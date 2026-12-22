//! The mTLS listener: sessions, turn leases, batches and adapter chunks.

use std::{pin::Pin, sync::Arc, time::Duration};

use futures_util::{Stream, stream};
use localrsi_types::{
    cluster::{ClusterNode, NodeState, RolloutBatch},
    error::ErrorReport,
    hardware::HardwareProfile,
    id::{ContentHash, NodeId},
    schema,
    time::UnixMillis,
};
use prost::Message as _;
use proto::{
    cluster_server::Cluster, coordinator_message::Message as Down,
    submit_turn_result_request::Result as Outcome, worker_message::Message as Up,
};
use tokio::{sync::mpsc, time::Instant};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status, Streaming};

use crate::{
    auth,
    calibration::CalibrationSet,
    hub::{Hub, NodeEntry, Session, TICK, VERSIONS_KEPT, announcement, lease_key, wrong_base},
    lease::{LEASE_MS, PREFIXES_MAX, Verdict},
    proto,
    staleness::Offer,
    wire,
};

/// Longest wait of `ClaimTurn`.
const POLL_MAX: Duration = Duration::from_secs(10);
const HELLO_WAIT: Duration = Duration::from_secs(10);
/// Hard cap of `TierPlan::slots`.
const SLOTS_MAX: u32 = 128;
/// Leases in one heartbeat. A worker has at most [`SLOTS_MAX`].
const LEASES_MAX: usize = 256;
const HARDWARE_JSON_MAX: usize = 64 * 1024;
const OUTBOUND: usize = 256;

pub(crate) struct Service(pub Arc<Hub>);

type Responses<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

/// Checked `WorkerHello`.
struct Hello {
    hardware: HardwareProfile,
    slots: u32,
    base: ContentHash,
    tokenizer: ContentHash,
}

impl Hello {
    fn read(hello: proto::WorkerHello) -> Result<Self, Status> {
        if hello.hardware_json.len() > HARDWARE_JSON_MAX || hello.slots == 0 {
            return Err(wire::invalid("hello"));
        }
        let hardware: HardwareProfile = serde_json::from_str(&hello.hardware_json)
            .map_err(|_| wire::invalid("hardware profile"))?;
        schema::check(
            "hardware profile",
            hardware.schema_version,
            schema::HARDWARE_PROFILE,
        )
        .map_err(|_| wire::invalid("hardware profile"))?;
        Ok(Self {
            hardware,
            slots: hello.slots.min(SLOTS_MAX),
            base: wire::hash32(&hello.base_weights_hash, "base weights hash")?,
            tokenizer: wire::hash32(&hello.tokenizer_hash, "tokenizer hash")?,
        })
    }
}

impl Service {
    /// Registers the session and queues what the worker needs first.
    fn connect(
        &self,
        node: NodeId,
        hello: Hello,
        address: String,
        outbound: mpsc::Sender<Result<proto::CoordinatorMessage, Status>>,
        stop: CancellationToken,
    ) -> Result<(u64, ClusterNode), Status> {
        let hub = &self.0;
        let now = hub.now();
        let mut core = hub.core();
        if core.base.is_some_and(|base| base != hello.base) {
            core.gate.report.wrong_base += 1;
            return Err(wrong_base());
        }
        // A tokenizer that differs from that of the other nodes would mix token IDs.
        let other = core
            .nodes
            .iter()
            .filter(|(id, entry)| **id != node && entry.session.is_some())
            .find(|(_, entry)| entry.base == hello.base && entry.tokenizer != hello.tokenizer);
        if other.is_some() {
            core.gate.report.wrong_base += 1;
            return Err(Status::failed_precondition(
                "this node has another tokenizer than the cluster",
            ));
        }
        core.next_session += 1;
        let (id, current) = (core.next_session, core.current);
        // Turns of the session that this one replaces were never submitted.
        core.leases.node_lost(node, now);
        let announced = core
            .published
            .get(&current)
            .map(|published| announcement(&published.broadcast))
            .transpose()
            .map_err(|_| Status::internal("announcement"))?;
        let entry = core
            .nodes
            .get_mut(&node)
            .ok_or_else(|| Status::unauthenticated("this node was removed"))?;
        if let Some(old) = entry.session.take() {
            old.stop.cancel();
        }
        entry.session = Some(Session { id, outbound, stop });
        entry.calibrated = false;
        entry.draining = false;
        entry.must_reach = current;
        // The worker may hold a version from before a restart of the coordinator, when the same
        // number could mean other weights. Only what it confirms in this session counts.
        entry.held.clear();
        entry.base = hello.base;
        entry.tokenizer = hello.tokenizer;
        entry.free_slots = hello.slots;
        entry.node.hardware = hello.hardware;
        entry.node.slots = hello.slots;
        entry.node.adapter_version = 0;
        entry.node.address = address;
        entry.node.logprob_drift = None;
        entry.node.last_heartbeat = UnixMillis(now);
        entry.send(Down::Calibration(CalibrationSet::request(
            hub.calibration.get(),
        )));
        if let Some(announced) = announced {
            entry.send(announced);
        }
        core.refresh(node);
        let view = core
            .nodes
            .get(&node)
            .map(|entry| entry.node.clone())
            .ok_or_else(|| Status::internal("node"))?;
        drop(core);
        hub.nodes_changed.notify_waiters();
        Ok((id, view))
    }

    fn receive(hub: &Hub, node: NodeId, session: u64, message: Up) -> Result<(), Status> {
        let now = hub.now();
        let mut core = hub.core();
        let current = core.current;
        let entry = core
            .nodes
            .get_mut(&node)
            .filter(|entry| {
                entry
                    .session
                    .as_ref()
                    .is_some_and(|known| known.id == session)
            })
            .ok_or_else(|| Status::aborted("the session was replaced"))?;
        entry.node.last_heartbeat = UnixMillis(now);
        match message {
            Up::Hello(_) => return Err(wire::invalid("second hello")),
            Up::Heartbeat(beat) => {
                if beat.adapter_version > current || !beat.tokens_per_second.is_finite() {
                    return Err(wire::invalid("heartbeat"));
                }
                entry.tokens_per_second = beat.tokens_per_second.max(0.0);
                entry.free_slots = beat.free_slots.min(entry.node.slots);
                let version = beat.adapter_version;
                entry.node.adapter_version = version;
                if version > 0 && !entry.held.contains(&version) {
                    entry.held.push(version);
                    if entry.held.len() > VERSIONS_KEPT {
                        entry.held.remove(0);
                    }
                    if let Some(published) = core.published.get_mut(&version) {
                        published.confirm(node);
                    }
                }
            }
            Up::Calibration(reply) => {
                entry.node.logprob_drift = hub.calibration.get().and_then(|set| set.drift(&reply));
                entry.calibrated = true;
            }
            Up::TaskFailed(failed) => {
                // Turn failures arrive with `SubmitTurnResult`. This reports trouble of the
                // node itself.
                let code = serde_json::from_str::<ErrorReport>(&failed.error_json)
                    .map_err(|_| wire::invalid("error report"))?
                    .code;
                let code: String = code
                    .chars()
                    .filter(char::is_ascii_graphic)
                    .take(64)
                    .collect();
                tracing::warn!(node = %entry.node.name, code, "a worker reported a failure");
                return Ok(());
            }
        }
        core.refresh(node);
        drop(core);
        hub.nodes_changed.notify_waiters();
        hub.work.notify_waiters();
        Ok(())
    }

    /// One attempt of `ClaimTurn`. `None`: the node has no session.
    fn try_claim(
        &self,
        node: NodeId,
        request: &proto::ClaimTurnRequest,
    ) -> Option<Vec<proto::LeasedTurn>> {
        let mut core = self.0.core();
        let state = core.refresh(node)?;
        if state == NodeState::Lost {
            return None;
        }
        if state != NodeState::Ready {
            return Some(vec![]);
        }
        let core = &mut *core;
        let (leases, nodes) = (&mut core.leases, &core.nodes);
        let entry = nodes.get(&node)?;
        let grants = leases.claim(
            node,
            request.free_lanes.min(entry.node.slots),
            &request.prefixes,
            self.0.now(),
            |version| entry.serves(version),
            |other| {
                nodes
                    .get(&other)
                    .is_some_and(|entry| entry.session.is_some())
            },
        );
        let turns = grants.into_iter().map(|grant| proto::LeasedTurn {
            task: Some(wire::task_to_wire(&grant.task, LEASE_MS)),
            token: Some(grant.token.into()),
            json_schema: grant.json_schema,
            token_logprobs: grant.token_logprobs,
            deadline_ms: grant.deadline_ms,
        });
        Some(turns.collect())
    }

    /// Everything about an uploaded batch except its age.
    fn check_batch(&self, node: NodeId, batch: &RolloutBatch) -> Result<Offer, Status> {
        let mut core = self.0.core();
        let current = core.current;
        let offer = core.gate.judge(current, batch.adapter_version);
        if batch.job_id != self.0.job_id || offer == Offer::Future {
            return Err(wire::invalid("job or adapter version"));
        }
        if offer == Offer::Stale {
            // Its hash may be from an earlier process, so nothing more can be checked.
            return Ok(offer);
        }
        let entry = core
            .nodes
            .get(&node)
            .ok_or_else(|| Status::unauthenticated("this node was removed"))?;
        if entry.tokenizer != batch.tokenizer_hash || core.base.is_some_and(|b| b != entry.base) {
            core.gate.report.wrong_base += 1;
            return Err(Status::failed_precondition(
                "the batch comes from another base model or tokenizer",
            ));
        }
        if core.hashes.get(&batch.adapter_version) != batch.adapter_hash.as_ref() {
            return Err(wire::invalid("adapter hash"));
        }
        Ok(offer)
    }
}

#[tonic::async_trait]
impl Cluster for Service {
    type SessionStream = Responses<proto::CoordinatorMessage>;

    async fn session(
        &self,
        request: Request<Streaming<proto::WorkerMessage>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let node = auth::caller(&request)?;
        let address = request
            .remote_addr()
            .map_or_else(String::new, |address| address.to_string());
        let mut inbound = request.into_inner();
        let first = tokio::time::timeout(HELLO_WAIT, inbound.message())
            .await
            .map_err(|_| Status::deadline_exceeded("no hello"))??;
        let Some(Up::Hello(hello)) = first.and_then(|message| message.message) else {
            return Err(wire::invalid("first message"));
        };
        let hello = Hello::read(hello)?;
        let (outbound, receiver) = mpsc::channel(OUTBOUND);
        let stop = self.0.stop.child_token();
        let (session, view) = self.connect(node, hello, address, outbound, stop.clone())?;
        self.0.save(&view).await.ok();

        let hub = Arc::clone(&self.0);
        tokio::spawn(async move {
            let ended = loop {
                let message = tokio::select! {
                    () = stop.cancelled() => break None,
                    message = inbound.message() => message,
                };
                let handled = match message {
                    Ok(Some(proto::WorkerMessage {
                        message: Some(message),
                    })) => Self::receive(&hub, node, session, message),
                    // An unknown message of a newer worker.
                    Ok(Some(_)) => Ok(()),
                    Ok(None) | Err(_) => break None,
                };
                if let Err(status) = handled {
                    break Some(status);
                }
            };
            if let Some(status) = ended {
                let sender = hub.core().nodes.get(&node).and_then(|entry| {
                    let known = entry.session.as_ref().filter(|known| known.id == session)?;
                    Some(known.outbound.clone())
                });
                if let Some(sender) = sender {
                    sender.try_send(Err(status)).ok();
                }
            }
            if let Some(view) = hub.lost(node, session) {
                hub.save(&view).await.ok();
            }
        });
        let messages = stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|message| (message, receiver))
        });
        Ok(Response::new(Box::pin(messages)))
    }

    async fn submit_batch(
        &self,
        request: Request<proto::RolloutBatch>,
    ) -> Result<Response<proto::BatchAck>, Status> {
        let node = auth::caller(&request)?;
        let hub = &self.0;
        let batch = wire::batch_from_wire(request.into_inner(), node)?;
        let offer = self.check_batch(node, &batch)?;
        let (seen, known, oldest_accepted) = {
            let mut core = hub.core();
            let seen = core.gate.was_seen(batch.batch_id);
            let known = batch
                .rollouts
                .iter()
                .all(|rollout| core.leases.produced(node, rollout.step_id));
            if seen {
                core.gate.report.duplicate += 1;
            } else if offer == Offer::Stale {
                core.gate.report.stale_dropped += 1;
            }
            (seen, known, core.gate.oldest_accepted(core.current))
        };
        let ack = |accepted| {
            Ok(Response::new(proto::BatchAck {
                accepted,
                oldest_accepted,
            }))
        };
        let Offer::Fresh { lag } = offer else {
            return ack(false);
        };
        if seen {
            return ack(true);
        }
        if !known {
            return ack(false);
        }
        if let Some(sink) = hub.sink.get() {
            // ARC-64: durable first, then the acknowledgement. The sink itself recognizes a
            // batch that was stored before a restart.
            let fresh = sink
                .store(&batch)
                .await
                .map_err(|_| Status::unavailable("the batch could not be stored"))?;
            let mut core = hub.core();
            if core.gate.mark_seen(batch.batch_id) && fresh {
                core.gate.count_accepted(lag);
            } else {
                core.gate.report.duplicate += 1;
            }
        } else {
            let mut core = hub.core();
            if !core.gate.has_room() {
                return Err(Status::resource_exhausted("the trainer is behind"));
            }
            if core.gate.mark_seen(batch.batch_id) {
                core.gate.keep(batch);
            } else {
                core.gate.report.duplicate += 1;
            }
        }
        ack(true)
    }

    type FetchAdapterStream = Responses<proto::AdapterChunk>;

    async fn fetch_adapter(
        &self,
        request: Request<proto::FetchAdapterRequest>,
    ) -> Result<Response<Self::FetchAdapterStream>, Status> {
        let node = auth::caller(&request)?;
        let request = request.into_inner();
        let hash = wire::hash32(&request.adapter_hash, "adapter hash")?;
        let (version, bytes, chunk_bytes, chunks) = {
            let core = self.0.core();
            let published = core
                .published
                .values()
                .find(|published| published.broadcast.adapter.adapter_hash == hash)
                .ok_or_else(|| Status::not_found("this adapter is not offered"))?;
            (
                published.report.version,
                Arc::clone(&published.bytes),
                published.broadcast.chunk_bytes as usize,
                published.broadcast.chunks,
            )
        };
        if request.first_chunk > chunks {
            return Err(wire::invalid("first chunk"));
        }
        let hub = Arc::clone(&self.0);
        let begun = Instant::now();
        let sent = (chunks - request.first_chunk) as usize;
        let chunks = stream::unfold(request.first_chunk, move |index| {
            let start = index as usize * chunk_bytes;
            let data = (index < chunks)
                .then(|| bytes.get(start..bytes.len().min(start + chunk_bytes)))
                .flatten()
                .map(<[u8]>::to_vec);
            let mut core = hub.core();
            let next = data.map(|data| {
                let chunk = proto::AdapterChunk { index, data };
                if let Some(published) = core.published.get_mut(&version) {
                    published.count_chunk(chunk.data.len(), chunk.encoded_len());
                }
                #[cfg(test)]
                let chunk = damage(&mut core.damage, chunk);
                (Ok(chunk), index + 1)
            });
            if next.is_none()
                && sent > 0
                && let Some(entry) = core.nodes.get_mut(&node)
            {
                measure(entry, sent * chunk_bytes, begun.elapsed());
            }
            std::future::ready(next)
        });
        Ok(Response::new(Box::pin(chunks)))
    }

    async fn claim_turn(
        &self,
        request: Request<proto::ClaimTurnRequest>,
    ) -> Result<Response<proto::ClaimTurnResponse>, Status> {
        let node = auth::caller(&request)?;
        let request = request.into_inner();
        if request.free_lanes == 0 || request.prefixes.len() > PREFIXES_MAX {
            return Err(wire::invalid("claim"));
        }
        let end = Instant::now() + POLL_MAX;
        loop {
            // Listen before looking, so a turn that arrives in between is not missed.
            let mut work = std::pin::pin!(self.0.work.notified());
            work.as_mut().enable();
            let turns = self
                .try_claim(node, &request)
                .ok_or_else(|| Status::failed_precondition("open a session first"))?;
            if !turns.is_empty() || Instant::now() >= end || self.0.stop.is_cancelled() {
                return Ok(Response::new(proto::ClaimTurnResponse { turns }));
            }
            tokio::select! {
                () = &mut work => {}
                () = tokio::time::sleep_until(end.min(Instant::now() + 4 * TICK)) => {}
                () = self.0.stop.cancelled() => {}
            }
        }
    }

    async fn heartbeat_lease(
        &self,
        request: Request<proto::HeartbeatLeaseRequest>,
    ) -> Result<Response<proto::HeartbeatLeaseResponse>, Status> {
        let node = auth::caller(&request)?;
        let leases = keys(request.into_inner().leases)?;
        let now = self.0.now();
        let mut core = self.0.core();
        // Any lease heartbeat shows that the node is alive (ARC-63).
        if let Some(entry) = core.nodes.get_mut(&node) {
            entry.node.last_heartbeat = UnixMillis(now);
        }
        let verdicts = leases
            .into_iter()
            .map(|(step, token)| {
                let verdict = if core.leases.heartbeat(node, step, token, now) {
                    proto::LeaseVerdict::Held
                } else {
                    proto::LeaseVerdict::Fenced
                };
                verdict.into()
            })
            .collect();
        Ok(Response::new(proto::HeartbeatLeaseResponse { verdicts }))
    }

    async fn submit_turn_result(
        &self,
        request: Request<proto::SubmitTurnResultRequest>,
    ) -> Result<Response<proto::SubmitTurnResultResponse>, Status> {
        let node = auth::caller(&request)?;
        let request = request.into_inner();
        let (step, token) = lease_key(&request.step_id, request.token)?;
        let content = wire::hash32(&request.content_hash, "content hash")?;
        let result = request.result.ok_or_else(|| wire::invalid("result"))?;
        let (text, trace) = match &result {
            Outcome::Output(output) => {
                wire::finish_from_wire(output.finish)?;
                let trace = output.trace.clone().map(wire::rollout_from_wire);
                (&output.text, trace.transpose()?)
            }
            Outcome::ErrorJson(json) => {
                serde_json::from_str::<ErrorReport>(json)
                    .map_err(|_| wire::invalid("error report"))?;
                (json, None)
            }
        };
        if wire::blob_hash(text) != content {
            return Err(wire::invalid("content hash"));
        }
        let now = self.0.now();
        let mut core = self.0.core();
        if let Some(turn) = core.leases.held(node, step, token, now)
            && let Outcome::Output(output) = &result
        {
            // The lease stays open after these errors. It ends by expiry or by a better answer.
            if output.adapter_version != turn.task.adapter_version {
                return Err(wire::invalid("adapter version"));
            }
            let trace_fits = match &trace {
                None => !turn.token_logprobs,
                Some(trace) => {
                    turn.token_logprobs
                        && trace.step_id == step
                        && trace.prompt_tokens_hash == wire::prompt_hash(&turn.task.messages)
                }
            };
            if !trace_fits {
                return Err(wire::invalid("token trace"));
            }
        }
        let verdict = match core.leases.submit(node, step, token, content, result, now) {
            Verdict::Accepted => proto::SubmitVerdict::Accepted,
            Verdict::Duplicate => proto::SubmitVerdict::Duplicate,
            Verdict::Fenced => proto::SubmitVerdict::Fenced,
        };
        Ok(Response::new(proto::SubmitTurnResultResponse {
            verdict: verdict.into(),
        }))
    }

    async fn revoke_lease(
        &self,
        request: Request<proto::RevokeLeaseRequest>,
    ) -> Result<Response<proto::RevokeLeaseResponse>, Status> {
        let node = auth::caller(&request)?;
        let leases = keys(request.into_inner().leases)?;
        let now = self.0.now();
        {
            let mut core = self.0.core();
            for (step, token) in leases {
                core.leases.give_back(node, step, token, now);
            }
        }
        self.0.work.notify_waiters();
        Ok(Response::new(proto::RevokeLeaseResponse {}))
    }
}

type Key = (localrsi_types::id::StepId, crate::lease::LeaseToken);

fn keys(leases: Vec<proto::HeldLease>) -> Result<Vec<Key>, Status> {
    if leases.len() > LEASES_MAX {
        return Err(wire::invalid("number of leases"));
    }
    leases
        .into_iter()
        .map(|lease| lease_key(&lease.step_id, lease.token))
        .collect()
}

/// Speed of a whole transfer as the sender sees it. Good to a few percent for adapters of
/// several MB, and too high for small ones, which fit into the socket buffers.
fn measure(entry: &mut NodeEntry, bytes: usize, elapsed: Duration) {
    let micros = elapsed.as_micros().max(1);
    let speed = bytes as u128 * 1_000_000 / micros;
    entry.node.link_bytes_per_second = u64::try_from(speed).unwrap_or(u64::MAX);
}

#[cfg(test)]
fn damage(planned: &mut Vec<u32>, mut chunk: proto::AdapterChunk) -> proto::AdapterChunk {
    if let Some(place) = planned.iter().position(|index| *index == chunk.index) {
        planned.remove(place);
        let middle = chunk.data.len() / 2;
        chunk.data[middle] ^= 1;
    }
    chunk
}
