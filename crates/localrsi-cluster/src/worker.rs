//! The rollout worker: pulls turns, generates them with a local backend and returns the text
//! (`08`, section 9.1). It has no database, no partition file and no credential of either.

use std::{
    collections::{BTreeMap, HashMap},
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

use futures_util::{StreamExt as _, stream};
use localrsi_types::{
    cluster::{AdapterBroadcast, Rollout, RolloutTask},
    error::{ClusterError, InferenceError},
    hardware::HardwareProfile,
    id::{ContentHash, StepId, TrainingJobId},
    inference::{
        CompletionChunk, CompletionRequest, FinishReason, InferenceBackend, LoraAdapterRef,
        TokenTrace, TokenUsage,
    },
    schema,
};
use proto::{
    coordinator_message::Message as Down, submit_turn_result_request::Result as Outcome,
    worker_message::Message as Up,
};
use tokio::{
    sync::mpsc,
    task::{AbortHandle, JoinHandle, JoinSet},
    time::{Instant, MissedTickBehavior, timeout},
};
use tokio_util::sync::CancellationToken;
use tonic::{Code, Status};

use crate::{
    adapters,
    calibration::SequenceScorer,
    client::{WorkerClient, call_error},
    hub::{VERSIONS_KEPT, project_dir},
    identity::{refused, transport},
    lease::{LEASE_MS, LeaseToken},
    proto, wire,
};

const BEAT: Duration = Duration::from_secs(2);
/// CP-143: after this many heartbeats without an answer the work is for nobody.
const BEATS_MISSED_MAX: u32 = 3;
const RETRY_MIN: Duration = Duration::from_millis(250);
const RETRY_MAX: Duration = Duration::from_secs(5);
/// Text of one turn. Leaves room for the trace in a 4 MiB message.
const TEXT_MAX: usize = 1024 * 1024;
/// Time for `RevokeLease` at the end.
const FAREWELL: Duration = Duration::from_secs(2);

/// What a worker can do beyond its backend.
#[derive(Clone, Default)]
pub struct WorkerOptions {
    /// Without it the node joins with an unknown log-probability drift (TR-42).
    pub scorer: Option<Arc<dyn SequenceScorer>>,
    /// `None`: derived from the base model, because `ModelDescriptor` has no tokenizer hash.
    pub tokenizer_hash: Option<ContentHash>,
}

/// State that outlives a connection.
struct Worker {
    backend: Arc<dyn InferenceBackend>,
    hardware_json: String,
    options: WorkerOptions,
    project_dir: PathBuf,
    base: ContentHash,
    tokenizer: ContentHash,
    /// Adapters that the backend has loaded, by version. At most [`VERSIONS_KEPT`].
    loaded: BTreeMap<u64, LoraAdapterRef>,
}

struct Held {
    token: LeaseToken,
    tokens: Arc<AtomicU32>,
    abort: AbortHandle,
}

impl Held {
    fn wire(&self, step: StepId) -> proto::HeldLease {
        proto::HeldLease {
            step_id: step.0.to_vec(),
            token: Some(self.token.into()),
            tokens_generated: self.tokens.load(Ordering::Relaxed),
        }
    }
}

enum End {
    Cancelled,
    Drained,
}

pub(crate) async fn serve(
    coordinator: SocketAddr,
    identity_dir: PathBuf,
    backend: Arc<dyn InferenceBackend>,
    hardware: HardwareProfile,
    options: WorkerOptions,
    cancel: CancellationToken,
) -> Result<(), ClusterError> {
    let base = wire::base_hash(backend.descriptor());
    let mut worker = Worker {
        hardware_json: serde_json::to_string(&hardware).map_err(transport)?,
        project_dir: project_dir(&identity_dir),
        base,
        tokenizer: options
            .tokenizer_hash
            .unwrap_or_else(|| wire::tokenizer_hash(base)),
        backend,
        options,
        loaded: BTreeMap::new(),
    };
    let mut wait = RETRY_MIN;
    loop {
        let begun = Instant::now();
        let attempt = async {
            let client = WorkerClient::connect(coordinator, identity_dir.clone()).await?;
            worker.run(&client, &cancel).await
        };
        let ended = tokio::select! {
            // `run` handles the token itself, because it has leases to return.
            biased;
            ended = attempt => ended,
            () = async {
                cancel.cancelled().await;
                tokio::time::sleep(2 * FAREWELL).await;
            } => return Ok(()),
        };
        match ended {
            Ok(End::Cancelled | End::Drained) => return Ok(()),
            // Not paired, revoked, or another base model. Repeating would not help.
            Err(error @ (ClusterError::Refused { .. } | ClusterError::NotImplemented(_))) => {
                return Err(error);
            }
            Err(error) => tracing::info!(%error, "no connection to the coordinator, retrying"),
        }
        if begun.elapsed() > RETRY_MAX {
            wait = RETRY_MIN;
        }
        tokio::select! {
            () = cancel.cancelled() => return Ok(()),
            () = tokio::time::sleep(wait) => {}
        }
        wait = RETRY_MAX.min(2 * wait);
    }
}

fn up(message: Up) -> proto::WorkerMessage {
    proto::WorkerMessage {
        message: Some(message),
    }
}

/// The task ends with the session.
struct Aborting<T>(JoinHandle<T>);

impl<T> Drop for Aborting<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn finished<T>(task: &mut Option<Aborting<T>>) -> Result<T, ClusterError> {
    match task {
        Some(running) => (&mut running.0).await.map_err(transport),
        None => std::future::pending().await,
    }
}

type Claimed = Result<Vec<proto::LeasedTurn>, Status>;
type Beaten = Option<Result<Vec<proto::LeaseVerdict>, Status>>;

impl Worker {
    fn hello(&self) -> Up {
        Up::Hello(proto::WorkerHello {
            hardware_json: self.hardware_json.clone(),
            slots: self.backend.slots().max(1),
            adapter_version: self.loaded.keys().next_back().copied().unwrap_or(0),
            base_weights_hash: self.base.0.to_vec(),
            tokenizer_hash: self.tokenizer.0.to_vec(),
            backend_version: format!("{:?}", self.backend.descriptor().backend),
        })
    }

    async fn calibrate(&self, request: proto::CalibrationRequest) -> proto::CalibrationReply {
        let mut sequences = vec![];
        if let Some(scorer) = &self.options.scorer {
            for sequence in request.sequences {
                match scorer.score(&sequence.tokens).await {
                    Ok(logprobs) => sequences.push(proto::TokenLogprobs { logprobs }),
                    // An incomplete reply means "unknown".
                    Err(_) => break,
                }
            }
        }
        proto::CalibrationReply { sequences }
    }

    /// One session, from hello to the end of the connection.
    async fn run(
        &mut self,
        client: &WorkerClient,
        cancel: &CancellationToken,
    ) -> Result<End, ClusterError> {
        let (sender, receiver) = mpsc::channel::<proto::WorkerMessage>(16);
        let lost = || transport("the session ended");
        sender.send(up(self.hello())).await.map_err(|_| lost())?;
        let messages = stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|message| (message, receiver))
        });
        let mut inbound = client.session(messages).await.map_err(call_error)?;

        let mut jobs: JoinSet<StepId> = JoinSet::new();
        let mut held: HashMap<StepId, Held> = HashMap::new();
        let mut claim: Option<Aborting<Claimed>> = None;
        let mut beating: Option<Aborting<Beaten>> = None;
        let mut syncing: Option<Aborting<Result<LoraAdapterRef, ClusterError>>> = None;
        let mut beat = tokio::time::interval(BEAT);
        beat.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let (mut calibrated, mut draining, mut missed) = (false, false, 0);
        // Newest version that this session announced and the backend loaded.
        let mut serving = 0;
        let mut meter = Meter::new();

        loop {
            let busy = u32::try_from(held.len()).unwrap_or(u32::MAX);
            let free = self.backend.slots().saturating_sub(busy);
            if draining && held.is_empty() && claim.is_none() {
                return Ok(End::Drained);
            }
            if calibrated && !draining && free > 0 && claim.is_none() {
                let (client, request) = (
                    client.clone(),
                    proto::ClaimTurnRequest {
                        free_lanes: free,
                        adapter_version: serving,
                        prefixes: vec![],
                    },
                );
                claim = Some(Aborting(tokio::spawn(async move {
                    client.claim_turn(request).await
                })));
            }
            tokio::select! {
                () = cancel.cancelled() => {
                    // A turn that a running claim is about to bring expires on its own.
                    let leases = held.iter().map(|(step, held)| held.wire(*step)).collect();
                    timeout(FAREWELL, client.revoke_lease(leases, "worker stops")).await.ok();
                    return Ok(End::Cancelled);
                }
                message = inbound.message() => {
                    let message = message.map_err(call_error)?.ok_or_else(lost)?;
                    match message.message {
                        Some(Down::Adapter(announced)) => {
                            let broadcast = read_broadcast(announced)?;
                            syncing = Some(self.sync(client, broadcast));
                        }
                        Some(Down::Cancel(cancel)) => {
                            let step = wire::id16(&cancel.step_id, "step ID").map(StepId);
                            let token = wire::token(cancel.token);
                            if let (Ok(step), Ok(token)) = (step, token)
                                && held.get(&step).is_some_and(|held| held.token == token)
                                && let Some(held) = held.remove(&step)
                            {
                                held.abort.abort();
                            }
                        }
                        Some(Down::Drain(_)) => draining = true,
                        Some(Down::Calibration(request)) => {
                            let reply = self.calibrate(request).await;
                            sender.send(up(Up::Calibration(reply))).await.map_err(|_| lost())?;
                            calibrated = true;
                        }
                        // A message of a newer coordinator.
                        None => {}
                    }
                }
                _ = beat.tick() => {
                    sender
                        .send(up(meter.heartbeat(serving, free, &held)))
                        .await
                        .map_err(|_| lost())?;
                    if beating.is_none() && !held.is_empty() {
                        let steps: Vec<StepId> = held.keys().copied().collect();
                        let leases: Vec<_> =
                            held.iter().map(|(step, held)| held.wire(*step)).collect();
                        let (client, sent) = (client.clone(), steps.len());
                        debug_assert_eq!(leases.len(), sent);
                        beating = Some(Aborting(tokio::spawn(async move {
                            timeout(BEAT, client.heartbeat_lease(leases)).await.ok()
                        })));
                        meter.asked = steps;
                    }
                }
                answer = finished(&mut beating) => {
                    beating = None;
                    if let Some(Ok(verdicts)) = answer? {
                        missed = 0;
                        for (step, verdict) in meter.asked.drain(..).zip(verdicts) {
                            // `UNSPECIFIED` counts as fenced.
                            if verdict != proto::LeaseVerdict::Held
                                && let Some(held) = held.remove(&step)
                            {
                                held.abort.abort();
                            }
                        }
                    } else {
                        missed += 1;
                        if missed >= BEATS_MISSED_MAX {
                            return Err(transport("the coordinator does not answer"));
                        }
                    }
                }
                turns = finished(&mut claim) => {
                    claim = None;
                    match turns? {
                        Ok(turns) => {
                            for turn in turns {
                                self.start(client, turn, &mut jobs, &mut held).await;
                            }
                        }
                        Err(status) if matches!(
                            status.code(),
                            Code::Unauthenticated | Code::FailedPrecondition
                        ) => {
                            // The session is over. Its stream says why.
                            calibrated = false;
                        }
                        Err(status) => return Err(call_error(status)),
                    }
                }
                Some(done) = jobs.join_next_with_id() => {
                    match done {
                        Ok((id, step)) => {
                            if held.get(&step).is_some_and(|held| held.abort.id() == id) {
                                held.remove(&step);
                            }
                        }
                        // Aborted, or it panicked. Then the lease expires and moves on.
                        Err(error) => held.retain(|_, held| held.abort.id() != error.id()),
                    }
                }
                adapter = finished(&mut syncing) => {
                    syncing = None;
                    let adapter = adapter??;
                    serving = adapter.version;
                    self.loaded.insert(serving, adapter);
                    self.unload_old();
                    // At once, because the coordinator waits for it.
                    sender
                        .send(up(meter.heartbeat(serving, free, &held)))
                        .await
                        .map_err(|_| lost())?;
                }
            }
        }
    }

    /// Fetches, checks, installs and loads an adapter while the old one keeps serving.
    fn sync(
        &mut self,
        client: &WorkerClient,
        broadcast: AdapterBroadcast,
    ) -> Aborting<Result<LoraAdapterRef, ClusterError>> {
        let version = broadcast.adapter.version;
        let hash = broadcast.adapter.adapter_hash;
        let ready = self
            .loaded
            .get(&version)
            .filter(|known| known.adapter_hash == hash)
            .cloned();
        // After a restart the coordinator may use old numbers for new weights.
        self.loaded
            .retain(|known, _| *known < version || (*known == version && ready.is_some()));
        let (client, backend) = (client.clone(), Arc::clone(&self.backend));
        let project_dir = self.project_dir.clone();
        Aborting(tokio::spawn(async move {
            if let Some(ready) = ready {
                return Ok(ready);
            }
            let mut wait = RETRY_MIN;
            loop {
                let error = match obtain(&client, &backend, &project_dir, &broadcast).await {
                    Ok(adapter) => return Ok(adapter),
                    Err(error) => error,
                };
                // Until it works, or a newer version replaces this task. The node keeps its old
                // version, and the coordinator gives it no turn that needs the new one.
                tracing::warn!(version, %error, "the adapter is not in use yet, retrying");
                tokio::time::sleep(wait).await;
                wait = RETRY_MAX.min(2 * wait);
            }
        }))
    }

    fn unload_old(&mut self) {
        while self.loaded.len() > VERSIONS_KEPT {
            if let Some((version, old)) = self.loaded.pop_first() {
                let backend = Arc::clone(&self.backend);
                // Waits for turns that still use it (CP-147).
                tokio::spawn(async move {
                    if let Err(error) = backend.unload_adapter(old.adapter_hash).await {
                        tracing::warn!(version, %error, "an old adapter stays loaded");
                    }
                });
            }
        }
    }

    async fn start(
        &self,
        client: &WorkerClient,
        turn: proto::LeasedTurn,
        jobs: &mut JoinSet<StepId>,
        held: &mut HashMap<StepId, Held>,
    ) {
        let lease = proto::HeldLease {
            step_id: turn
                .task
                .as_ref()
                .map_or(vec![], |task| task.step_id.clone()),
            token: turn.token,
            tokens_generated: 0,
        };
        let parsed = turn
            .task
            .ok_or_else(|| wire::invalid("task"))
            .and_then(wire::task_from_wire)
            .and_then(|task| Ok((task, wire::token(turn.token)?)));
        let adapter = |task: &RolloutTask| match task.adapter_version {
            0 => Some(None),
            version => self.loaded.get(&version).cloned().map(Some),
        };
        let Ok((task, token, adapter)) = parsed.and_then(|(task, token)| {
            let adapter = adapter(&task).ok_or_else(|| wire::invalid("adapter version"))?;
            Ok((task, token, adapter))
        }) else {
            // Another node may be able to serve it.
            client.revoke_lease(vec![lease], "cannot serve").await.ok();
            return;
        };
        let step = task.step_id;
        let tokens = Arc::new(AtomicU32::new(0));
        let request = CompletionRequest {
            schema_version: schema::COMPLETION_REQUEST,
            step_id: step,
            model: self.backend.descriptor().id.clone(),
            messages: task.messages,
            sampling: task.sampling,
            json_schema: turn.json_schema,
            token_logprobs: turn.token_logprobs,
            adapter,
            deadline_ms: turn.deadline_ms,
            hint: None,
            guard: Default::default(),
        };
        let job = Job {
            client: client.clone(),
            backend: Arc::clone(&self.backend),
            token,
            adapter_version: task.adapter_version,
            tokens: Arc::clone(&tokens),
        };
        let abort = jobs.spawn(async move {
            job.run(request).await;
            step
        });
        let known = Held {
            token,
            tokens,
            abort,
        };
        if let Some(old) = held.insert(step, known) {
            // The same step under a newer lease.
            old.abort.abort();
        }
    }
}

/// Tokens per second over the last heartbeats, for `cluster status`.
struct Meter {
    last: Instant,
    /// Tokens of each running step at the last heartbeat.
    counted: HashMap<StepId, u32>,
    /// Steps in the lease heartbeat that is on its way, in order.
    asked: Vec<StepId>,
}

impl Meter {
    fn new() -> Self {
        Self {
            last: Instant::now(),
            counted: HashMap::new(),
            asked: vec![],
        }
    }

    fn heartbeat(&mut self, adapter_version: u64, free: u32, held: &HashMap<StepId, Held>) -> Up {
        let now: HashMap<StepId, u32> = held
            .iter()
            .map(|(step, held)| (*step, held.tokens.load(Ordering::Relaxed)))
            .collect();
        let new: u32 = now
            .iter()
            .map(|(step, count)| count.saturating_sub(self.counted.get(step).copied().unwrap_or(0)))
            .sum();
        let seconds = self.last.elapsed().as_secs_f32().max(0.001);
        self.counted = now;
        self.last = Instant::now();
        Up::Heartbeat(proto::Heartbeat {
            adapter_version,
            free_slots: free,
            tokens_per_second: new as f32 / seconds,
        })
    }
}

fn read_broadcast(announced: proto::AdapterBroadcast) -> Result<AdapterBroadcast, ClusterError> {
    let broadcast = AdapterBroadcast {
        schema_version: announced.schema_version,
        job_id: TrainingJobId(wire::id16(&announced.job_id, "job ID").map_err(call_error)?),
        adapter: serde_json::from_str(&announced.adapter_json)
            .map_err(|_| refused("the coordinator sent a malformed adapter"))?,
        chunk_bytes: announced.chunk_bytes,
        chunks: announced.chunks,
        oldest_accepted: announced.oldest_accepted,
    };
    adapters::check_broadcast(&broadcast)?;
    Ok(broadcast)
}

/// Pull chunks, verify, write a temporary file, fsync, rename, load (`02`, section 8.1).
async fn obtain(
    client: &WorkerClient,
    backend: &Arc<dyn InferenceBackend>,
    project_dir: &std::path::Path,
    broadcast: &AdapterBroadcast,
) -> Result<LoraAdapterRef, ClusterError> {
    let local = adapters::local_reference(&broadcast.adapter);
    let (root, wanted) = (project_dir.to_owned(), local.clone());
    let present = tokio::task::spawn_blocking(move || adapters::read_file(&root, &wanted).is_ok())
        .await
        .map_err(transport)?;
    if !present {
        let bytes = client.fetch(broadcast).await?;
        let (root, adapter) = (project_dir.to_owned(), broadcast.adapter.clone());
        tokio::task::spawn_blocking(move || adapters::install(&root, &adapter, &bytes))
            .await
            .map_err(transport)??;
    }
    backend.load_adapter(&local).await.map_err(transport)?;
    Ok(local)
}

struct Job {
    client: WorkerClient,
    backend: Arc<dyn InferenceBackend>,
    token: LeaseToken,
    adapter_version: u64,
    tokens: Arc<AtomicU32>,
}

impl Job {
    async fn run(self, request: CompletionRequest) {
        let step = request.step_id;
        let result = match self.generate(request).await {
            Ok(output) => Outcome::Output(output),
            Err(error) => match serde_json::to_string(&wire::report(&error)) {
                Ok(json) => Outcome::ErrorJson(json),
                // The lease expires and the turn moves on.
                Err(_) => return,
            },
        };
        let content = match &result {
            Outcome::Output(output) => wire::blob_hash(&output.text),
            Outcome::ErrorJson(json) => wire::blob_hash(json),
        };
        let request = proto::SubmitTurnResultRequest {
            step_id: step.0.to_vec(),
            token: Some(self.token.into()),
            content_hash: content.0.to_vec(),
            result: Some(result),
        };
        // CP-141: the answer may be lost, so the call is repeated until the lease must be over.
        let end = Instant::now() + Duration::from_millis(LEASE_MS.into());
        let mut wait = RETRY_MIN;
        while Instant::now() < end {
            let answer = self.client.submit_turn_result(request.clone()).await;
            match answer.map_err(call_error) {
                Ok(_) => return,
                Err(ClusterError::Transport(_)) => {
                    tokio::time::sleep(wait).await;
                    wait *= 2;
                }
                Err(error) => {
                    tracing::warn!(%step, %error, "the coordinator refused a result");
                    return;
                }
            }
        }
    }

    async fn generate(
        &self,
        request: CompletionRequest,
    ) -> Result<proto::TurnOutput, InferenceError> {
        let protocol = |reason: &str| InferenceError::Protocol {
            reason: reason.to_owned(),
        };
        let (step, wants_trace) = (request.step_id, request.token_logprobs);
        let prompt = wire::prompt_hash(&request.messages);
        let mut chunks = self.backend.complete(request).await?;
        let (mut text, mut calls) = (String::new(), String::new());
        let (mut tokens, mut logprobs) = (vec![], vec![]);
        let mut end: Option<(FinishReason, TokenUsage)> = None;
        while let Some(chunk) = chunks.next().await {
            match chunk? {
                CompletionChunk::Text { delta } => {
                    text.push_str(delta.get());
                    self.tokens.fetch_add(1, Ordering::Relaxed);
                }
                CompletionChunk::Tokens { trace } => {
                    tokens.extend_from_slice(trace.tokens());
                    logprobs.extend_from_slice(trace.logprobs());
                }
                CompletionChunk::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => {
                    let call = wire::WireToolCall {
                        id,
                        name,
                        arguments: arguments_json.into_inner(),
                    };
                    wire::push_tool_call(&mut calls, &call)
                        .map_err(|_| protocol("a tool call cannot be encoded"))?;
                }
                CompletionChunk::Finished { reason, usage } => {
                    end = Some((reason, usage));
                    break;
                }
            }
            if text.len() + calls.len() > TEXT_MAX {
                return Err(protocol("the output is too long"));
            }
        }
        let (finish, usage) = end.ok_or_else(|| protocol("the stream ended early"))?;
        text.push_str(&calls);
        let trace = wants_trace
            .then(|| {
                TokenTrace::new(tokens, logprobs).map(|completion| {
                    wire::rollout_to_wire(&Rollout {
                        step_id: step,
                        prompt_tokens_hash: prompt,
                        completion,
                        finish,
                    })
                })
            })
            .transpose()?;
        Ok(proto::TurnOutput {
            text,
            finish: wire::finish_to_wire(finish).into(),
            prompt_tokens: usage.prompt_tokens,
            cached_prompt_tokens: usage.cached_prompt_tokens,
            completion_tokens: usage.completion_tokens,
            adapter_version: self.adapter_version,
            trace,
        })
    }
}
