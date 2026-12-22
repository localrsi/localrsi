//! State that the gRPC handlers, the rollout pool and the turn backend share.
//!
//! One mutex guards leases, nodes and adapter versions. It is held for map operations only,
//! never across an `await`.

use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::Duration,
};

use localrsi_types::{
    cluster::{AdapterBroadcast, ClusterNode, NodeState},
    error::{ClusterError, StoreError},
    id::{ContentHash, NodeId, StepId, TrainingJobId},
    redact::Redactor,
    store::ProjectStore,
    time::Clock,
};
use tokio::sync::{
    Notify,
    mpsc::{Sender, UnboundedReceiver, unbounded_channel},
};
use tokio_util::sync::CancellationToken;
use tonic::Status;

use crate::{
    adapters::{self, BroadcastReport, Published},
    auth::Members,
    calibration::{CalibrationSet, DRIFT_MAX},
    identity::{refused, transport},
    lease::{LeaseTable, LeaseToken, Turn, TurnEvent},
    proto,
    staleness::{BatchSink, StalenessGate},
};

/// A node without a heartbeat for this long is `Lost` (ARC-63).
const NODE_TIMEOUT_MS: i64 = 6_000;
/// How often expiries are looked for. Also bounds how late a waiting worker steals a turn.
pub(crate) const TICK: Duration = Duration::from_millis(250);
/// Versions whose bytes stay in memory, and that a worker keeps loaded.
pub(crate) const VERSIONS_KEPT: usize = 2;
/// Longest wait of `publish` for the first node.
const PUBLISH_WAIT: Duration = Duration::from_secs(120);

pub(crate) type Outbound = Sender<Result<proto::CoordinatorMessage, Status>>;

pub(crate) struct Session {
    pub id: u64,
    pub outbound: Outbound,
    pub stop: CancellationToken,
}

pub(crate) struct NodeEntry {
    pub node: ClusterNode,
    pub session: Option<Session>,
    pub calibrated: bool,
    pub draining: bool,
    /// The version that was current when the node connected. It gets no turn before it has it.
    pub must_reach: u64,
    /// Versions the node reported in this session, newest last. At most [`VERSIONS_KEPT`].
    pub held: Vec<u64>,
    pub base: ContentHash,
    pub tokenizer: ContentHash,
    pub tokens_per_second: f32,
    pub free_slots: u32,
}

impl NodeEntry {
    /// A paired node that is not connected.
    pub fn offline(mut node: ClusterNode) -> Self {
        node.state = NodeState::Lost;
        Self {
            node,
            session: None,
            calibrated: false,
            draining: false,
            must_reach: 0,
            held: vec![],
            base: ContentHash([0; 32]),
            tokenizer: ContentHash([0; 32]),
            tokens_per_second: 0.0,
            free_slots: 0,
        }
    }

    pub fn serves(&self, version: u64) -> bool {
        // The base model stays loaded under every adapter.
        self.session.is_some() && (version == 0 || self.held.contains(&version))
    }

    pub fn recompute(&self) -> bool {
        self.node
            .logprob_drift
            .is_none_or(|drift| drift.get() > DRIFT_MAX)
    }

    pub fn send(&self, message: proto::coordinator_message::Message) {
        if let Some(session) = &self.session {
            let message = proto::CoordinatorMessage {
                message: Some(message),
            };
            if session.outbound.try_send(Ok(message)).is_err() {
                // It reads nothing any more. Reconnecting brings it up to date.
                session.stop.cancel();
            }
        }
    }
}

pub(crate) struct Core {
    pub leases: LeaseTable,
    pub gate: StalenessGate,
    pub nodes: HashMap<NodeId, NodeEntry>,
    /// Base model that every node must have. Unknown until the first model or adapter is named.
    pub base: Option<ContentHash>,
    pub current: u64,
    /// Every version of this process, for the checks on uploaded batches.
    pub hashes: BTreeMap<u64, ContentHash>,
    pub published: BTreeMap<u64, Published>,
    pub next_session: u64,
    pub next_batch: u64,
    max_lag: u64,
    /// Chunks to damage once, by index.
    #[cfg(test)]
    pub damage: Vec<u32>,
}

impl Core {
    /// Sets [`ClusterNode::state`] from what is known.
    pub fn refresh(&mut self, node: NodeId) -> Option<NodeState> {
        let (current, limit) = (self.current, self.max_lag.max(1));
        let entry = self.nodes.get_mut(&node)?;
        let version = entry.node.adapter_version;
        entry.node.state = if entry.session.is_none() {
            NodeState::Lost
        } else if entry.draining {
            NodeState::Draining
        } else if !entry.calibrated
            || version < entry.must_reach
            // CP-149: two versions behind, it syncs first.
            || current.saturating_sub(version) >= limit
        {
            NodeState::Syncing
        } else {
            NodeState::Ready
        };
        Some(entry.node.state)
    }

    pub fn views(&mut self) -> Vec<ClusterNode> {
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for id in ids {
            self.refresh(id);
        }
        let mut views: Vec<ClusterNode> = self
            .nodes
            .values()
            .map(|entry| entry.node.clone())
            .collect();
        views.sort_by(|a, b| a.name.cmp(&b.name));
        views
    }

    pub fn ready(&mut self) -> usize {
        let views = self.views();
        views
            .iter()
            .filter(|node| node.state == NodeState::Ready)
            .count()
    }

    fn servable(&self, version: u64) -> bool {
        version == 0
            || version == self.current
            || self.nodes.values().any(|entry| entry.serves(version))
    }
}

pub(crate) struct Hub {
    core: Mutex<Core>,
    /// Turns were queued, or a node may claim more than before.
    pub work: Notify,
    /// A node reported an adapter version or changed its state.
    pub nodes_changed: Notify,
    pub clock: Arc<dyn Clock>,
    pub project: Arc<dyn ProjectStore>,
    pub members: Arc<Members>,
    pub job_id: TrainingJobId,
    pub max_lag: u64,
    pub identity_dir: PathBuf,
    /// Parent of `identity_dir`. Adapter paths are relative to it (`02`, section 6.1).
    pub project_dir: PathBuf,
    /// Number of starts. `run_epoch` of the turns of `generate`.
    pub epoch: u64,
    pub stop: CancellationToken,
    pub redactor: OnceLock<Arc<dyn Redactor>>,
    pub sink: OnceLock<Arc<dyn BatchSink>>,
    pub calibration: OnceLock<CalibrationSet>,
}

/// Why a turn could not be queued.
#[derive(Debug)]
pub(crate) enum OpenError {
    AlreadyOpen,
    Version { version: u64, current: u64 },
}

/// Cancels the turn when its owner goes away, and tells the worker to stop.
pub(crate) struct TurnGuard {
    hub: Arc<Hub>,
    step: StepId,
    ticket: u64,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        // After the result was accepted there is nothing left to cancel.
        let mut core = self.hub.core();
        if let Some((node, token)) = core.leases.cancel(self.step, self.ticket)
            && let Some(entry) = core.nodes.get(&node)
        {
            entry.send(proto::coordinator_message::Message::Cancel(proto::Cancel {
                step_id: self.step.0.to_vec(),
                token: Some(token.into()),
            }));
        }
    }
}

pub(crate) fn store_error(error: StoreError) -> ClusterError {
    match error {
        StoreError::NotImplemented(error) => ClusterError::NotImplemented(error),
        error => transport(error),
    }
}

/// The directory above `identity_dir`.
pub(crate) fn project_dir(identity_dir: &std::path::Path) -> PathBuf {
    match identity_dir.parent() {
        Some(parent) if parent != std::path::Path::new("") => parent.to_owned(),
        _ => PathBuf::from("."),
    }
}

impl Hub {
    pub fn new(
        config: crate::CoordinatorConfig,
        project: Arc<dyn ProjectStore>,
        clock: Arc<dyn Clock>,
        epoch: u64,
    ) -> Self {
        Self {
            core: Mutex::new(Core {
                leases: LeaseTable::new(epoch),
                gate: StalenessGate::new(config.max_staleness),
                nodes: HashMap::new(),
                base: None,
                current: 0,
                hashes: BTreeMap::new(),
                published: BTreeMap::new(),
                next_session: 0,
                // Batch IDs hash this number. Starting above all earlier ones keeps them unique.
                next_batch: epoch << 32,
                max_lag: config.max_staleness,
                #[cfg(test)]
                damage: vec![],
            }),
            work: Notify::new(),
            nodes_changed: Notify::new(),
            clock,
            project,
            members: Arc::default(),
            job_id: config.job_id,
            max_lag: config.max_staleness,
            project_dir: project_dir(&config.identity_dir),
            identity_dir: config.identity_dir,
            epoch,
            stop: CancellationToken::new(),
            redactor: OnceLock::new(),
            sink: OnceLock::new(),
            calibration: OnceLock::new(),
        }
    }

    pub fn core(&self) -> std::sync::MutexGuard<'_, Core> {
        self.core.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn now(&self) -> i64 {
        self.clock.now().0
    }

    /// Names the base model of the cluster. Connected nodes with another one are dropped.
    pub fn expect_base(&self, base: ContentHash) -> Result<(), ClusterError> {
        let mut core = self.core();
        match core.base {
            Some(known) if known == base => Ok(()),
            Some(_) => Err(refused("the cluster already serves other base weights")),
            None => {
                core.base = Some(base);
                for entry in core.nodes.values().filter(|entry| entry.base != base) {
                    if let Some(session) = &entry.session {
                        session.outbound.try_send(Err(wrong_base())).ok();
                        session.stop.cancel();
                    }
                }
                Ok(())
            }
        }
    }

    pub fn open(
        self: &Arc<Self>,
        turn: Turn,
    ) -> Result<(UnboundedReceiver<TurnEvent>, TurnGuard), OpenError> {
        let (sender, receiver) = unbounded_channel();
        let step = turn.task.step_id;
        let version = turn.task.adapter_version;
        let ticket = {
            let mut core = self.core();
            if version > core.current || !core.servable(version) {
                return Err(OpenError::Version {
                    version,
                    current: core.current,
                });
            }
            core.leases
                .enqueue(turn, self.now(), sender)
                .ok_or(OpenError::AlreadyOpen)?
        };
        self.work.notify_waiters();
        let guard = TurnGuard {
            hub: Arc::clone(self),
            step,
            ticket,
        };
        Ok((receiver, guard))
    }

    /// Ends one session. A newer session of the same node is left alone.
    pub fn lost(&self, node: NodeId, session: u64) -> Option<ClusterNode> {
        let now = self.now();
        let view = {
            let mut core = self.core();
            let entry = core.nodes.get_mut(&node)?;
            if entry.session.as_ref()?.id != session {
                return None;
            }
            if let Some(session) = entry.session.take() {
                session.stop.cancel();
            }
            let turns = core.leases.node_lost(node, now);
            core.refresh(node);
            let view = core.nodes.get(&node)?.node.clone();
            tracing::info!(node = %view.name, turns, "node lost, its turns are queued again");
            view
        };
        self.work.notify_waiters();
        self.nodes_changed.notify_waiters();
        Some(view)
    }

    /// Expired leases, silent nodes, and turns that nobody can serve any more.
    fn tick(&self) -> Vec<ClusterNode> {
        let now = self.now();
        let silent: Vec<(NodeId, u64)> = {
            let mut core = self.core();
            core.leases.expire(now);
            let core = &mut *core;
            let (nodes, current) = (&core.nodes, core.current);
            core.leases.fail_unservable(current, |version| {
                version == 0
                    || version == current
                    || nodes.values().any(|entry| entry.serves(version))
            });
            nodes
                .iter()
                .filter(|(_, entry)| now - entry.node.last_heartbeat.0 >= NODE_TIMEOUT_MS)
                .filter_map(|(id, entry)| Some((*id, entry.session.as_ref()?.id)))
                .collect()
        };
        // Also wakes workers whose waiting time for another node's turn is over.
        self.work.notify_waiters();
        silent
            .into_iter()
            .filter_map(|(node, session)| self.lost(node, session))
            .collect()
    }

    pub async fn reap(self: Arc<Self>) {
        let mut timer = tokio::time::interval(TICK);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = self.stop.cancelled() => return,
                _ = timer.tick() => {}
            }
            for node in self.tick() {
                self.save(&node).await.ok();
            }
        }
    }

    /// Display data. The cluster works without it, so callers may ignore a failure.
    pub async fn save(&self, node: &ClusterNode) -> Result<(), ClusterError> {
        let saved = self.project.put_node(node).await;
        if let Err(error) = &saved {
            tracing::warn!(node = %node.name, %error, "the node record was not saved");
        }
        saved.map_err(store_error)
    }

    /// `RolloutPool::publish`: announce, then wait for the first node that serves the version.
    pub async fn publish(&self, broadcast: AdapterBroadcast) -> Result<(), ClusterError> {
        adapters::check_broadcast(&broadcast)?;
        if broadcast.job_id != self.job_id {
            return Err(refused("the adapter belongs to another training job"));
        }
        let version = broadcast.adapter.version;
        let newer = |current: u64| {
            if version > current {
                Ok(())
            } else {
                Err(ClusterError::StaleAdapter { version, current })
            }
        };
        newer(self.core().current)?;
        self.expect_base(broadcast.adapter.base_weights_hash)?;
        let (root, adapter) = (self.project_dir.clone(), broadcast.adapter.clone());
        let bytes = tokio::task::spawn_blocking(move || adapters::read_file(&root, &adapter))
            .await
            .map_err(transport)??;
        let announcement = announcement(&broadcast)?;
        {
            let mut core = self.core();
            // Another publish may have finished while the file was read.
            newer(core.current)?;
            core.current = version;
            core.hashes.insert(version, broadcast.adapter.adapter_hash);
            core.gate.raise_floor(broadcast.oldest_accepted);
            let peers = core
                .nodes
                .iter()
                .filter(|(_, entry)| entry.session.is_some())
                .map(|(id, _)| *id)
                .collect();
            core.published
                .insert(version, Published::new(broadcast, bytes, peers));
            while core.published.len() > VERSIONS_KEPT {
                core.published.pop_first();
            }
            for entry in core.nodes.values() {
                entry.send(announcement.clone());
            }
        }
        let served = async {
            loop {
                let mut changed = std::pin::pin!(self.nodes_changed.notified());
                changed.as_mut().enable();
                if self
                    .core()
                    .nodes
                    .values()
                    .any(|entry| entry.serves(version))
                {
                    return Ok(());
                }
                tokio::select! {
                    () = &mut changed => {}
                    () = self.stop.cancelled() => {
                        return Err(transport("the coordinator is shutting down"));
                    }
                }
            }
        };
        tokio::time::timeout(PUBLISH_WAIT, served)
            .await
            .unwrap_or_else(|_| {
                Err(transport(format!(
                    "no node served adapter version {version} within {} s",
                    PUBLISH_WAIT.as_secs()
                )))
            })
    }

    pub fn broadcasts(&self) -> Vec<BroadcastReport> {
        let core = self.core();
        core.published
            .values()
            .map(|published| published.report.clone())
            .collect()
    }
}

pub(crate) fn wrong_base() -> Status {
    Status::failed_precondition("this node serves another base model than the cluster")
}

pub(crate) fn announcement(
    broadcast: &AdapterBroadcast,
) -> Result<proto::coordinator_message::Message, ClusterError> {
    Ok(proto::coordinator_message::Message::Adapter(
        proto::AdapterBroadcast {
            schema_version: broadcast.schema_version,
            job_id: broadcast.job_id.0.to_vec(),
            adapter_json: serde_json::to_string(&broadcast.adapter).map_err(transport)?,
            chunk_bytes: broadcast.chunk_bytes,
            chunks: broadcast.chunks,
            oldest_accepted: broadcast.oldest_accepted,
        },
    ))
}

/// For `HeldLease` and friends.
pub(crate) fn lease_key(
    step: &[u8],
    token: Option<proto::LeaseToken>,
) -> Result<(StepId, LeaseToken), Status> {
    Ok((
        StepId(crate::wire::id16(step, "step ID")?),
        crate::wire::token(token)?,
    ))
}
