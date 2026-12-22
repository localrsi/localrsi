//! LAN rollouts over gRPC, and planning for Thunderbolt 5.
//!
//! | Module | Content |
//! | :--- | :--- |
//! | `lease` | Turn leases with fencing tokens (CP-140 to CP-146) |
//! | `hub`, `service` | Coordinator state and the mTLS listener |
//! | `auth`, `identity`, `pairing` | Join codes, certificates, bearer tokens (FR-079) |
//! | `adapters` | Chunked LoRA broadcast with checksums (FR-080, NFR-033) |
//! | `staleness` | Adapter version lag of rollouts (FR-081) |
//! | `turn_backend`, `pool` | [`InferenceBackend`] and [`RolloutPool`] over the leases |
//! | `client`, `worker` | The other side |
//! | [`jaccl`] | Modes B and C (FR-083) |
//!
//! **Authentication.** Every call on the cluster listener needs a certificate of the cluster CA
//! and the bearer token of the same node, on loopback too. The token is derived from the join
//! code on both sides, so it never crosses the plaintext pairing listener.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use async_trait::async_trait;
use localrsi_types::{
    cluster::*,
    error::ClusterError,
    hardware::HardwareProfile,
    id::TrainingJobId,
    inference::{InferenceBackend, ModelDescriptor},
    redact::Redactor,
    store::ProjectStore,
    time::Clock,
};
use tokio::{net::TcpListener, task::JoinHandle};
use tokio_util::sync::CancellationToken;
use tonic::transport::{Server, server::TcpIncoming};

mod adapters;
mod auth;
mod calibration;
mod client;
mod files;
mod hub;
mod identity;
pub mod jaccl;
mod lease;
mod pairing;
mod pool;
mod service;
mod staleness;
mod turn_backend;
mod wire;
mod worker;

#[doc(hidden)]
pub mod link_check;

/// Generated from `proto/cluster.proto`.
#[doc(hidden)]
#[allow(clippy::all, clippy::unwrap_used, clippy::expect_used)]
pub mod proto {
    tonic::include_proto!("localrsi.cluster.v1");
}

pub use adapters::{BroadcastReport, CHUNK_BYTES, adapter_hash, broadcast_of, shortest_round_ms};
pub use calibration::{CalibrationSet, DRIFT_MAX, SequenceScorer};
pub use client::WorkerClient;
pub use lease::LeaseStats;
pub use pairing::CODE_VALID;
pub use staleness::{
    BatchSink, RunStoreSink, StalenessReport, TaggedBatch, adapter_version_lag, trajectory_lag,
};
pub use worker::WorkerOptions;

use hub::{Hub, NodeEntry};
use identity::{Authority, NodeFile, refused, transport};
use proto::cluster_server::ClusterServer;

/// Shutdown waits this long for calls that are still running.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(5);

pub struct CoordinatorConfig {
    pub bind: SocketAddr,
    /// CA and node certificates, `0600`.
    pub identity_dir: PathBuf,
    pub job_id: TrainingJobId,
    pub max_staleness: u64,
}

/// One line of `cluster status`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeStatus {
    pub node: ClusterNode,
    pub tokens_per_second: f32,
    pub free_slots: u32,
    /// Versions behind the newest broadcast.
    pub adapter_version_lag: u64,
}

/// Implements [`RolloutPool`]. Dropping it stops the listener and all sessions.
pub struct Coordinator {
    hub: Arc<Hub>,
    authority: Arc<Authority>,
    bind: SocketAddr,
    address: SocketAddr,
    pairing: Mutex<Option<pairing::Window>>,
    server: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        self.hub.stop.cancel();
    }
}

impl Coordinator {
    pub async fn bind(
        config: CoordinatorConfig,
        project: Arc<dyn ProjectStore>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ClusterError> {
        let nodes = project.nodes().await.map_err(hub::store_error)?;
        let dir = config.identity_dir.clone();
        let (authority, epoch, paired) =
            tokio::task::spawn_blocking(move || open_identity(&dir, nodes))
                .await
                .map_err(transport)??;
        let bind = config.bind;
        let listener = TcpListener::bind(bind).await.map_err(transport)?;
        let address = listener.local_addr().map_err(transport)?;
        let hub = Arc::new(Hub::new(config, project, clock, epoch));
        for (node, file) in paired {
            hub.members
                .admit(node.node_id, file.fingerprint, file.bearer_hash()?);
            hub.core()
                .nodes
                .insert(node.node_id, NodeEntry::offline(node));
        }
        let service = ClusterServer::with_interceptor(
            service::Service(Arc::clone(&hub)),
            auth::Gate(Arc::clone(&hub.members)),
        );
        let stop = hub.stop.clone();
        let server = Server::builder()
            .tls_config(authority.server_tls()?)
            .map_err(transport)?
            .http2_keepalive_interval(Some(Duration::from_secs(2)))
            .http2_keepalive_timeout(Some(Duration::from_secs(4)))
            .add_service(service)
            .serve_with_incoming_shutdown(
                TcpIncoming::from(listener).with_nodelay(Some(true)),
                async move { stop.cancelled().await },
            );
        let server = tokio::spawn(async move {
            if let Err(error) = server.await {
                tracing::error!(%error, "the cluster listener failed");
            }
        });
        tokio::spawn(Arc::clone(&hub).reap());
        Ok(Self {
            hub,
            authority: Arc::new(authority),
            bind,
            address,
            pairing: Mutex::new(None),
            server: Mutex::new(Some(server)),
        })
    }

    /// Redacts worker output a second time before it enters the swarm. Without it, the text is
    /// trusted to be redacted by the worker, so production code must set it.
    #[must_use]
    pub fn with_redactor(self, redactor: Arc<dyn Redactor>) -> Self {
        self.hub.redactor.set(redactor).ok();
        self
    }

    /// Stores uploaded batches durably before they are acknowledged (ARC-64). Without it they
    /// wait in memory for [`Self::take_batches`], and a restart loses them.
    #[must_use]
    pub fn with_batch_sink(self, sink: Arc<dyn BatchSink>) -> Self {
        self.hub.sink.set(sink).ok();
        self
    }

    /// Compares every joining node with the trainer (TR-42). Without it, or for a worker without
    /// a [`SequenceScorer`], `logprob_drift` is `None` and the trainer must recompute.
    #[must_use]
    pub fn with_calibration(self, set: CalibrationSet) -> Self {
        self.hub.calibration.set(set).ok();
        self
    }

    /// Address of the cluster listener.
    #[must_use]
    pub const fn address(&self) -> SocketAddr {
        self.address
    }

    /// Address for `cluster join`, while an invitation is open.
    #[must_use]
    pub fn pairing_address(&self) -> Option<SocketAddr> {
        let window = self.pairing.lock().unwrap_or_else(PoisonError::into_inner);
        window
            .as_ref()
            .filter(|window| !window.close.is_cancelled())
            .map(|window| window.address)
    }

    /// `cluster init`: opens the pairing listener for 10 minutes and returns a one-time code.
    ///
    /// It listens one port above the cluster listener, or on a free port when `bind` has port 0.
    /// See [`Self::pairing_address`]. A new invitation ends the previous one.
    pub async fn invite(&self) -> Result<String, ClusterError> {
        let port = match self.bind.port() {
            0 => 0,
            port => port
                .checked_add(1)
                .ok_or_else(|| refused("the port above the cluster port does not exist"))?,
        };
        let previous = {
            let mut window = self.pairing.lock().unwrap_or_else(PoisonError::into_inner);
            window.take()
        };
        if let Some(previous) = previous {
            previous.close.cancel();
            // Its listener needs a moment to free the port.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let (window, code) = pairing::open(
            Arc::clone(&self.hub),
            Arc::clone(&self.authority),
            SocketAddr::new(self.bind.ip(), port),
            self.address.port(),
        )
        .await?;
        *self.pairing.lock().unwrap_or_else(PoisonError::into_inner) = Some(window);
        Ok(code)
    }

    /// Revokes a node's certificate and drops its connection.
    pub async fn revoke(&self, name: &str) -> Result<(), ClusterError> {
        let hub = &self.hub;
        let id = hub
            .core()
            .nodes
            .values()
            .find(|entry| entry.node.name == name)
            .map(|entry| entry.node.node_id)
            .ok_or_else(|| refused(format!("no node is called `{name}`")))?;
        // Shut the door first. The durable record follows.
        hub.members.expel(id);
        {
            let now = hub.now();
            let mut core = hub.core();
            core.leases.node_lost(id, now);
            if let Some(session) = core.nodes.remove(&id).and_then(|entry| entry.session) {
                let status = tonic::Status::unauthenticated("this node was revoked");
                session.outbound.try_send(Err(status)).ok();
                session.stop.cancel();
            }
        }
        hub.work.notify_waiters();
        hub.nodes_changed.notify_waiters();
        hub.project
            .revoke_node(id)
            .await
            .map_err(hub::store_error)?;
        let dir = hub.identity_dir.clone();
        tokio::task::spawn_blocking(move || NodeFile::delete(&dir, id))
            .await
            .map_err(transport)?
    }

    /// Lets a node finish its turns and then disconnect.
    pub fn drain(&self, name: &str) -> Result<(), ClusterError> {
        let mut core = self.hub.core();
        let entry = core
            .nodes
            .values_mut()
            .find(|entry| entry.node.name == name)
            .ok_or_else(|| refused(format!("no node is called `{name}`")))?;
        entry.draining = true;
        entry.send(proto::coordinator_message::Message::Drain(proto::Drain {}));
        Ok(())
    }

    /// All ready workers as one backend. `run_epoch` is `Lease::epoch` of the run.
    #[must_use]
    pub fn turn_backend(
        &self,
        model: ModelDescriptor,
        run_epoch: u64,
    ) -> Arc<dyn InferenceBackend> {
        Arc::new(turn_backend::TurnBackend::new(
            Arc::clone(&self.hub),
            model,
            run_epoch,
        ))
    }

    /// Uploaded batches that may train now, oldest first, each with its lag. For use without a
    /// [`BatchSink`]. With one, the trainer reads `RunStore::ready_batches`.
    #[must_use]
    pub fn take_batches(&self, limit: usize) -> Vec<TaggedBatch> {
        let mut core = self.hub.core();
        let current = core.current;
        let taken = core.gate.take(current, limit);
        taken
            .into_iter()
            .map(|(batch, adapter_version_lag)| TaggedBatch {
                recompute_logprobs: core
                    .nodes
                    .get(&batch.node_id)
                    .is_none_or(NodeEntry::recompute),
                adapter_version_lag,
                batch,
            })
            .collect()
    }

    /// For `cluster status`, by name.
    #[must_use]
    pub fn status(&self) -> Vec<NodeStatus> {
        let mut core = self.hub.core();
        let current = core.current;
        core.views()
            .into_iter()
            .map(|node| {
                let live = core.nodes.get(&node.node_id);
                NodeStatus {
                    tokens_per_second: live.map_or(0.0, |entry| entry.tokens_per_second),
                    free_slots: live.map_or(0, |entry| entry.free_slots),
                    adapter_version_lag: current.saturating_sub(node.adapter_version),
                    node,
                }
            })
            .collect()
    }

    #[must_use]
    pub fn lease_stats(&self) -> LeaseStats {
        self.hub.core().leases.stats
    }

    #[must_use]
    pub fn staleness(&self) -> StalenessReport {
        self.hub.core().gate.report.clone()
    }

    /// Cost of the two newest broadcasts, oldest first.
    #[must_use]
    pub fn broadcasts(&self) -> Vec<BroadcastReport> {
        self.hub.broadcasts()
    }

    /// Shortest round that keeps broadcasts of `adapter_bytes` below 2% on the slowest measured
    /// link (FR-080). `None` until a node has fetched an adapter.
    #[must_use]
    pub fn shortest_round_ms(&self, adapter_bytes: u64) -> Option<u64> {
        let core = self.hub.core();
        let links = core.nodes.values().filter(|entry| entry.session.is_some());
        let peers = links.clone().count() as u64;
        let slowest = links
            .map(|entry| entry.node.link_bytes_per_second)
            .filter(|speed| *speed > 0)
            .min()?;
        adapters::shortest_round_ms(peers, adapter_bytes, slowest)
    }

    /// Stops the listener and waits until its port is free. Workers reconnect to the next
    /// coordinator on the same address.
    pub async fn shutdown(&self) {
        self.hub.stop.cancel();
        let server = {
            let mut server = self.server.lock().unwrap_or_else(PoisonError::into_inner);
            server.take()
        };
        if let Some(server) = server {
            let abort = server.abort_handle();
            if tokio::time::timeout(SHUTDOWN_WAIT, server).await.is_err() {
                abort.abort();
            }
        }
    }
}

type Paired = Vec<(ClusterNode, NodeFile)>;

/// CA, start number and the nodes that may connect. Blocking.
fn open_identity(
    dir: &Path,
    nodes: Vec<ClusterNode>,
) -> Result<(Authority, u64, Paired), ClusterError> {
    files::private_dir(dir).map_err(|error| identity::file_error("identity directory", &error))?;
    let authority = Authority::open(dir)?;
    let epoch = identity::next_epoch(dir)?;
    let mut paired = vec![];
    for node in nodes {
        if node.role != NodeRole::RolloutWorker {
            continue;
        }
        match NodeFile::load(dir, node.node_id)? {
            Some(file) if file.fingerprint == node.certificate_fingerprint => {
                paired.push((node, file));
            }
            // Without its token hash nobody can check the node, so it stays outside.
            _ => tracing::warn!(node = %node.name, "this node must be paired again"),
        }
    }
    Ok((authority, epoch, paired))
}

#[async_trait]
impl RolloutPool for Coordinator {
    fn mode(&self) -> Option<ClusterMode> {
        Some(ClusterMode::AsyncLan)
    }

    fn nodes(&self) -> Vec<ClusterNode> {
        self.hub.core().views()
    }

    async fn generate(&self, tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError> {
        pool::generate(&self.hub, tasks).await
    }

    async fn publish(&self, adapter: AdapterBroadcast) -> Result<(), ClusterError> {
        self.hub.publish(adapter).await
    }
}

/// `cluster join`: pairs, then stores the certificate in `identity_dir`.
pub async fn join(
    coordinator: SocketAddr,
    code: &str,
    node_name: &str,
    identity_dir: PathBuf,
) -> Result<(), ClusterError> {
    pairing::join(coordinator, code, node_name, identity_dir).await
}

/// Cluster address of the coordinator that this machine joined, for [`serve_worker`].
pub fn joined_coordinator(identity_dir: &Path) -> Result<SocketAddr, ClusterError> {
    identity::WorkerIdentity::load(identity_dir).map(|identity| identity.coordinator)
}

/// Generates for the coordinator until cancelled. Has no data access of any kind.
///
/// `backend` must resolve adapter paths relative to the parent of `identity_dir`, where
/// broadcast adapters are installed as `adapters/<hash>/`.
pub async fn serve_worker(
    coordinator: SocketAddr,
    identity_dir: PathBuf,
    backend: Arc<dyn InferenceBackend>,
    hardware: HardwareProfile,
    cancel: CancellationToken,
) -> Result<(), ClusterError> {
    let options = WorkerOptions::default();
    serve_worker_with(
        coordinator,
        identity_dir,
        backend,
        hardware,
        options,
        cancel,
    )
    .await
}

/// [`serve_worker`] with calibration and an explicit tokenizer hash.
pub async fn serve_worker_with(
    coordinator: SocketAddr,
    identity_dir: PathBuf,
    backend: Arc<dyn InferenceBackend>,
    hardware: HardwareProfile,
    options: WorkerOptions,
    cancel: CancellationToken,
) -> Result<(), ClusterError> {
    worker::serve(
        coordinator,
        identity_dir,
        backend,
        hardware,
        options,
        cancel,
    )
    .await
}

#[cfg(test)]
mod tests;
