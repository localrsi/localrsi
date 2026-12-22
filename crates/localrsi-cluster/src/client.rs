//! Typed calls of a worker. Every request carries the node's certificate and bearer token.

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use localrsi_types::{
    cluster::{AdapterBroadcast, RolloutBatch},
    error::ClusterError,
    id::NodeId,
};
use proto::cluster_client::ClusterClient;
use tonic::{
    Code, Request, Status, Streaming,
    metadata::{Ascii, MetadataValue},
    service::{Interceptor, interceptor::InterceptedService},
    transport::{Channel, Endpoint},
};

use crate::{
    adapters::Assembler,
    identity::{WorkerIdentity, refused, transport},
    proto, wire,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Finds a dead link faster than the 6 s after which the coordinator gives up on a node.
const KEEPALIVE: Duration = Duration::from_secs(2);
/// Two adapter chunks on their way at once, and enough for a 10 GbE link.
const STREAM_WINDOW: u32 = 4 * 1024 * 1024;
const FETCH_RETRIES: u32 = 5;

#[derive(Clone)]
struct Bearer(MetadataValue<Ascii>);

impl Interceptor for Bearer {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        request
            .metadata_mut()
            .insert("authorization", self.0.clone());
        Ok(request)
    }
}

/// A connection to the coordinator. Clones share it.
#[derive(Clone)]
pub struct WorkerClient {
    inner: ClusterClient<InterceptedService<Channel, Bearer>>,
    node: NodeId,
}

/// `Refused` for answers that repeating cannot change.
pub(crate) fn call_error(status: Status) -> ClusterError {
    match status.code() {
        Code::Unauthenticated
        | Code::PermissionDenied
        | Code::InvalidArgument
        | Code::FailedPrecondition => refused(status.message()),
        _ => transport(status),
    }
}

impl WorkerClient {
    /// Uses the files that [`crate::join`] stored.
    pub async fn connect(
        coordinator: SocketAddr,
        identity_dir: PathBuf,
    ) -> Result<Self, ClusterError> {
        let identity = tokio::task::spawn_blocking(move || WorkerIdentity::load(&identity_dir))
            .await
            .map_err(transport)??;
        let mut bearer: MetadataValue<Ascii> = format!("Bearer {}", identity.bearer.trim())
            .parse()
            .map_err(|_| refused("the bearer file is damaged"))?;
        // Keeps it out of debug output.
        bearer.set_sensitive(true);
        let channel = Endpoint::from_shared(format!("https://{coordinator}"))
            .and_then(|endpoint| endpoint.tls_config(identity.client_tls()))
            .map_err(transport)?
            .connect_timeout(CONNECT_TIMEOUT)
            .http2_keep_alive_interval(KEEPALIVE)
            .keep_alive_timeout(2 * KEEPALIVE)
            .keep_alive_while_idle(true)
            .initial_stream_window_size(STREAM_WINDOW)
            .initial_connection_window_size(2 * STREAM_WINDOW)
            .connect()
            .await
            .map_err(transport)?;
        Ok(Self {
            inner: ClusterClient::with_interceptor(channel, Bearer(bearer)),
            node: identity.node_id,
        })
    }

    #[must_use]
    pub const fn node_id(&self) -> NodeId {
        self.node
    }

    /// `true` if the batch counts, also when it was uploaded before. `false` if it is too old or
    /// holds steps that this node did not produce; the second value is the oldest version that
    /// still counts.
    pub async fn submit_batch(&self, batch: &RolloutBatch) -> Result<(bool, u64), ClusterError> {
        let ack = self
            .inner
            .clone()
            .submit_batch(wire::batch_to_wire(batch))
            .await
            .map_err(call_error)?
            .into_inner();
        Ok((ack.accepted, ack.oldest_accepted))
    }

    /// Downloads the bytes of an announced adapter. A broken transfer continues at the first
    /// missing chunk. The caller checks the bytes before it uses them.
    pub(crate) async fn fetch(
        &self,
        broadcast: &AdapterBroadcast,
    ) -> Result<Vec<u8>, ClusterError> {
        self.fetch_rest(broadcast, Assembler::new(broadcast)).await
    }

    pub(crate) async fn fetch_rest(
        &self,
        broadcast: &AdapterBroadcast,
        mut assembler: Assembler,
    ) -> Result<Vec<u8>, ClusterError> {
        let mut failures = 0;
        while !assembler.is_complete() {
            let request = proto::FetchAdapterRequest {
                adapter_hash: broadcast.adapter.adapter_hash.0.to_vec(),
                first_chunk: assembler.next_chunk(),
            };
            let before = assembler.next_chunk();
            let error = match self.inner.clone().fetch_adapter(request).await {
                Err(status) => call_error(status),
                Ok(chunks) => match receive(chunks.into_inner(), &mut assembler).await {
                    Ok(()) => continue,
                    Err(error) => error,
                },
            };
            if !matches!(error, ClusterError::Transport(_)) {
                return Err(error);
            }
            failures = if assembler.next_chunk() > before {
                1
            } else {
                failures + 1
            };
            if failures > FETCH_RETRIES {
                return Err(error);
            }
            tokio::time::sleep(Duration::from_millis(100 << failures)).await;
        }
        Ok(assembler.into_bytes())
    }
}

async fn receive(
    mut chunks: Streaming<proto::AdapterChunk>,
    assembler: &mut Assembler,
) -> Result<(), ClusterError> {
    while let Some(chunk) = chunks.message().await.map_err(call_error)? {
        assembler.push(chunk.index, &chunk.data)?;
    }
    if assembler.is_complete() {
        Ok(())
    } else {
        Err(transport("the adapter stream ended early"))
    }
}

/// The raw protocol, for the worker loop and for tests of its rules.
#[doc(hidden)]
impl WorkerClient {
    pub async fn session(
        &self,
        messages: impl futures_util::Stream<Item = proto::WorkerMessage> + Send + 'static,
    ) -> Result<Streaming<proto::CoordinatorMessage>, Status> {
        let answer = self.inner.clone().session(messages).await?;
        Ok(answer.into_inner())
    }

    pub async fn claim_turn(
        &self,
        request: proto::ClaimTurnRequest,
    ) -> Result<Vec<proto::LeasedTurn>, Status> {
        let answer = self.inner.clone().claim_turn(request).await?;
        Ok(answer.into_inner().turns)
    }

    pub async fn heartbeat_lease(
        &self,
        leases: Vec<proto::HeldLease>,
    ) -> Result<Vec<proto::LeaseVerdict>, Status> {
        let request = proto::HeartbeatLeaseRequest { leases };
        let answer = self.inner.clone().heartbeat_lease(request).await?;
        Ok(answer.into_inner().verdicts().collect())
    }

    pub async fn submit_turn_result(
        &self,
        request: proto::SubmitTurnResultRequest,
    ) -> Result<proto::SubmitVerdict, Status> {
        let answer = self.inner.clone().submit_turn_result(request).await?;
        Ok(answer.into_inner().verdict())
    }

    pub async fn revoke_lease(
        &self,
        leases: Vec<proto::HeldLease>,
        reason: &str,
    ) -> Result<(), Status> {
        let request = proto::RevokeLeaseRequest {
            leases,
            reason: reason.to_owned(),
        };
        self.inner.clone().revoke_lease(request).await?;
        Ok(())
    }
}
