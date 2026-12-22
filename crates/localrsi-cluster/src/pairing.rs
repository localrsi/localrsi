//! Pairing over a plaintext listener (FR-079, `02` section 8.1).
//!
//! The join code never crosses the wire. Both messages carry a MAC keyed with it, the worker's
//! private key stays on the worker, and each side derives the node's bearer token from the code.

use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use localrsi_types::{
    cluster::{ClusterNode, NodeRole, NodeState},
    error::ClusterError,
    hardware::{Accelerator, HardwareProfile, RdmaStatus},
    id::NodeId,
    schema,
    time::UnixMillis,
};
use proto::{
    pairing_client::PairingClient,
    pairing_server::{Pairing, PairingServer},
};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tonic::{
    Code, Request, Response, Status,
    transport::{Endpoint, Server, server::TcpIncoming},
};

use crate::{
    hub::{Hub, NodeEntry},
    identity::{
        Authority, JoinSecret, NodeFile, WorkerIdentity, bearer_hash, fingerprint, random, refused,
        signing_request, transport, valid_name,
    },
    proto,
};

/// A join code is valid this long.
pub const CODE_VALID: Duration = Duration::from_secs(600);
const MESSAGE_MAX: usize = 64 * 1024;
const CALL_TIMEOUT: Duration = Duration::from_secs(10);

/// The open pairing listener.
pub(crate) struct Window {
    pub address: SocketAddr,
    pub close: CancellationToken,
}

struct Service {
    hub: Arc<Hub>,
    authority: Arc<Authority>,
    cluster_port: u16,
    /// Taken by the first valid request.
    secret: Mutex<Option<JoinSecret>>,
    /// By the coordinator's clock.
    expires: i64,
    close: CancellationToken,
}

fn join_mac(secret: &JoinSecret, request: &proto::PairRequest) -> blake3::Hash {
    let name = request.node_name.as_bytes();
    secret.mac("join", &[&request.nonce, name, &request.csr_der])
}

fn accept_mac(secret: &JoinSecret, nonce: &[u8], response: &proto::PairResponse) -> blake3::Hash {
    secret.mac(
        "accept",
        &[
            nonce,
            &response.node_id,
            &response.certificate_der,
            &response.ca_certificate_der,
            &response.cluster_port.to_le_bytes(),
        ],
    )
}

impl Service {
    fn take_secret(&self, request: &proto::PairRequest) -> Result<JoinSecret, Status> {
        // The same answer for a wrong, used and expired code.
        let refuse = || Status::permission_denied("the join code is invalid, used or expired");
        let mut secret = self.secret.lock().unwrap_or_else(PoisonError::into_inner);
        if self.hub.now() >= self.expires {
            *secret = None;
        }
        let known = secret.as_ref().ok_or_else(refuse)?;
        // Constant time.
        if join_mac(known, request) != *request.mac.as_slice() {
            return Err(refuse());
        }
        if request.nonce.len() != 16 || !valid_name(&request.node_name) {
            return Err(Status::invalid_argument("invalid name or nonce"));
        }
        secret.take().ok_or_else(refuse)
    }

    async fn accept(
        &self,
        secret: &JoinSecret,
        request: &proto::PairRequest,
        address: String,
    ) -> Result<proto::PairResponse, ClusterError> {
        let hub = &self.hub;
        let ca = &self.authority.certificate_der;
        let node_id = NodeId::derive(&[request.node_name.as_bytes(), ca]);
        let certificate_der = self.authority.sign(node_id, &request.csr_der)?;
        let fingerprint = fingerprint(&certificate_der);
        let token = secret.bearer(&request.nonce, node_id);
        let node = ClusterNode {
            schema_version: schema::CLUSTER_NODE,
            node_id,
            name: request.node_name.clone(),
            role: NodeRole::RolloutWorker,
            state: NodeState::Lost,
            address,
            certificate_fingerprint: fingerprint,
            hardware: unknown_hardware(),
            slots: 0,
            adapter_version: 0,
            logprob_drift: None,
            link_bytes_per_second: 0,
            last_heartbeat: UnixMillis(hub.now()),
        };
        hub.save(&node).await?;
        // A revoked node stays revoked, also under a new certificate.
        let nodes = hub.project.nodes().await.map_err(crate::hub::store_error)?;
        if !nodes.iter().any(|known| known.node_id == node_id) {
            return Err(refused("a node with this name was revoked"));
        }
        let file = NodeFile::new(node_id, fingerprint, &token);
        let dir = hub.identity_dir.clone();
        tokio::task::spawn_blocking(move || file.save(&dir))
            .await
            .map_err(transport)??;
        {
            let mut core = hub.core();
            let replaced = core.nodes.insert(node_id, NodeEntry::offline(node));
            if let Some(session) = replaced.and_then(|entry| entry.session) {
                session.stop.cancel();
                let now = hub.now();
                core.leases.node_lost(node_id, now);
            }
        }
        hub.members
            .admit(node_id, fingerprint, bearer_hash(token.as_bytes()));
        let mut response = proto::PairResponse {
            node_id: node_id.0.to_vec(),
            certificate_der,
            ca_certificate_der: ca.clone(),
            cluster_port: self.cluster_port.into(),
            mac: vec![],
        };
        response.mac = accept_mac(secret, &request.nonce, &response)
            .as_bytes()
            .to_vec();
        Ok(response)
    }
}

/// Until the first `WorkerHello`.
fn unknown_hardware() -> HardwareProfile {
    HardwareProfile {
        schema_version: schema::HARDWARE_PROFILE,
        os: "unknown".to_owned(),
        os_version: "unknown".to_owned(),
        arch: "unknown".to_owned(),
        performance_cores: 0,
        efficiency_cores: 0,
        ram_bytes: 0,
        free_disk_bytes: 0,
        accelerator: Accelerator::None,
        gpu_ceiling: None,
        rdma: RdmaStatus {
            thunderbolt_generation: 0,
            os_supported: false,
            enabled: None,
            devices: vec![],
            blockers: vec!["the node has not connected yet".to_owned()],
        },
        backends: vec![],
    }
}

#[tonic::async_trait]
impl Pairing for Service {
    async fn pair(
        &self,
        request: Request<proto::PairRequest>,
    ) -> Result<Response<proto::PairResponse>, Status> {
        let address = request
            .remote_addr()
            .map_or_else(String::new, |address| address.to_string());
        let request = request.into_inner();
        let secret = self.take_secret(&request)?;
        // The code is used up, whatever happens next.
        self.close.cancel();
        self.accept(&secret, &request, address)
            .await
            .map(Response::new)
            .map_err(|error| {
                tracing::warn!(%error, "pairing failed");
                Status::failed_precondition("pairing failed, see the log of the coordinator")
            })
    }
}

/// Opens the listener. It closes after one pairing, after [`CODE_VALID`], or with the hub.
pub(crate) async fn open(
    hub: Arc<Hub>,
    authority: Arc<Authority>,
    bind: SocketAddr,
    cluster_port: u16,
) -> Result<(Window, String), ClusterError> {
    let secret = JoinSecret::generate()?;
    let code = secret.code();
    let listener = TcpListener::bind(bind).await.map_err(transport)?;
    let address = listener.local_addr().map_err(transport)?;
    let close = hub.stop.child_token();
    let valid = i64::try_from(CODE_VALID.as_millis()).unwrap_or(i64::MAX);
    let service = Service {
        expires: hub.now().saturating_add(valid),
        hub,
        authority,
        cluster_port,
        secret: Mutex::new(Some(secret)),
        close: close.clone(),
    };
    let service = PairingServer::new(service).max_decoding_message_size(MESSAGE_MAX);
    let stop = close.clone();
    // The answer to the last request is still sent: shutdown is graceful.
    let server = Server::builder()
        .timeout(CALL_TIMEOUT)
        .add_service(service)
        .serve_with_incoming_shutdown(TcpIncoming::from(listener), async move {
            tokio::time::timeout(CODE_VALID, stop.cancelled())
                .await
                .ok();
        });
    tokio::spawn(async move {
        if let Err(error) = server.await {
            tracing::warn!(%error, "the pairing listener failed");
        }
    });
    Ok((Window { address, close }, code))
}

/// `cluster join`.
pub(crate) async fn join(
    coordinator: SocketAddr,
    code: &str,
    node_name: &str,
    identity_dir: PathBuf,
) -> Result<(), ClusterError> {
    let secret = JoinSecret::parse(code)?;
    if !valid_name(node_name) {
        return Err(refused(
            "a node name has 1 to 63 letters, digits, `.`, `_` or `-`",
        ));
    }
    let (key_pem, csr_der) = signing_request(node_name)?;
    let nonce: [u8; 16] = random()?;
    let mut request = proto::PairRequest {
        node_name: node_name.to_owned(),
        csr_der,
        nonce: nonce.to_vec(),
        mac: vec![],
    };
    request.mac = join_mac(&secret, &request).as_bytes().to_vec();

    let channel = Endpoint::from_shared(format!("http://{coordinator}"))
        .map_err(transport)?
        .connect_timeout(CALL_TIMEOUT)
        .timeout(CALL_TIMEOUT)
        .connect()
        .await
        .map_err(transport)?;
    let response = PairingClient::new(channel)
        .max_decoding_message_size(MESSAGE_MAX)
        .pair(request)
        .await
        .map_err(|status| match status.code() {
            Code::PermissionDenied => ClusterError::JoinCode,
            Code::InvalidArgument | Code::FailedPrecondition => refused(status.message()),
            _ => transport(status),
        })?
        .into_inner();
    // Someone else on the port cannot know the code. Constant time.
    if accept_mac(&secret, &nonce, &response) != *response.mac.as_slice() {
        return Err(ClusterError::JoinCode);
    }
    let malformed = || refused("the coordinator sent a malformed answer");
    let node_id = NodeId(
        response
            .node_id
            .as_slice()
            .try_into()
            .map_err(|_| malformed())?,
    );
    let port = u16::try_from(response.cluster_port).map_err(|_| malformed())?;
    let identity = WorkerIdentity {
        node_id,
        coordinator: SocketAddr::new(coordinator.ip(), port),
        ca_der: response.ca_certificate_der,
        certificate_der: response.certificate_der,
        key_pem,
        bearer: secret.bearer(&nonce, node_id),
    };
    tokio::task::spawn_blocking(move || identity.save(&identity_dir))
        .await
        .map_err(transport)?
}
