//! Phase 3B only: one `ClaimTurn` over mutual TLS on loopback, so that the linker keeps `tonic`,
//! `rustls` and `rcgen` (`02` ARC-28).

use std::pin::Pin;

use futures_util::Stream;
use localrsi_types::error::Cause;
use rcgen::{BasicConstraints, CertificateParams, CertifiedIssuer, IsCa, KeyPair};
use tokio::net::TcpListener;
use tonic::{
    Request, Response, Status,
    transport::{
        Certificate, ClientTlsConfig, Endpoint, Identity, Server, ServerTlsConfig,
        server::TcpIncoming,
    },
};

use crate::proto::{
    self,
    cluster_client::ClusterClient,
    cluster_server::{Cluster, ClusterServer},
};

struct NoWork;

#[tonic::async_trait]
impl Cluster for NoWork {
    type SessionStream =
        Pin<Box<dyn Stream<Item = Result<proto::CoordinatorMessage, Status>> + Send>>;

    async fn session(
        &self,
        _: Request<tonic::Streaming<proto::WorkerMessage>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        Err(Status::unimplemented("Session"))
    }

    async fn submit_batch(
        &self,
        _: Request<proto::RolloutBatch>,
    ) -> Result<Response<proto::BatchAck>, Status> {
        Err(Status::unimplemented("SubmitBatch"))
    }

    type FetchAdapterStream =
        Pin<Box<dyn Stream<Item = Result<proto::AdapterChunk, Status>> + Send>>;

    async fn fetch_adapter(
        &self,
        _: Request<proto::FetchAdapterRequest>,
    ) -> Result<Response<Self::FetchAdapterStream>, Status> {
        Err(Status::unimplemented("FetchAdapter"))
    }

    async fn claim_turn(
        &self,
        request: Request<proto::ClaimTurnRequest>,
    ) -> Result<Response<proto::ClaimTurnResponse>, Status> {
        // The handler sees who called: the node ID comes from the certificate (CP-146).
        if request.peer_certs().is_none_or(|chain| chain.is_empty()) {
            return Err(Status::unauthenticated("no client certificate"));
        }
        Ok(Response::new(proto::ClaimTurnResponse { turns: vec![] }))
    }

    async fn heartbeat_lease(
        &self,
        _: Request<proto::HeartbeatLeaseRequest>,
    ) -> Result<Response<proto::HeartbeatLeaseResponse>, Status> {
        Err(Status::unimplemented("HeartbeatLease"))
    }

    async fn submit_turn_result(
        &self,
        _: Request<proto::SubmitTurnResultRequest>,
    ) -> Result<Response<proto::SubmitTurnResultResponse>, Status> {
        Err(Status::unimplemented("SubmitTurnResult"))
    }

    async fn revoke_lease(
        &self,
        _: Request<proto::RevokeLeaseRequest>,
    ) -> Result<Response<proto::RevokeLeaseResponse>, Status> {
        Err(Status::unimplemented("RevokeLease"))
    }
}

/// Starts a server that has no work, claims once, and stops it.
pub async fn tonic() -> Result<String, Cause> {
    let mut authority = CertificateParams::new(vec![])?;
    authority.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let authority = CertifiedIssuer::self_signed(authority, KeyPair::generate()?)?;
    let identity = || -> Result<Identity, rcgen::Error> {
        let key = KeyPair::generate()?;
        let params = CertificateParams::new(vec!["localhost".to_owned()])?;
        let certificate = params.signed_by(&key, &authority)?;
        Ok(Identity::from_pem(certificate.pem(), key.serialize_pem()))
    };
    let root = Certificate::from_pem(authority.pem());

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let tls = ServerTlsConfig::new()
        .identity(identity()?)
        .client_ca_root(root.clone());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = Server::builder()
        .tls_config(tls)?
        .add_service(ClusterServer::new(NoWork))
        .serve_with_incoming_shutdown(TcpIncoming::from(listener), async {
            stopped.await.ok();
        });
    let server = tokio::spawn(server);

    let tls = ClientTlsConfig::new()
        .domain_name("localhost")
        .ca_certificate(root)
        .identity(identity()?);
    let channel = Endpoint::from_shared(format!("https://127.0.0.1:{port}"))?
        .tls_config(tls)?
        .connect()
        .await?;
    let answer = ClusterClient::new(channel)
        .claim_turn(proto::ClaimTurnRequest {
            free_lanes: 1,
            adapter_version: 0,
            prefixes: vec![],
        })
        .await?
        .into_inner();
    stop.send(()).ok();
    server.await??;
    if answer.turns.is_empty() {
        Ok("tonic ClaimTurn over mutual TLS".to_owned())
    } else {
        Err("a server without work returned a turn".into())
    }
}
