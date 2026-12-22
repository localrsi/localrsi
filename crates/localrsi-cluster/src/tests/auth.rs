//! FR-079 and `07` N-11: certificate and bearer token, on loopback too.

use std::sync::Arc;

use localrsi_types::{cluster::RolloutPool as _, error::ClusterError};
use tonic::{Code, Request, transport::Endpoint};

use super::{common::*, rig::*};
use crate::{
    WorkerClient, files,
    identity::WorkerIdentity,
    proto::{self, cluster_client::ClusterClient},
};

async fn claim_code(
    identity: &WorkerIdentity,
    address: std::net::SocketAddr,
    header: Option<&str>,
) -> Code {
    let channel = Endpoint::from_shared(format!("https://{address}"))
        .unwrap()
        .tls_config(identity.client_tls())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut request = Request::new(proto::ClaimTurnRequest {
        free_lanes: 1,
        adapter_version: 0,
        prefixes: vec![],
    });
    if let Some(header) = header {
        request
            .metadata_mut()
            .insert("authorization", header.parse().unwrap());
    }
    let status = ClusterClient::new(channel)
        .claim_turn(request)
        .await
        .unwrap_err();
    status.code()
}

#[tokio::test(flavor = "multi_thread")]
async fn n_11_a_missing_or_wrong_bearer_is_unauthenticated_on_loopback() {
    let rig = Rig::new(TestClock::frozen()).await;
    let address = rig.coordinator.address();
    assert!(address.ip().is_loopback());
    let mine = WorkerIdentity::load(&rig.pair("mac-a").await).unwrap();
    let other = WorkerIdentity::load(&rig.pair("mac-b").await).unwrap();

    // The certificate is valid in every case.
    let good = format!("Bearer {}", mine.bearer);
    let mut flipped = good.clone().into_bytes();
    let last = flipped.len() - 1;
    flipped[last] = if flipped[last] == b'0' { b'1' } else { b'0' };
    let flipped = String::from_utf8(flipped).unwrap();
    let foreign = format!("Bearer {}", other.bearer);
    let basic = format!("Basic {}", mine.bearer);
    for header in [
        None,
        Some(""),
        Some("Bearer "),
        Some("Bearer wrong"),
        Some(flipped.as_str()),
        Some(foreign.as_str()),
        Some(basic.as_str()),
        Some(&good[..good.len() - 1]),
    ] {
        let code = claim_code(&mine, address, header).await;
        assert_eq!(code, Code::Unauthenticated, "{header:?}");
    }
    // Past the gate, the call fails only because no session is open.
    assert_eq!(
        claim_code(&mine, address, Some(&good)).await,
        Code::FailedPrecondition
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn every_method_is_behind_the_gate() {
    let rig = Rig::new(TestClock::frozen()).await;
    let identity = rig.pair("mac-a").await;
    files::write_atomic(&identity, "bearer", b"0123").unwrap();
    let client = WorkerClient::connect(rig.coordinator.address(), identity)
        .await
        .unwrap();
    let step = proto::HeldLease {
        step_id: vec![1; 16],
        token: Some(proto::LeaseToken {
            run_epoch: 1,
            lease_epoch: 1,
        }),
        tokens_generated: 0,
    };
    let codes = [
        Manual::open(client.clone()).await.err().unwrap().code(),
        client
            .heartbeat_lease(vec![step.clone()])
            .await
            .unwrap_err()
            .code(),
        client
            .revoke_lease(vec![step.clone()], "")
            .await
            .unwrap_err()
            .code(),
        client
            .submit_turn_result(proto::SubmitTurnResultRequest::default())
            .await
            .unwrap_err()
            .code(),
    ];
    assert_eq!(codes, [Code::Unauthenticated; 4]);
    let bytes = lora_file(1_000, 1);
    let adapter = crate::adapters::fixture::reference(&bytes, 1, 16);
    let broadcast = crate::broadcast_of(JOB, adapter, 2);
    assert!(matches!(
        client.fetch(&broadcast).await,
        Err(ClusterError::Refused { .. })
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_without_a_cluster_certificate_gets_no_connection() {
    let rig = Rig::new(TestClock::frozen()).await;
    let mine = WorkerIdentity::load(&rig.pair("mac-a").await).unwrap();
    // Another cluster, with its own CA and a node that is valid there.
    let foreign = Rig::new(TestClock::frozen()).await;
    let stranger = WorkerIdentity::load(&foreign.pair("mac-a").await).unwrap();

    let address = rig.coordinator.address();
    let intruder = WorkerIdentity {
        ca_der: mine.ca_der.clone(),
        ..stranger
    };
    let call = async {
        let channel = Endpoint::from_shared(format!("https://{address}"))
            .unwrap()
            .tls_config(intruder.client_tls())
            .unwrap()
            .connect()
            .await?;
        let mut request = Request::new(proto::ClaimTurnRequest::default());
        let header = format!("Bearer {}", mine.bearer);
        request
            .metadata_mut()
            .insert("authorization", header.parse().unwrap());
        // TLS 1.3 reports a refused client certificate with the first read.
        let answer = ClusterClient::new(channel).claim_turn(request).await;
        assert!(matches!(
            answer.unwrap_err().code(),
            Code::Unknown | Code::Unavailable | Code::Internal | Code::Cancelled
        ));
        Ok::<(), tonic::transport::Error>(())
    };
    call.await.ok();
    assert!(
        rig.coordinator
            .nodes()
            .iter()
            .all(|node| node.state == localrsi_types::cluster::NodeState::Lost)
    );

    // Plain HTTP/2 does not get through either.
    let plain = Endpoint::from_shared(format!("http://{address}"))
        .unwrap()
        .connect()
        .await;
    if let Ok(channel) = plain {
        let answer = ClusterClient::new(channel)
            .claim_turn(proto::ClaimTurnRequest::default())
            .await;
        assert!(answer.is_err());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_join_code_works_once_and_for_ten_minutes() {
    let rig = Rig::new(TestClock::frozen()).await;
    let join = |address, code: String, name: &'static str| {
        let dir = rig.identity(name);
        async move { crate::join(address, &code, name, dir).await }
    };
    let code = rig.coordinator.invite().await.unwrap();
    let address = rig.coordinator.pairing_address().unwrap();

    // A wrong code does not use up the right one.
    let wrong = "A".repeat(26);
    assert!(matches!(
        join(address, wrong, "mac-a").await,
        Err(ClusterError::JoinCode)
    ));
    assert!(!rig.identity("mac-a").exists());
    join(address, code.clone(), "mac-a").await.unwrap();
    assert!(join(address, code, "mac-b").await.is_err(), "second use");
    assert_eq!(rig.coordinator.pairing_address(), None);

    let code = rig.coordinator.invite().await.unwrap();
    let address = rig.coordinator.pairing_address().unwrap();
    rig.clock.advance(600_000);
    assert!(matches!(
        join(address, code, "mac-b").await,
        Err(ClusterError::JoinCode)
    ));
    assert_eq!(rig.coordinator.nodes().len(), 1);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        for file in ["node.key", "bearer"] {
            let path = rig.identity("mac-a").join(file);
            let mode = std::fs::metadata(path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "{file}");
        }
    }
    // The coordinator keeps a hash of the token, not the token.
    let token = std::fs::read_to_string(rig.identity("mac-a").join("bearer")).unwrap();
    for entry in std::fs::read_dir(rig.dir.path().join("main/cluster")).unwrap() {
        let content = std::fs::read(entry.unwrap().path()).unwrap();
        assert!(
            !content
                .windows(token.len())
                .any(|part| part == token.as_bytes())
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_revoked_node_is_cut_off_and_cannot_pair_again_under_its_name() {
    let rig = Rig::new(TestClock::frozen()).await;
    let mut worker = rig.connect("mac-a").await;
    let backend = rig.coordinator.turn_backend(descriptor(), 1);
    let running = tokio::spawn(async move { backend.complete(request(1, None)).await.map(|_| ()) });
    assert_eq!(worker.claim(1).await.len(), 1);
    running.await.unwrap().unwrap();

    rig.coordinator.revoke("mac-a").await.unwrap();
    let ended = loop {
        match worker.down.message().await {
            Ok(Some(_)) => {}
            other => break other,
        }
    };
    assert!(ended.is_err_and(|status| status.code() == Code::Unauthenticated));
    let request = proto::ClaimTurnRequest {
        free_lanes: 1,
        adapter_version: 0,
        prefixes: vec![],
    };
    let status = worker.client.claim_turn(request).await.unwrap_err();
    assert_eq!(status.code(), Code::Unauthenticated);

    let code = rig.coordinator.invite().await.unwrap();
    let address = rig.coordinator.pairing_address().unwrap();
    let again = crate::join(address, &code, "mac-a", rig.identity("again")).await;
    assert!(
        matches!(again, Err(ClusterError::Refused { .. })),
        "{again:?}"
    );
    assert!(rig.coordinator.revoke("nobody").await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn arc_60_another_base_or_tokenizer_is_refused() {
    let rig = Rig::new(TestClock::frozen()).await;
    let _backend: Arc<_> = rig.coordinator.turn_backend(descriptor(), 1);
    let _good = rig.connect("mac-a").await;
    let identity = rig.pair("mac-b").await;
    let client = WorkerClient::connect(rig.coordinator.address(), identity)
        .await
        .unwrap();
    let mut base = hello();
    base.base_weights_hash = vec![8; 32];
    let mut tokenizer = hello();
    tokenizer.tokenizer_hash = vec![8; 32];
    for bad in [base, tokenizer] {
        let status = Manual::open_with(client.clone(), bad).await.err().unwrap();
        assert_eq!(status.code(), Code::FailedPrecondition);
    }
    let mut short = hello();
    short.base_weights_hash.pop();
    let status = Manual::open_with(client.clone(), short)
        .await
        .err()
        .unwrap();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(rig.coordinator.staleness().wrong_base, 2);
    Manual::open(client).await.unwrap();
}
