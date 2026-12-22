//! A coordinator on loopback, and a worker that speaks the protocol by hand.

use std::{path::PathBuf, sync::Arc};

use futures_util::stream;
use localrsi_types::id::StepId;
use tokio::sync::mpsc;
use tonic::{Status, Streaming};

use super::common::*;
use crate::{
    Coordinator, CoordinatorConfig, WorkerClient,
    lease::LeaseToken,
    proto::{self, worker_message::Message as Up},
    wire,
};

pub(crate) struct Rig {
    pub dir: tempfile::TempDir,
    pub clock: Arc<TestClock>,
    pub coordinator: Coordinator,
}

impl Rig {
    pub async fn new(clock: Arc<TestClock>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let config = CoordinatorConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            identity_dir: dir.path().join("main/cluster"),
            job_id: JOB,
            max_staleness: 2,
        };
        let project = Arc::<MemoryProject>::default();
        let coordinator = Coordinator::bind(config, project, clock.clone())
            .await
            .unwrap();
        Self {
            dir,
            clock,
            coordinator,
        }
    }

    pub fn identity(&self, name: &str) -> PathBuf {
        self.dir.path().join(name).join("cluster")
    }

    pub async fn pair(&self, name: &str) -> PathBuf {
        let code = self.coordinator.invite().await.unwrap();
        let address = self.coordinator.pairing_address().unwrap();
        let identity = self.identity(name);
        crate::join(address, &code, name, identity.clone())
            .await
            .unwrap();
        identity
    }

    pub async fn connect(&self, name: &str) -> Manual {
        let identity = self.pair(name).await;
        let client = WorkerClient::connect(self.coordinator.address(), identity)
            .await
            .unwrap();
        Manual::open(client).await.unwrap()
    }
}

/// Holds a session. Its owner makes every other call.
pub(crate) struct Manual {
    pub client: WorkerClient,
    pub up: mpsc::Sender<proto::WorkerMessage>,
    pub down: Streaming<proto::CoordinatorMessage>,
}

pub(crate) fn hello() -> proto::WorkerHello {
    proto::WorkerHello {
        hardware_json: serde_json::to_string(&m4_max()).unwrap(),
        slots: 4,
        adapter_version: 0,
        base_weights_hash: BASE.0.to_vec(),
        tokenizer_hash: wire::tokenizer_hash(BASE).0.to_vec(),
        backend_version: "test".to_owned(),
    }
}

impl Manual {
    pub async fn open(client: WorkerClient) -> Result<Self, Status> {
        Self::open_with(client, hello()).await
    }

    pub async fn open_with(
        client: WorkerClient,
        hello: proto::WorkerHello,
    ) -> Result<Self, Status> {
        let (up, receiver) = mpsc::channel(16);
        let message = |message| proto::WorkerMessage {
            message: Some(message),
        };
        up.send(message(Up::Hello(hello))).await.unwrap();
        let messages = stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|message| (message, receiver))
        });
        let down = client.session(messages).await?;
        let calibration = Up::Calibration(proto::CalibrationReply { sequences: vec![] });
        up.send(message(calibration)).await.unwrap();
        Ok(Self { client, up, down })
    }

    pub async fn claim(&self, lanes: u32) -> Vec<proto::LeasedTurn> {
        let request = proto::ClaimTurnRequest {
            free_lanes: lanes,
            adapter_version: 0,
            prefixes: vec![],
        };
        self.client.claim_turn(request).await.unwrap()
    }

    pub async fn renew(&self, turn: &proto::LeasedTurn) -> proto::LeaseVerdict {
        self.client.heartbeat_lease(vec![held(turn)]).await.unwrap()[0]
    }

    pub async fn submit(&self, turn: &proto::LeasedTurn, text: &str) -> proto::SubmitVerdict {
        self.client
            .submit_turn_result(result(turn, text))
            .await
            .unwrap()
    }
}

pub(crate) fn step_of(turn: &proto::LeasedTurn) -> StepId {
    let id = &turn.task.as_ref().unwrap().step_id;
    StepId(id.as_slice().try_into().unwrap())
}

pub(crate) fn token_of(turn: &proto::LeasedTurn) -> LeaseToken {
    wire::token(turn.token).unwrap()
}

pub(crate) fn held(turn: &proto::LeasedTurn) -> proto::HeldLease {
    proto::HeldLease {
        step_id: step_of(turn).0.to_vec(),
        token: turn.token,
        tokens_generated: 1,
    }
}

pub(crate) fn result(turn: &proto::LeasedTurn, text: &str) -> proto::SubmitTurnResultRequest {
    let output = proto::TurnOutput {
        text: text.to_owned(),
        finish: proto::FinishReason::Stop.into(),
        prompt_tokens: 5,
        cached_prompt_tokens: 0,
        completion_tokens: 3,
        adapter_version: turn.task.as_ref().unwrap().adapter_version,
        trace: turn.token_logprobs.then(|| proto::Rollout {
            step_id: step_of(turn).0.to_vec(),
            prompt_tokens_hash: wire::prompt_hash(&prompt()).0.to_vec(),
            tokens: vec![1, 2, 3],
            logprobs: vec![-0.1; 3],
            finish: proto::FinishReason::Stop.into(),
        }),
    };
    proto::SubmitTurnResultRequest {
        step_id: step_of(turn).0.to_vec(),
        token: turn.token,
        content_hash: wire::blob_hash(text).0.to_vec(),
        result: Some(proto::submit_turn_result_request::Result::Output(output)),
    }
}
