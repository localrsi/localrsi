//! LAN rollouts over gRPC, and planning for Thunderbolt 5.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use async_trait::async_trait;
use localrsi_types::{
    cluster::*,
    error::{ClusterError, LocalRsiError},
    hardware::HardwareProfile,
    id::TrainingJobId,
    inference::{InferenceBackend, ModelDescriptor},
    store::ProjectStore,
    time::Clock,
};
use tokio_util::sync::CancellationToken;

mod turn_backend;

#[doc(hidden)]
pub mod link_check;

/// Generated from `proto/cluster.proto`.
#[doc(hidden)]
#[allow(clippy::all, clippy::unwrap_used, clippy::expect_used)]
pub mod proto {
    tonic::include_proto!("localrsi.cluster.v1");
}

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

pub struct CoordinatorConfig {
    pub bind: SocketAddr,
    /// CA and node certificates, `0600`.
    pub identity_dir: PathBuf,
    pub job_id: TrainingJobId,
    pub max_staleness: u64,
}

/// Implements [`RolloutPool`].
pub struct Coordinator {
    _private: (),
}

impl Coordinator {
    pub async fn bind(
        _config: CoordinatorConfig,
        _project: Arc<dyn ProjectStore>,
        _clock: Arc<dyn Clock>,
    ) -> Result<Self, ClusterError> {
        Err(todo("Coordinator::bind").into())
    }

    /// `cluster init`: opens the pairing listener for 10 minutes and returns a one-time code.
    pub async fn invite(&self) -> Result<String, ClusterError> {
        Err(todo("Coordinator::invite").into())
    }

    /// Revokes a node's certificate and drops its connection.
    pub async fn revoke(&self, _name: &str) -> Result<(), ClusterError> {
        Err(todo("Coordinator::revoke").into())
    }

    /// All ready workers as one backend. `run_epoch` is `Lease::epoch` of the run.
    #[must_use]
    pub fn turn_backend(
        &self,
        model: ModelDescriptor,
        run_epoch: u64,
    ) -> Arc<dyn InferenceBackend> {
        Arc::new(turn_backend::TurnBackend::new(model, run_epoch))
    }
}

#[async_trait]
impl RolloutPool for Coordinator {
    fn mode(&self) -> Option<ClusterMode> {
        Some(ClusterMode::AsyncLan)
    }

    fn nodes(&self) -> Vec<ClusterNode> {
        vec![]
    }

    async fn generate(&self, _tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError> {
        Err(todo("Coordinator::generate").into())
    }

    async fn publish(&self, _adapter: AdapterBroadcast) -> Result<(), ClusterError> {
        Err(todo("Coordinator::publish").into())
    }
}

/// `cluster join`: pairs, then stores the certificate in `identity_dir`.
pub async fn join(
    _coordinator: SocketAddr,
    _code: &str,
    _node_name: &str,
    _identity_dir: PathBuf,
) -> Result<(), ClusterError> {
    Err(todo("cluster::join").into())
}

/// Generates for the coordinator until cancelled. Has no data access of any kind.
pub async fn serve_worker(
    _coordinator: SocketAddr,
    _identity_dir: PathBuf,
    _backend: Arc<dyn InferenceBackend>,
    _hardware: HardwareProfile,
    _cancel: CancellationToken,
) -> Result<(), ClusterError> {
    Err(todo("cluster::serve_worker").into())
}

/// Modes B and C.
pub mod jaccl {
    use localrsi_types::{cluster::ClusterNode, error::ClusterError};

    /// A validated full mesh. Contains hostfile JSON for `mlx.launch --backend jaccl`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct MeshPlan {
        pub hostfile_json: String,
        pub ranks: u32,
        /// Arguments for `mlx.launch`, without a shell.
        pub launch_args: Vec<String>,
    }

    /// TR-46 preflight. Returns the first unmet condition as `RdmaUnavailable`.
    pub fn plan(_nodes: &[ClusterNode]) -> Result<MeshPlan, ClusterError> {
        Err(super::todo("jaccl::plan").into())
    }
}

#[cfg(test)]
mod tests {
    use prost::Message as _;

    use super::proto;

    /// `cluster.rs`: 48 KB for 7,000 completion tokens. Token IDs are below 2^21, so a varint
    /// takes 3 bytes at most, and a log-probability takes 4.
    #[test]
    fn a_batch_of_7000_tokens_stays_near_48_kb() {
        let rollout = proto::Rollout {
            step_id: vec![1; 16],
            prompt_tokens_hash: vec![2; 32],
            tokens: (0..7_000).map(|index| 16_384 + index * 19).collect(),
            logprobs: vec![-0.25; 7_000],
            finish: proto::FinishReason::Stop.into(),
        };
        let batch = proto::RolloutBatch {
            schema_version: 1,
            batch_id: vec![3; 16],
            job_id: vec![4; 16],
            adapter_version: 9,
            adapter_hash: Some(vec![5; 32]),
            tokenizer_hash: vec![6; 32],
            rollouts: vec![rollout],
            generation_ms: 60_000,
        };
        let bytes = batch.encoded_len();
        assert!((45_000..=50_000).contains(&bytes), "{bytes} bytes");
    }

    #[test]
    fn a_lease_token_round_trips_and_an_unknown_verdict_is_not_held() {
        let cancel = proto::Cancel {
            step_id: vec![1; 16],
            token: Some(proto::LeaseToken {
                run_epoch: 3,
                lease_epoch: 2,
            }),
        };
        let decoded = proto::Cancel::decode(cancel.encode_to_vec().as_slice());
        assert_eq!(decoded, Ok(cancel));
        assert_eq!(
            proto::LeaseVerdict::default(),
            proto::LeaseVerdict::Unspecified
        );
        assert!(proto::LeaseVerdict::try_from(99).is_err());
    }
}
