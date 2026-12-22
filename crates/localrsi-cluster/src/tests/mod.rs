//! Tests that need the raw protocol or a planned fault. Those that use only the public surface
//! are in `tests/`.

mod auth;
mod broadcast;
#[path = "../../tests/common/mod.rs"]
mod common;
mod fencing;
mod rig;

use prost::Message as _;

use crate::proto;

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
