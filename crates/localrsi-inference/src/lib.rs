//! OpenAI-compatible router.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{fmt, path::Path, sync::Arc};

use async_trait::async_trait;
use localrsi_types::{
    error::{InferenceError, LocalRsiError},
    id::ContentHash,
    inference::*,
    redact::Redactor,
};

#[doc(hidden)]
pub mod link_check;

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

pub struct ConnectOptions {
    pub egress: EgressClass,
    /// From the environment, never from a config file.
    pub api_key: Option<ApiKey>,
    /// Upper bound from `TierPlan::slots`.
    pub max_slots: u32,
    pub redactor: Arc<dyn Redactor>,
}

/// `Debug` prints `ApiKey(..)`.
pub struct ApiKey {
    _value: String,
}

impl ApiKey {
    #[must_use]
    pub fn new(value: String) -> Self {
        Self { _value: value }
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

/// Checks egress, pins the address, runs the FR-036 capability test and returns a backend whose
/// descriptor holds the measured capabilities.
pub async fn connect(
    _model: ModelDescriptor,
    _options: ConnectOptions,
) -> Result<Arc<dyn InferenceBackend>, InferenceError> {
    Err(todo("inference::connect").into())
}

/// Deterministic scripted backend (FR-039). In the library, not behind `cfg(test)`, so that the
/// swarm's and CLI's tests and the `B4` benchmark can use it.
///
/// Scaffold: has a descriptor and no slots, and refuses every request.
#[must_use]
pub fn fake(_seed: u64) -> Arc<dyn InferenceBackend> {
    Arc::new(FakeBackend {
        descriptor: ModelDescriptor {
            id: "fake".to_owned(),
            backend_model: "fake".to_owned(),
            backend: BackendKind::Fake,
            endpoint: None,
            weights_hash: None,
            parameters_millions: 0,
            context_tokens: 0,
            footprint: MemoryFootprint {
                weights_bytes: 0,
                kv_full_bytes_per_token: 0,
                kv_window_bytes_per_token: 0,
                window_tokens: 0,
                fixed_bytes_per_slot: 0,
            },
            capabilities: BackendCapabilities {
                batching: false,
                kv_4bit: false,
                prefix_cache: false,
                lora_hot_swap: false,
                token_logprobs: false,
                constrained_json: false,
                seed: SeedSupport::Unsupported,
            },
            price: TokenPrice::default(),
            license: "Apache-2.0".to_owned(),
            outputs_may_train: false,
        },
    })
}

struct FakeBackend {
    descriptor: ModelDescriptor,
}

#[async_trait]
impl InferenceBackend for FakeBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        0
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Err(todo("InferenceBackend::health").into())
    }

    async fn complete(
        &self,
        _request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        Err(todo("InferenceBackend::complete").into())
    }

    async fn load_adapter(&self, _adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        Err(todo("InferenceBackend::load_adapter").into())
    }

    async fn unload_adapter(&self, _adapter: ContentHash) -> Result<(), InferenceError> {
        Err(todo("InferenceBackend::unload_adapter").into())
    }
}

/// Serves a recorded `transcripts.jsonl`, keyed by `StepId` (FR-096).
pub fn replay(_transcripts: &Path) -> Result<Arc<dyn InferenceBackend>, InferenceError> {
    Err(todo("inference::replay").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_api_key_never_prints() {
        let printed = format!("{:?}", ApiKey::new("sk-secret".to_owned()));
        assert_eq!(printed, "ApiKey(..)");
    }
}
