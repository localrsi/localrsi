//! OpenAI-compatible router.
//!
//! | Module | Content |
//! | :--- | :--- |
//! | `router`, `turn` | One request, from admission to `Finished` |
//! | `capability` | Which server is this, and what can it do (FR-036) |
//! | `providers` | Cloud APIs by name: addresses, keys, headers |
//! | `budget` | Dollar cap, prices, what each call cost |
//! | `journal` | Billable tries on disk before they are sent |
//! | `hybrid` | Cheap and frontier models in one run |
//! | `endpoint` | Egress consent and address pinning (FR-038) |
//! | `transport`, `http1` | TLS through `reqwest`; plain HTTP on loopback only |
//! | `sse`, `wire`, `assemble` | Stream events to chunks |
//! | `loop_guard` | Stops output that repeats itself |
//! | `retry`, `breaker`, `admission` | Backoff, circuit breaker, slots |
//! | `affinity`, `telemetry` | Prefix hashes, server slots, cache residency |
//! | `adapter` | LoRA checks and versions (FR-037) |
//! | `action` | Typed values out of model text (FR-034) |
//! | `fake`, `replay` | Backends without a model (FR-039) |
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{fmt, path::Path, sync::Arc};

use localrsi_types::{error::InferenceError, inference::*, redact::Redactor};

mod action;
mod adapter;
mod admission;
mod affinity;
mod assemble;
mod breaker;
mod budget;
mod capability;
mod config;
mod connection;
mod endpoint;
mod failure;
mod fake;
mod http1;
mod hybrid;
mod journal;
#[doc(hidden)]
pub mod link_check;
mod loop_guard;
mod providers;
mod replay;
mod retry;
mod router;
mod scrub;
mod sse;
mod telemetry;
mod transport;
mod turn;
mod wire;

pub use action::{InvalidAction, parse_action};
pub use adapter::{AdapterStatus, adapter_hash};
pub use affinity::prompt_prefix_hash;
pub use breaker::CircuitState;
pub use budget::{
    BudgetExhausted, BudgetSnapshot, CallsByTier, CostPolicy, CostSource, CostTier,
    DollarBudgetGovernor, InvalidAmount, ModelPricing, NanoUsd, Reservation, catalog_price,
};
pub use config::{BreakerPolicy, KvCacheType, LoopPolicy, RetryPolicy, RouterConfig, Timeouts};
pub use endpoint::is_ollama_cloud_model;
pub use failure::CircuitOpen;
pub use fake::{Script, ScriptEvent, ScriptedBackend, ScriptedFailure, SeenRequest};
pub use hybrid::{
    Arm, ArmSnapshot, BanditPolicy, HybridPolicy, HybridRouter, HybridSnapshot, RouteReason,
    Routed, Routing, Work,
};
pub use journal::{AttemptJournal, NotRecorded};
pub use loop_guard::DecodeLoop;
pub use providers::{ProviderConfig, ProviderPreset};
pub use router::Router;
pub use telemetry::{KvTelemetry, StopCause, TurnReport};
pub use wire::Dialect;

pub struct ConnectOptions {
    pub egress: EgressClass,
    /// From the environment, never from a config file.
    pub api_key: Option<ApiKey>,
    /// Upper bound from `TierPlan::slots`.
    pub max_slots: u32,
    pub redactor: Arc<dyn Redactor>,
}

/// `Debug` prints `ApiKey(..)`. The bytes are overwritten on drop.
pub struct ApiKey {
    value: String,
}

impl ApiKey {
    #[must_use]
    pub fn new(value: String) -> Self {
        Self { value }
    }

    pub(crate) fn expose(&self) -> &str {
        &self.value
    }
}

impl Drop for ApiKey {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.value).into_bytes();
        bytes.fill(0);
        // Keeps the compiler from removing the write.
        std::hint::black_box(&bytes);
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

/// Checks egress, pins the address, runs the FR-036 capability test and returns a backend whose
/// descriptor holds the measured capabilities.
///
/// For an `https` endpoint the process must have installed its TLS provider, as `localrsi-cli`
/// does at start. [`Router::connect`] takes a [`RouterConfig`] and gives access to telemetry.
pub async fn connect(
    model: ModelDescriptor,
    options: ConnectOptions,
) -> Result<Arc<dyn InferenceBackend>, InferenceError> {
    let router = Router::connect(model, options, RouterConfig::default()).await?;
    Ok(Arc::new(router))
}

/// Deterministic scripted backend (FR-039). In the library, not behind `cfg(test)`, so that the
/// swarm's and CLI's tests and the `B4` benchmark can use it.
///
/// Every answer depends only on `seed` and the `StepId`. [`ScriptedBackend`] takes scripts.
#[must_use]
pub fn fake(seed: u64) -> Arc<dyn InferenceBackend> {
    Arc::new(ScriptedBackend::new(seed))
}

/// Serves a recorded `transcripts.jsonl`, keyed by `StepId` (FR-096). Reads the file once, so
/// call it before the runtime is busy.
pub fn replay(transcripts: &Path) -> Result<Arc<dyn InferenceBackend>, InferenceError> {
    replay::open(transcripts)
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
