//! Tuning of a [`Router`](crate::Router). The defaults are those of `08`, sections 3.3 and 8.3.

use std::{path::PathBuf, time::Duration};

use tokio_util::sync::CancellationToken;

use crate::{budget::CostPolicy, providers::ProviderConfig};

/// Everything `connect` does not take. `RouterConfig::default()` is what `connect` uses.
#[derive(Debug, Clone)]
pub struct RouterConfig {
    /// Orders the admission queue (FR-035) and draws the retry jitter.
    pub seed: u64,
    /// `LoraAdapterRef::path` is relative to it.
    pub project_dir: PathBuf,
    pub timeouts: Timeouts,
    pub retry: RetryPolicy,
    pub breaker: BreakerPolicy,
    pub loop_guard: LoopPolicy,
    /// How the operator started the server. No known server reports its KV type, so without this
    /// a 4-bit cache is never assumed.
    pub kv_cache: KvCacheType,
    /// `None` recognizes a cloud API by the host of the endpoint.
    pub provider: Option<ProviderConfig>,
    pub cost: CostPolicy,
    /// Cancels every request of this router. Each open stream then ends with `Deadline`, the one
    /// error of class `Cancelled`.
    pub shutdown: CancellationToken,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            project_dir: PathBuf::from("."),
            timeouts: Timeouts::default(),
            retry: RetryPolicy::default(),
            breaker: BreakerPolicy::default(),
            loop_guard: LoopPolicy::default(),
            kv_cache: KvCacheType::Undeclared,
            provider: None,
            cost: CostPolicy::default(),
            shutdown: CancellationToken::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    #[default]
    Undeclared,
    Fp16,
    /// `llama-server -ctk q4_0 -ctv q4_0`, or `muse-inference serve --native-kv-storage q4_1`.
    FourBit,
}

#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    pub connect: Duration,
    /// Lower bound of the first-token limit, which is `max(this, 8 * p95)`.
    pub first_token: Duration,
    /// Longest gap between two tokens.
    pub between_tokens: Duration,
    /// How long to wait for the usage record after the last token.
    pub usage: Duration,
    /// Health checks, model lists and adapter calls.
    pub control: Duration,
    /// First request of the capability test. The server may load the model for it.
    pub model_load: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(5),
            first_token: Duration::from_secs(30),
            between_tokens: Duration::from_secs(10),
            usage: Duration::from_secs(2),
            control: Duration::from_secs(10),
            model_load: Duration::from_secs(300),
        }
    }
}

/// ARC-20: hard upper bound on keeping a serialized request body for retries.
pub const MAX_KEEP_BODY: Duration = Duration::from_secs(1);

/// Short retries before the first token. Longer waits belong to the durable `Backoff` state of
/// the scheduler, which holds neither a slot nor a prompt.
#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    /// Including the first one.
    pub attempts: u32,
    pub base: Duration,
    pub cap: Duration,
    /// A server that asks for more than this gets no retry here: the caller sees `Saturated`.
    pub max_wait: Duration,
    /// The request body is kept this long after it was first sent, then dropped, whatever the turn
    /// waits for by then (ARC-20). Values above [`MAX_KEEP_BODY`] (1 s) are clamped to 1 s, while
    /// shorter caller-configured deadlines are preserved. A failure after that goes to the caller,
    /// and so does one whose next try would come later than that.
    pub keep_body: Duration,
}

impl RetryPolicy {
    /// Effective body retention deadline enforced by the router, clamped to [`MAX_KEEP_BODY`].
    #[must_use]
    pub fn effective_keep_body(&self) -> Duration {
        self.keep_body.min(MAX_KEEP_BODY)
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            attempts: 3,
            base: Duration::from_millis(250),
            cap: Duration::from_secs(5),
            max_wait: Duration::from_secs(5),
            keep_body: MAX_KEEP_BODY,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BreakerPolicy {
    /// Failures in a row that open it.
    pub consecutive: u32,
    /// Failures among the last 20 results that open it.
    pub of_last_20: u32,
    pub open_min: Duration,
    pub open_max: Duration,
    /// Successes in a row that close it again.
    pub close_after: u32,
}

impl Default for BreakerPolicy {
    fn default() -> Self {
        Self {
            consecutive: 5,
            of_last_20: 10,
            open_min: Duration::from_secs(1),
            open_max: Duration::from_secs(60),
            close_after: 3,
        }
    }
}

/// When a repeating tail counts as a decode loop. The unit must repeat exactly.
#[derive(Debug, Clone, Copy)]
pub struct LoopPolicy {
    pub enabled: bool,
    pub min_repeats: u32,
    /// Bytes the repetition must cover.
    pub min_bytes: u32,
    /// The same for units of at most 8 bytes: rules of dashes, table separators, runs of zeros.
    pub min_bytes_short: u32,
}

impl Default for LoopPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            min_repeats: 8,
            min_bytes: 768,
            min_bytes_short: 2048,
        }
    }
}
