//! What the router saw: one report per turn, and the KV residency estimate of `08`, section 3.3.

use std::{
    collections::{HashMap, VecDeque},
    time::Duration,
};

use localrsi_types::{
    id::{AgentId, ContentHash, StepId},
    inference::{FinishReason, TokenUsage},
};

use crate::{
    budget::{CostSource, NanoUsd},
    failure::millis,
    loop_guard::DecodeLoop,
};

/// Turns in the rolling windows and in [`Router::recent_turns`](crate::Router::recent_turns).
pub(crate) const RECENT: usize = 64;
/// Size of the agent arena (CP-03).
const AGENTS: usize = 1024;
const WALL_TTL_MS: u64 = 30_000;

/// Why a turn ended. The stream itself can only say `Stop`, `Length` or `ToolCall`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopCause {
    Model(FinishReason),
    /// The router cut a repeating output. The stream reports `Length`.
    DecodeLoop(DecodeLoop),
    /// The caller dropped the stream.
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnReport {
    pub step_id: StepId,
    /// The policy that wrote this turn: adapter hash and version, for the staleness limits of
    /// ARC-62. `None` for the base model.
    pub adapter: Option<(ContentHash, u64)>,
    pub stop: StopCause,
    pub usage: TokenUsage,
    /// The server sent no usage record. Completion tokens are then counted from the stream, and
    /// prompt tokens are a quarter of the prompt's bytes.
    pub usage_estimated: bool,
    /// All tries of this turn together.
    pub cost: NanoUsd,
    /// For the last try.
    pub cost_source: CostSource,
    /// Requests sent for this turn, retries included.
    pub attempts: u32,
    pub first_token_ms: Option<u64>,
    pub total_ms: u64,
    pub prefix: [u64; 4],
    /// `llama-server` slot.
    pub slot: Option<u32>,
    /// Reasoning text that was received and dropped. It is not part of an action.
    pub reasoning_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvTelemetry {
    pub turns: u64,
    pub prompt_tokens: u64,
    pub cached_prompt_tokens: u64,
    /// Cached share of the prompt tokens of the last 64 turns.
    pub hit_ratio: f64,
    /// Tokens written to the cache since the start.
    pub kv_clock: u64,
    /// `C_hat`: how many newer tokens a prefix survives.
    pub capacity_tokens: u64,
    pub tokens_per_ms: f64,
}

struct Stamp {
    kv_stamp: u64,
    kv_tokens: u64,
    ended_ms: u64,
}

pub(crate) struct Telemetry {
    turns: VecDeque<TurnReport>,
    first_token_ms: VecDeque<u64>,
    usage: VecDeque<TokenUsage>,
    agents: HashMap<AgentId, Stamp>,
    total: KvTelemetry,
    capacity_min: u64,
    capacity_max: u64,
    capacity_start: u64,
    last_end_ms: u64,
}

fn push<T>(ring: &mut VecDeque<T>, value: T) {
    if ring.len() == RECENT {
        ring.pop_front();
    }
    ring.push_back(value);
}

impl Telemetry {
    pub fn new(slots: u32, context_tokens: u32) -> Self {
        let context = u64::from(context_tokens.max(1));
        let start = (u64::from(slots) * context / 2).max(context);
        Self {
            turns: VecDeque::with_capacity(RECENT),
            first_token_ms: VecDeque::with_capacity(RECENT),
            usage: VecDeque::with_capacity(RECENT),
            agents: HashMap::new(),
            total: KvTelemetry {
                turns: 0,
                prompt_tokens: 0,
                cached_prompt_tokens: 0,
                hit_ratio: 0.0,
                kv_clock: 0,
                capacity_tokens: start,
                tokens_per_ms: 0.0,
            },
            capacity_min: context,
            capacity_max: 8 * start,
            capacity_start: start,
            last_end_ms: 0,
        }
    }

    pub fn kv(&self) -> KvTelemetry {
        self.total
    }

    pub fn kv_clock(&self) -> u64 {
        self.total.kv_clock
    }

    pub fn turns(&self) -> Vec<TurnReport> {
        self.turns.iter().cloned().collect()
    }

    pub fn report(&mut self, report: TurnReport) {
        if let Some(ms) = report.first_token_ms {
            push(&mut self.first_token_ms, ms);
        }
        push(&mut self.turns, report);
    }

    /// `max(least, 8 * p95)` of the time to the first token.
    pub fn first_token_limit(&self, least: Duration) -> Duration {
        let mut sorted: Vec<u64> = self.first_token_ms.iter().copied().collect();
        sorted.sort_unstable();
        let p95 = sorted.get((sorted.len() * 95).div_ceil(100).saturating_sub(1));
        least.max(Duration::from_millis(
            p95.copied().unwrap_or(0).saturating_mul(8),
        ))
    }

    /// A finished turn whose usage the server reported. `dispatched` is the KV clock at dispatch.
    pub fn completed(
        &mut self,
        agent: Option<AgentId>,
        usage: TokenUsage,
        dispatched: u64,
        now_ms: u64,
    ) {
        let (prompt, cached) = (
            u64::from(usage.prompt_tokens),
            u64::from(usage.cached_prompt_tokens),
        );
        let tokens = prompt + u64::from(usage.completion_tokens);
        if let Some(stamp) = agent.and_then(|agent| self.agents.get(&agent)) {
            let reusable = stamp.kv_tokens.min(prompt);
            let newer = dispatched.saturating_sub(stamp.kv_stamp);
            self.learn(cached, reusable, newer);
        }

        let written = tokens - cached;
        self.total.kv_clock += written;
        let elapsed = now_ms.saturating_sub(self.last_end_ms).max(1);
        self.last_end_ms = now_ms;
        let rate = written as f64 / elapsed as f64;
        self.total.tokens_per_ms = if self.total.turns == 0 {
            rate
        } else {
            self.total.tokens_per_ms + (rate - self.total.tokens_per_ms) / 8.0
        };
        self.total.turns += 1;
        self.total.prompt_tokens += prompt;
        self.total.cached_prompt_tokens += cached;
        push(&mut self.usage, usage);
        let sum = |part: fn(&TokenUsage) -> u32| -> f64 {
            self.usage.iter().map(|usage| f64::from(part(usage))).sum()
        };
        self.total.hit_ratio =
            sum(|usage| usage.cached_prompt_tokens) / sum(|usage| usage.prompt_tokens).max(1.0);

        if let Some(agent) = agent {
            if self.agents.len() >= AGENTS && !self.agents.contains_key(&agent) {
                let oldest = self.agents.iter().min_by_key(|(id, s)| (s.kv_stamp, **id));
                if let Some(oldest) = oldest.map(|(id, _)| *id) {
                    self.agents.remove(&oldest);
                }
            }
            self.agents.insert(
                agent,
                Stamp {
                    kv_stamp: self.total.kv_clock,
                    kv_tokens: tokens,
                    ended_ms: now_ms,
                },
            );
        }
    }

    /// Falls twice as fast as it rises, so errors lean toward "not cached".
    fn learn(&mut self, cached: u64, reusable: u64, newer: u64) {
        let capacity = self.total.capacity_tokens;
        let survived = 5 * newer / 4;
        let updated = if reusable == 0 {
            capacity
        } else if 4 * cached >= 3 * reusable && survived > capacity {
            capacity + (survived.min(self.capacity_max).saturating_sub(capacity)) / 4
        } else if 4 * cached < reusable && newer < capacity {
            capacity - (capacity - newer) / 2
        } else {
            capacity
        };
        self.total.capacity_tokens = updated.max(self.capacity_min);
    }

    /// How long the agent's prefix should stay cached. Zero when it is not expected to be.
    pub fn residency_ms(&self, agent: AgentId, now_ms: u64) -> u64 {
        let Some(stamp) = self.agents.get(&agent) else {
            return 0;
        };
        let age = self.total.kv_clock - stamp.kv_stamp;
        let left = (7 * self.total.capacity_tokens / 8).saturating_sub(age);
        let by_clock = if self.total.tokens_per_ms > 0.0 {
            (left as f64 / self.total.tokens_per_ms) as u64
        } else {
            WALL_TTL_MS
        };
        by_clock.min(WALL_TTL_MS.saturating_sub(now_ms.saturating_sub(stamp.ended_ms)))
    }

    /// CP-27: after a restart or an out-of-memory response nothing is cached.
    pub fn forget(&mut self) {
        self.agents.clear();
        self.total.capacity_tokens = self.capacity_start;
    }
}

pub(crate) fn since_ms(start: tokio::time::Instant) -> u64 {
    millis(start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(prompt: u32, cached: u32, completion: u32) -> TokenUsage {
        TokenUsage {
            prompt_tokens: prompt,
            cached_prompt_tokens: cached,
            completion_tokens: completion,
        }
    }

    #[test]
    fn hit_ratio_and_clock_follow_the_usage() {
        let mut telemetry = Telemetry::new(4, 8000);
        let agent = AgentId([1; 16]);
        assert_eq!(telemetry.residency_ms(agent, 0), 0);
        telemetry.completed(Some(agent), usage(1000, 0, 100), 0, 1000);
        telemetry.completed(Some(agent), usage(1200, 1000, 100), 1100, 2000);
        let kv = telemetry.kv();
        assert_eq!((kv.turns, kv.kv_clock), (2, 1400));
        assert!((kv.hit_ratio - 1000.0 / 2200.0).abs() < 1e-12);
        assert_eq!(kv.capacity_tokens, 16_000);
        let ttl = telemetry.residency_ms(agent, 2000);
        assert!((1..=WALL_TTL_MS).contains(&ttl), "{ttl}");
        assert_eq!(telemetry.residency_ms(agent, 2000 + WALL_TTL_MS), 0);
        telemetry.forget();
        assert_eq!(telemetry.residency_ms(agent, 2000), 0);
    }

    #[test]
    fn capacity_falls_fast_rises_slowly_and_stays_in_bounds() {
        let mut telemetry = Telemetry::new(4, 8000);
        // Evicted although only 1,000 newer tokens were written.
        telemetry.learn(0, 4000, 1000);
        assert_eq!(telemetry.kv().capacity_tokens, 8500);
        // Survived 20,000 newer tokens.
        telemetry.learn(4000, 4000, 20_000);
        assert_eq!(telemetry.kv().capacity_tokens, 8500 + (25_000 - 8500) / 4);
        for _ in 0..100 {
            telemetry.learn(0, 4000, 0);
        }
        assert_eq!(telemetry.kv().capacity_tokens, 8000);
        for _ in 0..100 {
            telemetry.learn(4000, 4000, u64::MAX / 8);
        }
        assert!(telemetry.kv().capacity_tokens <= 8 * 16_000);
    }

    #[test]
    fn memory_is_bounded() {
        let mut telemetry = Telemetry::new(4, 8000);
        for n in 0..5000u32 {
            let agent = AgentId::derive(&[&n.to_le_bytes()]);
            telemetry.completed(Some(agent), usage(10, 0, 1), 0, u64::from(n));
        }
        assert_eq!(
            (telemetry.agents.len(), telemetry.usage.len()),
            (AGENTS, RECENT)
        );
    }

    #[test]
    fn the_first_token_limit_follows_p95() {
        let mut telemetry = Telemetry::new(1, 8000);
        let least = Duration::from_secs(30);
        assert_eq!(telemetry.first_token_limit(least), least);
        telemetry.first_token_ms.extend((1..=60).map(|n| n * 100));
        assert_eq!(
            telemetry.first_token_limit(least),
            Duration::from_millis(8 * 5700)
        );
    }
}
