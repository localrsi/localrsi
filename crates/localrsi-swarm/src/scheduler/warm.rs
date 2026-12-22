//! Estimated residency of KV prefixes (spec `08`, section 3.3).
//!
//! Local servers give no pin and no eviction notice. What evicts a prefix is mostly the amount
//! of newer KV data, so residency is measured on a clock that counts tokens written.

/// Hard limit in milliseconds, whatever the clock says.
const WALL_TTL_MS: i64 = 30_000;
/// A shorter prefix is not worth a priority.
const MIN_SAVED: u32 = 512;
/// The last warm turns that decide whether warm priority works at all (CP-26).
const WINDOW: u32 = 64;
const OFF_TURNS: u32 = 256;
/// A lane never waits longer for its agent.
pub(crate) const LINGER_MS: i64 = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvClock {
    /// Tokens written since the start.
    pub(crate) clock: u64,
    /// Estimated tokens of newer data that a prefix survives.
    pub(crate) c_hat: u64,
    c_min: u64,
    c_max: u64,
    /// Tokens written per second, moving average.
    rate: u64,
    last_ms: i64,
    /// One bit per recent warm turn: did the cache hit?
    hits: u64,
    seen: u32,
    /// Turns until warm priority is tried again. 0 is "on".
    pub(crate) off: u32,
    enabled: bool,
    /// Prompt tokens per second of one lane, moving average.
    prefill: u64,
    /// Output tokens per second of one lane, moving average.
    decode: u64,
    /// Returns without a lingering lane, and how many of them missed the cache.
    returns: u32,
    misses: u32,
    /// Moving average of tool latency in ms: `[kind][memo hit]`.
    tools: [[u32; 2]; 3],
}

/// What a finished turn says about the cache.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Finished {
    pub(crate) prompt: u32,
    pub(crate) cached: u32,
    pub(crate) completion: u32,
    /// `kv_tokens` and `kv_stamp` of the agent before this turn.
    pub(crate) kv_tokens: u32,
    pub(crate) kv_stamp: u64,
    /// KV clock at the grant.
    pub(crate) dispatched: u64,
    pub(crate) warm: bool,
    pub(crate) lingered: bool,
    pub(crate) prefill_ms: i64,
    pub(crate) decode_ms: i64,
    pub(crate) now: i64,
}

impl KvClock {
    pub(crate) fn new(lanes: u32, context_tokens: u32, prefix_cache: bool) -> Self {
        let context = u64::from(context_tokens.max(1));
        let start = (u64::from(lanes.max(1)) * context / 2).max(context);
        Self {
            clock: 0,
            c_hat: start,
            c_min: context,
            c_max: 8 * start,
            rate: 0,
            last_ms: 0,
            hits: 0,
            seen: 0,
            off: 0,
            enabled: prefix_cache,
            prefill: 1_500,
            decode: 75,
            returns: 0,
            misses: 0,
            tools: [[100, 5], [400, 5], [200, 5]],
        }
    }

    /// Learns from a finished turn and returns the agent's new `kv_stamp`.
    pub(crate) fn finish(&mut self, turn: &Finished) -> u64 {
        let known = turn.kv_tokens.min(turn.prompt);
        if turn.kv_stamp > 0 && known > 0 {
            let hit = u64::from(turn.cached) * 4 >= u64::from(known) * 3;
            let miss = u64::from(turn.cached) * 4 < u64::from(known);
            let age = turn.dispatched.saturating_sub(turn.kv_stamp);
            if hit && 5 * age / 4 > self.c_hat {
                self.c_hat += ((5 * age / 4).min(self.c_max).saturating_sub(self.c_hat)) / 4;
            }
            if miss && age < self.c_hat {
                // Falls twice as fast as it rises, so errors lean toward "not cached".
                self.c_hat -= (self.c_hat - age) / 2;
            }
            self.c_hat = self.c_hat.max(self.c_min);
            if turn.warm {
                self.hits = self.hits << 1 | u64::from(hit);
                self.seen = (self.seen + 1).min(WINDOW);
                if self.seen == WINDOW && self.hits.count_ones() * 2 < WINDOW {
                    (self.off, self.seen, self.hits) = (OFF_TURNS, 0, 0);
                }
            }
            if !turn.lingered {
                self.returns = self.returns.saturating_add(1);
                self.misses = self.misses.saturating_add(u32::from(miss));
            }
        }
        self.off = self.off.saturating_sub(1);
        let written =
            u64::from(turn.prompt.saturating_sub(turn.cached)) + u64::from(turn.completion);
        self.clock += written;
        let elapsed = (turn.now - self.last_ms).max(1) as u64;
        self.last_ms = turn.now;
        average(&mut self.rate, written * 1_000 / elapsed);
        let uncached = u64::from(turn.prompt.saturating_sub(turn.cached));
        if uncached >= 256 {
            average(
                &mut self.prefill,
                uncached * 1_000 / turn.prefill_ms.max(1) as u64,
            );
        }
        if turn.completion >= 16 {
            average(
                &mut self.decode,
                u64::from(turn.completion) * 1_000 / turn.decode_ms.max(1) as u64,
            );
        }
        self.clock
    }

    /// Prompt tokens per output token in cost, clamped to 4..=64 (section 3.2).
    pub(crate) fn rho(&self) -> u64 {
        (self.prefill / self.decode.max(1)).clamp(4, 64)
    }

    fn on(&self) -> bool {
        self.enabled && self.off == 0
    }

    /// Expected tokens in cache for a prefix of this age.
    pub(crate) fn resident(&self, kv_tokens: u32, kv_stamp: u64) -> u32 {
        let fresh =
            self.enabled && kv_stamp > 0 && self.clock.saturating_sub(kv_stamp) < self.c_hat;
        if fresh { kv_tokens } else { 0 }
    }

    /// Milliseconds for which the prefix is worth a priority. `None` means it is not.
    pub(crate) fn ttl(&self, kv_tokens: u32, kv_stamp: u64, since_turn_ms: i64) -> Option<i64> {
        if !self.on() || kv_stamp == 0 || kv_tokens < MIN_SAVED {
            return None;
        }
        let age = self.clock.saturating_sub(kv_stamp);
        let left = (7 * self.c_hat / 8).saturating_sub(age);
        let by_clock = left.saturating_mul(1_000) / self.rate.max(1);
        let ttl = i64::try_from(by_clock)
            .unwrap_or(i64::MAX)
            .min(WALL_TTL_MS - since_turn_ms);
        (ttl > 0).then_some(ttl)
    }

    /// Whether the lane should wait for its agent, and how long (section 3.3).
    pub(crate) fn linger(&self, tool: usize, kv_tokens: u32) -> Option<i64> {
        if !self.on() {
            return None;
        }
        // Whether the memo will answer is unknown, so the slower average decides.
        let expected = i64::from(self.tools[tool.min(2)][0]);
        let missed = u64::from(self.misses) * 1_000 / u64::from(self.returns.max(16));
        let benefit = missed * u64::from(kv_tokens) / self.prefill.max(1);
        let worth = expected <= LINGER_MS && expected < i64::try_from(benefit).unwrap_or(i64::MAX);
        worth.then(|| LINGER_MS.min(2 * expected))
    }

    pub(crate) fn tool_took(&mut self, tool: usize, memo: bool, elapsed_ms: u32) {
        let mean = &mut self.tools[tool.min(2)][usize::from(memo)];
        *mean = (u64::from(*mean) * 7 / 8 + u64::from(elapsed_ms) / 8) as u32;
    }

    /// A restart or an adapter change loses every prefix (CP-27).
    pub(crate) fn clear(&mut self) {
        (self.hits, self.seen, self.off) = (0, 0, 0);
    }

    pub(crate) fn words(&self) -> [u64; 16] {
        let tools = self.tools.as_flattened();
        [
            self.clock,
            self.c_hat,
            self.rate,
            self.last_ms as u64,
            self.hits,
            u64::from(self.seen),
            u64::from(self.off),
            self.prefill,
            self.decode,
            u64::from(self.returns),
            u64::from(self.misses),
            u64::from(tools[0]) << 32 | u64::from(tools[1]),
            u64::from(tools[2]) << 32 | u64::from(tools[3]),
            u64::from(tools[4]) << 32 | u64::from(tools[5]),
            self.c_min,
            self.c_max,
        ]
    }
}

fn average(mean: &mut u64, sample: u64) {
    *mean = if *mean == 0 {
        sample
    } else {
        (*mean * 7 + sample) / 8
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(clock: &KvClock, age: u64, cached: u32) -> Finished {
        Finished {
            prompt: 8_000,
            cached,
            completion: 400,
            kv_tokens: 7_400,
            kv_stamp: clock.clock.saturating_sub(age).max(1),
            dispatched: clock.clock.max(age + 1),
            warm: true,
            lingered: false,
            prefill_ms: 400,
            decode_ms: 6_000,
            now: clock.last_ms + 750,
        }
    }

    #[test]
    fn the_estimate_follows_hits_and_falls_faster_on_misses() {
        let mut clock = KvClock::new(8, 32_768, true);
        clock.clock = 10_000_000;
        let start = clock.c_hat;
        assert_eq!(start, 131_072);
        clock.finish(&turn(&clock.clone(), 200_000, 7_400));
        let grown = clock.c_hat;
        assert!(grown > start);
        clock.finish(&turn(&clock.clone(), 40_000, 0));
        assert!(
            start - clock.c_hat > (grown - start) / 2,
            "{} from {grown}",
            clock.c_hat
        );
        for _ in 0..100 {
            clock.finish(&turn(&clock.clone(), 1, 0));
        }
        assert_eq!(clock.c_hat, 32_768, "never below one context");
    }

    #[test]
    fn fr_036_no_warm_without_capability() {
        let mut clock = KvClock::new(8, 32_768, false);
        clock.finish(&turn(&clock.clone(), 1, 7_400));
        assert_eq!(clock.ttl(8_000, clock.clock, 0), None);
        assert_eq!(clock.linger(0, 8_000), None);
        assert_eq!(clock.resident(8_000, clock.clock), 0);
    }

    #[test]
    fn warmth_expires_by_clock_and_by_wall_time() {
        let mut clock = KvClock::new(8, 32_768, true);
        for _ in 0..200 {
            clock.finish(&turn(&clock.clone(), 1, 7_400));
        }
        let ttl = clock.ttl(8_000, clock.clock, 0).unwrap();
        assert!((1..=WALL_TTL_MS).contains(&ttl));
        assert_eq!(clock.ttl(8_000, clock.clock, WALL_TTL_MS), None);
        assert_eq!(clock.ttl(MIN_SAVED - 1, clock.clock, 0), None);
        // An eighth of the estimate is left: 16,384 tokens at 1,333 per second.
        let old = clock.clock - 3 * clock.c_hat / 4;
        assert!((11_000..14_000).contains(&clock.ttl(8_000, old, 0).unwrap()));
        assert_eq!(clock.ttl(8_000, clock.clock - 7 * clock.c_hat / 8, 0), None);
        assert_eq!(
            clock.ttl(8_000, 0, 0),
            None,
            "never warm before a first turn"
        );
    }

    #[test]
    fn cp_26_warm_priority_turns_itself_off_and_on_again() {
        let mut clock = KvClock::new(8, 32_768, true);
        for _ in 0..WINDOW {
            clock.finish(&turn(&clock.clone(), 1, 0));
        }
        assert!(clock.off > 0 && clock.ttl(8_000, clock.clock, 0).is_none());
        for _ in 0..OFF_TURNS {
            clock.finish(&Finished {
                warm: false,
                ..turn(&clock.clone(), 1, 7_400)
            });
        }
        assert_eq!(clock.off, 0);
        assert!(clock.ttl(8_000, clock.clock, 0).is_some());
    }

    #[test]
    fn a_lane_lingers_only_when_the_cache_would_be_lost() {
        let mut clock = KvClock::new(1, 32_768, true);
        assert_eq!(clock.linger(0, 8_000), None, "no miss was seen yet");
        for _ in 0..40 {
            clock.finish(&Finished {
                warm: false,
                ..turn(&clock.clone(), 1, 0)
            });
        }
        assert_eq!(clock.linger(0, 8_000), Some(200));
        for _ in 0..40 {
            clock.tool_took(0, false, 3_000);
        }
        assert_eq!(clock.linger(0, 8_000), None, "the tool is too slow");
    }
}
