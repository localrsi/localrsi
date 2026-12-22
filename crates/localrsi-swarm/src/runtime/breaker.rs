//! One circuit breaker per route (spec `08`, section 8.3). Pure.

use localrsi_types::control::BreakerState;

const ROW: u8 = 5;
const WINDOW: u32 = 20;
const IN_WINDOW: u32 = 10;
const TRIALS: u8 = 3;
const FIRST_MS: i64 = 1_000;
const LONGEST_MS: i64 = 60_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Breaker {
    pub(crate) state: BreakerState,
    in_a_row: u8,
    /// One bit per recent turn, 1 is a failure.
    history: u32,
    trials: u8,
    backoff_ms: i64,
    /// End of the current `Open` period.
    pub(crate) until: i64,
    /// First opening since it was last closed.
    pub(crate) open_since: i64,
    /// Raised with each opening. A timer of an earlier one is stale.
    pub(crate) opening: u32,
}

impl Default for Breaker {
    fn default() -> Self {
        Self {
            state: BreakerState::Closed,
            in_a_row: 0,
            history: 0,
            trials: 0,
            backoff_ms: FIRST_MS,
            until: 0,
            open_since: 0,
            opening: 0,
        }
    }
}

impl Breaker {
    pub(crate) const fn admits(&self) -> bool {
        !matches!(self.state, BreakerState::Open)
    }

    pub(crate) const fn lane_limit(&self) -> u32 {
        match self.state {
            BreakerState::Closed => u32::MAX,
            BreakerState::HalfOpen => 1,
            BreakerState::Open => 0,
        }
    }

    /// Returns true when the state changed.
    pub(crate) fn succeeded(&mut self) -> bool {
        self.in_a_row = 0;
        self.history = (self.history << 1) & ((1 << WINDOW) - 1);
        if self.state != BreakerState::HalfOpen {
            return false;
        }
        self.trials += 1;
        if self.trials < TRIALS {
            return false;
        }
        *self = self.reset();
        true
    }

    /// Closed again. The count of openings goes on, so an old timer stays stale.
    pub(crate) fn reset(&self) -> Self {
        Self {
            opening: self.opening,
            ..Self::default()
        }
    }

    /// Returns true when the breaker opened. The caller arms a timer at `until`.
    pub(crate) fn failed(&mut self, now: i64) -> bool {
        self.in_a_row = self.in_a_row.saturating_add(1);
        self.history = ((self.history << 1) | 1) & ((1 << WINDOW) - 1);
        let open = match self.state {
            BreakerState::Open => return false,
            BreakerState::HalfOpen => true,
            BreakerState::Closed => self.in_a_row >= ROW || self.history.count_ones() >= IN_WINDOW,
        };
        if open {
            self.open(now);
        }
        open
    }

    fn open(&mut self, now: i64) {
        if self.state == BreakerState::Closed {
            (self.backoff_ms, self.open_since) = (FIRST_MS, now);
        } else {
            self.backoff_ms = (self.backoff_ms * 2).min(LONGEST_MS);
        }
        self.state = BreakerState::Open;
        self.until = now + self.backoff_ms;
        self.opening = self.opening.wrapping_add(1);
        (self.trials, self.history, self.in_a_row) = (0, 0, 0);
    }

    /// The timer of one opening. Returns true when a probe should start.
    pub(crate) fn half_open(&mut self, opening: u32) -> bool {
        if self.state != BreakerState::Open || self.opening != opening {
            return false;
        }
        self.state = BreakerState::HalfOpen;
        self.trials = 0;
        true
    }

    /// `health()` failed. Returns true when the breaker opened.
    pub(crate) fn refuse(&mut self, now: i64) -> bool {
        if self.state == BreakerState::Open {
            return false;
        }
        self.open(now);
        true
    }

    pub(crate) const fn words(&self) -> [u64; 5] {
        [
            self.state as u64
                | (self.in_a_row as u64) << 8
                | (self.trials as u64) << 16
                | (self.history as u64) << 32,
            self.backoff_ms as u64,
            self.until as u64,
            self.open_since as u64,
            self.opening as u64,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_in_a_row_or_half_of_twenty_open_it() {
        let mut breaker = Breaker::default();
        for _ in 0..4 {
            assert!(!breaker.failed(0));
        }
        breaker.succeeded();
        assert!(!breaker.failed(0));
        let mut breaker = Breaker::default();
        let mut opened = 0;
        for _ in 0..10 {
            breaker.succeeded();
            opened += u32::from(breaker.failed(7));
        }
        assert_eq!((opened, breaker.state), (1, BreakerState::Open));
        assert_eq!(breaker.until, 1_007);
    }

    #[test]
    fn it_doubles_its_wait_and_closes_after_three_trials() {
        let mut breaker = Breaker::default();
        for _ in 0..5 {
            let _ = breaker.failed(0);
        }
        for expected in [2_000, 4_000, 8_000, 16_000, 32_000, 60_000, 60_000] {
            let opening = breaker.opening;
            assert!(
                !breaker.half_open(opening.wrapping_sub(1)),
                "an old timer is ignored"
            );
            assert!(breaker.half_open(opening));
            assert_eq!(breaker.lane_limit(), 1);
            assert!(breaker.refuse(100) && !breaker.refuse(100));
            assert_eq!(breaker.until, 100 + expected);
        }
        assert_eq!(breaker.open_since, 0, "one outage");
        assert!(breaker.half_open(breaker.opening));
        assert!(!breaker.succeeded() && !breaker.succeeded() && breaker.succeeded());
        assert!(breaker.admits());
        for _ in 0..5 {
            let _ = breaker.failed(500);
        }
        assert_eq!(breaker.until, 1_500, "the wait starts over");
    }
}
