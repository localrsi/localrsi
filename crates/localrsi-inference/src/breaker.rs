//! Circuit breaker of one endpoint (`08`, section 8.3).

use std::{
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use tokio::time::Instant;

use crate::config::BreakerPolicy;

const WINDOW: u32 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed,
    Open,
    /// One request at a time, each after a health check.
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Success,
    Failure,
    /// Says nothing about the server: cancelled by the caller, 4xx, out of memory.
    Neutral,
}

#[derive(Debug, PartialEq, Eq)]
enum State {
    Closed,
    Open { until: Duration },
    HalfOpen { busy: bool, successes: u32 },
}

#[derive(Debug, PartialEq, Eq)]
enum Admit {
    Normal,
    Trial,
    Rejected(Duration),
}

/// Pure: `now` is the time since the breaker was made.
struct Machine {
    policy: BreakerPolicy,
    state: State,
    /// Newest result in bit 0. A set bit is a failure.
    recent: u32,
    in_a_row: u32,
    open_for: Duration,
}

impl Machine {
    fn new(policy: BreakerPolicy) -> Self {
        Self {
            policy,
            state: State::Closed,
            recent: 0,
            in_a_row: 0,
            open_for: policy.open_min,
        }
    }

    fn admit(&mut self, now: Duration) -> Admit {
        if matches!(self.state, State::Open { until } if until <= now) {
            self.state = State::HalfOpen {
                busy: false,
                successes: 0,
            };
        }
        match &mut self.state {
            State::Closed => Admit::Normal,
            State::Open { until } => Admit::Rejected(*until - now),
            State::HalfOpen { busy: true, .. } => Admit::Rejected(self.policy.open_min),
            State::HalfOpen { busy, .. } => {
                *busy = true;
                Admit::Trial
            }
        }
    }

    fn record(&mut self, now: Duration, trial: bool, verdict: Verdict) {
        match &mut self.state {
            State::Closed if !trial => {
                if verdict == Verdict::Neutral {
                    return;
                }
                let failed = verdict == Verdict::Failure;
                self.recent = (self.recent << 1 | u32::from(failed)) & ((1 << WINDOW) - 1);
                self.in_a_row = if failed { self.in_a_row + 1 } else { 0 };
                if self.in_a_row >= self.policy.consecutive
                    || self.recent.count_ones() >= self.policy.of_last_20
                {
                    self.open(now);
                }
            }
            State::HalfOpen { busy, successes } if trial => match verdict {
                Verdict::Failure => {
                    self.open_for = (self.open_for * 2).min(self.policy.open_max);
                    self.open(now);
                }
                Verdict::Neutral => *busy = false,
                Verdict::Success => {
                    *busy = false;
                    *successes += 1;
                    if *successes >= self.policy.close_after {
                        *self = Self::new(self.policy);
                    }
                }
            },
            // A request from before the breaker opened. Its result is old news.
            _ => {}
        }
    }

    fn open(&mut self, now: Duration) {
        self.state = State::Open {
            until: now + self.open_for,
        };
        self.recent = 0;
        self.in_a_row = 0;
    }
}

pub(crate) struct Breaker {
    machine: Mutex<Machine>,
    made: Instant,
}

impl Breaker {
    pub fn new(policy: BreakerPolicy) -> Arc<Self> {
        Arc::new(Self {
            machine: Mutex::new(Machine::new(policy)),
            made: Instant::now(),
        })
    }

    fn with<T>(&self, f: impl FnOnce(&mut Machine, Duration) -> T) -> T {
        let mut machine = self.machine.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut machine, self.made.elapsed())
    }

    /// `Err` holds the time until the next chance.
    pub fn admit(self: &Arc<Self>) -> Result<Pass, Duration> {
        let trial = match self.with(Machine::admit) {
            Admit::Normal => false,
            Admit::Trial => true,
            Admit::Rejected(wait) => return Err(wait),
        };
        Ok(Pass {
            breaker: self.clone(),
            trial,
            reported: false,
        })
    }

    pub fn state(&self) -> CircuitState {
        self.with(|machine, now| match machine.state {
            State::Closed => CircuitState::Closed,
            State::Open { until } if now < until => CircuitState::Open,
            State::Open { .. } | State::HalfOpen { .. } => CircuitState::HalfOpen,
        })
    }
}

/// Permission for one try. Dropping it without a verdict, as a cancelled caller does, counts as
/// `Neutral`, so a half-open breaker never waits for a result that will not come.
pub(crate) struct Pass {
    breaker: Arc<Breaker>,
    pub trial: bool,
    reported: bool,
}

impl Pass {
    pub fn record(mut self, verdict: Verdict) {
        self.report(verdict);
    }

    fn report(&mut self, verdict: Verdict) {
        if !std::mem::replace(&mut self.reported, true) {
            let trial = self.trial;
            self.breaker
                .with(|machine, now| machine.record(now, trial, verdict));
        }
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        self.report(Verdict::Neutral);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: Duration = Duration::from_secs(1);

    fn opened() -> Machine {
        let mut machine = Machine::new(BreakerPolicy::default());
        for _ in 0..5 {
            assert_eq!(machine.admit(Duration::ZERO), Admit::Normal);
            machine.record(Duration::ZERO, false, Verdict::Failure);
        }
        machine
    }

    #[test]
    fn five_failures_in_a_row_open_it_and_three_successes_close_it() {
        let mut machine = opened();
        assert_eq!(machine.admit(S / 4), Admit::Rejected(S * 3 / 4));
        for _ in 0..3 {
            assert_eq!(machine.admit(S), Admit::Trial);
            assert_eq!(machine.admit(S), Admit::Rejected(S), "one lane only");
            machine.record(S, true, Verdict::Success);
        }
        assert_eq!(machine.admit(S), Admit::Normal);
    }

    #[test]
    fn ten_of_twenty_open_it_without_a_streak() {
        let mut machine = Machine::new(BreakerPolicy::default());
        for n in 0..19 {
            assert_eq!(machine.admit(S), Admit::Normal, "{n}");
            let verdict = if n % 2 == 0 {
                Verdict::Failure
            } else {
                Verdict::Success
            };
            machine.record(S, false, verdict);
        }
        assert!(matches!(machine.admit(S), Admit::Rejected(_)));
    }

    #[test]
    fn neutral_results_never_open_it() {
        let mut machine = Machine::new(BreakerPolicy::default());
        for _ in 0..100 {
            machine.record(S, false, Verdict::Neutral);
        }
        assert_eq!(machine.admit(S), Admit::Normal);
    }

    #[test]
    fn a_failed_trial_doubles_the_wait_up_to_the_maximum() {
        let mut machine = opened();
        let mut now = S;
        for expected in [2, 4, 8, 16, 32, 60, 60] {
            assert_eq!(machine.admit(now), Admit::Trial);
            machine.record(now, true, Verdict::Failure);
            assert_eq!(machine.admit(now), Admit::Rejected(S * expected));
            now += S * expected;
        }
    }

    #[test]
    fn late_results_and_cancelled_trials_change_nothing() {
        let mut machine = opened();
        machine.record(S / 2, false, Verdict::Success);
        assert!(matches!(machine.admit(S / 2), Admit::Rejected(_)));
        assert_eq!(machine.admit(S), Admit::Trial);
        machine.record(S, false, Verdict::Failure);
        machine.record(S, true, Verdict::Neutral);
        assert_eq!(machine.admit(S), Admit::Trial);
    }

    #[tokio::test]
    async fn a_dropped_pass_frees_the_trial() {
        let breaker = Breaker::new(BreakerPolicy {
            consecutive: 1,
            open_min: Duration::ZERO,
            ..BreakerPolicy::default()
        });
        breaker.admit().unwrap().record(Verdict::Failure);
        assert_eq!(breaker.state(), CircuitState::HalfOpen);
        let trial = breaker.admit().unwrap();
        assert!(trial.trial && breaker.admit().is_err());
        drop(trial);
        assert!(breaker.admit().is_ok());
    }
}
