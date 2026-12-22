//! Token, dollar and time budgets (spec `08`, section 8.4). Pure. The database decides; this copy
//! avoids grants that it would refuse (CP-128).

use localrsi_types::{error::BudgetResource, swarm::BudgetSpec};

/// From here on Scouts end with their rung, and what is left belongs to Skeptics.
const ENDING_PERMILLE: u64 = 850;
/// Skeptics may go on this long after the wall-clock budget has ended.
pub(crate) const GRACE_MS: i64 = 600_000;
/// A longer gap between two events means that the process was down or the machine slept.
const LONGEST_GAP_MS: i64 = 60_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Budget {
    max_wall_ms: Option<u64>,
    max_tokens: Option<u64>,
    max_spend: Option<u64>,
    /// Time in which the run was alive.
    pub(crate) elapsed_ms: i64,
    pub(crate) spend_settled: u64,
    pub(crate) spend_reserved: u64,
    pub(crate) tokens_settled: u64,
    pub(crate) tokens_reserved: u64,
    /// `elapsed_ms` when all Scouts were stopped.
    pub(crate) scouts_stopped_at: Option<i64>,
}

impl Budget {
    pub(crate) fn new(spec: &BudgetSpec, _now: i64) -> Self {
        Self {
            max_wall_ms: spec.max_wall_ms,
            max_tokens: spec.max_tokens,
            max_spend: spec.max_spend.map(|spend| spend.0),
            elapsed_ms: 0,
            spend_settled: 0,
            spend_reserved: 0,
            tokens_settled: 0,
            tokens_reserved: 0,
            scouts_stopped_at: None,
        }
    }

    pub(crate) fn tick(&mut self, from: i64, to: i64) {
        self.elapsed_ms += (to - from).clamp(0, LONGEST_GAP_MS);
    }

    /// `None` when the reservation fits.
    pub(crate) fn refuses(&self, spend: u64, tokens: u64) -> Option<BudgetResource> {
        let over = |max: Option<u64>, used: u64| max.is_some_and(|max| used > max);
        if over(
            self.max_spend,
            self.spend_settled + self.spend_reserved + spend,
        ) {
            Some(BudgetResource::Spend)
        } else if over(
            self.max_tokens,
            self.tokens_settled + self.tokens_reserved + tokens,
        ) {
            Some(BudgetResource::Tokens)
        } else {
            None
        }
    }

    pub(crate) fn reserve(&mut self, spend: u64, tokens: u64) {
        self.spend_reserved += spend;
        self.tokens_reserved += tokens;
    }

    /// Replaces a reservation by what was used.
    pub(crate) fn settle(&mut self, reserved: (u64, u64), used: (u64, u64)) {
        self.spend_reserved = self.spend_reserved.saturating_sub(reserved.0);
        self.tokens_reserved = self.tokens_reserved.saturating_sub(reserved.1);
        self.spend_settled += used.0;
        self.tokens_settled += used.1;
    }

    pub(crate) fn wall_is_over(&self) -> bool {
        self.max_wall_ms
            .is_some_and(|max| self.elapsed_ms as u64 >= max)
    }

    /// The largest used share of any budget, in thousandths.
    pub(crate) fn used_permille(&self) -> u64 {
        let share = |max: Option<u64>, used: u64| match max {
            Some(max) if used > 0 => used.saturating_mul(1_000) / max.max(1),
            _ => 0,
        };
        share(self.max_wall_ms, self.elapsed_ms as u64)
            .max(share(self.max_tokens, self.tokens_settled))
            .max(share(self.max_spend, self.spend_settled))
    }

    pub(crate) fn is_ending(&self) -> bool {
        self.used_permille() >= ENDING_PERMILLE
    }

    pub(crate) fn grace_is_over(&self) -> bool {
        self.scouts_stopped_at
            .is_some_and(|at| self.elapsed_ms - at >= GRACE_MS)
    }

    pub(crate) fn words(&self) -> [u64; 6] {
        [
            self.elapsed_ms as u64,
            self.spend_settled,
            self.spend_reserved,
            self.tokens_settled,
            self.tokens_reserved,
            self.scouts_stopped_at.map_or(u64::MAX, |at| at as u64),
        ]
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::num::MicroUsd;

    use super::*;

    fn budget() -> Budget {
        let spec = BudgetSpec {
            max_wall_ms: Some(1_000_000),
            max_tokens: Some(10_000),
            max_spend: Some(MicroUsd(500)),
            min_free_disk_bytes: 0,
        };
        Budget::new(&spec, 0)
    }

    #[test]
    fn reservations_count_until_they_are_settled() {
        let mut budget = budget();
        budget.reserve(400, 9_000);
        assert_eq!(budget.refuses(101, 0), Some(BudgetResource::Spend));
        assert_eq!(budget.refuses(100, 1_001), Some(BudgetResource::Tokens));
        assert_eq!(budget.refuses(100, 1_000), None);
        budget.settle((400, 9_000), (10, 500));
        assert_eq!(budget.refuses(490, 9_500), None);
        assert_eq!((budget.spend_reserved, budget.tokens_reserved), (0, 0));
    }

    #[test]
    fn a_crash_or_sleep_does_not_use_up_the_night() {
        let mut budget = budget();
        budget.tick(0, 8 * 3_600_000);
        assert_eq!(budget.elapsed_ms, LONGEST_GAP_MS);
        budget.tick(100, 50);
        assert_eq!(
            budget.elapsed_ms, LONGEST_GAP_MS,
            "time never runs backwards"
        );
        for _ in 0..16 {
            budget.tick(0, 50_000);
        }
        assert!(budget.is_ending() && !budget.wall_is_over());
        assert!(!budget.grace_is_over());
    }

    #[test]
    fn a_zero_spend_limit_is_not_used_up_by_local_models() {
        let spec = BudgetSpec {
            max_wall_ms: None,
            max_tokens: None,
            max_spend: Some(MicroUsd(0)),
            min_free_disk_bytes: 0,
        };
        let budget = Budget::new(&spec, 0);
        assert_eq!((budget.used_permille(), budget.refuses(0, 1)), (0, None));
        assert_eq!(budget.refuses(1, 1), Some(BudgetResource::Spend));
    }
}
