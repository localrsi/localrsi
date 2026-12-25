//! Memory governor (spec `08`, section 7.3). Pure. The level changes when agents run, never what
//! they see (CP-110).

use localrsi_types::control::MemoryLevel;

pub(crate) const MB: u64 = 1_000_000;
/// `(enter at, leave below)` for Soft, Hard and Emergency.
const MARKS: [(MemoryLevel, u64, u64); 3] = [
    (MemoryLevel::Soft, 35 * MB, 32 * MB),
    (MemoryLevel::Hard, 45 * MB, 42 * MB),
    (MemoryLevel::Emergency, 48 * MB, 45 * MB),
];
/// CP-112 and CP-113.
const EMERGENCY_LIMIT_MS: i64 = 60_000;
const HARD_REPORT_MS: i64 = 300_000;
const HARD_LANES: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Governor {
    pub(crate) level: MemoryLevel,
    pub(crate) governed: u64,
    /// When the level was reached.
    since: i64,
    reported: bool,
}

/// Prompts whose messages are made before their turn is granted (CP-36a). With one, the second of
/// two calls that end at about the same time would wait for its prompt.
pub(crate) const AHEAD: usize = 2;

impl Governor {
    /// Returns the new level when it changed.
    pub(crate) fn sample(&mut self, governed: u64, now: i64) -> Option<MemoryLevel> {
        self.governed = governed;
        let mut level = MemoryLevel::Normal;
        for (mark, enter, leave) in MARKS {
            // Between the two marks a level that is reached is kept.
            let held = self.level as u8 >= mark as u8;
            if governed >= enter || (held && governed >= leave) {
                level = mark;
            }
        }
        if level == self.level {
            return None;
        }
        (self.level, self.since, self.reported) = (level, now, false);
        Some(level)
    }

    pub(crate) const fn builders(&self) -> u32 {
        match self.level {
            MemoryLevel::Normal => 8,
            MemoryLevel::Soft => 4,
            MemoryLevel::Hard | MemoryLevel::Emergency => 2,
        }
    }

    /// Whether there is memory for [`AHEAD`] more prompts, whose turns are not granted yet.
    pub(crate) const fn works_ahead(&self) -> bool {
        matches!(self.level, MemoryLevel::Normal | MemoryLevel::Soft)
    }

    pub(crate) const fn lane_limit(&self) -> u32 {
        match self.level {
            MemoryLevel::Normal | MemoryLevel::Soft => u32::MAX,
            MemoryLevel::Hard | MemoryLevel::Emergency => HARD_LANES,
        }
    }

    /// No admission and no allotment.
    pub(crate) const fn closes_admission(&self) -> bool {
        matches!(self.level, MemoryLevel::Hard | MemoryLevel::Emergency)
    }

    /// No grants at all: the turns in flight have to end first.
    pub(crate) const fn is_waiting_for_quiet(&self) -> bool {
        matches!(self.level, MemoryLevel::Emergency)
    }

    /// Waiting would not help any more, so the run pauses.
    pub(crate) const fn gives_up(&self, now: i64, in_flight: u32) -> bool {
        self.is_waiting_for_quiet() && in_flight == 0 && now - self.since >= EMERGENCY_LIMIT_MS
    }

    /// True once per stay at Hard or above.
    pub(crate) const fn wants_report(&mut self, now: i64) -> bool {
        let due = self.closes_admission() && !self.reported && now - self.since >= HARD_REPORT_MS;
        if due {
            self.reported = true;
        }
        due
    }

    pub(crate) const fn words(&self) -> [u64; 3] {
        [
            self.level as u64 | (self.reported as u64) << 8,
            self.governed,
            self.since as u64,
        ]
    }
}

/// Bounds of section 2.3 that depend on the configuration, in bytes. The state itself is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LedgerInputs {
    pub(crate) state: u64,
    pub(crate) lanes: u64,
    pub(crate) builders: u64,
    pub(crate) islands: u64,
    pub(crate) warm_cache: u64,
    pub(crate) batches: u64,
}

/// The accounted total. Every part is at its bound or measured, so the sum cannot be exceeded.
#[must_use]
pub(crate) const fn ledger(inputs: &LedgerInputs) -> u64 {
    const BASELINE: u64 = 7_200_000;
    const INGRESS: u64 = 1_312 * 128;
    const PAGE_CACHES: u64 = 3 * 2_048 * 1_024 + 3 * 512 * 1_024;
    const OBSERVERS: u64 = 300_000 + 4 * 40_000 + 1_000_000;
    const COMPLETION: u64 = 32 * 1_024;
    const HOLD_BACK: u64 = 64 * 1_024;
    const PROMPT: u64 = 2 * 128 * 1_024;
    const SHARED_PREFIX: u64 = 26_000;
    BASELINE
        + INGRESS
        + PAGE_CACHES
        + OBSERVERS
        + inputs.state
        + inputs.lanes * (COMPLETION + HOLD_BACK)
        // Answers that are read after their lane has a new call.
        + super::turn::READERS as u64 * COMPLETION
        + inputs.builders * PROMPT
        + inputs.islands * SHARED_PREFIX
        + inputs.warm_cache
        + inputs.batches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_have_hysteresis() {
        let mut governor = Governor::default();
        for (mb, level) in [
            (34, MemoryLevel::Normal),
            (35, MemoryLevel::Soft),
            (33, MemoryLevel::Soft),
            (31, MemoryLevel::Normal),
            (46, MemoryLevel::Hard),
            (43, MemoryLevel::Hard),
            (41, MemoryLevel::Soft),
            (60, MemoryLevel::Emergency),
            (46, MemoryLevel::Emergency),
            (44, MemoryLevel::Hard),
            (10, MemoryLevel::Normal),
        ] {
            governor.sample(mb * MB, 0);
            assert_eq!(governor.level, level, "{mb} MB");
        }
        assert_eq!(governor.sample(10 * MB, 0), None);
    }

    #[test]
    fn each_level_takes_something_away() {
        let mut governor = Governor::default();
        assert_eq!(
            (governor.builders(), governor.closes_admission()),
            (8, false)
        );
        governor.sample(36 * MB, 0);
        assert_eq!((governor.builders(), governor.lane_limit()), (4, u32::MAX));
        assert!(governor.works_ahead());
        governor.sample(45 * MB, 0);
        assert_eq!((governor.builders(), governor.lane_limit()), (2, 16));
        assert!(!governor.works_ahead());
        assert!(!governor.wants_report(299_999) && governor.wants_report(300_000));
        assert!(!governor.wants_report(900_000), "once");
        governor.sample(50 * MB, 1_000);
        assert!(governor.is_waiting_for_quiet());
        assert!(!governor.gives_up(61_000, 1) && governor.gives_up(61_000, 0));
    }

    /// The two columns of section 2.3.
    #[test]
    fn the_ledger_matches_the_memory_account() {
        let inputs = |lanes| LedgerInputs {
            state: 4_905_000,
            lanes,
            builders: 8 + AHEAD as u64,
            islands: 16,
            warm_cache: 2 * 1_024 * 1_024,
            batches: 2 * 64 * 8 * 1_024,
        };
        let (many, few) = (ledger(&inputs(128)), ledger(&inputs(16)));
        assert!((40_000_000..41_000_000).contains(&many), "{many}");
        assert!((29_000_000..30_000_000).contains(&few), "{few}");
    }
}
