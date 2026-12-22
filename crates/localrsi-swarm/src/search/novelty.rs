//! The novelty gate (spec `08`, section 4.3). No model call, no data access, a few microseconds.

use crate::core::{
    event::ClaimFacts,
    hyps::{HypRow, Hypotheses},
};

/// Largest Hamming distance of two sketches that still counts as the same question.
pub(crate) const NEAR: u32 = 3;
/// After too many audited claims turned out useful (CP-51).
pub(crate) const NEAR_TIGHT: u32 = 1;
const SCAN: usize = 256;
/// One rejected near duplicate in 50 is let through as an audit sample.
pub(crate) const AUDIT_ONE_IN: u64 = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gate {
    New,
    /// The same test in different words. Its row.
    Duplicate(u32),
    /// The same question with almost the same literals. The closest row.
    Near(u32),
}

/// Compares a claim with the closed epochs that its author could see (CP-48). `exempt` names rows
/// that the author may refine: its own and its parents'.
#[must_use]
pub(crate) fn gate(
    hyps: &Hypotheses,
    facts: &ClaimFacts,
    visible_epoch: u32,
    threshold: u32,
    exempt: impl Fn(u32, &HypRow) -> bool,
) -> Gate {
    let visible = |row: &HypRow| row.epoch != 0 && row.epoch <= visible_epoch;
    if let Some(row) = hyps.find(facts.hypothesis)
        && hyps.get(row).is_some_and(visible)
    {
        return Gate::Duplicate(row);
    }
    let near = hyps
        .with_coarse(facts.coarse)
        .take_while(|(_, row)| visible(row))
        .take(SCAN)
        .map(|(index, row)| ((row.sketch ^ facts.sketch).count_ones(), row, index))
        .filter(|(distance, row, index)| *distance <= threshold && !exempt(*index, row))
        .min_by_key(|(distance, row, _)| (*distance, row.id));
    near.map_or(Gate::New, |(_, _, index)| Gate::Near(index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::hyps::tests::facts;

    fn table() -> Hypotheses {
        let mut hyps = Hypotheses::new();
        // Same coarse key, sketches 0b0, 0b1111, and one from a later epoch.
        for (id, sketch, epoch) in [(0, 0u64, 1), (1, 0b1111, 2), (2, 0b1_0000_0000, 5)] {
            hyps.register(&facts(id, 7, sketch), 0);
            hyps.rows[id as usize].epoch = epoch;
            hyps.publish(id);
        }
        hyps
    }

    #[test]
    fn duplicates_and_near_duplicates_are_found() {
        let hyps = table();
        let none = |_: u32, _: &HypRow| false;
        assert_eq!(
            gate(&hyps, &facts(0, 7, 99), 1, NEAR, none),
            Gate::Duplicate(0)
        );
        assert_eq!(
            gate(&hyps, &facts(9, 7, 0b111), 2, NEAR, none),
            Gate::Near(1)
        );
        assert_eq!(
            gate(&hyps, &facts(9, 7, 0b111), 2, NEAR_TIGHT, none),
            Gate::Near(1)
        );
        assert_eq!(gate(&hyps, &facts(9, 8, 0b111), 2, NEAR, none), Gate::New);
        assert_eq!(
            gate(&hyps, &facts(9, 7, 0xFFFF_0000), 2, NEAR, none),
            Gate::New
        );
    }

    #[test]
    fn cp_48_later_epochs_are_invisible() {
        let hyps = table();
        let none = |_: u32, _: &HypRow| false;
        assert_eq!(
            gate(&hyps, &facts(2, 7, 0xFF00_0000), 4, NEAR, none),
            Gate::New
        );
        assert_eq!(
            gate(&hyps, &facts(2, 7, 0xFF00_0000), 5, NEAR, none),
            Gate::Duplicate(2)
        );
        assert_eq!(
            gate(&hyps, &facts(9, 7, 0b1111), 1, NEAR_TIGHT, none),
            Gate::New
        );
    }

    #[test]
    fn an_author_may_refine_its_own_claim() {
        let hyps = table();
        let own = |row: u32, _: &HypRow| row == 1;
        assert_eq!(
            gate(&hyps, &facts(9, 7, 0b1111), 2, NEAR_TIGHT, own),
            Gate::New
        );
        assert_eq!(
            gate(&hyps, &facts(1, 7, 0b1111), 2, NEAR, own),
            Gate::Duplicate(1),
            "not repeat it"
        );
    }

    /// CQ-11: under 50 microseconds at p99, with a full table and full buckets. The limit holds
    /// for optimized code; other builds only keep the order of magnitude honest.
    #[test]
    fn the_gate_is_fast_with_a_full_table() {
        let mut hyps = Hypotheses::new();
        for id in 0..crate::core::hyps::MAX_CLAIMS as u32 {
            hyps.register(&facts(id, id % 48, u64::from(id) << 20), 0);
            hyps.rows[id as usize].epoch = 1;
        }
        for id in 0..crate::core::hyps::MAX_CLAIMS as u32 {
            hyps.publish(id);
        }
        let mut times: Vec<_> = (0..10_000u32)
            .map(|id| {
                let claim = facts(1_000_000 + id, id % 48, u64::MAX);
                let started = std::time::Instant::now();
                assert_eq!(gate(&hyps, &claim, 1, NEAR, |_, _| false), Gate::New);
                started.elapsed()
            })
            .collect();
        times.sort_unstable();
        let (half, p99) = (times[5_000], times[9_900]);
        println!("novelty gate: p50 {half:?}, p99 {p99:?}");
        let limit = if cfg!(debug_assertions) { 1_000 } else { 50 };
        assert!(p99.as_micros() < limit, "{p99:?}");
    }
}
