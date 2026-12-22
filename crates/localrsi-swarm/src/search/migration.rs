//! Migration between islands and the entropy guard (spec `08`, section 4.5).

use std::collections::{BTreeSet, VecDeque};

use super::archive::{Archive, key_parts};
use crate::core::{fx::log2_q16, hyps::Hypotheses, rng::Stream};

/// Epochs over which claims are counted.
const WINDOW: u32 = 8;
/// More claims than eight epochs can hold with 128 lanes.
const MAX_CLAIMS: usize = 8_192;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub(crate) enum Diversity {
    #[default]
    Diverse,
    Narrowing,
    Collapsing,
}

#[derive(Default)]
pub(crate) struct Guard {
    pub(crate) level: Diversity,
    /// 0 is "everyone in one area", 1,000 is "evenly spread".
    pub(crate) milli: u32,
    /// `(epoch, coarse area)`.
    claims: VecDeque<(u32, u16)>,
}

impl Guard {
    pub(crate) fn new() -> Self {
        Self {
            milli: 1_000,
            ..Self::default()
        }
    }

    pub(crate) fn add(&mut self, epoch: u32, cluster: u8, family: u8) {
        if self.claims.len() == MAX_CLAIMS {
            self.claims.pop_front();
        }
        self.claims
            .push_back((epoch, u16::from(cluster) * 8 + u16::from(family)));
    }

    /// CP-57: with fewer than 32 claims it keeps its level, with fewer than 4 areas it is off.
    pub(crate) fn close(&mut self, epoch: u32, areas: u32) {
        while self
            .claims
            .front()
            .is_some_and(|(seen, _)| seen + WINDOW <= epoch)
        {
            self.claims.pop_front();
        }
        let n = self.claims.len() as u64;
        if areas < 4 || n < 32 {
            return;
        }
        let mut counts = [0u64; 1_024];
        for (_, area) in &self.claims {
            counts[usize::from(*area) % 1_024] += 1;
        }
        let weighted: u64 = counts.iter().map(|count| count * log2_q16(*count)).sum();
        let entropy = (n * log2_q16(n)).saturating_sub(weighted) / n;
        let most = log2_q16(u64::from(areas).min(n)).max(1);
        self.milli = (entropy * 1_000 / most).min(1_000) as u32;
        self.level = match (self.milli, self.level) {
            (700.., _) => Diversity::Diverse,
            // Once collapsed, the guard waits for a clear recovery.
            (600.., Diversity::Collapsing) => Diversity::Narrowing,
            (_, Diversity::Collapsing) | (..500, _) => Diversity::Collapsing,
            _ => Diversity::Narrowing,
        };
    }

    /// Elites that move per 100 cells of the source.
    const fn rate(&self) -> usize {
        match self.level {
            Diversity::Diverse => 10,
            Diversity::Narrowing => 5,
            Diversity::Collapsing => 0,
        }
    }

    /// Part of `state_hash`.
    pub(crate) fn words(&self) -> impl Iterator<Item = u64> {
        let head = [
            self.level as u64,
            u64::from(self.milli),
            self.claims.len() as u64,
        ];
        head.into_iter().chain(
            self.claims
                .iter()
                .map(|(epoch, area)| u64::from(*epoch) << 16 | u64::from(*area)),
        )
    }
}

/// Connections of one migration: the ring, plus a long link per island with probability 1/4
/// while the search is diverse.
pub(crate) fn links(islands: u8, seed: u64, ordinal: u32, guard: &Guard) -> Vec<(u8, u8)> {
    if islands < 2 || guard.rate() == 0 {
        return Vec::new();
    }
    let mut stream = Stream::new(seed, "migration", u64::from(ordinal), 0);
    let mut links = Vec::new();
    for from in 0..islands {
        let next = (from + 1) % islands;
        links.push((from, next));
        // Both draws happen in any case, so one island's link does not shift another's.
        let (long, jump) = (
            stream.chance(1, 4),
            stream.below(u64::from(islands.max(3)) - 2) as u8,
        );
        if long && islands > 2 && guard.level == Diversity::Diverse {
            links.push((from, (next + 1 + jump) % islands));
        }
    }
    links
}

/// Elites of `from` that `to` should get: first those whose `(entity, measure, method)` is absent
/// there, then by score, then by ID.
pub(crate) fn emigrants(
    archive: &Archive,
    hyps: &Hypotheses,
    guard: &Guard,
    from: u8,
    to: u8,
) -> Vec<u32> {
    let source = archive.island(from);
    let count = source.len() * guard.rate() / 100;
    let trait_of = |key: u64| {
        let parts = key_parts(key);
        (parts.entity, parts.measure, parts.method)
    };
    let known: BTreeSet<_> = archive
        .island(to)
        .iter()
        .map(|cell| trait_of(cell.key))
        .collect();
    let mut elites: Vec<_> = source
        .iter()
        .filter_map(|cell| {
            Some((
                known.contains(&trait_of(cell.key)),
                cell.score,
                hyps.get(cell.elite)?.id,
                cell.elite,
            ))
        })
        .collect();
    elites.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    elites
        .into_iter()
        .take(count)
        .map(|elite| elite.3)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{core::hyps::tests::facts, search::island::SearchSpace};

    fn guard(spread: u16, claims: u32) -> Guard {
        let mut guard = Guard::new();
        for n in 0..claims {
            guard.add(1, (n % u32::from(spread)) as u8, 0);
        }
        guard.close(1, 40);
        guard
    }

    #[test]
    fn the_guard_has_three_levels_and_hysteresis() {
        assert_eq!(guard(40, 400).level, Diversity::Diverse);
        assert_eq!((guard(40, 400).milli, guard(1, 400).milli), (1_000, 0));
        assert_eq!(guard(9, 400).level, Diversity::Narrowing);
        let mut guard = guard(2, 400);
        assert_eq!(guard.level, Diversity::Collapsing);
        for n in 0..400 {
            guard.add(9, (n % 8) as u8, 0);
        }
        guard.close(9, 40);
        assert!((500..600).contains(&guard.milli), "{}", guard.milli);
        assert_eq!(guard.level, Diversity::Collapsing, "not before 0.60");
        for n in 0..3_000 {
            guard.add(17, (n % 11) as u8, 0);
        }
        guard.close(17, 40);
        assert_eq!(guard.level, Diversity::Narrowing);
    }

    #[test]
    fn cp_57_small_samples_and_small_schemas_keep_the_level() {
        assert_eq!(guard(1, 31).level, Diversity::Diverse);
        let mut small = Guard::new();
        for _ in 0..100 {
            small.add(1, 0, 0);
        }
        small.close(1, 3);
        assert_eq!(small.level, Diversity::Diverse);
    }

    #[test]
    fn the_ring_is_complete_and_long_links_skip_the_neighbor() {
        let diverse = Guard::new();
        let mut long = 0;
        for ordinal in 0..100 {
            let links = links(8, 3, ordinal, &diverse);
            for island in 0..8 {
                assert!(links.contains(&(island, (island + 1) % 8)));
            }
            long += links.len() - 8;
            assert!(links.iter().all(|(from, to)| from != to));
            assert_eq!(links, super::links(8, 3, ordinal, &diverse));
        }
        assert!((140..260).contains(&long), "a quarter of 800: {long}");
        assert!(links(1, 3, 0, &diverse).is_empty());
        assert!(
            links(8, 3, 0, &guard(1, 400)).is_empty(),
            "no migration in a collapse"
        );
        assert_eq!(links(2, 3, 0, &diverse).len(), 2);
    }

    #[test]
    fn a_tenth_of_the_elites_moves_and_the_unknown_ones_first() {
        let mut hyps = Hypotheses::new();
        let space = SearchSpace::default();
        let mut archive = Archive::new(100);
        for n in 0..30u32 {
            let mut claim = facts(n, 0, 0);
            claim.entity = n as u16;
            hyps.register(&claim, 0);
            hyps.rows[n as usize].evidence = n as u8;
            archive.offer(&hyps, &space, 0, n);
        }
        archive.offer(&hyps, &space, 1, 29);
        let moved = emigrants(&archive, &hyps, &Guard::new(), 0, 1);
        assert_eq!(moved, [28, 27, 26], "29 is known there");
        assert!(
            emigrants(&archive, &hyps, &Guard::new(), 1, 0).is_empty(),
            "under 10 cells"
        );
    }
}
