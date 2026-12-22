//! MAP-Elites archive (spec `08`, section 4.2). It guides the search and certifies nothing.

use super::island::SearchSpace;
use crate::core::{
    event::Method,
    hyps::{HypRow, Hypotheses, mark},
};

/// `(sig + eff) / 2 / 1024`, 0..=64. Significance beyond p = 1e-6 adds nothing, or large tables
/// would fill the archive with tiny effects.
#[must_use]
pub(crate) fn evidence(log10p_milli: u32, band_milli: u32) -> u8 {
    let significance = (u64::from(log10p_milli.saturating_sub(1_301)) * 65_536 / 4_699).min(65_536);
    let effect = u64::from(band_milli.min(5_000)) * 65_536 / 5_000;
    ((significance + effect) / 2 / 1_024) as u8
}

/// In units of 2^-16. The parsimony term is at most half an evidence step, so a simpler claim
/// wins only between claims of equal evidence.
#[must_use]
pub(crate) fn score(evidence: u8, complexity: u8) -> u32 {
    u32::from(evidence) * 1_024 + 512 / (1 + u32::from(complexity))
}

/// Sorts like `CellKey`, because names and methods are interned in string order.
#[must_use]
pub(crate) fn cell_key(island: u8, row: &HypRow) -> u64 {
    u64::from(island) << 56
        | u64::from(row.entity) << 40
        | u64::from(row.measure) << 24
        | u64::from(row.method as u8) << 16
        | u64::from(row.band) << 8
        | u64::from(row.complexity_band())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KeyParts {
    pub(crate) island: u8,
    pub(crate) entity: u16,
    pub(crate) measure: u16,
    pub(crate) method: u8,
    pub(crate) band: u8,
    pub(crate) complexity: u8,
}

#[must_use]
pub(crate) const fn key_parts(key: u64) -> KeyParts {
    KeyParts {
        island: (key >> 56) as u8,
        entity: (key >> 40) as u16,
        measure: (key >> 24) as u16,
        method: (key >> 16) as u8,
        band: (key >> 8) as u8,
        complexity: key as u8,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Cell {
    pub(crate) key: u64,
    /// Row of the hypothesis table.
    pub(crate) elite: u32,
    pub(crate) score: u32,
    /// Agents that got this elite as a parent.
    pub(crate) children: u32,
    pub(crate) visits: u32,
}

pub(crate) struct Archive {
    /// Sorted by key.
    pub(crate) cells: Vec<Cell>,
    limit: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Offer {
    /// The offered hypothesis is now the elite of its cell.
    pub(crate) won: bool,
    /// It opened a behavior that its island did not have (`G = 1`).
    pub(crate) opened: bool,
    /// Evidence steps gained over the elite it replaced.
    pub(crate) gain: u32,
    /// Cell dropped to stay within the limit (CP-47), with its elite.
    pub(crate) evicted: Option<(u64, u32)>,
}

impl Archive {
    pub(crate) fn new(limit: u32) -> Self {
        let limit = limit.clamp(1, 10_000) as usize;
        Self {
            cells: Vec::with_capacity(limit + 1),
            limit,
        }
    }

    fn find(&self, key: u64) -> Result<usize, usize> {
        self.cells.binary_search_by_key(&key, |cell| cell.key)
    }

    pub(crate) fn get(&self, key: u64) -> Option<&Cell> {
        self.find(key).ok().map(|index| &self.cells[index])
    }

    pub(crate) fn island(&self, island: u8) -> &[Cell] {
        let start = self
            .cells
            .partition_point(|cell| cell.key >> 56 < u64::from(island));
        let end = self
            .cells
            .partition_point(|cell| cell.key >> 56 <= u64::from(island));
        &self.cells[start..end]
    }

    pub(crate) fn island_mut(&mut self, island: u8) -> &mut [Cell] {
        let start = self
            .cells
            .partition_point(|cell| cell.key >> 56 < u64::from(island));
        let end = self
            .cells
            .partition_point(|cell| cell.key >> 56 <= u64::from(island));
        &mut self.cells[start..end]
    }

    /// CP-45. Ties go to the smaller `HypothesisId`.
    pub(crate) fn offer(
        &mut self,
        hyps: &Hypotheses,
        space: &SearchSpace,
        island: u8,
        row: u32,
    ) -> Offer {
        let Some(candidate) = hyps.get(row) else {
            return Offer::default();
        };
        let key = cell_key(island, candidate);
        let score = score(candidate.evidence, candidate.complexity);
        match self.find(key) {
            Ok(index) => {
                let cell = &mut self.cells[index];
                cell.visits = cell.visits.saturating_add(1);
                let smaller = hyps
                    .get(cell.elite)
                    .is_none_or(|elite| candidate.id < elite.id);
                if score < cell.score || (score == cell.score && !smaller) {
                    return Offer::default();
                }
                let gain = (score - cell.score) / 1_024;
                (cell.elite, cell.score, cell.children) = (row, score, 0);
                Offer {
                    won: true,
                    gain,
                    ..Offer::default()
                }
            }
            Err(index) => {
                let axes = |cell: &Cell| axes(space, cell.key);
                let new = Cell {
                    key,
                    elite: row,
                    score,
                    children: 0,
                    visits: 1,
                };
                let opened = !self
                    .island(island)
                    .iter()
                    .any(|cell| axes(cell) == axes(&new));
                self.cells.insert(index, new);
                let evicted = (self.cells.len() > self.limit).then(|| self.evict());
                let won = evicted.is_none_or(|(dropped, _)| dropped != key);
                Offer {
                    won,
                    opened: won && opened,
                    gain: 0,
                    evicted: evicted.filter(|_| won),
                }
            }
        }
    }

    /// CP-47: the lowest score of the island with the most cells, ties to the larger key.
    fn evict(&mut self) -> (u64, u32) {
        let mut counts = [0usize; 256];
        for cell in &self.cells {
            counts[(cell.key >> 56) as usize] += 1;
        }
        let island = (0..256)
            .max_by_key(|island| (counts[*island], 256 - island))
            .unwrap_or(0);
        let start = self
            .cells
            .partition_point(|cell| cell.key >> 56 < island as u64);
        let worst = (start..start + counts[island])
            .min_by_key(|index| (self.cells[*index].score, u64::MAX - self.cells[*index].key))
            .unwrap_or(start);
        let cell = self.cells.remove(worst);
        (cell.key, cell.elite)
    }

    /// Removes a refuted hypothesis wherever it is an elite, and refills each cell with the best
    /// remaining candidate of the same key (CP-46). Returns `(key, successor)`.
    pub(crate) fn vacate(&mut self, hyps: &Hypotheses, row: u32) -> Vec<(u64, Option<u32>)> {
        let mut vacated = Vec::new();
        for index in (0..self.cells.len()).rev() {
            if self.cells[index].elite != row {
                continue;
            }
            let key = self.cells[index].key;
            let island = (key >> 56) as u8;
            let best = hyps
                .rows
                .iter()
                .enumerate()
                .filter(|(other, candidate)| {
                    *other != row as usize
                        && candidate.epoch != 0
                        && candidate.is_open()
                        && candidate.has(mark::PASSED)
                        && candidate.island == island
                        && cell_key(island, candidate) == key
                })
                .max_by(|(_, a), (_, b)| {
                    let order = |row: &HypRow| score(row.evidence, row.complexity);
                    order(a).cmp(&order(b)).then(b.id.cmp(&a.id))
                });
            let successor = best.map(|(other, _)| other as u32);
            match best {
                Some((other, candidate)) => {
                    let cell = &mut self.cells[index];
                    cell.elite = other as u32;
                    cell.score = score(candidate.evidence, candidate.complexity);
                    cell.children = 0;
                }
                None => drop(self.cells.remove(index)),
            }
            vacated.push((key, successor));
        }
        vacated
    }

    /// Occupied cells on the four axes, per island.
    pub(crate) fn coverage(&self, space: &SearchSpace) -> Vec<u32> {
        let mut occupied: Vec<_> = self
            .cells
            .iter()
            .map(|cell| (key_parts(cell.key).island, axes(space, cell.key)))
            .collect();
        occupied.sort_unstable();
        occupied.dedup();
        let mut cells = vec![0; occupied.last().map_or(0, |last| usize::from(last.0) + 1)];
        for (island, _) in occupied {
            cells[usize::from(island)] += 1;
        }
        cells
    }

    pub(crate) fn bytes(&self) -> usize {
        self.cells.capacity() * size_of::<Cell>()
    }
}

/// Neighborhood, analysis family, effect band and complexity band.
#[must_use]
pub(crate) fn axes(space: &SearchSpace, key: u64) -> (u8, u8, u8, u8) {
    let parts = key_parts(key);
    let family = Method::from_index(parts.method).map_or(0, Method::family);
    (
        space.cluster(parts.entity),
        family,
        parts.band,
        parts.complexity,
    )
}

#[cfg(test)]
mod tests {
    use localrsi_types::{id::HypothesisId, swarm::HypothesisStatus};
    use proptest::prelude::*;

    use super::*;
    use crate::{core::hyps::tests::facts, search::island::TableNode};

    fn table(rows: &[(u8, u8, u8)]) -> Hypotheses {
        let mut hyps = Hypotheses::new();
        for (index, (evidence, band, complexity)) in rows.iter().enumerate() {
            hyps.register(&facts(index as u32, 0, 0), 0);
            let row = &mut hyps.rows[index];
            row.id = HypothesisId([index as u8; 16]);
            (row.evidence, row.band, row.complexity) = (*evidence, *band, *complexity);
            row.status = HypothesisStatus::Candidate;
            row.marks = mark::PASSED | mark::SUPPORTED | mark::TESTED;
            row.epoch = 1;
        }
        hyps
    }

    #[test]
    fn evidence_and_score_match_the_formulas() {
        assert_eq!(evidence(1_301, 0), 0);
        assert_eq!(evidence(6_000, 5_000), 64);
        assert_eq!(evidence(u32::MAX, 9_999), 64);
        assert_eq!(evidence(6_000, 0), 32);
        assert_eq!(score(64, 0), 66_048);
        assert!(score(10, 0) < score(11, 255), "evidence beats simplicity");
        assert!(score(10, 1) > score(10, 2));
    }

    #[test]
    fn fr_043_archive_bounded_and_ordered() {
        let rows: Vec<(u8, u8, u8)> = (0..200).map(|n| (n % 60, n % 10, n % 9)).collect();
        let hyps = table(&rows);
        let space = SearchSpace::default();
        let mut archive = Archive::new(20);
        for row in 0..200 {
            let before = archive.cells.len();
            let offer = archive.offer(&hyps, &space, (row % 3) as u8, row);
            assert!(archive.cells.len() <= 20);
            assert!(archive.cells.is_sorted_by_key(|cell| cell.key));
            assert!(offer.won || offer.evicted.is_none());
            assert!(archive.cells.len() >= before);
        }
        let sizes: Vec<usize> = (0..3).map(|island| archive.island(island).len()).collect();
        assert_eq!(sizes.iter().sum::<usize>(), archive.cells.len());
        assert!(
            sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1,
            "{sizes:?}"
        );
    }

    #[test]
    fn equal_scores_go_to_the_smaller_id() {
        let hyps = table(&[(10, 2, 3), (10, 2, 3), (11, 2, 3)]);
        let space = SearchSpace::default();
        let mut archive = Archive::new(9);
        assert!(archive.offer(&hyps, &space, 0, 1).opened);
        assert!(archive.offer(&hyps, &space, 0, 0).won);
        assert!(!archive.offer(&hyps, &space, 0, 1).won);
        let better = archive.offer(&hyps, &space, 0, 2);
        assert_eq!((better.won, better.opened, better.gain), (true, false, 1));
        assert_eq!(archive.cells[0].visits, 4);
    }

    /// Two tables of one neighborhood are one place in the space, on one island.
    #[test]
    fn coverage_counts_the_four_axes() {
        let mut hyps = table(&[(10, 2, 3), (10, 2, 3), (10, 7, 3), (10, 2, 3)]);
        for (row, entity) in [0, 1, 0, 2].into_iter().enumerate() {
            hyps.rows[row].entity = entity;
        }
        let space = SearchSpace {
            tables: [(0, 0), (1, 0), (2, 1)]
                .map(|(name, cluster)| TableNode {
                    name,
                    cluster,
                    hub: false,
                })
                .into(),
            ..SearchSpace::default()
        };
        let mut archive = Archive::new(9);
        assert!(archive.coverage(&space).is_empty());
        for (island, row) in [(0, 0), (0, 1), (0, 2), (2, 0), (2, 3)] {
            archive.offer(&hyps, &space, island, row);
        }
        assert_eq!(archive.cells.len(), 5);
        assert_eq!(archive.coverage(&space), [2, 0, 2]);
    }

    #[test]
    fn cp_46_vacated_cell_refilled() {
        let mut hyps = table(&[(10, 2, 3), (30, 2, 3), (20, 2, 3), (25, 2, 3), (40, 7, 3)]);
        let space = SearchSpace::default();
        let mut archive = Archive::new(9);
        for row in 0..5 {
            archive.offer(&hyps, &space, 0, row);
        }
        archive.offer(&hyps, &space, 1, 1);
        hyps.rows[1].status = HypothesisStatus::Refuted;
        hyps.rows[3].status = HypothesisStatus::Unsupported;
        let key = cell_key(0, &hyps.rows[1]);
        let vacated = archive.vacate(&hyps, 1);
        assert_eq!(vacated.len(), 2, "the migrated copy goes too");
        assert!(
            vacated.contains(&(key, Some(2))),
            "best open candidate of the key"
        );
        assert_eq!(archive.get(key).unwrap().elite, 2);
        hyps.rows[2].status = HypothesisStatus::Refuted;
        hyps.rows[0].status = HypothesisStatus::Refuted;
        assert_eq!(archive.vacate(&hyps, 2), [(key, None)]);
        assert_eq!(archive.cells.len(), 1);
    }

    proptest! {
        /// The archive is a function of the set of offers, not of their order, below the limit.
        #[test]
        fn offers_commute(
            rows in proptest::collection::vec((0u8..=64, 0u8..=9, 0u8..12), 1..40),
            seed in any::<u64>(),
        ) {
            let hyps = table(&rows);
            let space = SearchSpace::default();
            let run = |order: &[u32]| {
                let mut archive = Archive::new(1_000);
                for row in order {
                    archive.offer(&hyps, &space, 0, *row);
                }
                archive.cells.iter().map(|cell| (cell.key, cell.elite, cell.score)).collect::<Vec<_>>()
            };
            let mut order: Vec<u32> = (0..rows.len() as u32).collect();
            let sorted = run(&order);
            crate::core::rng::Stream::new(seed, "test", 0, 0).shuffle(&mut order);
            prop_assert_eq!(run(&order), sorted);
        }
    }
}
