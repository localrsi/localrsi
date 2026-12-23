//! The hypothesis table and its indexes. Fixed capacity, allocated once (INV-04).

use localrsi_types::{
    id::{ContentHash, HypothesisId},
    swarm::HypothesisStatus,
    verify::Direction,
};

use super::{
    arena::NONE,
    event::{ClaimFacts, Evidence, Method},
};

/// 1,000 agents with 24 turns each cannot make more explicit claims.
pub(crate) const MAX_CLAIMS: usize = 24_576;
/// Load factor below one half.
const BUCKETS: usize = 65_536;
/// Sealed queries whose groups can be counted.
pub(crate) const MAX_SEALED: usize = BUCKETS / 2;

/// Answer of [`Hypotheses::count_sealed`].
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Counted {
    /// Seen for the first time, and remembered: its groups are to be added to `M`.
    New,
    /// Its groups are in `M` already.
    Duplicate,
    /// It is new and cannot be remembered. Its groups are not in `M`, so its result must not be
    /// shown to anyone.
    CapacityExceeded,
}

pub(crate) mod mark {
    /// The test has run and the digest is filled in.
    pub(crate) const TESTED: u8 = 1 << 0;
    /// `p <= 0.05` and the effect is large enough.
    pub(crate) const SUPPORTED: u8 = 1 << 1;
    /// All five batteries passed.
    pub(crate) const PASSED: u8 = 1 << 2;
    /// Offered to the archive, so it has Skeptics (CP-71).
    pub(crate) const CHALLENGED: u8 = 1 << 3;
    /// A battery gave no verdict, or Skeptics failed too often. It cannot become a finalist
    /// (CP-75).
    pub(crate) const UNRESOLVED: u8 = 1 << 4;
}

/// 64 bytes. Row numbers depend on arrival order, so no steering decision may compare them and no
/// hash may contain them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct HypRow {
    pub(crate) id: HypothesisId,
    pub(crate) sketch: u64,
    pub(crate) effect_q16: i32,
    pub(crate) log10p_milli: u32,
    /// Close that made it visible. 0 while its first turn is not in a closed epoch.
    pub(crate) epoch: u32,
    /// Ordinal of the author. `NONE` before the first close.
    pub(crate) author: u32,
    /// Row of the parent elite, or `NONE`.
    pub(crate) parent: u32,
    pub(crate) coarse: u32,
    pub(crate) entity: u16,
    pub(crate) measure: u16,
    /// `u` of section 4.2, saturating.
    pub(crate) complexity: u8,
    /// Skeptics that failed or were quarantined.
    pub(crate) skeptics_failed: u8,
    pub(crate) evidence: u8,
    pub(crate) band: u8,
    pub(crate) method: Method,
    pub(crate) direction: u8,
    pub(crate) island: u8,
    pub(crate) status: HypothesisStatus,
    pub(crate) marks: u8,
    /// Finished Skeptics.
    pub(crate) skeptics_done: u8,
    /// Skeptics created, replacements included.
    pub(crate) skeptics_made: u8,
    /// Route of the author, for CP-64.
    pub(crate) route: u8,
}

const _: () = assert!(size_of::<HypRow>() == 64);

impl HypRow {
    pub(crate) const fn has(&self, mark: u8) -> bool {
        self.marks & mark != 0
    }

    /// 0..=3, from `u` (section 4.2).
    pub(crate) const fn complexity_band(&self) -> u8 {
        match self.complexity {
            0..=2 => 0,
            3..=4 => 1,
            5..=7 => 2,
            _ => 3,
        }
    }

    pub(crate) const fn direction(&self) -> Direction {
        match self.direction {
            0 => Direction::Less,
            1 => Direction::Greater,
            _ => Direction::TwoSided,
        }
    }

    /// Candidate that may still be challenged or frozen.
    pub(crate) const fn is_open(&self) -> bool {
        matches!(
            self.status,
            HypothesisStatus::Candidate | HypothesisStatus::Survived
        )
    }
}

pub(crate) struct Hypotheses {
    pub(crate) rows: Vec<HypRow>,
    /// Row number plus one, 0 is empty. Linear probing.
    index: Box<[u32]>,
    /// Sealed queries whose implicit groups are counted. 0 is empty.
    sealed: Box<[u64]>,
    sealed_len: usize,
    /// `(coarse, insertion number, row)` of closed epochs, sorted (CP-48). The insertion order is
    /// the fold order, so a scan is the same in every replay.
    near: Vec<(u32, u32, u32)>,
}

impl Hypotheses {
    pub(crate) fn new() -> Self {
        Self {
            rows: Vec::with_capacity(MAX_CLAIMS),
            index: vec![0; BUCKETS].into_boxed_slice(),
            sealed: vec![0; BUCKETS].into_boxed_slice(),
            sealed_len: 0,
            near: Vec::with_capacity(MAX_CLAIMS),
        }
    }

    pub(crate) fn is_full(&self) -> bool {
        self.rows.len() >= MAX_CLAIMS
    }

    pub(crate) fn get(&self, row: u32) -> Option<&HypRow> {
        self.rows.get(row as usize)
    }

    pub(crate) fn get_mut(&mut self, row: u32) -> Option<&mut HypRow> {
        self.rows.get_mut(row as usize)
    }

    pub(crate) fn find(&self, id: HypothesisId) -> Option<u32> {
        self.probe(id).ok()
    }

    /// The row, or the free bucket where it belongs. The table is never more than half full.
    fn probe(&self, id: HypothesisId) -> Result<u32, usize> {
        let mut bucket = tag(&id.0) as usize % BUCKETS;
        loop {
            match self.index[bucket] {
                0 => return Err(bucket),
                stored if self.rows[stored as usize - 1].id == id => return Ok(stored - 1),
                _ => bucket = (bucket + 1) % BUCKETS,
            }
        }
    }

    /// Adds the claim unless it is known. Returns its row and whether it is new. `None` when the
    /// table is full.
    pub(crate) fn register(&mut self, facts: &ClaimFacts, route: u8) -> Option<(u32, bool)> {
        let bucket = match self.probe(facts.hypothesis) {
            Ok(row) => return Some((row, false)),
            Err(bucket) => bucket,
        };
        if self.is_full() {
            return None;
        }
        let row = self.rows.len() as u32;
        self.rows.push(HypRow {
            id: facts.hypothesis,
            sketch: facts.sketch,
            effect_q16: 0,
            log10p_milli: 0,
            epoch: 0,
            author: NONE,
            parent: NONE,
            coarse: facts.coarse,
            entity: facts.entity,
            measure: facts.measure,
            complexity: facts.complexity.min(255) as u8,
            skeptics_failed: 0,
            evidence: 0,
            band: 0,
            method: facts.method,
            direction: match facts.direction {
                Direction::Less => 0,
                Direction::Greater => 1,
                Direction::TwoSided => 2,
            },
            island: 0,
            status: HypothesisStatus::Registered,
            marks: 0,
            skeptics_done: 0,
            skeptics_made: 0,
            route,
        });
        self.index[bucket] = row + 1;
        Some((row, true))
    }

    /// Stores a result. The same test always gives the same result, so a second write is harmless.
    pub(crate) fn record(&mut self, row: u32, evidence: &Evidence) {
        let Some(row) = self.get_mut(row) else { return };
        row.log10p_milli = evidence.log10p_milli;
        row.effect_q16 = evidence.effect_q16;
        row.band = (evidence.band_milli / 1_000).min(9) as u8;
        row.evidence = crate::search::archive::evidence(evidence.log10p_milli, evidence.band_milli);
        row.marks |= mark::TESTED;
        if evidence.supported {
            row.marks |= mark::SUPPORTED;
        }
        if evidence.passed() {
            row.marks |= mark::PASSED;
        }
    }

    /// Whether the groups of a sealed query still have to be added to `M` (MT-04).
    pub(crate) fn count_sealed(&mut self, sealed: ContentHash) -> Counted {
        let tag = tag(&sealed.0).max(1);
        let mut bucket = tag as usize % BUCKETS;
        while self.sealed[bucket] != 0 {
            if self.sealed[bucket] == tag {
                return Counted::Duplicate;
            }
            bucket = (bucket + 1) % BUCKETS;
        }
        // Queries that only explore have groups too, so the claim limit does not bound this table.
        if self.sealed_len >= MAX_SEALED {
            return Counted::CapacityExceeded;
        }
        self.sealed[bucket] = tag;
        self.sealed_len += 1;
        Counted::New
    }

    /// Adds a hypothesis of a closing epoch to the near-duplicate index.
    pub(crate) fn publish(&mut self, row: u32) {
        let Some(coarse) = self.get(row).map(|row| row.coarse) else {
            return;
        };
        let entry = (coarse, self.near.len() as u32, row);
        let at = self.near.partition_point(|known| *known < entry);
        self.near.insert(at, entry);
    }

    /// Published rows with this coarse key, oldest first.
    pub(crate) fn with_coarse(&self, coarse: u32) -> impl Iterator<Item = (u32, &HypRow)> {
        let start = self.near.partition_point(|entry| entry.0 < coarse);
        self.near[start..]
            .iter()
            .take_while(move |entry| entry.0 == coarse)
            .filter_map(|entry| Some((entry.2, self.get(entry.2)?)))
    }

    pub(crate) fn bytes(&self) -> usize {
        self.rows.capacity() * size_of::<HypRow>()
            + size_of_val(&*self.index)
            + size_of_val(&*self.sealed)
            + self.near.capacity() * size_of::<(u32, u32, u32)>()
    }
}

/// The IDs are hashes, so their first bytes are uniform.
fn tag(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .take(8)
        .rev()
        .fold(0, |tag, byte| (tag << 8) | u64::from(*byte))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn facts(id: u32, coarse: u32, sketch: u64) -> ClaimFacts {
        ClaimFacts {
            hypothesis: HypothesisId::derive(&[&id.to_le_bytes()]),
            claim_hash: ContentHash([0; 32]),
            sketch,
            coarse,
            entity: 1,
            measure: 2,
            method: Method::WelchT,
            direction: Direction::Greater,
            complexity: 3,
            transform: false,
        }
    }

    #[test]
    fn registration_is_idempotent_and_bounded() {
        let mut table = Hypotheses::new();
        let bytes = table.bytes();
        for id in 0..MAX_CLAIMS as u32 {
            assert_eq!(table.register(&facts(id, id % 7, 0), 0), Some((id, true)));
        }
        assert_eq!(table.register(&facts(5, 0, 0), 0), Some((5, false)));
        assert_eq!(table.register(&facts(u32::MAX, 0, 0), 0), None, "full");
        assert_eq!(table.find(facts(9, 0, 0).hypothesis), Some(9));
        assert_eq!(table.find(facts(u32::MAX, 0, 0).hypothesis), None);
        assert_eq!(table.bytes(), bytes, "nothing grows after the start");
        assert!(bytes < 1_573_000 + 1_180_000, "section 2.3: {bytes}");
    }

    #[test]
    fn a_sealed_query_counts_once() {
        let mut table = Hypotheses::new();
        let hash = |n: u32| ContentHash::of_parts("test", &[&n.to_le_bytes()]);
        for n in 0..1_000 {
            assert_eq!(table.count_sealed(hash(n)), Counted::New);
            assert_eq!(table.count_sealed(hash(n)), Counted::Duplicate);
        }
        assert_eq!(table.count_sealed(ContentHash([0; 32])), Counted::New);
    }

    /// `10b`: a new query looked like a known one when the table was full, so `M` was too small.
    #[test]
    fn astra_10b_a_full_table_is_not_a_duplicate() {
        let mut table = Hypotheses::new();
        let bytes = table.bytes();
        let hash = |n: usize| ContentHash::of_parts("test", &[&n.to_le_bytes()]);
        for n in 0..MAX_SEALED {
            assert_eq!(table.count_sealed(hash(n)), Counted::New, "{n}");
        }
        assert_eq!(
            table.count_sealed(hash(MAX_SEALED)),
            Counted::CapacityExceeded
        );
        assert_eq!(
            table.count_sealed(hash(MAX_SEALED)),
            Counted::CapacityExceeded,
            "refusing it does not make it known"
        );
        assert_eq!(table.count_sealed(hash(7)), Counted::Duplicate);
        assert_eq!(table.bytes(), bytes);
    }

    #[test]
    fn near_rows_come_in_publication_order() {
        let mut table = Hypotheses::new();
        for id in 0..6 {
            table.register(&facts(id, id % 2, 0), 0);
        }
        for row in [4, 0, 3, 2] {
            table.publish(row);
        }
        let rows: Vec<u32> = table.with_coarse(0).map(|(row, _)| row).collect();
        assert_eq!(rows, [4, 0, 2]);
        assert_eq!(table.with_coarse(9).count(), 0);
    }
}
