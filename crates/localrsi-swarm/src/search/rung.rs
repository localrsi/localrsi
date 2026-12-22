//! Successive halving without a barrier (spec `08`, section 5.4).

use localrsi_types::id::AgentId;

use super::island::MAX_ISLANDS;

pub(crate) const RUNGS: usize = 3;
/// One third of a rung continues.
const ETA: usize = 3;
/// An island promotes at least a sixth of its own.
const ISLAND_QUOTA: usize = 6;
/// Invalid actions in a row that end an agent.
pub(crate) const INVALID_LIMIT: u8 = 3;

/// Turns after which each rung ends: 4, 12 and 24 by default.
#[must_use]
pub(crate) const fn rung_ends(max_steps: u32) -> [u16; RUNGS] {
    let last = if max_steps == 0 { 1 } else { max_steps };
    [
        last.div_ceil(6) as u16,
        last.div_ceil(2) as u16,
        last as u16,
    ]
}

/// What an agent has to show. A low merit does not mean a bad result: a correct "no effect"
/// still gives a hypothesis its status and counts in M.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Record {
    /// 0..=64, over its admitted hypotheses.
    pub(crate) best_evidence: u8,
    pub(crate) cells: u8,
    pub(crate) hypotheses: u16,
    pub(crate) invalid: u8,
    pub(crate) repeats: u8,
}

#[must_use]
pub(crate) fn merit(record: Record) -> i32 {
    1_024 * i32::from(record.best_evidence)
        + 256 * i32::from(record.cells.min(4))
        + 32 * i32::from(record.hypotheses.min(8))
        - 64 * i32::from(record.invalid.min(8))
        - 32 * i32::from(record.repeats.min(8))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Fate {
    Waiting,
    Promoted,
    Pruned,
    /// Ended for another reason while it waited.
    Gone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) merit: i32,
    pub(crate) agent: AgentId,
    pub(crate) slot: u32,
    pub(crate) island: u8,
    pub(crate) fate: Fate,
}

/// Every agent that ever completed one rung, best first.
#[derive(Default)]
pub(crate) struct RungBook {
    pub(crate) entries: Vec<Entry>,
}

/// How many agents can still complete the rung at most, those that did included.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Reach {
    pub(crate) total: usize,
    pub(crate) island: [usize; MAX_ISLANDS],
}

impl RungBook {
    pub(crate) fn add(&mut self, entry: Entry) {
        let order = |entry: &Entry| (std::cmp::Reverse(entry.merit), entry.agent);
        let at = self
            .entries
            .partition_point(|known| order(known) < order(&entry));
        self.entries.insert(at, entry);
    }

    pub(crate) fn waiting(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.fate == Fate::Waiting)
            .count()
    }

    pub(crate) fn leave(&mut self, agent: AgentId) {
        let entry = self.entries.iter_mut().find(|entry| entry.agent == agent);
        if let Some(entry) = entry.filter(|entry| entry.fate == Fate::Waiting) {
            entry.fate = Fate::Gone;
        }
    }

    /// Upper bound of the promotions still to come among `open` undecided agents.
    pub(crate) fn promotable(&self, reach: &Reach, open: usize) -> usize {
        let quotas: usize = reach
            .island
            .iter()
            .map(|count| count.div_ceil(ISLAND_QUOTA))
            .sum();
        open.min(reach.total.div_ceil(ETA) + quotas)
    }

    /// Promotes and prunes. `(promoted slots, pruned slots)`, best first.
    pub(crate) fn decide(&mut self, reach: &Reach) -> (Vec<u32>, Vec<u32>) {
        let mut size = [0usize; MAX_ISLANDS];
        let mut promoted = [0usize; MAX_ISLANDS];
        for entry in &self.entries {
            size[usize::from(entry.island)] += 1;
            promoted[usize::from(entry.island)] += usize::from(entry.fate == Fate::Promoted);
        }
        let mut total: usize = promoted.iter().sum();
        let mut up = Vec::new();
        // The island quotas come first. If they alone exceed the total, they win.
        for entry in &mut self.entries {
            let island = usize::from(entry.island);
            if entry.fate == Fate::Waiting && promoted[island] < size[island].div_ceil(ISLAND_QUOTA)
            {
                entry.fate = Fate::Promoted;
                promoted[island] += 1;
                total += 1;
                up.push(entry.slot);
            }
        }
        for entry in &mut self.entries {
            if entry.fate == Fate::Waiting && total < self_third(size.iter().sum()) {
                entry.fate = Fate::Promoted;
                total += 1;
                up.push(entry.slot);
            }
        }
        let complete = reach.total <= self.entries.len();
        let keep = reach.total.div_ceil(ETA).max(1);
        let mut seen = [0usize; MAX_ISLANDS];
        let mut out = Vec::new();
        for (rank, entry) in self.entries.iter_mut().enumerate() {
            let island = usize::from(entry.island);
            seen[island] += 1;
            if entry.fate != Fate::Waiting {
                continue;
            }
            let beyond =
                rank + 1 > keep && seen[island] > reach.island[island].div_ceil(ISLAND_QUOTA);
            if beyond {
                entry.fate = Fate::Pruned;
                out.push(entry.slot);
            } else if complete {
                // Section 5.4 leaves these open: they belong to the best third, but agents that
                // were ahead of them for a while have used up `floor(n / 3)`. Nobody can arrive any
                // more, so waiting would never end, and pruning would punish them for being late.
                entry.fate = Fate::Promoted;
                up.push(entry.slot);
            }
        }
        (up, out)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Entry>()
    }
}

const fn self_third(count: usize) -> usize {
    count / ETA
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn rungs_end_at_4_12_and_24() {
        assert_eq!(rung_ends(24), [4, 12, 24]);
        assert_eq!(rung_ends(6), [1, 3, 6]);
        assert_eq!(rung_ends(1), [1, 1, 1]);
    }

    #[test]
    fn evidence_outranks_effort() {
        let strong = merit(Record {
            best_evidence: 3,
            ..Record::default()
        });
        let busy = merit(Record {
            cells: 9,
            hypotheses: 99,
            ..Record::default()
        });
        assert!(strong > busy);
        assert!(
            merit(Record {
                invalid: 200,
                repeats: 200,
                ..Record::default()
            }) >= -768
        );
    }

    fn entry(agent: u32, merit: i32, island: u8) -> Entry {
        Entry {
            merit,
            agent: AgentId::derive(&[&agent.to_le_bytes()]),
            slot: agent,
            island,
            fate: Fate::Waiting,
        }
    }

    proptest! {
        /// Agents arrive in any order and in any batches. In the end the best third is
        /// promoted, nobody waits, and every island kept its quota.
        #[test]
        fn halving_does_not_depend_on_patience(
            merits in proptest::collection::vec((0i32..50, 0u8..4), 1..120),
            batch in 1usize..20,
        ) {
            let mut reach = Reach { total: merits.len(), ..Reach::default() };
            for (_, island) in &merits {
                reach.island[usize::from(*island)] += 1;
            }
            let mut book = RungBook::default();
            let mut up = Vec::new();
            for (index, chunk) in merits.chunks(batch).enumerate() {
                for (offset, (merit, island)) in chunk.iter().enumerate() {
                    book.add(entry((index * batch + offset) as u32, *merit, *island));
                }
                let (promoted, _) = book.decide(&reach);
                up.extend(promoted);
            }
            prop_assert_eq!(book.waiting(), 0);
            let quotas: usize = reach.island.iter().map(|count| count.div_ceil(6)).sum();
            let keep = merits.len().div_ceil(3);
            prop_assert!(up.len() >= merits.len() / 3);
            prop_assert!(up.len() <= (merits.len() / 3).max(quotas) + quotas + keep);
            // The best third always continues, however late it was.
            prop_assert!(book.entries[..keep].iter().all(|entry| entry.fate == Fate::Promoted));
            for island in 0..4u8 {
                let own: Vec<_> = book.entries.iter().filter(|entry| entry.island == island).collect();
                let promoted = own.iter().filter(|entry| entry.fate == Fate::Promoted).count();
                prop_assert!(promoted >= own.len().div_ceil(6));
            }
        }
    }
}
