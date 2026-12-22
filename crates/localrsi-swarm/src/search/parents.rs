//! Parents and inspirations of a new Scout (spec `08`, section 4.2).

use serde::{Deserialize, Serialize};

use super::{
    archive::{Archive, axes},
    island::SearchSpace,
};
use crate::core::{hyps::Hypotheses, rng::Stream};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Operator {
    /// Change one axis: another measure, family or window.
    Mutate,
    /// The parent's measure with an inspiration's method or grouping.
    Cross,
    /// A narrower population or an added control.
    Refine,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Draw {
    pub(crate) operator: Option<Operator>,
    /// Row of the hypothesis table.
    pub(crate) parent: Option<u32>,
    pub(crate) inspirations: Vec<u32>,
}

/// Below this many cells an island has nothing worth inheriting.
const MIN_CELLS: usize = 8;
const POOL: usize = 16;

pub(crate) fn draw(
    archive: &mut Archive,
    hyps: &Hypotheses,
    space: &SearchSpace,
    island: u8,
    collapsing: bool,
    key: (u64, u32, u32),
) -> Draw {
    let (seed, epoch, agent) = key;
    let mut stream = Stream::new(seed, "parents", u64::from(epoch), u64::from(agent));
    let cells = archive.island_mut(island);
    if epoch <= 2 || cells.len() < MIN_CELLS || collapsing || stream.chance(1, 2) {
        return Draw::default();
    }
    let weight =
        |evidence: u8, children: u32| (1 + u64::from(evidence)) * 64 / (1 + u64::from(children));
    let evidence = |row: u32| hyps.get(row).map_or(0, |row| row.evidence);
    let total: u64 = cells
        .iter()
        .map(|cell| weight(evidence(cell.elite), cell.children))
        .sum();
    let mut at = stream.below(total);
    let index = cells.iter().position(|cell| {
        let own = weight(evidence(cell.elite), cell.children);
        let hit = at < own;
        at = at.saturating_sub(own);
        hit
    });
    let Some(index) = index else {
        return Draw::default();
    };
    cells[index].children += 1;
    let parent = (cells[index].elite, axes(space, cells[index].key));

    let mut pool: Vec<_> = (0..POOL)
        .map(|_| &cells[stream.below(cells.len() as u64) as usize])
        .filter(|cell| cell.elite != parent.0)
        .filter_map(|cell| {
            let (a, b) = (axes(space, cell.key), parent.1);
            let distance = u8::from(a.0 != b.0)
                + u8::from(a.1 != b.1)
                + u8::from(a.2 != b.2)
                + u8::from(a.3 != b.3);
            Some((
                std::cmp::Reverse((distance, cell.score)),
                hyps.get(cell.elite)?.id,
                cell.elite,
            ))
        })
        .collect();
    pool.sort_unstable();
    pool.dedup_by_key(|entry| entry.2);
    let operator = match stream.below(100) {
        0..60 => Operator::Mutate,
        60..85 => Operator::Cross,
        _ => Operator::Refine,
    };
    Draw {
        operator: Some(operator),
        parent: Some(parent.0),
        inspirations: pool.into_iter().take(2).map(|entry| entry.2).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::hyps::tests::facts;

    fn archive(cells: u32) -> (Hypotheses, Archive) {
        let (mut hyps, mut archive) = (Hypotheses::new(), Archive::new(100));
        for n in 0..cells {
            let mut claim = facts(n, 0, 0);
            claim.entity = n as u16;
            hyps.register(&claim, 0);
            hyps.rows[n as usize].evidence = if n == 3 { 60 } else { 5 };
            hyps.rows[n as usize].band = (n % 10) as u8;
            archive.offer(&hyps, &SearchSpace::default(), 0, n);
        }
        (hyps, archive)
    }

    #[test]
    fn early_epochs_small_islands_and_collapse_start_fresh() {
        let space = SearchSpace::default();
        let (hyps, mut few) = archive(7);
        let (more_hyps, mut more) = archive(20);
        for agent in 0..50 {
            assert_eq!(
                draw(&mut few, &hyps, &space, 0, false, (1, 9, agent)),
                Draw::default()
            );
            assert_eq!(
                draw(&mut more, &more_hyps, &space, 0, false, (1, 2, agent)),
                Draw::default()
            );
            assert_eq!(
                draw(&mut more, &more_hyps, &space, 0, true, (1, 9, agent)),
                Draw::default()
            );
        }
    }

    #[test]
    fn good_parents_are_drawn_more_often_but_not_without_limit() {
        let space = SearchSpace::default();
        let (hyps, mut archive) = archive(20);
        let mut parents = [0u32; 20];
        let mut fresh = 0;
        for agent in 0..1_000 {
            let draw = draw(&mut archive, &hyps, &space, 0, false, (1, 9, agent));
            match draw.parent {
                Some(row) => {
                    parents[row as usize] += 1;
                    assert_eq!(draw.inspirations.len(), 2);
                    assert!(!draw.inspirations.contains(&row));
                    assert_ne!(draw.inspirations[0], draw.inspirations[1]);
                }
                None => fresh += 1,
            }
        }
        assert!((430..570).contains(&fresh), "half start fresh: {fresh}");
        assert!(parents[3] > parents[4] && parents[3] < 200, "{parents:?}");
        assert!(parents.iter().all(|count| *count > 0));
    }
}
