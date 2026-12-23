//! The claim's own query, repeated over a table without its suspicious rows.
//!
//! The planner writes `{family}.claim.raw`, the claim as it is, next to one `{family}.claim.{name}`
//! per kind of suspicious rows. All of them have one row per group, or one per group and part of
//! the rows, which add up. They are optional: a claim that cannot be repeated is judged by the
//! rest of its battery.

use localrsi_types::{error::VerifyError, verify::EvidenceSet};

use super::evidence::{Cell, Frame, contrast};
use crate::math::ln_normal_sf;

const LN_P_05: f64 = -2.995_732_273_553_991;

/// What became of the claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Answer {
    /// There is no such evidence.
    Unknown,
    /// The claim shows no effect as it is, so that nothing can take it away.
    Weak,
    /// No row of either group was suspicious.
    Same,
    Holds(Change),
    /// The effect is gone, less than half as large, or points the other way.
    Fails(Change),
}

/// Differences between the group means, and the smaller share of rows that a group kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Change {
    pub(super) before: f64,
    /// `None` if a group has no rows left.
    pub(super) after: Option<f64>,
    pub(super) kept: [f64; 2],
}

impl Change {
    pub(super) fn least_kept(self) -> f64 {
        self.kept[0].min(self.kept[1])
    }
}

impl Answer {
    /// The claim was repeated, and stands.
    pub(super) fn stands(self) -> bool {
        matches!(self, Self::Same | Self::Holds(_))
    }

    pub(super) fn change(self) -> Option<Change> {
        match self {
            Self::Holds(change) | Self::Fails(change) => Some(change),
            _ => None,
        }
    }
}

type Groups = Vec<(String, Cell)>;

/// `(group, n, successes)` or `(group, n, mean, variance)` of every group.
///
/// These are the claim's own columns. A group with a null, its label too, is left out like in the
/// claim's sample, and never read as 0 (P2-H4);
/// only the variance of a single row may be null, as `var_samp` returns it.
fn groups(frame: &Frame<'_>) -> Result<Groups, VerifyError> {
    let (names, n) = (frame.labels("grp")?, frame.optional_numbers("n")?);
    let cells: Vec<Option<Cell>> = if frame.has("successes") {
        let pairs = n.into_iter().zip(frame.optional_numbers("successes")?);
        pairs
            .map(|(n, sum)| {
                let sum = sum?;
                Some(Cell {
                    n: n?,
                    sum,
                    squares: sum,
                })
            })
            .collect()
    } else {
        let moments = frame.optional_numbers("mean")?.into_iter();
        n.into_iter()
            .zip(moments.zip(frame.optional_numbers("variance")?))
            .map(|(n, (mean, variance))| {
                let (n, mean) = (n?, mean?);
                let variance = if n > 1.0 { variance? } else { 0.0 };
                Some(Cell {
                    n,
                    sum: n * mean,
                    squares: variance * (n - 1.0).max(0.0) + n * mean * mean,
                })
            })
            .collect()
    };
    // A claim measured in parts has one row per part and group (P5-C2a-fix3 #5). The sums of a
    // group add up; its moments do not.
    let mut merged: std::collections::BTreeMap<String, Cell> = std::collections::BTreeMap::new();
    for (name, cell) in names.into_iter().zip(cells) {
        if let (Some(name), Some(cell)) = (name, cell) {
            merged.entry(name).or_default().add(cell);
        }
    }
    let mut groups: Groups = merged.into_iter().collect();
    groups.retain(|(_, cell)| cell.n > 0.0);
    Ok(groups)
}

/// `ln` of the two-sided p-value of the difference, `None` with fewer than 2 rows on a side. Rates
/// share one variance: a group without a success has none of its own, and any distance from it would
/// look certain.
fn ln_p(rates: bool, a: Cell, b: Cell) -> Option<f64> {
    if !rates || a.n.min(b.n) < 2.0 {
        return contrast(a, b).map(|welch| welch.ln_p);
    }
    let rate = (a.sum + b.sum) / (a.n + b.n);
    let variance = rate * (1.0 - rate) * (1.0 / a.n + 1.0 / b.n);
    let z = (a.arm().mean - b.arm().mean).abs() / variance.sqrt();
    Some(if variance > 0.0 {
        std::f64::consts::LN_2 + ln_normal_sf(z)
    } else {
        0.0
    })
}

/// Compares `{family}.claim.{name}` with `{family}.claim.raw`.
///
/// `patient` is for a repair that also removes many good rows: then a lost significance counts
/// only if a group lost more than a fifth of its rows.
pub(super) fn repeat(
    evidence: &EvidenceSet,
    family: &str,
    name: &str,
    patient: bool,
) -> Result<Answer, VerifyError> {
    let find = |name: &str| Frame::get(evidence, &format!("{family}.claim.{name}")).ok();
    let (Some(raw), Some(repaired)) = (find("raw"), find(name)) else {
        return Ok(Answer::Unknown);
    };
    let rates = raw.has("successes");
    let (raw, repaired) = (groups(&raw)?, groups(&repaired)?);
    let [(first, a), (second, b)] = &raw[..] else {
        return Ok(Answer::Unknown);
    };
    let effect = |a: Cell, b: Cell| a.arm().mean - b.arm().mean;
    let before = effect(*a, *b);
    if ln_p(rates, *a, *b).is_none_or(|p| p > LN_P_05) || before == 0.0 {
        return Ok(Answer::Weak);
    }
    let left = |group: &String| {
        let found = repaired.iter().find(|(name, _)| name == group);
        found.map_or(Cell::default(), |(_, cell)| *cell)
    };
    let (x, y) = (left(first), left(second));
    if (x, y) == (*a, *b) {
        return Ok(Answer::Same);
    }
    let kept = [x.n / a.n, y.n / b.n];
    let Some(remaining) = ln_p(rates, x, y) else {
        let after = None;
        return Ok(Answer::Fails(Change {
            before,
            after,
            kept,
        }));
    };
    let after = effect(x, y);
    let change = Change {
        before,
        after: Some(after),
        kept,
    };
    let lost = after / before < 0.5;
    let weak = remaining > LN_P_05 && (!patient || change.least_kept() < 0.8);
    Ok(if lost || weak {
        Answer::Fails(change)
    } else {
        Answer::Holds(change)
    })
}
