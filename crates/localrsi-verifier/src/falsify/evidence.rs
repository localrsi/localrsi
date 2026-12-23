//! Reads query results into plain columns, and picks the contrast.

use std::collections::BTreeMap;

use arrow_array::{
    Array, BooleanArray, Decimal128Array, Float32Array, Float64Array, Int16Array, Int32Array,
    Int64Array, LargeStringArray, StringArray, StringViewArray, UInt32Array, UInt64Array,
};
use localrsi_types::{data::QueryResult, error::VerifyError, verify::EvidenceSet};

use crate::{
    math::invalid,
    stats::{Arm, Welch, welch},
};

/// One query result with columns looked up by name.
pub(super) struct Frame<'a>(&'a QueryResult);

impl<'a> Frame<'a> {
    pub(super) const fn of(result: &'a QueryResult) -> Self {
        Self(result)
    }

    pub(super) fn get(evidence: &'a EvidenceSet, key: &str) -> Result<Self, VerifyError> {
        evidence
            .get(key)
            .map(Self)
            .ok_or_else(|| VerifyError::MissingEvidence {
                key: key.to_owned(),
            })
    }

    /// Every result whose key starts with `prefix`, with the rest of the key.
    pub(super) fn all(
        evidence: &'a EvidenceSet,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, Self)> {
        evidence
            .iter()
            .filter_map(move |(key, result)| Some((key.strip_prefix(prefix)?, Self(result))))
    }

    /// Rows are missing, so no statement about absence can be made from it.
    pub(super) fn truncated(&self) -> bool {
        self.0.receipt.truncated
    }

    pub(super) fn has(&self, column: &str) -> bool {
        self.0.schema.index_of(column).is_ok()
    }

    fn arrays(&self, column: &str) -> Result<Vec<&'a dyn Array>, VerifyError> {
        self.0
            .batches
            .iter()
            .map(|batch| {
                batch
                    .column_by_name(column)
                    .map(AsRef::as_ref)
                    .ok_or_else(|| invalid(format!("evidence has no column `{column}`")))
            })
            .collect()
    }

    /// Nulls become `None`. Non-finite values are an error (NUM-03).
    pub(super) fn optional_numbers(&self, column: &str) -> Result<Vec<Option<f64>>, VerifyError> {
        let mut values = Vec::new();
        for array in self.arrays(column)? {
            for i in 0..array.len() {
                let value = if array.is_null(i) {
                    None
                } else {
                    let value = number(array, i).ok_or_else(|| {
                        invalid(format!("evidence column `{column}` is not numeric"))
                    })?;
                    Some(crate::math::finite(value)?.get())
                };
                values.push(value);
            }
        }
        Ok(values)
    }

    /// A `count` or `sum` that the verifier's own query computes: over no rows it is null, which
    /// is a total of 0. Use [`Self::numbers`] for anything else (P2-H4).
    pub(super) fn sums(&self, column: &str) -> Result<Vec<f64>, VerifyError> {
        let values = self.optional_numbers(column)?;
        Ok(values.into_iter().map(|v| v.unwrap_or(0.0)).collect())
    }

    /// First row of a one-row [`Self::sums`] result, 0 for no rows.
    pub(super) fn sum(&self, column: &str) -> Result<f64, VerifyError> {
        Ok(self.sums(column)?.first().copied().unwrap_or(0.0))
    }

    /// Values that are never null. A null is an error, never 0: a missing loss would otherwise
    /// count as a perfect one (P2-H4).
    pub(super) fn numbers(&self, column: &str) -> Result<Vec<f64>, VerifyError> {
        self.optional_numbers(column)?
            .into_iter()
            .map(|v| v.ok_or_else(|| invalid(format!("evidence column `{column}` has a null"))))
            .collect()
    }

    /// Labels, `None` where they are null. No text stands for a null, because any text can be a
    /// label (P2-H4).
    pub(super) fn labels(&self, column: &str) -> Result<Vec<Option<String>>, VerifyError> {
        let mut values = Vec::new();
        for array in self.arrays(column)? {
            for i in 0..array.len() {
                values.push(if array.is_null(i) {
                    None
                } else {
                    let value = text(array, i).ok_or_else(|| {
                        invalid(format!("evidence column `{column}` is not text"))
                    })?;
                    Some(value)
                });
            }
        }
        Ok(values)
    }

    /// Levels that the planner wrote, which spell a null of the data as `!` next to `=text`.
    pub(super) fn text(&self, column: &str) -> Result<Vec<String>, VerifyError> {
        self.labels(column)?
            .into_iter()
            .map(|v| v.ok_or_else(|| invalid(format!("evidence column `{column}` has a null"))))
            .collect()
    }
}

fn number(array: &dyn Array, i: usize) -> Option<f64> {
    let any = array.as_any();
    macro_rules! read {
        ($($kind:ty),+) => {$(
            if let Some(array) = any.downcast_ref::<$kind>() {
                return Some(array.value(i) as f64);
            }
        )+};
    }
    read!(
        Float64Array,
        Int64Array,
        UInt64Array,
        Int32Array,
        UInt32Array,
        Int16Array,
        Float32Array
    );
    if let Some(array) = any.downcast_ref::<Decimal128Array>() {
        return format!("{}e{}", array.value(i), -i32::from(array.scale()))
            .parse()
            .ok();
    }
    let array = any.downcast_ref::<BooleanArray>()?;
    Some(f64::from(u8::from(array.value(i))))
}

fn text(array: &dyn Array, i: usize) -> Option<String> {
    let any = array.as_any();
    if let Some(array) = any.downcast_ref::<StringArray>() {
        return Some(array.value(i).to_owned());
    }
    if let Some(array) = any.downcast_ref::<StringViewArray>() {
        return Some(array.value(i).to_owned());
    }
    let array = any.downcast_ref::<LargeStringArray>()?;
    Some(array.value(i).to_owned())
}

// ---------------------------------------------------------------- sums

/// `n`, `Σy` and `Σy²` of some rows.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Cell {
    pub(super) n: f64,
    pub(super) sum: f64,
    pub(super) squares: f64,
}

impl Cell {
    pub(super) fn add(&mut self, other: Self) {
        self.n += other.n;
        self.sum += other.sum;
        self.squares += other.squares;
    }

    pub(super) fn arm(self) -> Arm {
        Arm::from_sums(self.n, self.sum, self.squares)
    }

    /// Every value is 0 or 1.
    pub(super) fn is_binary(self) -> bool {
        self.sum >= 0.0 && self.sum <= self.n && (self.sum - self.squares).abs() < 1e-6
    }
}

impl FromIterator<Cell> for Cell {
    fn from_iter<I: IntoIterator<Item = Cell>>(cells: I) -> Self {
        let mut total = Self::default();
        for cell in cells {
            total.add(cell);
        }
        total
    }
}

/// Difference of two groups. `None` with fewer than 2 rows on a side. Two different constants
/// are a certain difference, not an undefined one, because here nothing is certified from it.
pub(super) fn contrast(a: Cell, b: Cell) -> Option<Welch> {
    match welch(a.arm(), b.arm()) {
        Ok(result) => Some(result),
        Err(VerifyError::DegenerateVariance) => Some(Welch {
            t: f64::MAX.copysign(a.arm().mean - b.arm().mean),
            df: a.n + b.n - 2.0,
            ln_p: crate::math::LN_P_PERFECT,
            standard_error: 0.0,
        }),
        Err(_) => None,
    }
}

// ---------------------------------------------------------------- exposure

/// Levels of the one or two exposure columns of a row.
pub(super) type Levels = (String, String);

/// The level of a row whose child rows have more levels than a set can hold. It tells no rows
/// apart exactly, so a column that has it gives no condition and no stratum (P5-C2a-fix3 #4).
pub(super) const TOO_MANY_LEVELS: &str = "&-1";

/// A condition on one exposure column. Levels are written by the planner: `=text` for a category,
/// `#10` to `#19` for a decile, `!` for null. Of the child rows of a row, `&5` says that the levels
/// 0 and 2 are among them, and `#00` that there are none.
#[derive(Debug, Clone, PartialEq)]
enum Condition {
    Any,
    Is(String),
    AtLeast(String),
    Below(String),
    /// At least one child row has this level.
    Has(u32),
}

impl Condition {
    fn holds(&self, level: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Is(wanted) => level == wanted,
            Self::AtLeast(cut) => level.starts_with('#') && level >= cut.as_str(),
            Self::Below(cut) => level.starts_with('#') && level < cut.as_str(),
            Self::Has(bit) => set(level).is_some_and(|set| set >> bit & 1 == 1),
        }
    }

    /// Two categories give one condition, so that the contrast is the first minus the second.
    fn candidates<'a>(levels: impl Iterator<Item = &'a String>) -> Vec<Self> {
        let mut levels: Vec<&String> = levels.filter(|level| *level != "!").collect();
        if levels.iter().any(|level| *level == TOO_MANY_LEVELS) {
            return vec![Self::Any];
        }
        levels.sort_unstable();
        levels.dedup();
        if levels.len() < 2 {
            return vec![Self::Any];
        }
        if let Some(sets) = levels.iter().map(|l| set(l)).collect::<Option<Vec<_>>>() {
            let any = sets.iter().fold(0, |all, set| all | set);
            let all = sets.iter().fold(u64::MAX, |all, set| all & set);
            // A level that every row has tells no rows apart.
            let bits = (0..u64::BITS).filter(|bit| (any & !all) >> bit & 1 == 1);
            return bits.map(Self::Has).collect();
        }
        if levels.iter().all(|level| level.starts_with('#')) {
            return levels[1..]
                .iter()
                .flat_map(|cut| [Self::AtLeast((*cut).clone()), Self::Below((*cut).clone())])
                .collect();
        }
        if levels.len() == 2 {
            levels.truncate(1);
        }
        levels.into_iter().cloned().map(Self::Is).collect()
    }
}

/// The levels in a set, as bits.
fn set(level: &str) -> Option<u64> {
    level.strip_prefix('&')?.parse().ok()
}

/// The exposed rows: a conjunction of one condition per exposure column.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Exposure(Condition, Condition);

impl Exposure {
    pub(super) const EVERYTHING: Self = Self(Condition::Any, Condition::Any);

    pub(super) fn holds(&self, levels: &Levels) -> bool {
        self.0.holds(&levels.0) && self.1.holds(&levels.1)
    }

    pub(super) fn candidates<'a>(levels: impl Iterator<Item = &'a Levels> + Clone) -> Vec<Self> {
        let first = Condition::candidates(levels.clone().map(|l| &l.0));
        let second = Condition::candidates(levels.map(|l| &l.1));
        first
            .iter()
            .flat_map(|a| second.iter().map(|b| Self(a.clone(), b.clone())))
            .collect()
    }

    /// `(exposed, rest)`.
    pub(super) fn split<'a>(
        &self,
        cells: impl IntoIterator<Item = (&'a Levels, Cell)>,
    ) -> (Cell, Cell) {
        let (mut exposed, mut rest) = (Cell::default(), Cell::default());
        for (levels, cell) in cells {
            if self.holds(levels) {
                exposed.add(cell);
            } else {
                rest.add(cell);
            }
        }
        (exposed, rest)
    }

    /// The claim's own contrast, where the levels are its groups ([`super::plan`], FB-2): the
    /// first of exactly two against the other. `None` for any other number of groups, or for
    /// levels that are not groups of the claim (P5-C2a-fix3 #4).
    pub(super) fn of_claim(cells: &BTreeMap<Levels, Cell>) -> Option<Self> {
        let mut groups = cells.keys();
        let (Some(first), Some(second), None) = (groups.next(), groups.next(), groups.next())
        else {
            return None;
        };
        let group = |level: &Levels| level.0.starts_with('=') && level.1.is_empty();
        (group(first) && group(second) && first.0 != second.0)
            .then(|| Self(Condition::Is(first.0.clone()), Condition::Any))
    }

    /// The condition with the largest `|t|` against all other rows.
    pub(super) fn strongest(cells: &BTreeMap<Levels, Cell>) -> Option<(Self, Welch)> {
        Self::candidates(cells.keys())
            .into_iter()
            .filter(|exposure| *exposure != Self::EVERYTHING)
            .filter_map(|exposure| {
                let (a, b) = exposure.split(cells.iter().map(|(l, c)| (l, *c)));
                Some((contrast(a, b)?, exposure))
            })
            // The first of equals, so that the choice does not depend on anything else.
            .reduce(|best, next| {
                if next.0.t.abs() > best.0.t.abs() {
                    next
                } else {
                    best
                }
            })
            .map(|(welch, exposure)| (exposure, welch))
    }
}

/// Exposure levels and outcome sums of every row of a grouped result.
pub(super) fn cells(frame: &Frame<'_>) -> Result<Vec<(Levels, Cell)>, VerifyError> {
    let levels = frame.text("x1")?.into_iter().zip(frame.text("x2")?);
    let (n, sum, squares) = (
        frame.sums("n")?,
        frame.sums("sum_y")?,
        frame.sums("sum_y2")?,
    );
    Ok(levels
        .zip(n.into_iter().zip(sum).zip(squares))
        .map(|(levels, ((n, sum), squares))| (levels, Cell { n, sum, squares }))
        .collect())
}

pub(super) fn by_level(rows: impl IntoIterator<Item = (Levels, Cell)>) -> BTreeMap<Levels, Cell> {
    let mut totals: BTreeMap<Levels, Cell> = BTreeMap::new();
    for (levels, cell) in rows {
        totals.entry(levels).or_default().add(cell);
    }
    totals
}
