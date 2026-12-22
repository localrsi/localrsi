//! Two groups and contingency tables: Welch, two proportions, chi-square, Fisher.

use localrsi_types::{error::VerifyError, id::HypothesisId, verify::*};

use super::{Outcome, directed, effect, summary::wilson};
use crate::math::{
    Hypergeometric, Random, Z95, invalid, ln_chi_square_sf, ln_normal_sf, ln_t_two_sided,
    magnitude, mean_variance, sum, t_critical95,
};

// ---------------------------------------------------------------- Welch

/// Size, mean and unbiased variance of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Arm {
    pub(crate) n: f64,
    pub(crate) mean: f64,
    pub(crate) variance: f64,
}

impl From<Moments> for Arm {
    fn from(m: Moments) -> Self {
        Self {
            n: m.n as f64,
            mean: m.mean.get(),
            variance: m.variance.get(),
        }
    }
}

impl Arm {
    /// From `n`, `Σy` and `Σy²` of a grouped query.
    pub(crate) fn from_sums(n: f64, sum: f64, squares: f64) -> Self {
        let mean = if n > 0.0 { sum / n } else { 0.0 };
        let variance = if n > 1.0 {
            // Rounding in Σy² of a constant column must not look like spread.
            let centered = squares - sum * mean;
            if centered <= 1e-12 * squares.abs() {
                0.0
            } else {
                centered / (n - 1.0)
            }
        } else {
            0.0
        };
        Self { n, mean, variance }
    }
}

/// `t`, degrees of freedom and two-sided `ln p` for `a - b`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Welch {
    pub(crate) t: f64,
    pub(crate) df: f64,
    pub(crate) ln_p: f64,
    pub(crate) standard_error: f64,
}

/// ST-11 on already scaled moments. Equal constants give `p = 1`.
pub(crate) fn welch(a: Arm, b: Arm) -> Result<Welch, VerifyError> {
    let fewest = a.n.min(b.n);
    if fewest < 2.0 {
        return Err(VerifyError::InsufficientData {
            test: "welch_t".to_owned(),
            needed: 2,
            found: fewest as u64,
        });
    }
    let (va, vb) = (a.variance / a.n, b.variance / b.n);
    let (total, difference) = (va + vb, a.mean - b.mean);
    if total == 0.0 {
        return if difference == 0.0 {
            Ok(Welch {
                t: 0.0,
                df: a.n + b.n - 2.0,
                ln_p: 0.0,
                standard_error: 0.0,
            })
        } else {
            Err(VerifyError::DegenerateVariance)
        };
    }
    let (wa, wb) = (va / total, vb / total);
    let df = 1.0 / (wa * wa / (a.n - 1.0) + wb * wb / (b.n - 1.0));
    let standard_error = total.sqrt();
    let t = difference / standard_error;
    Ok(Welch {
        t,
        df,
        ln_p: ln_t_two_sided(t, df),
        standard_error,
    })
}

pub(super) fn welch_values(
    a: &[f64],
    b: &[f64],
    direction: Direction,
) -> Result<Outcome, VerifyError> {
    // One factor for both groups leaves t and its degrees of freedom unchanged.
    let scale = magnitude(a.iter().chain(b).copied());
    let arm = |values: &[f64]| {
        let scaled: Vec<f64> = values.iter().map(|x| x / scale).collect();
        let (mean, variance) = mean_variance(&scaled);
        Arm {
            n: values.len() as f64,
            mean,
            variance,
        }
    };
    welch_scaled(arm(a), arm(b), scale, direction)
}

pub(super) fn welch_test(a: Arm, b: Arm, direction: Direction) -> Result<Outcome, VerifyError> {
    if a.variance < 0.0 || b.variance < 0.0 {
        return Err(invalid("a variance is negative"));
    }
    let scale = magnitude([a.mean, b.mean, a.variance.sqrt(), b.variance.sqrt()]);
    let arm = |m: Arm| Arm {
        n: m.n,
        mean: m.mean / scale,
        variance: (m.variance.sqrt() / scale).powi(2),
    };
    welch_scaled(arm(a), arm(b), scale, direction)
}

fn welch_scaled(a: Arm, b: Arm, scale: f64, direction: Direction) -> Result<Outcome, VerifyError> {
    let w = welch(a, b)?;
    let n = a.n + b.n;
    let mut outcome = Outcome::new(
        StatTest::WelchT,
        n as u64,
        w.t,
        directed(w.ln_p, w.t, direction),
    );
    outcome.df = Some(w.df);
    outcome.effect = mean_difference(a, b, &w, scale);
    Ok(outcome)
}

pub(super) fn mean_difference(a: Arm, b: Arm, w: &Welch, scale: f64) -> Option<Effect> {
    let n = a.n + b.n;
    let difference = a.mean - b.mean;
    let margin = if w.standard_error > 0.0 {
        t_critical95(w.df) * w.standard_error
    } else {
        0.0
    };
    let pooled = (((a.n - 1.0) * a.variance + (b.n - 1.0) * b.variance) / (n - 2.0)).sqrt();
    let hedges = 1.0 - 3.0 / (4.0 * n - 9.0);
    effect(
        EffectKind::MeanDifference,
        difference * scale,
        ((difference - margin) * scale, (difference + margin) * scale),
        (b.mean != 0.0).then(|| difference / b.mean.abs()),
        (pooled > 0.0).then(|| hedges * difference / pooled),
    )
}

// ---------------------------------------------------------------- two proportions

pub(super) fn check_counts(a: (u64, u64), b: (u64, u64)) -> Result<(), VerifyError> {
    if a.1 > a.0 || b.1 > b.0 {
        return Err(invalid("more successes than rows"));
    }
    let fewest = a.0.min(b.0);
    if fewest == 0 {
        return Err(VerifyError::InsufficientData {
            test: "two_proportions".to_owned(),
            needed: 1,
            found: 0,
        });
    }
    if a.0.checked_add(b.0).is_none() {
        return Err(invalid("row counts overflow"));
    }
    Ok(())
}

/// Difference of two rates with the Newcombe interval.
fn risk_difference((na, xa): (u64, u64), (nb, xb): (u64, u64)) -> Option<Effect> {
    let (na, xa, nb, xb) = (na as f64, xa as f64, nb as f64, xb as f64);
    let (pa, pb) = (xa / na, xb / nb);
    let ((la, ua), (lb, ub)) = (wilson(xa, na), wilson(xb, nb));
    let difference = pa - pb;
    let pooled = (xa + xb) / (na + nb);
    let spread = (pooled * (1.0 - pooled)).sqrt();
    effect(
        EffectKind::RiskDifference,
        difference,
        (
            difference - (pa - la).hypot(ub - pb),
            difference + (ua - pa).hypot(pb - lb),
        ),
        (pb > 0.0).then(|| difference / pb),
        (spread > 0.0).then(|| difference / spread),
    )
}

/// ST-13. Falls back to Fisher when an expected count is below 5.
pub(super) fn two_proportions(
    a: (u64, u64),
    b: (u64, u64),
    direction: Direction,
) -> Result<Outcome, VerifyError> {
    check_counts(a, b)?;
    let (na, nb) = (a.0 as f64, b.0 as f64);
    let successes = a.1 as f64 + b.1 as f64;
    let (n, failures) = (na + nb, na + nb - successes);
    if na.min(nb) * successes.min(failures) / n < 5.0 {
        let mut exact = fisher([a.1, a.0 - a.1, b.1, b.0 - b.1], direction)?;
        // Stay in the unit that the claim's minimum effect was frozen in.
        exact.effect = risk_difference(a, b);
        exact.warnings.push(TestWarning::SmallExpectedCounts);
        return Ok(exact);
    }
    let pooled = successes / n;
    let error = (pooled * (failures / n) * (1.0 / na + 1.0 / nb)).sqrt();
    let z = (a.1 as f64 / na - b.1 as f64 / nb) / error;
    let two_sided = (std::f64::consts::LN_2 + ln_normal_sf(z.abs())).min(0.0);
    let mut outcome = Outcome::new(
        StatTest::TwoProportionZ,
        a.0 + b.0,
        z,
        directed(two_sided, z, direction),
    );
    outcome.effect = risk_difference(a, b);
    Ok(outcome)
}

// ---------------------------------------------------------------- tables

/// Row-major counts without empty rows and columns.
#[derive(Debug, Clone)]
pub(super) struct Table {
    rows: usize,
    cols: usize,
    counts: Vec<u64>,
    row_sums: Vec<u64>,
    col_sums: Vec<u64>,
    total: u64,
    original: (u32, u32),
    raw: Vec<u64>,
}

impl Table {
    pub(super) fn new(rows: u32, cols: u32, counts: &[u64]) -> Result<Self, VerifyError> {
        let (r, c) = (rows as usize, cols as usize);
        if r.checked_mul(c) != Some(counts.len()) || r < 2 || c < 2 {
            return Err(invalid(
                "a contingency table needs rows * cols counts, at least 2 x 2",
            ));
        }
        let total = counts
            .iter()
            .try_fold(0u64, |total, n| total.checked_add(*n))
            .ok_or_else(|| invalid("table counts overflow"))?;
        let row_sum = |i: usize| (0..c).map(|j| counts[i * c + j]).sum::<u64>();
        let col_sum = |j: usize| (0..r).map(|i| counts[i * c + j]).sum::<u64>();
        let keep_rows: Vec<usize> = (0..r).filter(|i| row_sum(*i) > 0).collect();
        let keep_cols: Vec<usize> = (0..c).filter(|j| col_sum(*j) > 0).collect();
        Ok(Self {
            rows: keep_rows.len(),
            cols: keep_cols.len(),
            counts: keep_rows
                .iter()
                .flat_map(|i| keep_cols.iter().map(move |j| counts[i * c + j]))
                .collect(),
            row_sums: keep_rows.iter().map(|i| row_sum(*i)).collect(),
            col_sums: keep_cols.iter().map(|j| col_sum(*j)).collect(),
            total,
            original: (rows, cols),
            raw: counts.to_vec(),
        })
    }

    pub(super) fn two_by_two(&self) -> Result<[u64; 4], VerifyError> {
        match (self.original, self.raw.as_slice()) {
            ((2, 2), &[a, b, c, d]) => Ok([a, b, c, d]),
            _ => Err(invalid("Fisher's exact test needs a 2 x 2 table")),
        }
    }

    fn expected(&self, i: usize, j: usize) -> f64 {
        self.row_sums[i] as f64 * (self.col_sums[j] as f64 / self.total as f64)
    }

    fn statistic(&self, counts: &[u64]) -> f64 {
        sum((0..self.rows).flat_map(|i| {
            (0..self.cols).map(move |j| {
                let expected = self.expected(i, j);
                (counts[i * self.cols + j] as f64 - expected).powi(2) / expected
            })
        }))
    }

    /// Bias-corrected Cramér's V with an interval on Fisher's z scale.
    fn cramers_v(&self, x2: f64) -> Option<Effect> {
        let (value, low, high) = cramers_v(x2, self.total as f64, self.rows, self.cols);
        effect(EffectKind::CramersV, value, (low, high), None, None)
    }
}

pub(crate) fn cramers_v(x2: f64, n: f64, rows: usize, cols: usize) -> (f64, f64, f64) {
    if n < 2.0 || rows < 2 || cols < 2 {
        return (0.0, 0.0, 1.0);
    }
    let (r, c) = (rows as f64, cols as f64);
    let phi = (x2 / n - (r - 1.0) * (c - 1.0) / (n - 1.0)).max(0.0);
    let shrink = |k: f64| k - (k - 1.0).powi(2) / (n - 1.0);
    let limit = shrink(r).min(shrink(c)) - 1.0;
    let value = if limit > 0.0 {
        (phi / limit).sqrt().min(1.0)
    } else {
        0.0
    };
    if n <= 3.0 {
        return (value, 0.0, 1.0);
    }
    let (z, margin) = (value.min(1.0 - 1e-15).atanh(), Z95 / (n - 3.0).sqrt());
    let low = (z - margin).tanh().max(0.0).min(value);
    (value, low, (z + margin).tanh().max(value))
}

/// ST-12. No Yates correction. Sparse tables use Fisher (2 x 2) or a permutation test.
pub(super) fn chi_square(
    table: &Table,
    direction: Direction,
    hypothesis: HypothesisId,
) -> Result<Outcome, VerifyError> {
    if direction != Direction::TwoSided {
        return Err(invalid("chi-square has no direction; claim it two-sided"));
    }
    if table.total == 0 {
        return Err(VerifyError::InsufficientData {
            test: "chi_square".to_owned(),
            needed: 1,
            found: 0,
        });
    }
    if table.rows < 2 || table.cols < 2 {
        return Ok(Outcome::new(StatTest::ChiSquare, table.total, 0.0, 0.0));
    }
    let cells = table.rows * table.cols;
    let (mut below_one, mut below_five) = (false, 0);
    for i in 0..table.rows {
        for j in 0..table.cols {
            let expected = table.expected(i, j);
            below_one |= expected < 1.0;
            below_five += usize::from(expected < 5.0);
        }
    }
    let x2 = table.statistic(&table.counts);
    if below_one || below_five * 5 > cells {
        if table.original == (2, 2) {
            let mut exact = fisher(table.two_by_two()?, direction)?;
            // The claim's minimum effect was frozen for Cramér's V.
            exact.effect = table.cramers_v(x2);
            exact.warnings.push(TestWarning::SmallExpectedCounts);
            return Ok(exact);
        }
        return Ok(permuted_table(table, x2, hypothesis));
    }
    let df = (table.rows - 1) as f64 * (table.cols - 1) as f64;
    let mut outcome = Outcome::new(
        StatTest::ChiSquare,
        table.total,
        x2,
        ln_chi_square_sf(x2, df),
    );
    outcome.df = Some(df);
    outcome.effect = table.cramers_v(x2);
    Ok(outcome)
}

/// Draws tables with the observed margins, cell by cell from hypergeometric distributions. This
/// is the distribution of a label permutation, at a cost that does not grow with the rows.
fn permuted_table(table: &Table, observed: f64, hypothesis: HypothesisId) -> Outcome {
    const RESAMPLES: u32 = 9_999;
    let mut random = Random::new("localrsi.permutation.v1", &[b"table", &hypothesis.0]);
    let limit = observed * (1.0 - 1e-12);
    let mut counts = vec![0u64; table.rows * table.cols];
    let mut hits = 0u32;
    for _ in 0..RESAMPLES {
        let mut left_in_col = table.col_sums.clone();
        let mut left = table.total;
        for i in 0..table.rows {
            let (mut row, mut pool) = (table.row_sums[i], left);
            for j in 0..table.cols {
                let marked = left_in_col[j];
                let draw = Hypergeometric {
                    n1: marked,
                    n2: pool - marked,
                    k: row,
                };
                let value = if draw.low() == draw.high() {
                    draw.low()
                } else {
                    draw.sample(draw.ln_pmf(draw.mode()), &mut random)
                };
                counts[i * table.cols + j] = value;
                left_in_col[j] -= value;
                row -= value;
                pool -= marked;
            }
            left -= table.row_sums[i];
        }
        hits += u32::from(table.statistic(&counts) >= limit);
    }
    let p = (1.0 + f64::from(hits)) / (f64::from(RESAMPLES) + 1.0);
    let test = StatTest::Permutation {
        resamples: RESAMPLES,
        seed: 0,
    };
    let mut outcome = Outcome::new(test, table.total, observed, p.ln());
    outcome.effect = table.cramers_v(observed);
    outcome.warnings.push(TestWarning::SmallExpectedCounts);
    outcome
}

/// ST-10 on `[a, b; c, d]`. The statistic is the odds ratio, or 0 where it is undefined.
pub(super) fn fisher([a, b, c, d]: [u64; 4], direction: Direction) -> Result<Outcome, VerifyError> {
    let total = [b, c, d]
        .iter()
        .try_fold(a, |total, n| total.checked_add(*n))
        .ok_or_else(|| invalid("table counts overflow"))?;
    let (n1, n2, k) = (a + b, c + d, a + c);
    let test = StatTest::FisherExact;
    if n1 == 0 || n2 == 0 || k == 0 || b + d == 0 {
        return Ok(Outcome::new(test, total, 0.0, 0.0));
    }
    let null = Hypergeometric { n1, n2, k };
    let ln_p = match direction {
        Direction::TwoSided => null.ln_two_sided(a),
        Direction::Greater => null.ln_upper(a),
        Direction::Less => null.ln_lower(a),
    };
    let shift = if [a, b, c, d].contains(&0) { 0.5 } else { 0.0 };
    let [fa, fb, fc, fd] = [a, b, c, d].map(|n| n as f64 + shift);
    let ln_ratio = fa.ln() + fd.ln() - fb.ln() - fc.ln();
    let margin = Z95 * (1.0 / fa + 1.0 / fb + 1.0 / fc + 1.0 / fd).sqrt();
    let ratio = if shift == 0.0 {
        // Exact products (NUM-06).
        (u128::from(a) * u128::from(d)) as f64 / (u128::from(b) * u128::from(c)) as f64
    } else {
        ln_ratio.exp()
    };
    let (rate_a, rate_b) = (a as f64 / n1 as f64, c as f64 / n2 as f64);
    let mut outcome = Outcome::new(test, total, ratio, ln_p);
    outcome.effect = effect(
        EffectKind::OddsRatio,
        ratio,
        ((ln_ratio - margin).exp(), (ln_ratio + margin).exp()),
        // Of the rates: a relative minimum effect means the same as for two proportions.
        (rate_b > 0.0).then(|| (rate_a - rate_b) / rate_b),
        None,
    );
    Ok(outcome)
}
