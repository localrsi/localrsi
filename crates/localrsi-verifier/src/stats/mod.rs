//! The test library of `05` section 2, behind [`run`].
//!
//! Nothing here is public that yields a p-value: `Verifier::test` with a `Registration` is the
//! only way to one (MT-03).

mod groups;
mod rank;
mod regression;
mod resample;
mod summary;

use localrsi_types::{
    error::VerifyError,
    id::{ContentHash, HypothesisId},
    num::FiniteF64,
    verify::*,
};

pub(crate) use groups::{Arm, Welch, cramers_v, welch};
pub(crate) use resample::{Losses, MAX_RESAMPLES, MIN_BLOCKS, skill_test};
pub(crate) use summary::MAX_ROWS_PER_ENTITY;
pub use summary::{check_independence, gini, required_resamples, wilson_interval};

use crate::math::{finite, invalid, p_from_ln};

/// What a test computes, before it becomes a [`TestResult`].
#[derive(Debug, Clone)]
pub(crate) struct Outcome {
    pub(crate) test: StatTest,
    pub(crate) n: u64,
    pub(crate) statistic: f64,
    pub(crate) df: Option<f64>,
    /// Natural logarithm of the p-value in the claim's direction.
    pub(crate) ln_p: f64,
    pub(crate) effect: Option<Effect>,
    pub(crate) warnings: Vec<TestWarning>,
}

impl Outcome {
    fn new(test: StatTest, n: u64, statistic: f64, ln_p: f64) -> Self {
        Self {
            test,
            n,
            statistic,
            df: None,
            ln_p,
            effect: None,
            warnings: Vec::new(),
        }
    }
}

/// `None` if a bound or the value is out of range, which only inputs near `f64::MAX` reach.
pub(crate) fn effect(
    kind: EffectKind,
    value: f64,
    (low, high): (f64, f64),
    relative: Option<f64>,
    standardized: Option<f64>,
) -> Option<Effect> {
    let optional = |v: Option<f64>| v.and_then(|v| FiniteF64::new(v).ok());
    Some(Effect {
        kind,
        value: FiniteF64::new(value).ok()?,
        ci95_low: FiniteF64::new(low).ok()?,
        ci95_high: FiniteF64::new(high).ok()?,
        relative: optional(relative),
        standardized: optional(standardized),
    })
}

/// `ln p` in the direction of the claim, from a symmetric two-sided `ln p` and the sign of the
/// statistic.
pub(crate) fn directed(ln_two_sided: f64, sign: f64, direction: Direction) -> f64 {
    let agrees = match direction {
        Direction::TwoSided => return ln_two_sided,
        Direction::Greater => sign >= 0.0,
        Direction::Less => sign <= 0.0,
    };
    let half = ln_two_sided - std::f64::consts::LN_2;
    if agrees {
        half
    } else {
        // At least one half, so nothing small is lost.
        crate::math::ln_one_minus_exp(half)
    }
}

pub(crate) fn plain(values: &[FiniteF64]) -> Vec<f64> {
    values.iter().map(|v| v.get()).collect()
}

fn sorted(values: &[FiniteF64]) -> Vec<f64> {
    let mut values = plain(values);
    values.sort_unstable_by(f64::total_cmp);
    values
}

/// Fewest rows of a correlation or regression claim (P2-M5). Three points on a line give a
/// p-value of `1e-301`, which would rank first in any screen.
pub(crate) const MIN_REGRESSION_ROWS: u64 = 10;

/// P2-M5. A claim about a correlation or a slope needs [`MIN_REGRESSION_ROWS`]. A perfect fit is a
/// column compared with a copy of itself or a few points on a line, not evidence: it keeps its
/// warning and gets `p = 1`, so it can never be supported or certified.
fn regression_claim(mut outcome: Outcome) -> Result<Outcome, VerifyError> {
    if !matches!(
        outcome.test,
        StatTest::Pearson | StatTest::Spearman | StatTest::OlsSlope
    ) {
        return Ok(outcome);
    }
    if outcome.n < MIN_REGRESSION_ROWS {
        return Err(VerifyError::InsufficientData {
            test: format!("{:?}", outcome.test),
            needed: MIN_REGRESSION_ROWS,
            found: outcome.n,
        });
    }
    if outcome.warnings.contains(&TestWarning::PerfectCorrelation) {
        outcome.ln_p = 0.0;
    }
    Ok(outcome)
}

/// Runs the claim's frozen test. Rows are sorted first, so their order never matters (NUM-05).
/// Correlations and slopes also pass [`regression_claim`].
pub(crate) fn run(
    hypothesis: HypothesisId,
    test: StatTest,
    direction: Direction,
    sample: &TestSample,
) -> Result<TestResult, VerifyError> {
    let outcome = regression_claim(compute(hypothesis, test, direction, sample)?)?;
    finish(outcome, direction, sample)
}

/// The test alone, without the rules for claims: the reference vectors of `05` section 2.
#[cfg(test)]
pub(crate) fn run_reference(
    hypothesis: HypothesisId,
    test: StatTest,
    direction: Direction,
    sample: &TestSample,
) -> Result<TestResult, VerifyError> {
    finish(
        compute(hypothesis, test, direction, sample)?,
        direction,
        sample,
    )
}

fn compute(
    hypothesis: HypothesisId,
    test: StatTest,
    direction: Direction,
    sample: &TestSample,
) -> Result<Outcome, VerifyError> {
    use StatTest as T;
    use TestSample as S;
    let outcome = match (test, sample) {
        (T::WelchT, S::Moments { a, b }) => {
            groups::welch_test(Arm::from(*a), Arm::from(*b), direction)?
        }
        (T::WelchT, S::Values { a, b }) => {
            let (a, b) = (sorted(a), sorted(b));
            groups::welch_values(&a, &b, direction)?
        }
        (T::TwoProportionZ, S::Counts { a, b }) => groups::two_proportions(*a, *b, direction)?,
        (T::FisherExact, S::Counts { a, b }) => {
            groups::check_counts(*a, *b)?;
            groups::fisher([a.1, a.0 - a.1, b.1, b.0 - b.1], direction)?
        }
        (T::ChiSquare | T::FisherExact, S::Contingency { rows, cols, counts }) => {
            let table = groups::Table::new(*rows, *cols, counts)?;
            if test == T::FisherExact {
                groups::fisher(table.two_by_two()?, direction)?
            } else {
                groups::chi_square(&table, direction, hypothesis)?
            }
        }
        (T::MannWhitneyU, S::Values { a, b }) => {
            rank::mann_whitney(&sorted(a), &sorted(b), direction)?
        }
        (T::Permutation { resamples, seed }, S::Values { a, b }) => resample::permutation(
            &sorted(a),
            &sorted(b),
            direction,
            resamples,
            seed,
            hypothesis,
        )?,
        (T::Pearson | T::Spearman, S::Pairs { x, y }) => {
            if x.len() != y.len() {
                return Err(invalid("pairs have different lengths"));
            }
            let mut pairs: Vec<(f64, f64)> =
                x.iter().zip(y).map(|(x, y)| (x.get(), y.get())).collect();
            pairs.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.total_cmp(&q.1)));
            let (x, y): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
            if test == T::Pearson {
                regression::pearson_test(&x, &y, direction)?
            } else {
                rank::spearman(&x, &y, direction)?
            }
        }
        (T::OlsSlope, S::Design { y, regressors }) => {
            regression::ols_test(&plain(y), regressors, direction)?
        }
        (
            T::PairedSkill { resamples, seed },
            S::PairedLosses {
                block,
                outcome,
                prediction,
            },
        ) => {
            let losses =
                crate::falsify::forecast_losses(block, &plain(outcome), &plain(prediction))?;
            resample::skill_test(&losses, direction, resamples, seed, hypothesis)?
        }
        _ => return Err(invalid("the sample does not have the shape of the test")),
    };
    Ok(outcome)
}

fn finish(
    outcome: Outcome,
    direction: Direction,
    sample: &TestSample,
) -> Result<TestResult, VerifyError> {
    Ok(TestResult {
        test: outcome.test,
        direction,
        n: outcome.n,
        // Nulls are dropped while a query result is read as a sample; none can reach this type.
        nulls_dropped: 0,
        statistic: finite(outcome.statistic)?,
        df: outcome.df.map(finite).transpose()?,
        p: p_from_ln(outcome.ln_p)?,
        effect: outcome.effect,
        warnings: outcome.warnings,
        input_hash: input_hash(sample),
    })
}

/// Independent of row order, like the test itself.
fn input_hash(sample: &TestSample) -> ContentHash {
    fn bits(values: &[f64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn rows(mut rows: Vec<Vec<u8>>) -> Vec<u8> {
        rows.sort_unstable();
        rows.concat()
    }
    let (shape, parts): (&str, Vec<Vec<u8>>) = match sample {
        TestSample::Moments { a, b } => (
            "moments",
            [a, b]
                .iter()
                .map(|m| {
                    let mut part = m.n.to_le_bytes().to_vec();
                    part.extend(bits(&[m.mean.get(), m.variance.get()]));
                    part
                })
                .collect(),
        ),
        TestSample::Counts { a, b } => (
            "counts",
            [a, b]
                .iter()
                .map(|(n, k)| [n.to_le_bytes(), k.to_le_bytes()].concat())
                .collect(),
        ),
        TestSample::Contingency { rows, cols, counts } => (
            "contingency",
            vec![
                rows.to_le_bytes().to_vec(),
                cols.to_le_bytes().to_vec(),
                counts.iter().flat_map(|n| n.to_le_bytes()).collect(),
            ],
        ),
        TestSample::Values { a, b } => ("values", vec![bits(&sorted(a)), bits(&sorted(b))]),
        TestSample::Pairs { x, y } => (
            "pairs",
            vec![rows(
                x.iter()
                    .zip(y)
                    .map(|(x, y)| bits(&[x.get(), y.get()]))
                    .collect(),
            )],
        ),
        TestSample::Design { y, regressors } => (
            "design",
            vec![rows(
                (0..y.len())
                    .map(|i| {
                        let mut row = bits(&[y[i].get()]);
                        for column in regressors {
                            row.extend(bits(&[column.get(i).map_or(0.0, |v| v.get())]));
                        }
                        row
                    })
                    .collect(),
            )],
        ),
        TestSample::PairedLosses {
            block,
            outcome,
            prediction,
        } => (
            "paired_losses",
            vec![rows(
                block
                    .iter()
                    .zip(outcome)
                    .zip(prediction)
                    .map(|((block, m), b)| {
                        // The length first, so that no label can stand for a part of a number.
                        let mut row = (block.len() as u64).to_le_bytes().to_vec();
                        row.extend(block.as_bytes());
                        row.extend(bits(&[m.get(), b.get()]));
                        row
                    })
                    .collect(),
            )],
        ),
    };
    let mut slices: Vec<&[u8]> = vec![shape.as_bytes()];
    slices.extend(parts.iter().map(Vec::as_slice));
    ContentHash::of_parts("localrsi.test_input.v1", &slices)
}

#[cfg(test)]
mod tests;
