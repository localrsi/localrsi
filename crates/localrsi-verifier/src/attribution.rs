//! Mix and rate (AT-01), Shapley values (AT-02) and the ranking of dimensions (AT-03).

use std::collections::BTreeSet;

use localrsi_types::{
    error::VerifyError,
    num::{ExactDecimal, FiniteF64},
    verify::{MixRateAttribution, SegmentEffect, SegmentTotals},
};

use crate::{
    exact::nearest,
    math::{Random, finite, invalid, mean_variance, sum},
};

fn undefined(driver: impl Into<String>) -> VerifyError {
    VerifyError::UndefinedAttribution {
        driver: driver.into(),
    }
}

/// The midpoint form. It has no interaction term, because half of it goes to each side.
pub(crate) fn mix_rate(segments: &[SegmentTotals]) -> Result<MixRateAttribution, VerifyError> {
    let names: BTreeSet<&str> = segments.iter().map(|s| s.segment.as_str()).collect();
    if names.len() != segments.len() {
        return Err(invalid("a segment is listed twice"));
    }
    let number = |value: ExactDecimal| finite(nearest(value)).map(FiniteF64::get);
    // (n0, d0, n1, d1)
    let mut totals = Vec::with_capacity(segments.len());
    for s in segments {
        let row = [
            number(s.numerator_before)?,
            number(s.denominator_before)?,
            number(s.numerator_after)?,
            number(s.denominator_after)?,
        ];
        if row[1] < 0.0 || row[3] < 0.0 {
            return Err(invalid("a denominator is negative"));
        }
        totals.push(row);
    }
    let column = |i: usize| sum(totals.iter().map(|row| row[i]));
    let (d0, d1) = (column(1), column(3));
    if d0 <= 0.0 {
        return Err(undefined("denominator before"));
    }
    if d1 <= 0.0 {
        return Err(undefined("denominator after"));
    }
    let (before, after) = (column(0) / d0, column(2) / d1);
    let middle = f64::midpoint(before, after);
    let mut effects = Vec::with_capacity(segments.len());
    for (segment, [n0, den0, n1, den1]) in segments.iter().zip(&totals) {
        let rate = |n: f64, d: f64| match (n == 0.0, d == 0.0) {
            (_, false) => Ok(Some(n / d)),
            (true, true) => Ok(None),
            (false, true) => Err(undefined(segment.segment.clone())),
        };
        let (r0, r1) = match (rate(*n0, *den0)?, rate(*n1, *den1)?) {
            (Some(r0), Some(r1)) => (r0, r1),
            // The segment appears or vanishes: all of its change is mix.
            (Some(r), None) | (None, Some(r)) => (r, r),
            (None, None) => (middle, middle),
        };
        let (w0, w1) = (den0 / d0, den1 / d1);
        effects.push(SegmentEffect {
            segment: segment.segment.clone(),
            mix: finite((w1 - w0) * (f64::midpoint(r0, r1) - middle))?,
            rate: finite(f64::midpoint(w0, w1) * (r1 - r0))?,
        });
    }
    let mix = sum(effects.iter().map(|e| e.mix.get()));
    let rate = sum(effects.iter().map(|e| e.rate.get()));
    let change = after - before;
    let tolerance = 1e-9 * change.abs().max(before.abs()).max(1e-12);
    if (change - mix - rate).abs() > tolerance {
        return Err(VerifyError::TooLarge {
            reason: "segments cancel beyond double precision".to_owned(),
        });
    }
    Ok(MixRateAttribution {
        before: finite(before)?,
        after: finite(after)?,
        mix: finite(mix)?,
        rate: finite(rate)?,
        segments: effects,
    })
}

/// Splits the change of an additive metric `Y = N * R` into `(volume, rate)`. Apply
/// `Analytics::mix_rate` to the rate part.
pub fn volume_and_rate(
    volume: (FiniteF64, FiniteF64),
    rate: (FiniteF64, FiniteF64),
) -> Result<(FiniteF64, FiniteF64), VerifyError> {
    let ((n0, n1), (r0, r1)) = (
        (volume.0.get(), volume.1.get()),
        (rate.0.get(), rate.1.get()),
    );
    Ok((
        finite((n1 - n0) * f64::midpoint(r0, r1))?,
        finite(f64::midpoint(n0, n1) * (r1 - r0))?,
    ))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShapleyAttribution {
    pub contributions: Vec<FiniteF64>,
    /// `None` when enumerated exactly. Otherwise the largest standard error of a contribution.
    pub standard_error: Option<FiniteF64>,
}

/// AT-02. Exact for up to 12 drivers, seeded antithetic sampling above that.
///
/// `metric` gets one value per driver. If it is not finite for some mix of `before` and `after`,
/// the attribution is undefined; it is never patched.
pub fn shapley(
    metric: &(dyn Fn(&[f64]) -> f64 + Sync),
    before: &[FiniteF64],
    after: &[FiniteF64],
    seed: u64,
) -> Result<ShapleyAttribution, VerifyError> {
    const EXACT: usize = 12;
    let n = before.len();
    if n == 0 || n != after.len() {
        return Err(invalid("drivers need one value before and one after"));
    }
    let evaluate = |inputs: &[f64], driver: usize| {
        let value = metric(inputs);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(undefined(format!("driver {driver}")))
        }
    };
    let start: Vec<f64> = before.iter().map(|v| v.get()).collect();
    if n > EXACT {
        return sampled(&evaluate, &start, after, seed);
    }
    // Bit j of the index: driver j is at its later value.
    let mut values = Vec::with_capacity(1 << n);
    let mut inputs = start.clone();
    for subset in 0usize..1 << n {
        for (j, input) in inputs.iter_mut().enumerate() {
            *input = if subset >> j & 1 == 1 {
                after[j].get()
            } else {
                start[j]
            };
        }
        values.push(evaluate(&inputs, subset.trailing_zeros() as usize % n)?);
    }
    // |S|! (n - |S| - 1)! / n! = 1 / (n C(n - 1, |S|))
    let mut weights = vec![1.0 / n as f64; n];
    for s in 1..n {
        weights[s] = weights[s - 1] * s as f64 / (n - s) as f64;
    }
    let contributions = (0..n)
        .map(|j| {
            finite(sum((0usize..1 << n)
                .filter(|subset| subset >> j & 1 == 0)
                .map(|subset| {
                    weights[subset.count_ones() as usize]
                        * (values[subset | 1 << j] - values[subset])
                })))
        })
        .collect::<Result<_, _>>()?;
    Ok(ShapleyAttribution {
        contributions,
        standard_error: None,
    })
}

/// The metric at some inputs. The number is the input that changed last, for error messages.
type Evaluate<'a> = dyn Fn(&[f64], usize) -> Result<f64, VerifyError> + 'a;

/// 1,000 random orders and their reverses. Each order telescopes, so the sum stays exact.
fn sampled(
    evaluate: &Evaluate<'_>,
    before: &[f64],
    after: &[FiniteF64],
    seed: u64,
) -> Result<ShapleyAttribution, VerifyError> {
    const PAIRS: usize = 1_000;
    let n = before.len();
    let mut random = Random::new("localrsi.shapley.v1", &[&seed.to_le_bytes()]);
    let mut order: Vec<usize> = (0..n).collect();
    let mut pairs = vec![Vec::with_capacity(PAIRS); n];
    let base = evaluate(before, 0)?;
    for _ in 0..PAIRS {
        random.shuffle(&mut order);
        let mut gains = vec![0.0; n];
        for _ in 0..2 {
            let (mut inputs, mut last) = (before.to_vec(), base);
            for j in &order {
                inputs[*j] = after[*j].get();
                let value = evaluate(&inputs, *j)?;
                gains[*j] += (value - last) / 2.0;
                last = value;
            }
            order.reverse();
        }
        for (gains, gain) in pairs.iter_mut().zip(gains) {
            gains.push(gain);
        }
    }
    let mut contributions = Vec::with_capacity(n);
    let mut worst = 0.0f64;
    for gains in &pairs {
        let (mean, variance) = mean_variance(gains);
        contributions.push(finite(mean)?);
        worst = worst.max((variance / PAIRS as f64).sqrt());
    }
    Ok(ShapleyAttribution {
        contributions,
        standard_error: Some(finite(worst)?),
    })
}

/// How well one dimension accounts for a change.
#[derive(Debug, Clone, PartialEq)]
pub struct DimensionRank {
    pub dimension: String,
    /// Jensen-Shannon divergence in bits between the contribution shares of both periods.
    pub divergence: FiniteF64,
    /// Fewest segments whose contributions reach 80% of the change.
    pub segments: usize,
}

/// AT-03. Best first. Leaves out dimensions that need more than 20 segments, because a dimension
/// with many values accounts for anything.
pub fn rank_dimensions(
    dimensions: &[(String, Vec<SegmentTotals>)],
) -> Result<Vec<DimensionRank>, VerifyError> {
    let mut ranks = Vec::new();
    for (dimension, segments) in dimensions {
        let shares = |pick: fn(&SegmentTotals) -> ExactDecimal| {
            let values: Vec<f64> = segments.iter().map(|s| nearest(pick(s))).collect();
            let total = sum(values.iter().copied());
            if total > 0.0 && total.is_finite() && values.iter().all(|v| *v >= 0.0) {
                Ok(values.into_iter().map(|v| v / total).collect::<Vec<f64>>())
            } else {
                Err(undefined(dimension.clone()))
            }
        };
        let (p, q) = (
            shares(|s| s.numerator_before)?,
            shares(|s| s.numerator_after)?,
        );
        let divergence = sum(p.iter().zip(&q).map(|(p, q)| {
            let middle = f64::midpoint(*p, *q);
            let term = |x: f64| {
                if x > 0.0 {
                    x * (x / middle).log2()
                } else {
                    0.0
                }
            };
            f64::midpoint(term(*p), term(*q))
        }));
        let attribution = mix_rate(segments)?;
        let change = attribution.after.get() - attribution.before.get();
        let mut gains: Vec<f64> = attribution
            .segments
            .iter()
            .map(|s| (s.mix.get() + s.rate.get()) * change.signum())
            .collect();
        gains.sort_unstable_by(|a, b| b.total_cmp(a));
        let (mut reached, mut count) = (0.0, 0);
        for gain in gains {
            if reached >= 0.8 * change.abs() * (1.0 - 1e-12) {
                break;
            }
            reached += gain;
            count += 1;
        }
        if count <= 20 {
            ranks.push(DimensionRank {
                dimension: dimension.clone(),
                divergence: finite(divergence.max(0.0))?,
                segments: count,
            });
        }
    }
    ranks.sort_by(|a, b| {
        b.divergence
            .get()
            .total_cmp(&a.divergence.get())
            .then(a.segments.cmp(&b.segments))
            .then_with(|| a.dimension.cmp(&b.dimension))
    });
    Ok(ranks)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::math::close;

    fn segment(name: &str, values: [&str; 4]) -> SegmentTotals {
        let [a, b, c, d] = values.map(|v| v.parse().unwrap());
        SegmentTotals {
            segment: name.to_owned(),
            numerator_before: a,
            denominator_before: b,
            numerator_after: c,
            denominator_after: d,
        }
    }

    fn finite_all(values: &[f64]) -> Vec<FiniteF64> {
        values.iter().map(|v| FiniteF64::new(*v).unwrap()).collect()
    }

    /// The table of AT-01.
    #[test]
    fn at_01_reference_table() {
        let result = mix_rate(&[
            segment("A", ["0.05", "0.5", "0.033", "0.3"]),
            segment("B", ["0.015", "0.3", "0.015", "0.3"]),
            segment("C", ["0.004", "0.2", "0.004", "0.4"]),
        ])
        .unwrap();
        close(result.before.get(), 0.069, 1e-14);
        close(result.after.get(), 0.052, 1e-14);
        close(result.mix.get(), -0.018, 1e-13);
        close(result.rate.get(), 0.001, 1e-12);
        close(result.segments[0].mix.get(), -0.0089, 1e-12);
        close(result.segments[0].rate.get(), 0.004, 1e-12);
        close(result.segments[2].mix.get(), -0.0091, 1e-12);
        close(result.segments[2].rate.get(), -0.003, 1e-12);
    }

    #[test]
    fn at_01_segments_that_appear_or_vanish_are_all_mix() {
        let result = mix_rate(&[
            segment("old", ["5", "50", "0", "0"]),
            segment("new", ["0", "0", "9", "30"]),
            segment("same", ["10", "50", "10", "50"]),
            segment("empty", ["0", "0", "0", "0"]),
        ])
        .unwrap();
        assert_eq!(result.rate.get(), 0.0);
        close(
            result.mix.get(),
            result.after.get() - result.before.get(),
            1e-12,
        );
        let broken = [
            segment("x", ["1", "0", "1", "1"]),
            segment("y", ["1", "1", "1", "1"]),
        ];
        assert!(matches!(
            mix_rate(&broken),
            Err(VerifyError::UndefinedAttribution { driver }) if driver == "x"
        ));
        assert!(mix_rate(&[]).is_err());
    }

    proptest! {
        /// `at_exact_sum_prop`: to 1e-9 relative error, with empty segments.
        #[test]
        fn at_exact_sum_prop(
            rows in proptest::collection::vec((0u32..1000, 0u32..1000, 0u32..1000, 0u32..1000), 1..20)
        ) {
            let mut segments: Vec<SegmentTotals> = rows
                .iter()
                .enumerate()
                .map(|(i, (n0, d0, n1, d1))| {
                    let n = |n: u32, d: u32| if d == 0 { 0 } else { n.min(d) };
                    segment(&i.to_string(), [
                        &n(*n0, *d0).to_string(), &d0.to_string(),
                        &n(*n1, *d1).to_string(), &d1.to_string(),
                    ])
                })
                .collect();
            segments.push(segment("base", ["1", "7", "2", "5"]));
            let r = mix_rate(&segments).unwrap();
            let change = r.after.get() - r.before.get();
            let error = (change - r.mix.get() - r.rate.get()).abs();
            prop_assert!(error <= 1e-9 * change.abs().max(r.before.get()));
        }

        #[test]
        fn at_shapley_sum_prop(
            pairs in proptest::collection::vec((0.1f64..10.0, 0.1f64..10.0), 1..15), seed: u64
        ) {
            let (before, after): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
            let metric = |x: &[f64]| x.iter().product::<f64>().ln() * x[0] + x.iter().sum::<f64>();
            let result =
                shapley(&metric, &finite_all(&before), &finite_all(&after), seed).unwrap();
            let total: f64 = result.contributions.iter().map(|v| v.get()).sum();
            let change = metric(&after) - metric(&before);
            prop_assert!((total - change).abs() <= 1e-9 * (1.0 + change.abs() + metric(&after).abs()));
            prop_assert_eq!(result.standard_error.is_none(), before.len() <= 12);
        }
    }

    /// Revenue = traffic * conversion * order value.
    #[test]
    fn at_02_reference_vector() {
        let result = shapley(
            &|x| x[0] * x[1] * x[2],
            &finite_all(&[1000.0, 0.04, 50.0]),
            &finite_all(&[1200.0, 0.03, 55.0]),
            0,
        )
        .unwrap();
        for (found, wanted) in
            result
                .contributions
                .iter()
                .zip([366.666_666_667, -578.333_333_333, 191.666_666_667])
        {
            close(found.get(), wanted, 1e-11);
        }
    }

    #[test]
    fn at_02_sampling_agrees_with_the_closed_form() {
        // For Σ xᵢ + x₀x₁ the interaction is shared equally.
        let metric = |x: &[f64]| x.iter().sum::<f64>() + x[0] * x[1];
        let result = shapley(&metric, &finite_all(&[0.0; 14]), &finite_all(&[1.0; 14]), 7).unwrap();
        // Antithetic pairs remove the variance of a two-way interaction.
        close(result.contributions[0].get(), 1.5, 1e-12);
        close(result.contributions[5].get(), 1.0, 1e-12);
        assert!(result.standard_error.unwrap().get() < 1e-12);
    }

    #[test]
    fn at_02_division_by_zero_is_undefined() {
        let ratio = |x: &[f64]| x[0] / x[1];
        let result = shapley(
            &ratio,
            &finite_all(&[1.0, 2.0]),
            &finite_all(&[1.0, 0.0]),
            0,
        );
        assert!(matches!(
            result,
            Err(VerifyError::UndefinedAttribution { .. })
        ));
    }

    #[test]
    fn at_03_prefers_the_dimension_that_moved() {
        let still = vec![
            segment("x", ["10", "100", "15", "100"]),
            segment("y", ["10", "100", "15", "100"]),
        ];
        let moved = vec![
            segment("a", ["10", "100", "20", "100"]),
            segment("b", ["10", "100", "10", "100"]),
        ];
        let many: Vec<SegmentTotals> = (0..60)
            .map(|i| segment(&i.to_string(), ["1", "10", "2", "10"]))
            .collect();
        let ranks = rank_dimensions(&[
            ("still".to_owned(), still),
            ("moved".to_owned(), moved),
            ("many".to_owned(), many),
        ])
        .unwrap();
        let names: Vec<&str> = ranks.iter().map(|r| r.dimension.as_str()).collect();
        assert_eq!(names, ["moved", "still"]);
        assert_eq!(ranks[0].segments, 1);
    }

    #[test]
    fn at_01_volume_split_is_exact() {
        let f = |v: f64| FiniteF64::new(v).unwrap();
        let (volume, rate) = volume_and_rate((f(100.0), f(140.0)), (f(0.5), f(0.25))).unwrap();
        assert_eq!(volume.get() + rate.get(), 140.0 * 0.25 - 100.0 * 0.5);
    }
}
