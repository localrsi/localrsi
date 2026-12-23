//! Pearson correlation (ST-16) and least squares with HC3 errors (ST-15).

use localrsi_types::{error::VerifyError, num::FiniteF64, verify::*};

use super::{Outcome, directed, effect};
use crate::math::{
    LN_P_PERFECT, Z95, invalid, ln_t_two_sided, magnitude, mean_variance, sum, t_critical95,
};

/// `r` closer to 1 than this is rounding of an exact linear relation.
const PERFECT: f64 = 1e-14;

/// Correlation from centered, scaled sums. `None` if a side is constant.
pub(crate) fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let centered = |values: &[f64]| {
        let scale = magnitude(values.iter().copied());
        let scaled: Vec<f64> = values.iter().map(|v| v / scale).collect();
        let (mean, variance) = mean_variance(&scaled);
        let norm = (variance * (values.len() as f64 - 1.0)).sqrt();
        (norm > 0.0).then(|| {
            scaled
                .iter()
                .map(|v| (v - mean) / norm)
                .collect::<Vec<f64>>()
        })
    };
    let (x, y) = (centered(x)?, centered(y)?);
    Some(sum(x.iter().zip(&y).map(|(x, y)| x * y)).clamp(-1.0, 1.0))
}

pub(super) fn pearson_test(
    x: &[f64],
    y: &[f64],
    direction: Direction,
) -> Result<Outcome, VerifyError> {
    correlation_outcome(StatTest::Pearson, EffectKind::PearsonR, x, y, direction)
}

pub(super) fn correlation_outcome(
    test: StatTest,
    kind: EffectKind,
    x: &[f64],
    y: &[f64],
    direction: Direction,
) -> Result<Outcome, VerifyError> {
    let n = x.len();
    if n < 3 {
        return Err(VerifyError::InsufficientData {
            test: "correlation".to_owned(),
            needed: 3,
            found: n as u64,
        });
    }
    let r = pearson(x, y).ok_or(VerifyError::DegenerateVariance)?;
    let df = n as f64 - 2.0;
    let perfect = 1.0 - r.abs() <= PERFECT;
    let ln_two_sided = if perfect {
        LN_P_PERFECT
    } else {
        // The factored form keeps its precision near |r| = 1.
        ln_t_two_sided(r * (df / ((1.0 - r) * (1.0 + r))).sqrt(), df)
    };
    let mut outcome = Outcome::new(test, n as u64, r, directed(ln_two_sided, r, direction));
    outcome.df = Some(df);
    let interval = if perfect {
        (r, r)
    } else if n < 4 {
        (-1.0, 1.0)
    } else {
        // Bonett and Wright's variance for ranks.
        let excess = if test == StatTest::Spearman {
            1.0 + r * r / 2.0
        } else {
            1.0
        };
        let (z, margin) = (r.atanh(), Z95 * (excess / (n as f64 - 3.0)).sqrt());
        ((z - margin).tanh(), (z + margin).tanh())
    };
    outcome.effect = effect(kind, r, interval, None, None);
    if perfect {
        outcome.warnings.push(TestWarning::PerfectCorrelation);
    }
    Ok(outcome)
}

/// Least squares with an intercept.
#[derive(Debug, Clone)]
pub(super) struct Fit {
    /// Slopes in the units of the input, without the intercept.
    pub(super) slopes: Vec<f64>,
    pub(super) classical: Vec<f64>,
    /// `None` if an observation has leverage 1.
    pub(super) hc3: Option<Vec<f64>>,
    pub(super) df: f64,
    pub(super) r_squared: f64,
}

/// Householder QR with column pivoting on centered, scaled columns. `XᵀX` is never formed.
pub(super) fn least_squares(y: &[f64], columns: &[Vec<f64>]) -> Result<Fit, VerifyError> {
    let (n, k) = (y.len(), columns.len());
    if n <= k + 1 {
        return Err(VerifyError::InsufficientData {
            test: "ols".to_owned(),
            needed: k as u64 + 2,
            found: n as u64,
        });
    }
    let standardize = |values: &[f64]| {
        let scale = magnitude(values.iter().copied());
        let scaled: Vec<f64> = values.iter().map(|v| v / scale).collect();
        let (mean, variance) = mean_variance(&scaled);
        let norm = (variance * (n as f64 - 1.0)).sqrt();
        (
            scaled
                .iter()
                .map(|v| if norm > 0.0 { (v - mean) / norm } else { 0.0 })
                .collect::<Vec<f64>>(),
            norm * scale,
        )
    };
    let (mut rhs, y_norm) = standardize(y);
    let (mut a, norms): (Vec<Vec<f64>>, Vec<f64>) = columns.iter().map(|c| standardize(c)).unzip();
    let singular = || invalid("regressors are constant or linearly dependent");
    if norms.contains(&0.0) {
        return Err(singular());
    }
    let mut order: Vec<usize> = (0..k).collect();
    let mut reflectors: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut diagonal = vec![0.0_f64; k];
    for step in 0..k {
        let tail = |c: &Vec<f64>| sum(c[step..].iter().map(|v| v * v));
        let pivot = (step..k)
            .max_by(|i, j| tail(&a[*i]).total_cmp(&tail(&a[*j])).then(j.cmp(i)))
            .unwrap_or(step);
        a.swap(step, pivot);
        order.swap(step, pivot);
        let norm = tail(&a[step]).sqrt();
        // Columns have norm 1, and the first pivot is the largest.
        if norm < 1e-10 * diagonal[0].abs().max(if step == 0 { 1.0 } else { 0.0 }) {
            return Err(singular());
        }
        let mut v = a[step][step..].to_vec();
        let alpha = if v[0] > 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let length = sum(v.iter().map(|x| x * x)).sqrt();
        v.iter_mut().for_each(|x| *x /= length);
        let reflect = |c: &mut [f64]| {
            let dot = 2.0 * sum(v.iter().zip(&*c).map(|(v, c)| v * c));
            c.iter_mut().zip(&v).for_each(|(c, v)| *c -= dot * v);
        };
        for column in &mut a[step + 1..] {
            reflect(&mut column[step..]);
        }
        reflect(&mut rhs[step..]);
        diagonal[step] = alpha;
        reflectors.push(v);
    }
    // R b = (Qᵀ y)[..k]; column j of `a` holds R[..j, j] above the diagonal.
    let back_substitute = |rhs: &[f64]| {
        let mut b = vec![0.0; k];
        for i in (0..k).rev() {
            let known = sum((i + 1..k).map(|j| a[j][i] * b[j]));
            b[i] = (rhs[i] - known) / diagonal[i];
        }
        b
    };
    let solution = back_substitute(&rhs[..k]);
    let mut residuals = rhs;
    residuals[..k].fill(0.0);
    let apply_q = |c: &mut [f64]| {
        for (step, v) in reflectors.iter().enumerate().rev() {
            let c = &mut c[step..];
            let dot = 2.0 * sum(v.iter().zip(&*c).map(|(v, c)| v * c));
            c.iter_mut().zip(v).for_each(|(c, v)| *c -= dot * v);
        }
    };
    apply_q(&mut residuals);
    let thin: Vec<Vec<f64>> = (0..k)
        .map(|j| {
            let mut q = vec![0.0; n];
            q[j] = 1.0;
            apply_q(&mut q);
            q
        })
        .collect();
    let rows = n as f64;
    let df = rows - k as f64 - 1.0;
    let squares = sum(residuals.iter().map(|e| e * e));
    let leverage: Vec<f64> = (0..n)
        .map(|i| 1.0 / rows + sum(thin.iter().map(|q| q[i] * q[i])))
        .collect();
    let defined = leverage.iter().all(|h| *h <= 1.0 - 1e-10);
    let mut slopes = vec![0.0; k];
    let (mut classical, mut robust) = (vec![0.0; k], vec![0.0; k]);
    for j in 0..k {
        // Row of (XᵀX)⁻¹Xᵀ for this coefficient: Q R⁻ᵀ e_j. Forward substitution in Rᵀ.
        let mut w = vec![0.0; k];
        for i in j..k {
            let known = sum((j..i).map(|l| a[i][l] * w[l]));
            let target = if i == j { 1.0 } else { 0.0 };
            w[i] = (target - known) / diagonal[i];
        }
        let unit = y_norm / norms[order[j]];
        slopes[order[j]] = solution[j] * unit;
        classical[order[j]] = (squares / df * sum(w.iter().map(|w| w * w))).sqrt() * unit;
        robust[order[j]] = sum((0..n).map(|i| {
            let weight = sum(w.iter().zip(&thin).map(|(w, q)| w * q[i]));
            (weight * residuals[i] / (1.0 - leverage[i])).powi(2)
        }))
        .sqrt()
            * unit;
    }
    Ok(Fit {
        slopes,
        classical,
        hc3: defined.then_some(robust),
        df,
        r_squared: if y_norm > 0.0 {
            (1.0 - squares).clamp(0.0, 1.0)
        } else {
            0.0
        },
    })
}

/// A robust error this many times smaller than the classical one says that the rows that decide
/// the slope have no scatter of their own.
const NEGLIGIBLE_ERROR: f64 = 0.01;

/// Slope of the first regressor. Without an error of the slope there is no test of it: HC3 is 0
/// if every row that pulls on the slope lies on the line, however the others scatter (P2-M5).
pub(super) fn ols_test(
    y: &[f64],
    regressors: &[Vec<FiniteF64>],
    direction: Direction,
) -> Result<Outcome, VerifyError> {
    if regressors.is_empty() || regressors.len() > 32 {
        return Err(invalid("a design needs 1 to 32 regressors"));
    }
    if regressors.iter().any(|c| c.len() != y.len()) {
        return Err(invalid("design columns have different lengths"));
    }
    // One stable order for every sum (NUM-05).
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_unstable_by(|i, j| {
        let by_y = y[*i].total_cmp(&y[*j]);
        regressors.iter().fold(by_y, |by, c| {
            by.then_with(|| c[*i].get().total_cmp(&c[*j].get()))
        })
    });
    let y: Vec<f64> = order.iter().map(|i| y[*i]).collect();
    let columns: Vec<Vec<f64>> = regressors
        .iter()
        .map(|c| order.iter().map(|i| c[*i].get()).collect())
        .collect();
    let fit = least_squares(&y, &columns)?;
    let slope = fit.slopes[0];
    let error = fit.hc3.as_ref().unwrap_or(&fit.classical)[0];
    let perfect = 1.0 - fit.r_squared <= PERFECT;
    let scatter = fit.classical[0];
    if !perfect && scatter > 0.0 && (!error.is_finite() || error <= NEGLIGIBLE_ERROR * scatter) {
        return Err(VerifyError::DegenerateVariance);
    }
    let (t, ln_two_sided) = if perfect || error == 0.0 {
        if slope == 0.0 {
            (0.0, 0.0)
        } else {
            (f64::MAX.copysign(slope), LN_P_PERFECT)
        }
    } else {
        (slope / error, ln_t_two_sided(slope / error, fit.df))
    };
    let mut outcome = Outcome::new(
        StatTest::OlsSlope,
        y.len() as u64,
        t,
        directed(ln_two_sided, slope, direction),
    );
    outcome.df = Some(fit.df);
    let margin = t_critical95(fit.df) * error;
    outcome.effect = effect(
        EffectKind::Slope,
        slope,
        (slope - margin, slope + margin),
        None,
        None,
    );
    if perfect && slope != 0.0 {
        outcome.warnings.push(TestWarning::PerfectCorrelation);
    }
    if fit.hc3.is_none() {
        outcome.warnings.push(TestWarning::ClassicalErrors);
    }
    Ok(outcome)
}
