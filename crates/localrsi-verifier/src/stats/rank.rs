//! Rank tests: Mann-Whitney U (ST-20) and Spearman (ST-17).

use std::f64::consts::LN_2;

use localrsi_types::{error::VerifyError, verify::*};

use super::{Outcome, effect, regression::correlation_outcome};
use crate::math::{Z95, ln_normal_sf};

/// Twice the midrank of every value, in input order, and `Σ(t³ - t)` over tie groups.
pub(crate) fn midranks(values: &[f64]) -> (Vec<u64>, u128) {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_unstable_by(|i, j| values[*i].total_cmp(&values[*j]).then(i.cmp(j)));
    let mut doubled = vec![0u64; values.len()];
    let (mut start, mut ties) = (0, 0u128);
    while start < order.len() {
        let value = values[order[start]];
        let mut end = start + 1;
        // `==` puts -0.0 and 0.0 in one group; `total_cmp` keeps them adjacent.
        while end < order.len() && values[order[end]] == value {
            end += 1;
        }
        for i in &order[start..end] {
            // Ranks start + 1 ..= end, so twice their mean is start + 1 + end.
            doubled[*i] = (start + 1 + end) as u64;
        }
        let t = (end - start) as u128;
        ties += t * t * t - t;
        start = end;
    }
    (doubled, ties)
}

pub(super) fn mann_whitney(
    a: &[f64],
    b: &[f64],
    direction: Direction,
) -> Result<Outcome, VerifyError> {
    let (n1, n2) = (a.len(), b.len());
    if n1 == 0 || n2 == 0 {
        return Err(VerifyError::InsufficientData {
            test: "mann_whitney_u".to_owned(),
            needed: 1,
            found: 0,
        });
    }
    let pooled: Vec<f64> = a.iter().chain(b).copied().collect();
    let (ranks, ties) = midranks(&pooled);
    // Doubled, so that half ranks stay integers: 2 U₁ = 2 R₁ - n₁(n₁ + 1).
    let twice_rank_sum: u128 = ranks[..n1].iter().map(|r| u128::from(*r)).sum();
    let twice_u = twice_rank_sum - (n1 as u128) * (n1 as u128 + 1);
    let product = n1 as u128 * n2 as u128;
    let u1 = twice_u as f64 / 2.0;
    let exact = if ties == 0 && n1.min(n2) <= 25 {
        exact_ln_p(n1, n2, (twice_u / 2) as usize, direction)
    } else {
        None
    };
    let ln_p = exact.unwrap_or_else(|| {
        let total = (n1 + n2) as f64;
        let variance = product as f64 / 12.0
            * ((total + 1.0) - ties as f64 / (total * (total - 1.0)).max(1.0));
        if variance <= 0.0 {
            return 0.0;
        }
        let distance = u1 - product as f64 / 2.0;
        let sigma = variance.sqrt();
        match direction {
            Direction::TwoSided => (LN_2 + ln_normal_sf((distance.abs() - 0.5) / sigma)).min(0.0),
            Direction::Greater => ln_normal_sf((distance - 0.5) / sigma),
            Direction::Less => ln_normal_sf((-distance - 0.5) / sigma),
        }
    });
    let mut outcome = Outcome::new(StatTest::MannWhitneyU, (n1 + n2) as u64, u1, ln_p);
    outcome.effect = rank_biserial(a, b, &ranks, u1 / product as f64);
    Ok(outcome)
}

/// Exact null distribution of U, or `None` if it needs more than 8 MB.
///
/// The counts are the coefficients of `Π (1 - q^(n+i)) / (1 - q^i)`, computed modulo a power of
/// two above `C(m+n, m)`. They are therefore exact integers, also where they exceed `f64`.
fn exact_ln_p(n1: usize, n2: usize, u: usize, direction: Direction) -> Option<f64> {
    const MAX_WORDS: usize = 1 << 20;
    let (m, n) = (n1.min(n2), n1.max(n2));
    let product = m.checked_mul(n)?;
    let half = product / 2;
    let bits: f64 = (1..=m).map(|i| ((n + i) as f64 / i as f64).log2()).sum();
    let limbs = (bits + 2.0) as usize / 64 + 1;
    if (half + 1).checked_mul(limbs)? > MAX_WORDS {
        return None;
    }
    let mut counts = vec![0u64; (half + 1) * limbs];
    counts[0] = 1;
    for i in 1..=m {
        for u in (n + i..=half).rev() {
            let (low, high) = counts.split_at_mut(u * limbs);
            let from = (u - n - i) * limbs;
            wrapping_sub(&mut high[..limbs], &low[from..from + limbs]);
        }
        for u in i..=half {
            let (low, high) = counts.split_at_mut(u * limbs);
            let from = (u - i) * limbs;
            wrapping_add(&mut high[..limbs], &low[from..from + limbs]);
        }
    }
    // Σ counts[0..=last]
    let cumulative = |last: usize| {
        let mut total = vec![0u64; limbs];
        for count in counts.chunks_exact(limbs).take(last + 1) {
            wrapping_add(&mut total, count);
        }
        total
    };
    let mut all = cumulative(half);
    let below = all.clone();
    wrapping_add(&mut all, &below);
    if product.is_multiple_of(2) {
        wrapping_sub(&mut all, &counts[half * limbs..]);
    }
    let ln_all = ln_wide(&all);
    // P(U <= x), for any x.
    let lower = |x: usize| {
        if x >= product {
            return 0.0;
        }
        if x <= half {
            return ln_wide(&cumulative(x)) - ln_all;
        }
        let mut rest = all.clone();
        wrapping_sub(&mut rest, &cumulative(product - x - 1));
        ln_wide(&rest) - ln_all
    };
    Some(match direction {
        Direction::TwoSided => (LN_2 + lower(u.min(product - u))).min(0.0),
        Direction::Less => lower(u),
        // The distribution is symmetric about mn / 2.
        Direction::Greater => lower(product - u),
    })
}

fn wrapping_add(to: &mut [u64], from: &[u64]) {
    let mut carry = false;
    for (t, f) in to.iter_mut().zip(from) {
        let (x, over) = t.overflowing_add(*f);
        let (x, more) = x.overflowing_add(u64::from(carry));
        (*t, carry) = (x, over | more);
    }
}

fn wrapping_sub(to: &mut [u64], from: &[u64]) {
    let mut borrow = false;
    for (t, f) in to.iter_mut().zip(from) {
        let (x, under) = t.overflowing_sub(*f);
        let (x, more) = x.overflowing_sub(u64::from(borrow));
        (*t, borrow) = (x, under | more);
    }
}

fn ln_wide(limbs: &[u64]) -> f64 {
    let Some(top) = limbs.iter().rposition(|limb| *limb != 0) else {
        return f64::NEG_INFINITY;
    };
    let below = if top > 0 { limbs[top - 1] } else { 0 };
    let head = limbs[top] as f64 + below as f64 / 2f64.powi(64);
    head.ln() + 64.0 * top as f64 * LN_2
}

/// `2 AUC - 1` with DeLong's variance and an interval on the logit scale.
fn rank_biserial(a: &[f64], b: &[f64], ranks: &[u64], auc: f64) -> Option<Effect> {
    let (n1, n2) = (a.len() as f64, b.len() as f64);
    let placements = |own: &[f64], ranks: &[u64], others: f64| {
        let (within, _) = midranks(own);
        let share: Vec<f64> = ranks
            .iter()
            .zip(&within)
            .map(|(pooled, own)| (pooled - own) as f64 / 2.0 / others)
            .collect();
        crate::math::mean_variance(&share).1 / own.len() as f64
    };
    let mut variance = placements(a, &ranks[..a.len()], n2) + placements(b, &ranks[a.len()..], n1);
    let edge = 1.0 / (2.0 * n1 * n2);
    let centre = auc.clamp(edge, 1.0 - edge);
    if variance <= 0.0 {
        // Complete separation: Hanley and McNeil's variance at the last resolvable AUC.
        let (q1, q2) = (
            centre / (2.0 - centre),
            2.0 * centre * centre / (1.0 + centre),
        );
        let square = centre * centre;
        variance =
            (centre * (1.0 - centre) + (n1 - 1.0) * (q1 - square) + (n2 - 1.0) * (q2 - square))
                / (n1 * n2);
    }
    let logit = (centre / (1.0 - centre)).ln();
    let margin = Z95 * variance.max(0.0).sqrt() / (centre * (1.0 - centre));
    let back = |x: f64| 1.0 / (1.0 + (-x).exp());
    let scaled = |auc: f64| 2.0 * auc - 1.0;
    effect(
        EffectKind::RankBiserial,
        scaled(auc),
        (
            scaled(back(logit - margin).min(auc)),
            scaled(back(logit + margin).max(auc)),
        ),
        None,
        None,
    )
}

/// ST-17. Exact permutation distribution up to 9 pairs, t approximation above.
pub(super) fn spearman(x: &[f64], y: &[f64], direction: Direction) -> Result<Outcome, VerifyError> {
    let (rx, ry) = (midranks(x).0, midranks(y).0);
    let as_f64 = |ranks: &[u64]| ranks.iter().map(|r| *r as f64).collect::<Vec<f64>>();
    let mut outcome = correlation_outcome(
        StatTest::Spearman,
        EffectKind::SpearmanRho,
        &as_f64(&rx),
        &as_f64(&ry),
        direction,
    )?;
    if x.len() <= 9 {
        outcome.ln_p = exact_spearman(&rx, &ry, direction);
        outcome.df = None;
    }
    Ok(outcome)
}

/// Compares `n Σ x y - Σx Σy` in integers over all `n!` orders (Heap's algorithm).
fn exact_spearman(x: &[u64], y: &[u64], direction: Direction) -> f64 {
    let n = x.len();
    let signed = |v: &[u64]| v.iter().map(|v| *v as i64).collect::<Vec<i64>>();
    let (x, mut y) = (signed(x), signed(y));
    let centre = x.iter().sum::<i64>() * y.iter().sum::<i64>();
    let mut products: i64 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
    let observed = products * n as i64 - centre;
    let (mut hits, mut orders) = (0u32, 0u32);
    let mut count = |products: i64| {
        let value = products * n as i64 - centre;
        orders += 1;
        hits += u32::from(match direction {
            Direction::TwoSided => value.abs() >= observed.abs(),
            Direction::Greater => value >= observed,
            Direction::Less => value <= observed,
        });
    };
    count(products);
    let mut stack = vec![0usize; n];
    let mut i = 1;
    while i < n {
        if stack[i] < i {
            let j = if i % 2 == 0 { 0 } else { stack[i] };
            products += (x[i] - x[j]) * (y[j] - y[i]);
            y.swap(i, j);
            count(products);
            stack[i] += 1;
            i = 1;
        } else {
            stack[i] = 0;
            i += 1;
        }
    }
    (f64::from(hits) / f64::from(orders)).ln()
}

/// Area under the ROC curve of `score` for the rows where `positive` holds.
#[cfg(test)]
pub(crate) fn auc(score: &[f64], positive: &[bool]) -> f64 {
    let (ranks, _) = midranks(score);
    let n1 = positive.iter().filter(|p| **p).count() as f64;
    let n2 = positive.len() as f64 - n1;
    let ranked = crate::math::sum(
        ranks
            .iter()
            .zip(positive)
            .filter(|(_, p)| **p)
            .map(|(r, _)| *r as f64 / 2.0),
    );
    (ranked - n1 * (n1 + 1.0) / 2.0) / (n1 * n2)
}
