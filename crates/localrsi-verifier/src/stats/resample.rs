//! Permutation test (ST-18) and the sign-flip test over blocks for predictive skill (FB-4, ST-21).

use std::collections::BTreeMap;

use localrsi_types::{error::VerifyError, id::HypothesisId, verify::*};

use super::{
    Outcome, effect,
    groups::{Arm, mean_difference, welch},
};
use crate::math::{Random, invalid, magnitude, mean_variance, sum};

/// Above 10⁷ a test takes hours.
pub(crate) const MAX_RESAMPLES: u32 = 10_000_000;
/// Blocks in which the two losses differ. With fewer, even a prediction that wins in all of them
/// proves little: seven of seven have `p = 1/128` at best.
pub(crate) const MIN_BLOCKS: usize = 8;
/// Up to this many blocks every pattern of signs is counted.
const EXACT_BLOCKS: usize = 20;
/// Draws for the interval of the skill, which describes and never decides.
const MAX_INTERVAL_DRAWS: u32 = 10_000;

fn check_resamples(resamples: u32) -> Result<(), VerifyError> {
    // Below 99 the smallest p-value is above 0.01.
    if (99..=MAX_RESAMPLES).contains(&resamples) {
        Ok(())
    } else {
        Err(invalid("resamples must be between 99 and 10,000,000"))
    }
}

/// Difference in means under random relabelling. `p = (1 + hits) / (B + 1)`.
pub(super) fn permutation(
    a: &[f64],
    b: &[f64],
    direction: Direction,
    resamples: u32,
    seed: u64,
    hypothesis: HypothesisId,
) -> Result<Outcome, VerifyError> {
    check_resamples(resamples)?;
    let fewest = a.len().min(b.len());
    if fewest < 2 {
        return Err(VerifyError::InsufficientData {
            test: "permutation".to_owned(),
            needed: 2,
            found: fewest as u64,
        });
    }
    let scale = magnitude(a.iter().chain(b).copied());
    let mut pool: Vec<f64> = a.iter().chain(b).map(|x| x / scale).collect();
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (total, sum_a) = (
        sum(pool.iter().copied()),
        sum(pool[..a.len()].iter().copied()),
    );
    let difference = |sum_a: f64| sum_a / na - (total - sum_a) / nb;
    let observed = difference(sum_a);
    // Relabellings that give the same groups must count as ties despite rounding.
    let slack = 1e-12 * (1.0 + observed.abs());
    let mut random = Random::new(
        "localrsi.permutation.v1",
        &[&seed.to_le_bytes(), &hypothesis.0],
    );
    let small_is_a = a.len() <= b.len();
    let mut hits = 0u32;
    for _ in 0..resamples {
        // A partial shuffle draws the smaller group.
        for i in 0..fewest {
            let j = i + random.below(pool.len() - i);
            pool.swap(i, j);
        }
        let drawn = sum(pool[..fewest].iter().copied());
        let value = difference(if small_is_a { drawn } else { total - drawn });
        hits += u32::from(match direction {
            Direction::TwoSided => value.abs() >= observed.abs() - slack,
            Direction::Greater => value >= observed - slack,
            Direction::Less => value <= observed + slack,
        });
    }
    let p = (1.0 + f64::from(hits)) / (f64::from(resamples) + 1.0);
    let test = StatTest::Permutation { resamples, seed };
    let mut outcome = Outcome::new(test, (a.len() + b.len()) as u64, observed * scale, p.ln());
    let arm = |values: &[f64]| {
        let scaled: Vec<f64> = values.iter().map(|x| x / scale).collect();
        let (mean, variance) = mean_variance(&scaled);
        Arm {
            n: values.len() as f64,
            mean,
            variance,
        }
    };
    let (a, b) = (arm(a), arm(b));
    outcome.effect = welch(a, b)
        .ok()
        .and_then(|w| mean_difference(a, b, &w, scale));
    Ok(outcome)
}

/// Per-block sums of paired losses.
#[derive(Debug, Clone)]
pub(crate) struct Losses {
    rows: u64,
    scale: f64,
    /// `(rows, model, baseline)`, by block, divided by `scale`.
    blocks: Vec<(f64, f64, f64)>,
}

impl Losses {
    pub(crate) fn new(block: &[u32], model: &[f64], baseline: &[f64]) -> Result<Self, VerifyError> {
        if block.len() != model.len() || block.len() != baseline.len() {
            return Err(invalid("loss columns have different lengths"));
        }
        if model.iter().chain(baseline).any(|loss| *loss < 0.0) {
            return Err(invalid("a loss is negative"));
        }
        let scale = magnitude(model.iter().chain(baseline).copied());
        let mut groups: BTreeMap<u32, Vec<(f64, f64)>> = BTreeMap::new();
        for ((block, m), b) in block.iter().zip(model).zip(baseline) {
            groups
                .entry(*block)
                .or_default()
                .push((m / scale, b / scale));
        }
        let blocks = groups
            .into_values()
            .map(|mut rows| {
                rows.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.total_cmp(&q.1)));
                (
                    rows.len() as f64,
                    sum(rows.iter().map(|r| r.0)),
                    sum(rows.iter().map(|r| r.1)),
                )
            })
            .collect();
        Ok(Self {
            rows: block.len() as u64,
            scale,
            blocks,
        })
    }

    pub(crate) fn baseline_total(&self) -> f64 {
        sum(self.blocks.iter().map(|b| b.2))
    }
}

/// `P(S >= s)` and `P(S <= s)` for the sum `S` of `differences` whose signs are drawn at random.
///
/// If neither forecast is better, the difference of a block is as likely to have the other sign.
/// Nothing else is assumed: no variance is estimated, so blocks that agree by chance cannot look
/// certain. Exact for few blocks, otherwise `(1 + hits) / (B + 1)`.
fn sign_flip(differences: &[f64], resamples: u32, random: &mut Random) -> (f64, f64) {
    let observed = sum(differences.iter().copied());
    let slack = 1e-12 * sum(differences.iter().map(|d| d.abs()));
    let (mut above, mut below, mut all) = (0u64, 0u64, 0u64);
    let mut count = |value: f64| {
        above += u64::from(value >= observed - slack);
        below += u64::from(value <= observed + slack);
        all += 1;
    };
    if differences.len() <= EXACT_BLOCKS {
        let sums = |part: &[f64]| -> Vec<f64> {
            (0..1u32 << part.len())
                .map(|signs| {
                    let signed = part.iter().enumerate();
                    sum(signed.map(|(i, d)| if signs >> i & 1 == 1 { -d } else { *d }))
                })
                .collect()
        };
        let (left, right) = differences.split_at(differences.len() / 2);
        let right = sums(right);
        for a in sums(left) {
            for b in &right {
                count(a + b);
            }
        }
        return (above as f64 / all as f64, below as f64 / all as f64);
    }
    // The pattern that was observed is one of the possible ones.
    count(observed);
    for _ in 0..resamples {
        let mut total = 0.0;
        for part in differences.chunks(64) {
            let signs = random.bits();
            for (i, d) in part.iter().enumerate() {
                total += if signs >> i & 1 == 1 { -d } else { *d };
            }
        }
        count(total);
    }
    (above as f64 / all as f64, below as f64 / all as f64)
}

/// `skill = 1 - Σ model / Σ baseline`. The p-value is that of a sign-flip test of the loss
/// difference per block, and needs [`MIN_BLOCKS`]. The interval is a bootstrap over whole blocks.
pub(crate) fn skill_test(
    losses: &Losses,
    direction: Direction,
    resamples: u32,
    seed: u64,
    hypothesis: HypothesisId,
) -> Result<Outcome, VerifyError> {
    check_resamples(resamples)?;
    let blocks = &losses.blocks;
    let test = StatTest::PairedSkill { resamples, seed };
    let (rows, model, baseline) = (
        losses.rows as f64,
        sum(blocks.iter().map(|b| b.1)),
        losses.baseline_total(),
    );
    if !blocks.is_empty() && baseline == 0.0 {
        // The baseline is already perfect: skill has no meaning.
        return Ok(Outcome::new(test, losses.rows, 0.0, 0.0));
    }
    let differences: Vec<f64> = blocks
        .iter()
        .map(|(_, m, b)| b - m)
        .filter(|d| *d != 0.0)
        .collect();
    if differences.len() < MIN_BLOCKS {
        return Err(VerifyError::InsufficientData {
            test: "paired_skill".to_owned(),
            needed: MIN_BLOCKS as u64,
            found: differences.len() as u64,
        });
    }
    let parts: [&[u8]; 2] = [&seed.to_le_bytes(), &hypothesis.0];
    let mut random = Random::new("localrsi.sign_flip.v1", &parts);
    let (above, below) = sign_flip(&differences, resamples, &mut random);
    let p = match direction {
        Direction::Greater => above,
        Direction::Less => below,
        Direction::TwoSided => (2.0 * above.min(below)).min(1.0),
    };
    let mut random = Random::new("localrsi.bootstrap.v1", &parts);
    let mut skills = Vec::new();
    for _ in 0..resamples.min(MAX_INTERVAL_DRAWS) {
        let (mut m, mut b) = (0.0, 0.0);
        for _ in 0..blocks.len() {
            let block = blocks[random.below(blocks.len())];
            m += block.1;
            b += block.2;
        }
        if b > 0.0 {
            skills.push(1.0 - m / b);
        }
    }
    skills.sort_unstable_by(f64::total_cmp);
    let at = |share: f64| {
        let index = (share * (skills.len() as f64 - 1.0)).round() as usize;
        skills.get(index).copied().unwrap_or(0.0)
    };
    let observed = (baseline - model) / rows;
    let mut outcome = Outcome::new(test, losses.rows, observed * losses.scale, p.ln());
    outcome.effect = effect(
        EffectKind::Skill,
        1.0 - model / baseline,
        (at(0.025), at(0.975)),
        None,
        None,
    );
    Ok(outcome)
}
