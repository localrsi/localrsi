//! The two-stage protocol of `05` section 5: the Discovery screen and the Vault correction.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use localrsi_types::{
    error::{Cause, VerifyError},
    id::{ContentHash, HypothesisId},
    num::{FiniteF64, PValue, UnitF64},
    schema,
    verify::*,
};

use crate::{
    falsify,
    math::{invalid, normal_isf},
    stats,
};

/// The level and denominator of one opening of a Vault (MT-13, MT-14).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// 1-based.
    pub look: u32,
    /// `alpha / 2^look`.
    pub alpha: UnitF64,
    /// `min(M, max_finalists)` at look 1 and `M` later. Never below the number of finalists.
    pub denominator: u64,
}

impl Look {
    /// `uses_prior` comes from the Vault ledger, never from a flag.
    pub fn new(
        alpha: UnitF64,
        uses_prior: u64,
        m: u64,
        max_finalists: u32,
        finalists: u64,
    ) -> Result<Self, VerifyError> {
        let look = uses_prior
            .checked_add(1)
            .and_then(|look| u32::try_from(look).ok())
            .ok_or_else(|| invalid("too many looks"))?;
        let capped = if look == 1 {
            m.min(u64::from(max_finalists))
        } else {
            m
        };
        Ok(Self {
            look,
            alpha: UnitF64::new(alpha.get() * 0.5f64.powf(f64::from(look)))?,
            denominator: capped.max(finalists).max(1),
        })
    }
}

/// MT-12: `min(0.05, max_finalists / m_run)`. A function of configuration and `m_run` only.
pub fn discovery_screen(m_run: u64, max_finalists: u32) -> Result<DiscoveryScreen, VerifyError> {
    let share = f64::from(max_finalists) / m_run.max(1) as f64;
    Ok(DiscoveryScreen {
        max_finalists,
        p_threshold: UnitF64::new(share.min(0.05))?,
    })
}

/// What the screen looks at. All of it comes from Discovery.
#[derive(Debug, Clone, Copy)]
pub struct Candidate<'a> {
    pub hypothesis_id: HypothesisId,
    pub claim: &'a Claim,
    pub discovery: &'a TestResult,
    /// [`FalsificationReport::survived`].
    pub survived: bool,
}

/// Stage 1. Returns positions in `candidates`, sorted by `HypothesisId`, as the freeze wants them.
#[must_use]
pub fn select_finalists(candidates: &[Candidate<'_>], screen: &DiscoveryScreen) -> Vec<usize> {
    let mut eligible: Vec<usize> = (0..candidates.len())
        .filter(|i| {
            let c = &candidates[*i];
            c.survived
                && c.discovery.p.p() <= screen.p_threshold.get()
                && effect_matches(c.claim, c.discovery, None)
        })
        .collect();
    let id = |i: &usize| candidates[*i].hypothesis_id;
    eligible.sort_by(|i, j| {
        let log = |i: &usize| candidates[*i].discovery.p.log10_p();
        log(i).total_cmp(&log(j)).then_with(|| id(i).cmp(&id(j)))
    });
    eligible.truncate(screen.max_finalists as usize);
    eligible.sort_by_key(id);
    eligible
}

/// Sign of an effect. An odds ratio is centered on 1, and Cramér's V has no sign.
fn effect_sign(effect: &Effect) -> f64 {
    let value = effect.value.get();
    let centered = match effect.kind {
        EffectKind::OddsRatio => value - 1.0,
        EffectKind::CramersV => value.abs(),
        _ => value,
    };
    if centered == 0.0 {
        0.0
    } else {
        centered.signum()
    }
}

/// MT-10: the frozen direction and the frozen minimum. For a two-sided claim the direction is the
/// sign that Discovery showed, `discovery_sign`.
fn effect_matches(claim: &Claim, result: &TestResult, discovery_sign: Option<f64>) -> bool {
    let Some(effect) = &result.effect else {
        return false;
    };
    let sign = effect_sign(effect);
    let agrees = match claim.direction {
        Direction::Greater => sign > 0.0,
        Direction::Less => sign < 0.0,
        Direction::TwoSided => sign != 0.0 && discovery_sign.is_none_or(|wanted| wanted == sign),
    };
    agrees && exceeds_minimum(effect, claim.min_effect)
}

fn exceeds_minimum(effect: &Effect, minimum: MinEffect) -> bool {
    let value = effect.value.get();
    // Already free of units, so the value itself is the relative and the standardized size.
    let unitless = matches!(
        effect.kind,
        EffectKind::CramersV
            | EffectKind::RankBiserial
            | EffectKind::SpearmanRho
            | EffectKind::PearsonR
            | EffectKind::Skill
    );
    let or_value = |size: Option<FiniteF64>| {
        size.map(|v| v.get().abs())
            .or_else(|| unitless.then_some(value.abs()))
    };
    let (size, minimum) = match minimum {
        MinEffect::Relative { value: minimum } => {
            // A change from exactly zero is larger than any fraction of it.
            let from_zero = matches!(
                effect.kind,
                EffectKind::MeanDifference | EffectKind::RiskDifference | EffectKind::OddsRatio
            )
            .then_some(f64::INFINITY);
            (or_value(effect.relative).or(from_zero), minimum)
        }
        MinEffect::Standardized { value: minimum } => {
            // Chinn's conversion of a log odds ratio.
            let converted = (effect.kind == EffectKind::OddsRatio && value > 0.0)
                .then(|| value.ln().abs() * 3f64.sqrt() / PI);
            (or_value(effect.standardized).or(converted), minimum)
        }
        MinEffect::Absolute { value: minimum } => {
            let size = if effect.kind == EffectKind::OddsRatio {
                (value - 1.0).abs()
            } else {
                value.abs()
            };
            (Some(size), minimum)
        }
    };
    size.is_some_and(|size| size >= minimum.get().abs())
}

/// Adjusted p-values in input order (MT-07). Takes nothing but the p-values, the denominator and
/// the method.
#[must_use]
pub fn adjust(p_values: &[PValue], denominator: u64, correction: Correction) -> Vec<PValue> {
    let m = p_values.len();
    let d = denominator.max(m as u64) as f64;
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|i, j| {
        let log = |i: &usize| p_values[*i].log10_p();
        log(i).total_cmp(&log(j)).then(i.cmp(j))
    });
    let factor = |rank: usize| match correction {
        Correction::BenjaminiHochberg => d / rank as f64,
        Correction::BenjaminiYekutieli => d * harmonic(d) / rank as f64,
        Correction::Holm => d - rank as f64 + 1.0,
    };
    let mut adjusted: Vec<f64> = order
        .iter()
        .enumerate()
        .map(|(i, index)| (p_values[*index].log10_p() + factor(i + 1).log10()).min(0.0))
        .collect();
    if correction == Correction::Holm {
        for i in 1..m {
            adjusted[i] = adjusted[i].max(adjusted[i - 1]);
        }
    } else {
        for i in (1..m).rev() {
            adjusted[i - 1] = adjusted[i - 1].min(adjusted[i]);
        }
    }
    let mut result = p_values.to_vec();
    for (index, log10) in order.into_iter().zip(adjusted) {
        // A finite logarithm that is at most 0 is always a p-value.
        if let Ok(p) = PValue::from_log10(log10) {
            result[index] = p;
        }
    }
    result
}

/// What `correction` multiplies the smallest p-value by.
pub(crate) fn first_rank_factor(denominator: u64, correction: Correction) -> f64 {
    let d = denominator.max(1) as f64;
    match correction {
        Correction::BenjaminiHochberg | Correction::Holm => d,
        Correction::BenjaminiYekutieli => d * harmonic(d),
    }
}

/// `Σ 1/i` for `i` up to `n`.
fn harmonic(n: f64) -> f64 {
    const EULER: f64 = 0.577_215_664_901_532_9;
    if n <= 1000.0 {
        return (1..=n as u32).rev().map(|i| 1.0 / f64::from(i)).sum();
    }
    n.ln() + EULER + 1.0 / (2.0 * n) - 1.0 / (12.0 * n * n)
}

pub(crate) fn claim_hash(claim: &Claim) -> Result<ContentHash, VerifyError> {
    ContentHash::of_json("localrsi.claim.v1", claim)
        .map_err(|error| VerifyError::Solver(Cause::from(error)))
}

/// Refuses a freeze that does not follow stage 1. The proof of `05` section 5.2 needs all of this.
fn check_freeze(input: &CertificationInput<'_>) -> Result<(), VerifyError> {
    let frozen = input.frozen;
    let hash = ContentHash::of_json("localrsi.freeze.v1", frozen)
        .map_err(|error| VerifyError::Solver(Cause::from(error)))?;
    if hash != input.freeze_hash {
        return Err(invalid(
            "the freeze hash does not match the frozen finalists",
        ));
    }
    let finalists = &frozen.finalists;
    if finalists.len() > frozen.screen.max_finalists as usize
        || finalists.len() as u64 > frozen.m_run
    {
        return Err(invalid("more finalists than the screen or M allows"));
    }
    if frozen.screen != discovery_screen(frozen.m_run, frozen.screen.max_finalists)? {
        return Err(invalid(
            "the screen is not min(0.05, max_finalists / m_run)",
        ));
    }
    let ids: BTreeSet<HypothesisId> = finalists
        .iter()
        .map(|f| f.registration.hypothesis_id)
        .collect();
    if ids.len() != finalists.len()
        || !finalists
            .iter()
            .map(|f| f.registration.hypothesis_id)
            .is_sorted()
    {
        return Err(invalid("finalists must be sorted and distinct"));
    }
    if finalists
        .iter()
        .any(|f| f.discovery.p.p() > frozen.screen.p_threshold.get())
    {
        return Err(invalid("a finalist did not pass the Discovery screen"));
    }
    if input.evidence.len() != finalists.len() {
        return Err(invalid("one evidence entry per finalist is required"));
    }
    for (finalist, evidence) in finalists.iter().zip(input.evidence) {
        let registration = &finalist.registration;
        if evidence.hypothesis_id != registration.hypothesis_id
            || evidence.claim_hash != registration.claim_hash
            || claim_hash(&finalist.claim)? != registration.claim_hash
            || finalist.vault_checks.claim_hash != registration.claim_hash
        {
            return Err(VerifyError::EvidenceMismatch {
                hypothesis: registration.hypothesis_id,
            });
        }
    }
    Ok(())
}

/// Smallest standardized effect found with 80% power at `level`, for this sample size (MT-11).
fn detectable(claim: &Claim, sample: &TestSample, level: f64) -> Option<f64> {
    let two_groups = |a: f64, b: f64| (1.0 / a + 1.0 / b).sqrt();
    let error = match sample {
        TestSample::Moments { a, b } => two_groups(a.n as f64, b.n as f64),
        TestSample::Counts { a, b } => two_groups(a.0 as f64, b.0 as f64),
        TestSample::Values { a, b } => two_groups(a.len() as f64, b.len() as f64),
        TestSample::Contingency { counts, .. } => {
            1.0 / counts.iter().map(|n| *n as f64).sum::<f64>().sqrt()
        }
        TestSample::Pairs { x, .. } => 1.0 / (x.len() as f64).sqrt(),
        TestSample::Design { y, .. } => 1.0 / (y.len() as f64).sqrt(),
        TestSample::PairedLosses { block, .. } => {
            1.0 / (block.iter().collect::<BTreeSet<_>>().len() as f64).sqrt()
        }
    };
    let tail = if claim.direction == Direction::TwoSided {
        level / 2.0
    } else {
        level
    };
    let size = (normal_isf(tail.max(f64::MIN_POSITIVE)) + normal_isf(0.2)) * error;
    size.is_finite().then_some(size)
}

/// The look that a freeze uses, and `M` over this run and every earlier one.
fn look_of(
    frozen: &FrozenFinalists,
    m_prior: u64,
    uses_prior: u64,
) -> Result<(Look, u64), VerifyError> {
    let m = frozen
        .m_run
        .checked_add(m_prior)
        .ok_or_else(|| invalid("M overflows"))?;
    let look = Look::new(
        frozen.alpha,
        uses_prior,
        m,
        frozen.screen.max_finalists,
        frozen.finalists.len() as u64,
    )?;
    Ok((look, m))
}

/// ST-18 at the look that was charged (P2-M4), in finalist order. A function of the freeze and the
/// ledger only, so it is known before the Vault opens. A resampling test runs with at least
/// [`stats::required_resamples`], so its smallest p-value can pass at rank 1. `None` if that takes
/// more than [`stats::MAX_RESAMPLES`]: the finalist is refused with `p = 1` and stays in `M`.
/// Every other test is unchanged.
pub(crate) fn vault_tests(
    frozen: &FrozenFinalists,
    m_prior: u64,
    uses_prior: u64,
) -> Result<Vec<Option<StatTest>>, VerifyError> {
    let (look, _) = look_of(frozen, m_prior, uses_prior)?;
    let test = |claim: &Claim| {
        let enough = |chosen: u32| {
            let needed = stats::required_resamples(
                look.alpha,
                look.denominator,
                frozen.correction,
                claim.direction,
            )
            .ok()?;
            (needed <= stats::MAX_RESAMPLES).then_some(chosen.max(needed))
        };
        Some(match claim.test {
            StatTest::Permutation { resamples, seed } => StatTest::Permutation {
                resamples: enough(resamples)?,
                seed,
            },
            StatTest::PairedSkill { resamples, seed } => StatTest::PairedSkill {
                resamples: enough(resamples)?,
                seed,
            },
            other => other,
        })
    };
    Ok(frozen.finalists.iter().map(|f| test(&f.claim)).collect())
}

/// Stage 2. Falsifiers, sign and minimum effect set `p = 1` before the correction (MT-09).
pub(crate) fn certify(input: &CertificationInput<'_>) -> Result<Certification, VerifyError> {
    check_freeze(input)?;
    let frozen = input.frozen;
    let count = frozen.finalists.len() as u64;
    let (look, m) = look_of(frozen, input.m_prior, input.uses_prior)?;
    // The same function that the gate asked before it opened the Vault.
    let tests = vault_tests(frozen, input.m_prior, input.uses_prior)?;
    let one = PValue::new(1.0)?;
    let mut measured = Vec::with_capacity(frozen.finalists.len());
    let finalists = frozen.finalists.iter().zip(input.evidence).zip(tests);
    for ((finalist, evidence), test) in finalists {
        let claim = &finalist.claim;
        // ST-21 before the test, on the Vault's own rows (P2-H3). Rows that repeat their
        // entities have no valid p-value, so the finalist gets `p = 1` like one with too little
        // data. A frozen count that did not come back is caught by FB-1 below.
        let independent = evidence
            .checks
            .get(falsify::INDEPENDENCE_KEY)
            .is_none_or(|counts| falsify::check_independence(counts).is_ok());
        // A test that cannot run on these rows has too little data; it must not stop the others.
        // So does a resampling test that could not reach rank 1 at this look (P2-M4).
        let result = evidence
            .sample
            .as_ref()
            .filter(|_| independent)
            .and_then(|sample| {
                let id = finalist.registration.hypothesis_id;
                stats::run(id, test?, claim.direction, sample).ok()
            });
        // A refused finalist was never read, so it has no evidence to judge.
        let checks = match test {
            Some(_) => falsify::on_vault(claim, &finalist.vault_checks, &evidence.checks)?,
            None => Vec::new(),
        };
        let blocked = match &result {
            None => Some(VaultVerdict::InsufficientData),
            Some(_) if checks.iter().any(|c| c.verdict != Verdict::Pass) => {
                Some(VaultVerdict::Falsified)
            }
            Some(result) => {
                let wanted = finalist.discovery.effect.as_ref().map(effect_sign);
                (!effect_matches(claim, result, wanted)).then_some(VaultVerdict::EffectMismatch)
            }
        };
        let p_used = match (&blocked, &result) {
            (None, Some(result)) => result.p,
            _ => one,
        };
        measured.push((result, checks, blocked, p_used));
    }
    let used: Vec<PValue> = measured.iter().map(|m| m.3).collect();
    let adjusted = adjust(&used, look.denominator, frozen.correction);
    let passes = |p: &PValue| p.p() <= look.alpha.get();
    let with_full_m = adjust(&used, m, frozen.correction);
    let mut ranks = vec![0u64; used.len()];
    let mut order: Vec<usize> = (0..used.len()).collect();
    order.sort_by(|i, j| {
        used[*i]
            .log10_p()
            .total_cmp(&used[*j].log10_p())
            .then(i.cmp(j))
    });
    for (rank, index) in order.into_iter().enumerate() {
        ranks[index] = rank as u64 + 1;
    }
    let mut certificates = Vec::with_capacity(measured.len());
    for (i, (vault, vault_checks, blocked, p_used)) in measured.into_iter().enumerate() {
        let finalist = &frozen.finalists[i];
        let verdict = blocked.unwrap_or(if passes(&adjusted[i]) {
            VaultVerdict::Certified
        } else {
            VaultVerdict::NotSignificant
        });
        certificates.push(VaultCertificate {
            schema_version: schema::VAULT_CERTIFICATE,
            run_id: frozen.run_id,
            hypothesis_id: finalist.registration.hypothesis_id,
            claim_hash: finalist.registration.claim_hash,
            freeze_hash: input.freeze_hash,
            split_hash: frozen.split_hash,
            isolation: input.isolation,
            correction: frozen.correction,
            alpha: frozen.alpha,
            m_run: frozen.m_run,
            m_prior: input.m_prior,
            look: look.look,
            alpha_look: look.alpha,
            denominator: look.denominator,
            rank: ranks[i],
            discovery: finalist.discovery.clone(),
            vault,
            p_used,
            p_adjusted: adjusted[i],
            vault_checks,
            query_receipt: input.evidence[i].receipt.result_hash,
            verdict,
        });
    }
    let certified = certificates
        .iter()
        .filter(|c| c.verdict == VaultVerdict::Certified)
        .count() as u64;
    let level = look.alpha.get() / look.denominator as f64;
    let detectable_effect = if certified == 0 {
        frozen
            .finalists
            .iter()
            .zip(input.evidence)
            .filter_map(|(f, e)| detectable(&f.claim, e.sample.as_ref()?, level))
            .min_by(f64::total_cmp)
            .map(FiniteF64::new)
            .transpose()?
    } else {
        None
    };
    Ok(Certification {
        summary: CertificationSummary {
            schema_version: schema::CERTIFICATION_SUMMARY,
            freeze_hash: input.freeze_hash,
            correction: frozen.correction,
            alpha: frozen.alpha,
            m_run: frozen.m_run,
            m_prior: input.m_prior,
            look: look.look,
            alpha_look: look.alpha,
            denominator: look.denominator,
            finalists: count,
            certified,
            certified_full_m: with_full_m.iter().filter(|p| passes(p)).count() as u64,
            detectable_effect,
        },
        certificates,
    })
}

#[cfg(test)]
mod tests;
