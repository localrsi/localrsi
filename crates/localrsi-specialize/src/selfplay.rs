//! Tier 3: Investigator against Skeptic (`05` section 10.5). Two adapters on one frozen base,
//! updated in turns.

use std::collections::VecDeque;

use localrsi_types::{
    error::SwarmError,
    inference::LoraAdapterRef,
    num::{PValue, UnitF64},
    verify::{FalsificationReport, Verdict},
};
use serde::{Deserialize, Serialize};

use crate::math::{Random, config, unit};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Investigator,
    Skeptic,
}

impl Role {
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::Investigator => Self::Skeptic,
            Self::Skeptic => Self::Investigator,
        }
    }

    /// Smallest share of synthetic tasks. The Skeptic needs reliable labels.
    #[must_use]
    pub fn synthetic_share(self, configured: f64) -> f64 {
        configured.max(match self {
            Self::Investigator => 0.2,
            Self::Skeptic => 0.5,
        })
    }
}

/// Which adapter trains at `step` (from 0). The other one is frozen.
#[must_use]
pub fn active(step: u64, swap_every: u32) -> Role {
    if (step / u64::from(swap_every.max(1))).is_multiple_of(2) {
        Role::Investigator
    } else {
        Role::Skeptic
    }
}

/// Past versions of one adapter. `None` stands for the parent the job started from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshots {
    limit: usize,
    past: VecDeque<Option<LoraAdapterRef>>,
}

impl Snapshots {
    #[must_use]
    pub fn new(limit: u32, parent: Option<LoraAdapterRef>) -> Self {
        Self {
            limit: limit.max(1) as usize,
            past: VecDeque::from([parent]),
        }
    }

    pub fn push(&mut self, adapter: LoraAdapterRef) {
        self.past.push_back(Some(adapter));
        while self.past.len() > self.limit {
            self.past.pop_front();
        }
    }

    #[must_use]
    pub fn latest(&self) -> Option<&LoraAdapterRef> {
        self.past.back()?.as_ref()
    }

    pub(crate) fn all(&self) -> impl Iterator<Item = &LoraAdapterRef> {
        self.past.iter().flatten()
    }

    /// Half of the games are against the latest opponent, half against one of the last
    /// `limit`, which keeps the two from cycling between brittle strategies.
    #[must_use]
    pub fn opponent(&self, seed: u64, step: u64, game: u64) -> Option<&LoraAdapterRef> {
        if game.is_multiple_of(2) {
            return self.latest();
        }
        let mut random = Random::new(
            "localrsi.opponent.v1",
            &[
                &seed.to_le_bytes(),
                &step.to_le_bytes(),
                &game.to_le_bytes(),
            ],
        );
        self.past.get(random.below(self.past.len()))?.as_ref()
    }
}

/// Running share of claims labelled false. The verifier clamps it to `[0.1, 0.9]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FalseShare {
    labelled: u64,
    of_which_false: u64,
}

impl FalseShare {
    pub fn observe(&mut self, claim_is_false: bool) {
        self.labelled += 1;
        self.of_which_false += u64::from(claim_is_false);
    }

    /// One pseudo-count on each side, so the first claims do not get extreme weights.
    pub fn get(self) -> Result<UnitF64, SwarmError> {
        unit((self.of_which_false + 1) as f64 / (self.labelled + 2) as f64)
    }
}

/// `ln P(Z > z)` for `z >= 0`; relative error of the tail below 1.2e-7.
fn ln_upper_tail(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * x);
    let poly = [
        0.170_872_77,
        -0.822_152_23,
        1.488_515_87,
        -1.135_203_98,
        0.278_868_07,
        -0.186_288_06,
        0.096_784_18,
        0.374_091_96,
        1.000_023_68,
        -1.265_512_23,
    ]
    .iter()
    .fold(0.0, |sum, c| sum * t + c);
    t.ln() - x * x + poly - std::f64::consts::LN_2
}

/// Chance that the inner holdout confirms the effect seen on Fit at 5%, two-sided, if that effect
/// is real and as large as it looked.
#[must_use]
pub fn holdout_power(fit: PValue, fit_rows: u64, holdout_rows: u64) -> f64 {
    let wanted = fit.log10_p() * std::f64::consts::LN_10 - std::f64::consts::LN_2;
    let (mut low, mut high) = (0.0f64, 1e4f64);
    for _ in 0..200 {
        let middle = (low + high) / 2.0;
        if ln_upper_tail(middle) > wanted {
            low = middle
        } else {
            high = middle
        }
    }
    let expected = low * (holdout_rows as f64 / fit_rows.max(1) as f64).sqrt();
    let margin = expected - 1.959_963_984_540_054;
    if margin >= 0.0 {
        1.0 - ln_upper_tail(margin).exp()
    } else {
        ln_upper_tail(-margin).exp()
    }
}

/// `Some(true)` when the claim is false. Planted truth decides on synthetic data. On real data a
/// claim that fails without enough power stays unlabelled, and is excluded.
#[must_use]
pub fn label(
    planted: Option<bool>,
    battery: &FalsificationReport,
    confirmed_on_holdout: bool,
    power: f64,
) -> Option<bool> {
    if let Some(is_true) = planted {
        return Some(!is_true);
    }
    if battery
        .results
        .iter()
        .any(|r| matches!(r.verdict, Verdict::Reject { .. }))
    {
        return Some(true);
    }
    match (battery.survived, confirmed_on_holdout) {
        (true, true) => Some(false),
        (_, false) if power >= 0.8 => Some(true),
        _ => None,
    }
}

/// Balanced accuracy of the Skeptic on a fixed synthetic set. Three drops in a row stop the run.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SkepticHealth {
    last: Option<f64>,
    drops: u32,
}

impl SkepticHealth {
    /// `true` when training must stop.
    pub fn observe(&mut self, balanced_accuracy: f64) -> bool {
        self.drops = match self.last {
            Some(last) if balanced_accuracy < last => self.drops + 1,
            _ => 0,
        };
        self.last = Some(balanced_accuracy);
        self.drops >= 3
    }
}

/// Mean of the hit rates on false and on true claims, from `(claim is false, answer was right)`.
pub fn balanced_accuracy(answers: &[(bool, bool)]) -> Result<f64, SwarmError> {
    let rate = |class: bool| {
        let of: Vec<bool> = answers
            .iter()
            .filter(|(c, _)| *c == class)
            .map(|(_, r)| *r)
            .collect();
        (!of.is_empty()).then(|| of.iter().filter(|r| **r).count() as f64 / of.len() as f64)
    };
    match (rate(true), rate(false)) {
        (Some(a), Some(b)) => Ok((a + b) / 2.0),
        _ => Err(config(
            "the fixed Skeptic set needs both true and false claims",
        )),
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::{
        id::{ContentHash, HypothesisId},
        redact::Redacted,
        verify::{CheckId, FalsifierKind, FalsifierResult},
    };

    use super::*;

    fn adapter(version: u64) -> LoraAdapterRef {
        LoraAdapterRef {
            schema_version: 1,
            adapter_hash: ContentHash::of_parts("test", &[&version.to_le_bytes()]),
            version,
            base_model: "m".into(),
            base_weights_hash: ContentHash::of_parts("test", &[]),
            rank: 16,
            target_modules: vec![],
            size_bytes: 1,
            path: "a".into(),
        }
    }

    #[test]
    fn schedule_alternates_every_25_steps() {
        let roles: Vec<Role> = [0, 24, 25, 49, 50].iter().map(|s| active(*s, 25)).collect();
        use Role::{Investigator as I, Skeptic as S};
        assert_eq!(roles, [I, I, S, S, I]);
        assert_eq!(I.synthetic_share(0.2), 0.2);
        assert_eq!(S.synthetic_share(0.2), 0.5);
    }

    #[test]
    fn opponents_are_half_latest_and_half_recent() {
        let mut pool = Snapshots::new(8, None);
        (1..=12).for_each(|v| pool.push(adapter(v)));
        let games: Vec<u64> = (0..4_000)
            .map(|g| pool.opponent(1, 0, g).unwrap().version)
            .collect();
        assert_eq!(games.iter().min(), Some(&5));
        let latest = games.iter().filter(|v| **v == 12).count() as f64 / 4_000.0;
        assert!((latest - 0.5625).abs() < 0.02, "{latest}");
    }

    #[test]
    fn power_follows_the_normal_approximation() {
        // z = 5.6 on Fit and a quarter of the rows: z = 2.8 expected, power 0.80.
        let p = PValue::new(2.143e-8).unwrap();
        assert!((holdout_power(p, 4_000, 1_000) - 0.7995).abs() < 1e-3);
        assert!(holdout_power(PValue::new(0.05).unwrap(), 100, 100) < 0.51);
        assert!(holdout_power(PValue::from_log10(-400.0).unwrap(), 100, 100) > 0.999_999);
    }

    fn battery(verdict: Verdict) -> FalsificationReport {
        let survived = verdict == Verdict::Pass;
        FalsificationReport {
            schema_version: 1,
            hypothesis_id: HypothesisId::derive(&[]),
            claim_hash: ContentHash::of_parts("test", &[]),
            results: vec![FalsifierResult {
                falsifier: FalsifierKind::Leakage,
                applicable: true,
                verdict,
                metrics: Default::default(),
                explanation: Redacted::literal(""),
                query_receipts: vec![],
            }],
            survived,
        }
    }

    #[test]
    fn labels_need_truth_a_rejection_or_power() {
        let pass = battery(Verdict::Pass);
        let reject = battery(Verdict::Reject {
            check: CheckId::Tautology,
        });
        let open = battery(Verdict::Unresolved {
            reason: String::new(),
        });
        assert_eq!(label(Some(true), &reject, false, 1.0), Some(false));
        assert_eq!(label(None, &reject, true, 1.0), Some(true));
        assert_eq!(label(None, &pass, true, 0.1), Some(false));
        assert_eq!(label(None, &pass, false, 0.9), Some(true));
        assert_eq!(label(None, &pass, false, 0.5), None);
        assert_eq!(label(None, &open, true, 0.9), None);
    }

    #[test]
    fn skeptic_health_needs_three_drops_in_a_row() {
        let mut health = SkepticHealth::default();
        let stops: Vec<bool> = [0.8, 0.7, 0.6, 0.65, 0.6, 0.5, 0.4]
            .iter()
            .map(|a| health.observe(*a))
            .collect();
        assert_eq!(stops, [false, false, false, false, false, false, true]);
        // Refuting everything is worth 0.5.
        assert_eq!(
            balanced_accuracy(&[(true, true), (false, false)]).unwrap(),
            0.5
        );
        assert!(balanced_accuracy(&[(true, true)]).is_err());
    }
}
