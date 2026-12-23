//! Tier 2: Dr. GRPO (`05` section 10.4). Rust owns rewards, advantages, the KL controller and the
//! stop limits; the worker owns the gradient. [`loss`] is the reference that both workers are
//! compared with (`tr_loss_parity`).

use std::collections::{BTreeMap, VecDeque};

use localrsi_types::error::{SwarmError, TrainerError};
use serde::{Deserialize, Serialize};

use crate::math::{config, mean, population_std, sum};

const SIGMA_DECAY: f64 = 0.99;
const SIGMA_FLOOR: f64 = 0.1;
/// FR-081.
pub const MAX_ADAPTER_LAG: u64 = 2;
/// TR-41.
const MAX_SEQUENCE_RATIO: f64 = 3.0;

/// `sigma_run` of TR-30: a moving average over the whole run. It sets the scale only. Dividing by
/// each group's own deviation would give nearly solved and nearly impossible tasks the largest
/// updates.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SigmaRun(Option<f64>);

impl SigmaRun {
    /// `max(sigma_run, 0.1)`.
    #[must_use]
    pub fn scale(self) -> f64 {
        self.0.unwrap_or(0.0).max(SIGMA_FLOOR)
    }

    fn observe(&mut self, deviation: f64) {
        self.0 = Some(self.0.map_or(deviation, |old| {
            SIGMA_DECAY * old + (1.0 - SIGMA_DECAY) * deviation
        }));
    }
}

/// Advantages of one batch, in input order, and the share of groups without any variance (TR-34).
#[derive(Debug, Clone, PartialEq)]
pub struct Advantages {
    pub values: Vec<f64>,
    pub zero_variance_groups: f64,
}

/// `A_i = (R_i - mean_group(R)) / max(sigma_run, 0.1)`. There is no division by the group's own
/// deviation and none by the length of the answer.
///
/// A non-finite reward stops the step. It is never read as 0 (RW-11).
pub fn advantages(
    rewards: &[f64],
    groups: &[u64],
    sigma: &mut SigmaRun,
) -> Result<Advantages, SwarmError> {
    if rewards.len() != groups.len() {
        return Err(config("each reward needs a group"));
    }
    if rewards.iter().any(|r| !r.is_finite()) {
        return Err(config("a reward is not finite, so the step is stopped"));
    }
    let mut by_group: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
    for (reward, group) in rewards.iter().zip(groups) {
        by_group.entry(*group).or_default().push(*reward);
    }
    let deviations: Vec<f64> = by_group.values().map(|r| population_std(r)).collect();
    if let Some(average) = mean(&deviations) {
        sigma.observe(average);
    }
    let centers: BTreeMap<u64, (f64, bool)> = by_group
        .iter()
        .map(|(group, r)| {
            let equal = r.iter().all(|v| *v == r[0]);
            (*group, (mean(r).unwrap_or(0.0), equal))
        })
        .collect();
    let values = rewards
        .iter()
        .zip(groups)
        .map(|(reward, group)| match centers.get(group) {
            // Exactly zero, not the rounding error of a mean.
            Some((_, true)) | None => 0.0,
            Some((center, false)) => (reward - center) / sigma.scale(),
        })
        .collect();
    let flat = centers.values().filter(|(_, equal)| *equal).count();
    Ok(Advantages {
        values,
        zero_variance_groups: flat as f64 / centers.len().max(1) as f64,
    })
}

/// Keeps `KL` per token near its target by moving `beta` within `[1e-4, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KlController {
    pub beta: f64,
    pub target: f64,
}

impl KlController {
    #[must_use]
    pub fn new(beta: f64, target: f64) -> Self {
        Self {
            beta: beta.clamp(1e-4, 1.0),
            target,
        }
    }

    pub fn observe(&mut self, kl: f64) {
        if kl > 1.5 * self.target {
            self.beta *= 1.5;
        } else if kl < self.target / 1.5 {
            self.beta /= 1.5;
        }
        self.beta = self.beta.clamp(1e-4, 1.0);
    }
}

/// How the token sum of one trajectory is scaled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalization {
    /// By the constant `T_max`. An answer cannot dilute its penalty by growing.
    DrGrpo { token_budget: u32 },
    /// By its own number of model tokens, as in the original GRPO. Reference only.
    Grpo,
}

/// One trajectory: log-probabilities per token under three policies, and which tokens the model
/// wrote (TR-03).
#[derive(Debug, Clone, Copy)]
pub struct LossRow<'a> {
    pub logp: &'a [f64],
    /// Under the adapter that sampled it.
    pub logp_old: &'a [f64],
    /// Under the parent adapter.
    pub logp_ref: &'a [f64],
    pub mask: &'a [bool],
    pub advantage: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Loss {
    pub value: f64,
    /// Mean per model token.
    pub kl: f64,
    /// `d value / d logp`, per row and token.
    pub gradient: Vec<Vec<f64>>,
}

/// TR-31:
/// `L = -1/(B T_max) sum_i sum_t (min(rho A, clamp(rho, 1-e, 1+e) A) - beta kl_t)`, with
/// `rho = exp(logp - logp_old)`, `d = logp_ref - logp`, `kl = exp(d) - d - 1`.
pub fn loss(
    rows: &[LossRow<'_>],
    clip: f64,
    beta: f64,
    normalization: Normalization,
) -> Result<Loss, SwarmError> {
    let batch = rows.len() as f64;
    let (mut terms, mut kls, mut gradient) = (vec![], vec![], vec![]);
    for row in rows {
        let n = row.logp.len();
        if [row.logp_old.len(), row.logp_ref.len(), row.mask.len()] != [n; 3] {
            return Err(config("a trajectory has columns of different lengths"));
        }
        let own = row.mask.iter().filter(|m| **m).count();
        let scale = match normalization {
            Normalization::DrGrpo { token_budget } => f64::from(token_budget.max(1)),
            Normalization::Grpo => own.max(1) as f64,
        } * batch;
        let mut slope = vec![0.0; n];
        for t in (0..n).filter(|t| row.mask[*t]) {
            let ratio = (row.logp[t] - row.logp_old[t]).exp();
            let free = ratio * row.advantage;
            let clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * row.advantage;
            let d = row.logp_ref[t] - row.logp[t];
            let kl = d.exp() - d - 1.0;
            terms.push(-(free.min(clipped) - beta * kl) / scale);
            kls.push(kl);
            // Where the clip binds, the surrogate is flat.
            let surrogate = if free <= clipped { free } else { 0.0 };
            slope[t] = -(surrogate - beta * (1.0 - d.exp())) / scale;
        }
        gradient.push(slope);
    }
    let value = sum(terms);
    if !value.is_finite() {
        return Err(TrainerError::Diverged { step: 0 }.into());
    }
    Ok(Loss {
        value,
        kl: mean(&kls).unwrap_or(0.0),
        gradient,
    })
}

/// Why a rollout was not trained on. Both counts go into the step's receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Dropped {
    pub stale: u64,
    pub off_policy: u64,
}

/// FR-081 and TR-41: at most `max_lag` versions behind, and a sequence ratio of at most 3.
/// `log_ratio` is `sum log rho` when the current policy has scored the rollout.
pub fn admit(
    current: u64,
    max_lag: u64,
    adapter_version: u64,
    log_ratio: Option<f64>,
    dropped: &mut Dropped,
) -> bool {
    // A version from the future belongs to another job.
    if adapter_version > current || current - adapter_version > max_lag {
        dropped.stale += 1;
        return false;
    }
    if log_ratio.is_some_and(|r| r.is_nan() || r > MAX_SEQUENCE_RATIO.ln()) {
        dropped.off_policy += 1;
        return false;
    }
    true
}

/// The rules that can stop a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopRule {
    /// TR-33.
    KlDrift,
    /// TR-34.
    RewardCollapse,
    /// TR-35.
    InvalidActions,
    /// TR-36.
    EntropyCollapse,
    /// TR-37.
    Abstention,
    /// TR-38.
    ValidationRegression,
    /// RW-09: a claim that is false on synthetic truth earned a reward.
    RewardHacking,
    /// Section 10.5, rule 4: the Skeptic got worse for 3 rounds.
    SkepticCollapse,
    /// The worker met a non-finite loss or gradient.
    Diverged,
    /// RW-09: fewer than [`AUDIT_MIN_CHECKED`] of the audited claims had planted truth, so the
    /// reward could not be checked (`11b`, P2-M8).
    AuditUnchecked,
    /// Section 9.6: every inner holdout of the step's databases has given its 2,000 claims. Not a
    /// failure: training ends and the best checkpoint is still judged (`11b`, P2-M11).
    HoldoutsExhausted,
}

/// Claims with planted truth that one reward audit must check (`11b`, P2-M8).
pub const AUDIT_MIN_CHECKED: usize = 10;

/// What one step showed. `None` where nothing was measured.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StepSignals {
    pub kl: Option<f64>,
    pub zero_variance_groups: Option<f64>,
    pub invalid_action_rate: Option<f64>,
    pub token_entropy: Option<f64>,
    /// On synthetic tasks that contain a signal.
    pub abstention_rate: Option<f64>,
    /// Mean and standard error.
    pub validation: Option<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Verdicts {
    pub warnings: Vec<StopRule>,
    /// The first limit that was passed. Training stops and the last good checkpoint is restored.
    pub stop: Option<StopRule>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
struct Window {
    values: VecDeque<f64>,
}

impl Window {
    fn push(&mut self, value: f64, size: usize) -> f64 {
        self.values.push_back(value);
        while self.values.len() > size {
            self.values.pop_front();
        }
        sum(self.values.iter().copied()) / self.values.len() as f64
    }
}

/// TR-33 to TR-38. Serializable, so a resumed run keeps its history.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StopMonitor {
    kl: Window,
    flat: Window,
    invalid_start: Option<f64>,
    entropy_start: Option<f64>,
    best: Option<f64>,
    regressions: u32,
}

impl StopMonitor {
    pub fn observe(&mut self, step: &StepSignals) -> Verdicts {
        let mut out = Verdicts::default();
        let mut judge = |rule, warn: bool, stop: bool| {
            if stop {
                out.stop = out.stop.or(Some(rule));
            } else if warn {
                out.warnings.push(rule);
            }
        };
        if let Some(kl) = step.kl {
            // A NaN compares false with every limit, so it is tested on its own.
            let average = self.kl.push(kl, 5);
            judge(
                StopRule::KlDrift,
                average > 0.03,
                average > 0.08 || average.is_nan(),
            );
        }
        if let Some(flat) = step.zero_variance_groups {
            let average = self.flat.push(flat, 20);
            let full = self.flat.values.len() == 20;
            judge(
                StopRule::RewardCollapse,
                full && average > 0.4,
                full && average > 0.7,
            );
        }
        if let Some(rate) = step.invalid_action_rate {
            let start = *self.invalid_start.get_or_insert(rate);
            judge(
                StopRule::InvalidActions,
                rate > 1.5 * start,
                rate > 2.0 * start && rate > 0.05,
            );
        }
        if let Some(entropy) = step.token_entropy {
            let start = *self.entropy_start.get_or_insert(entropy);
            judge(
                StopRule::EntropyCollapse,
                entropy < 0.5 * start,
                entropy < 0.25 * start,
            );
        }
        if let Some(rate) = step.abstention_rate {
            judge(StopRule::Abstention, rate > 0.5, rate > 0.8);
        }
        if let Some((score, error)) = step.validation {
            let best = self.best.map_or(score, |best| best.max(score));
            self.best = Some(best);
            self.regressions = if score < best - 2.0 * error {
                self.regressions + 1
            } else {
                0
            };
            judge(
                StopRule::ValidationRegression,
                score < best,
                self.regressions >= 3,
            );
        }
        out
    }

    /// Whether the last validation is the best one so far.
    #[must_use]
    pub fn is_best(&self, score: f64) -> bool {
        self.best.is_none_or(|best| score >= best)
    }
}

/// RW-09. `top` holds the highest-reward transcripts as `(q, claim is true on synthetic truth)`.
/// Only claims with planted truth can be checked; the caller keeps those before it takes the top
/// ones (`11b`, P2-M8). Fewer than [`AUDIT_MIN_CHECKED`] of them is a stop of its own: an audit
/// that checked nothing would otherwise pass.
#[must_use]
pub fn reward_audit(top: &[(f64, Option<bool>)]) -> Option<StopRule> {
    let checked = top.iter().filter(|(_, truth)| truth.is_some()).count();
    if top
        .iter()
        .any(|(q, truth)| *q > 0.0 && *truth == Some(false))
    {
        Some(StopRule::RewardHacking)
    } else if checked < AUDIT_MIN_CHECKED {
        Some(StopRule::AuditUnchecked)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn tr30_centers_by_group_and_scales_by_the_run() {
        let mut sigma = SigmaRun::default();
        let rewards = [1.0, 0.0, 0.5, 0.5, 0.2, 0.2];
        let a = advantages(&rewards, &[1, 1, 2, 2, 3, 3], &mut sigma).unwrap();
        // Deviations 0.5, 0 and 0: the average is 1/6.
        assert!((sigma.scale() - 1.0 / 6.0).abs() < 1e-15);
        assert_eq!(a.values, [3.0, -3.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((a.zero_variance_groups - 2.0 / 3.0).abs() < 1e-15);
    }

    /// Original GRPO divides by the group's deviation: a reward gap of 0.02 would then count as
    /// much as one of 1.
    #[test]
    fn tr30_small_gaps_give_small_advantages() {
        let mut sigma = SigmaRun::default();
        let a = advantages(&[1.0, 0.0, 0.52, 0.50], &[1, 1, 2, 2], &mut sigma).unwrap();
        assert!((a.values[0] / a.values[2] - 50.0).abs() < 1e-9);
    }

    #[test]
    fn tr30_scale_has_a_floor_and_a_memory() {
        let mut sigma = SigmaRun::default();
        let flat = advantages(&[0.3; 4], &[1; 4], &mut sigma).unwrap();
        assert_eq!((sigma.scale(), flat.values), (0.1, vec![0.0; 4]));
        let mut sigma = SigmaRun(Some(0.4));
        sigma.observe(0.2);
        assert!((sigma.scale() - 0.398).abs() < 1e-15);
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(advantages(&[0.0, bad], &[1, 1], &mut sigma).is_err());
        }
    }

    /// `TR_loss_parity`: the same rows, values and slopes as the Python workers check.
    #[test]
    fn tr_loss_parity() {
        #[derive(serde::Deserialize)]
        struct Row {
            logp: Vec<f64>,
            old: Vec<f64>,
            #[serde(rename = "ref")]
            parent: Vec<f64>,
            mask: Vec<bool>,
            advantage: f64,
        }
        #[derive(serde::Deserialize)]
        struct Case {
            normalization: String,
            beta: f64,
            loss: f64,
            kl_mean: f64,
            slope: Vec<f64>,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            clip: f64,
            token_budget: u32,
            rows: Vec<Row>,
            cases: Vec<Case>,
            adapter_hash_of_abc: localrsi_types::id::ContentHash,
        }
        let text = include_str!("../../../workers/fixtures/loss_parity.json");
        let fixture: Fixture = serde_json::from_str(text).unwrap();
        let rows: Vec<LossRow<'_>> = fixture
            .rows
            .iter()
            .map(|r| LossRow {
                logp: &r.logp,
                logp_old: &r.old,
                logp_ref: &r.parent,
                mask: &r.mask,
                advantage: r.advantage,
            })
            .collect();
        assert_eq!(fixture.cases.len(), 4);
        for case in &fixture.cases {
            let normalization = match case.normalization.as_str() {
                "dr_grpo" => Normalization::DrGrpo {
                    token_budget: fixture.token_budget,
                },
                _ => Normalization::Grpo,
            };
            let have = loss(&rows, fixture.clip, case.beta, normalization).unwrap();
            assert!((have.value / case.loss - 1.0).abs() < 1e-12);
            assert!((have.kl / case.kl_mean - 1.0).abs() < 1e-12);
            let slopes: Vec<f64> = have
                .gradient
                .iter()
                .zip(&fixture.rows)
                .flat_map(|(g, r)| g.iter().zip(&r.mask).filter(|(_, own)| **own))
                .map(|(g, _)| *g)
                .collect();
            assert_eq!(slopes.len(), case.slope.len());
            for (a, b) in slopes.iter().zip(&case.slope) {
                assert!((a - b).abs() < 1e-14, "{a} {b}");
            }
        }
        // The workers name adapters as the inference router does.
        assert_eq!(
            crate::adapter::adapter_hash(b"abc"),
            fixture.adapter_hash_of_abc
        );
    }

    fn row(n: usize, advantage: f64) -> (Vec<f64>, Vec<bool>, f64) {
        (vec![-1.0; n], vec![true; n], advantage)
    }

    fn at_start(rows: &[(Vec<f64>, Vec<bool>, f64)], normalization: Normalization) -> Loss {
        let rows: Vec<LossRow<'_>> = rows
            .iter()
            .map(|(logp, mask, advantage)| LossRow {
                logp,
                logp_old: logp,
                logp_ref: logp,
                mask,
                advantage: *advantage,
            })
            .collect();
        loss(&rows, 0.2, 0.02, normalization).unwrap()
    }

    /// RW-10. The gradient per token of a wrong answer: under GRPO it shrinks as the answer grows,
    /// under Dr. GRPO it does not.
    #[test]
    fn tr31_no_length_bias() {
        let push = |n, normalization| at_start(&[row(n, -1.0)], normalization).gradient[0][0];
        let fixed = Normalization::DrGrpo {
            token_budget: 1_024,
        };
        assert_eq!(push(10, fixed), push(1_000, fixed));
        assert!(
            (push(10, Normalization::Grpo) / push(1_000, Normalization::Grpo) - 100.0).abs() < 1e-9
        );
    }

    /// TR-03: tool output has no influence, whatever its log-probabilities are.
    #[test]
    fn tr_tool_mask() {
        let mask = [true, false, false, true];
        let run = |tool: f64| {
            let logp = [-0.5, tool, tool * 2.0, -0.7];
            let old = [-0.6, -9.0, -9.0, -0.7];
            let rows = [LossRow {
                logp: &logp,
                logp_old: &old,
                logp_ref: &old,
                mask: &mask,
                advantage: 0.8,
            }];
            loss(&rows, 0.2, 0.02, Normalization::DrGrpo { token_budget: 8 }).unwrap()
        };
        assert_eq!(run(-1.0), run(-7.0));
        assert_eq!(run(-1.0).gradient[0][1], 0.0);
    }

    proptest! {
        /// The analytic gradient equals central differences, away from the kinks of the clip.
        #[test]
        fn tr31_gradient_matches_finite_differences(
            tokens in prop::collection::vec((-3.0f64..-0.1, -0.5f64..0.5, -0.5f64..0.5, any::<bool>()), 1..8),
            advantage in -3.0f64..3.0,
            beta in 0.0f64..1.0,
        ) {
            let logp: Vec<f64> = tokens.iter().map(|t| t.0).collect();
            let old: Vec<f64> = tokens.iter().map(|t| t.0 + t.1).collect();
            let reference: Vec<f64> = tokens.iter().map(|t| t.0 + t.2).collect();
            let mask: Vec<bool> = tokens.iter().map(|t| t.3).collect();
            let kink = tokens.iter().any(|t| {
                let r = (-t.1).exp();
                (r - 0.8).abs() < 1e-3 || (r - 1.2).abs() < 1e-3
            });
            prop_assume!(!kink);
            let run = |logp: &[f64]| {
                let rows = [LossRow { logp, logp_old: &old, logp_ref: &reference, mask: &mask, advantage }];
                loss(&rows, 0.2, beta, Normalization::DrGrpo { token_budget: 16 }).unwrap()
            };
            let exact = run(&logp);
            prop_assert!(exact.kl >= 0.0);
            for t in 0..logp.len() {
                let shifted = |h: f64| {
                    let mut moved = logp.clone();
                    moved[t] += h;
                    run(&moved).value
                };
                let numeric = (shifted(1e-6) - shifted(-1e-6)) / 2e-6;
                prop_assert!((numeric - exact.gradient[0][t]).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn tr31_controller_stays_in_range() {
        let mut c = KlController::new(0.02, 0.01);
        c.observe(0.012);
        assert_eq!(c.beta, 0.02);
        c.observe(0.02);
        assert!((c.beta - 0.03).abs() < 1e-15);
        (0..50).for_each(|_| c.observe(1.0));
        assert_eq!(c.beta, 1.0);
        (0..99).for_each(|_| c.observe(0.0));
        assert_eq!(c.beta, 1e-4);
    }

    #[test]
    fn tr41_drops_stale_and_off_policy_rollouts() {
        let mut dropped = Dropped::default();
        let versions: Vec<bool> = (3..=8)
            .map(|v| admit(7, MAX_ADAPTER_LAG, v, None, &mut dropped))
            .collect();
        assert_eq!(versions, [false, false, true, true, true, false]);
        assert!(admit(7, 2, 7, Some(1.0), &mut dropped));
        assert!(!admit(7, 2, 7, Some(1.2), &mut dropped));
        assert!(!admit(7, 2, 7, Some(f64::NAN), &mut dropped));
        assert_eq!(
            dropped,
            Dropped {
                stale: 3,
                off_policy: 2
            }
        );
    }

    /// `tr_stop_limits`: each signal alone stops the run, and its near miss does not.
    #[test]
    fn tr_stop_limits() {
        type Case = (
            StopRule,
            usize,
            fn(usize) -> StepSignals,
            fn(usize) -> StepSignals,
        );
        let none = StepSignals::default;
        let cases: [Case; 6] = [
            (
                StopRule::KlDrift,
                5,
                |_| StepSignals {
                    kl: Some(0.09),
                    ..StepSignals::default()
                },
                |i| StepSignals {
                    kl: Some(if i == 4 { 0.3 } else { 0.02 }),
                    ..StepSignals::default()
                },
            ),
            (
                StopRule::RewardCollapse,
                20,
                |_| StepSignals {
                    zero_variance_groups: Some(0.75),
                    ..StepSignals::default()
                },
                |_| StepSignals {
                    zero_variance_groups: Some(0.65),
                    ..StepSignals::default()
                },
            ),
            (
                StopRule::InvalidActions,
                2,
                |i| StepSignals {
                    invalid_action_rate: Some([0.03, 0.07][i]),
                    ..StepSignals::default()
                },
                |i| StepSignals {
                    invalid_action_rate: Some([0.01, 0.04][i]),
                    ..StepSignals::default()
                },
            ),
            (
                StopRule::EntropyCollapse,
                2,
                |i| StepSignals {
                    token_entropy: Some([1.0, 0.2][i]),
                    ..StepSignals::default()
                },
                |i| StepSignals {
                    token_entropy: Some([1.0, 0.3][i]),
                    ..StepSignals::default()
                },
            ),
            (
                StopRule::Abstention,
                1,
                |_| StepSignals {
                    abstention_rate: Some(0.85),
                    ..StepSignals::default()
                },
                |_| StepSignals {
                    abstention_rate: Some(0.75),
                    ..StepSignals::default()
                },
            ),
            (
                StopRule::ValidationRegression,
                4,
                |i| StepSignals {
                    validation: Some(([0.5, 0.3, 0.3, 0.3][i], 0.05)),
                    ..StepSignals::default()
                },
                |i| StepSignals {
                    validation: Some(([0.5, 0.3, 0.45, 0.3][i], 0.05)),
                    ..StepSignals::default()
                },
            ),
        ];
        for (rule, steps, bad, close) in cases {
            let run = |signal: fn(usize) -> StepSignals| {
                let mut monitor = StopMonitor::default();
                (0..steps)
                    .map(|i| monitor.observe(&signal(i)))
                    .collect::<Vec<_>>()
            };
            let hit = run(bad);
            assert_eq!(hit.last().unwrap().stop, Some(rule));
            assert!(
                hit[..steps - 1]
                    .iter()
                    .all(|v| v.stop.is_none() || rule == StopRule::KlDrift)
            );
            assert!(run(close).iter().all(|v| v.stop.is_none()), "{rule:?}");
        }
        assert_eq!(StopMonitor::default().observe(&none()), Verdicts::default());
        let honest: Vec<(f64, Option<bool>)> = (0..AUDIT_MIN_CHECKED)
            .map(|i| (0.8, Some(i % 2 == 0)))
            .map(|(q, truth)| {
                if truth == Some(false) {
                    (0.0, truth)
                } else {
                    (q, truth)
                }
            })
            .collect();
        assert_eq!(reward_audit(&honest), None);
        assert_eq!(
            reward_audit(&[(0.1, Some(false))]),
            Some(StopRule::RewardHacking)
        );
    }

    /// `11b`, P2-M8: an audit whose claims have no planted truth checks nothing, so it cannot
    /// pass. Unchecked claims do not count towards the 10.
    #[test]
    fn p2_m8_an_audit_needs_ten_checked_claims() {
        assert_eq!(reward_audit(&[]), Some(StopRule::AuditUnchecked));
        let real = vec![(0.9, None); 20];
        assert_eq!(reward_audit(&real), Some(StopRule::AuditUnchecked));
        let mut few: Vec<(f64, Option<bool>)> = vec![(0.9, Some(true)); AUDIT_MIN_CHECKED - 1];
        few.extend(vec![(0.95, None); 11]);
        assert_eq!(reward_audit(&few), Some(StopRule::AuditUnchecked));
        few.push((0.9, Some(true)));
        assert_eq!(reward_audit(&few), None);
        // A false claim with a reward is hacking whatever the count.
        assert_eq!(
            reward_audit(&[(0.9, None), (0.4, Some(false))]),
            Some(StopRule::RewardHacking)
        );
    }
}
