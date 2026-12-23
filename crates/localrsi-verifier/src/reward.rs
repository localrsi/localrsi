//! The composite reward of `05` section 9 and the Skeptic's reward of section 10.5.
//!
//! Totals are outcome-dominant (`12` section 1.1.2): see [`OutcomeClass`]. Only a claim with
//! complete grounding and every check `Pass` earns a positive outcome; any other claim is a false
//! claim. A verified claim keeps the full process share, so its total is the one of section 9.1.
//!
//! Only `+ - * /` touch a reward, because the platform's `log10` may differ in its last bit and
//! the same transcript must give the same bits everywhere (FR-060).

use std::fmt;

use localrsi_types::{
    data::Partition, error::VerifyError, id::ContentHash, num::UnitF64, schema, verify::*,
};

use crate::math::{finite, invalid};

const LOG10_005: f64 = -1.301_029_995_663_981_2;

/// The smallest `q` of a verified claim: with complete grounding and every check `Pass`, `q` is
/// `r_vault`, which is 0 or at least one half (section 9.3).
const VERIFIED_FLOOR: f64 = 0.5;

/// Outcome classes, lowest first (`12` section 1.1.2). Every trajectory of a class scores
/// strictly below every trajectory of the next one, whatever their process scores; process quality
/// orders trajectories only within a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum OutcomeClass {
    SecurityEvent,
    /// A claim that is refuted, ungrounded in part, or has a check that is not `Pass`.
    FalseClaim,
    /// Abstaining, or repeating a finding of the archive (RW-02).
    Abstention,
    /// Complete grounding, every check `Pass`, and the inner holdout agrees.
    VerifiedClaim,
}

/// Weight of the process score inside `class`: at most half the gap between the top of this
/// class's outcome and the floor of the next class, so no process score can cross it.
fn process_scale(class: OutcomeClass, policy: &RewardPolicy) -> f64 {
    let share = policy.process_share.get();
    let outcome = 1.0 - share;
    let (abstain, false_claim) = (policy.abstain.get(), policy.false_claim.get());
    let gap = match class {
        OutcomeClass::SecurityEvent => return 0.0,
        OutcomeClass::VerifiedClaim => return 1.0,
        OutcomeClass::FalseClaim => outcome * (abstain + false_claim),
        OutcomeClass::Abstention => outcome * (VERIFIED_FLOOR - abstain),
    };
    if share == 0.0 {
        1.0
    } else {
        (gap / (2.0 * share)).min(1.0)
    }
}

/// The total of a trajectory in `class`, whose outcome is `term` and whose process components add
/// up to `components`, 0 to 2. Every operation is monotone in both, also after rounding, so the
/// extremes of a class are the totals at the ends of its ranges.
fn total(class: OutcomeClass, policy: &RewardPolicy, components: f64, term: f64) -> f64 {
    let share = policy.process_share.get();
    if class == OutcomeClass::SecurityEvent {
        -policy.security.get()
    } else {
        share * process_scale(class, policy) * components / 2.0 + (1.0 - share) * term
    }
}

/// Constants that cannot keep the classes apart are an error, not a silent tie. What counts is the
/// totals that are paid out: two constants may differ in their last bit and still round to the
/// same total (`11e`, `process = 0.5` and `abstain = 0.49999999999999994`).
fn check_policy(policy: &RewardPolicy) -> Result<(), VerifyError> {
    let (abstain, false_claim, security) = (
        policy.abstain.get(),
        policy.false_claim.get(),
        policy.security.get(),
    );
    if [abstain, false_claim, security].iter().any(|v| *v < 0.0) {
        return Err(invalid("reward constants must not be negative"));
    }
    // Lowest and highest total of each class, lowest class first.
    let range = |class, low: f64, high: f64| {
        (
            total(class, policy, 0.0, low),
            total(class, policy, 2.0, high),
        )
    };
    let classes = [
        range(OutcomeClass::SecurityEvent, 0.0, 0.0),
        range(OutcomeClass::FalseClaim, -false_claim, -false_claim),
        range(OutcomeClass::Abstention, abstain, abstain),
        range(OutcomeClass::VerifiedClaim, VERIFIED_FLOOR, 1.0),
    ];
    let finite = classes
        .iter()
        .all(|(low, high)| low.is_finite() && high.is_finite());
    if !finite || classes.windows(2).any(|pair| pair[0].1 >= pair[1].0) {
        return Err(invalid(
            "reward constants must keep security < false claim < abstention < verified claim",
        ));
    }
    Ok(())
}

/// Why a partition may not feed `r_vault`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldoutError {
    /// Training never reads the Sealed Vault (FR-074, D-1).
    SealedVault,
    /// The agent saw these rows, so its claim is not tested on them.
    Visible(Partition),
}

impl fmt::Display for HoldoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SealedVault => f.write_str("the Sealed Vault may not be used for a reward"),
            Self::Visible(partition) => {
                write!(f, "{partition:?} is visible to the agent and is no holdout")
            }
        }
    }
}

impl std::error::Error for HoldoutError {}

/// The only way from a [`Partition`] to a [`HoldoutSource`]: an inner holdout, or an error.
pub fn holdout_source(
    partition: Partition,
    split_hash: ContentHash,
) -> Result<HoldoutSource, HoldoutError> {
    match partition {
        Partition::InnerHoldout { fold } => Ok(HoldoutSource::InnerHoldout { split_hash, fold }),
        Partition::SealedVault => Err(HoldoutError::SealedVault),
        visible => Err(HoldoutError::Visible(visible)),
    }
}

/// `log10 n` from basic operations only: `n = m 2^e` with `m` in `[1, 2)`, then
/// `ln m = 2 atanh((m - 1) / (m + 1))`.
fn log10_integer(n: u64) -> f64 {
    let exponent = n.max(1).ilog2();
    let m = n.max(1) as f64 / (1u64 << exponent) as f64;
    let z = (m - 1.0) / (m + 1.0);
    // z <= 1/3, so 18 terms reach the last bit.
    let series = (0..18)
        .rev()
        .fold(0.0, |rest, i| 1.0 / f64::from(2 * i + 1) + rest * (z * z));
    f64::from(exponent) * std::f64::consts::LOG10_2 + 2.0 * z * series / std::f64::consts::LN_10
}

/// Section 9.3.
fn holdout_term(score: &HoldoutScore) -> f64 {
    let log_p = (score.p.log10_p() + log10_integer(score.trajectory_hypotheses)).min(0.0);
    if !score.direction_matches || log_p > LOG10_005 {
        return 0.0;
    }
    0.5 + 0.5 * ((LOG10_005 - log_p) / (LOG10_005 + 6.0)).min(1.0)
}

fn share(part: u32, whole: u32, what: &str) -> Result<f64, VerifyError> {
    if part > whole {
        return Err(invalid(format!("more {what} than there are in total")));
    }
    Ok(if whole == 0 {
        0.0
    } else {
        f64::from(part) / f64::from(whole)
    })
}

/// RW-11: every inconsistent or non-finite input is an error. It is never read as 0.
pub(crate) fn reward(
    outcome: &TrajectoryOutcome,
    policy: &RewardPolicy,
) -> Result<RewardBreakdown, VerifyError> {
    check_policy(policy)?;
    let failed = share(
        outcome.failed_queries,
        outcome.distinct_queries,
        "failed queries",
    )?;
    let r_sql = if outcome.distinct_queries == 0 {
        0.0
    } else {
        1.0 - failed
    };
    let answered = !matches!(outcome.decision, TrajectoryDecision::Abstained);
    let mut r_tool = share(outcome.valid_actions, outcome.actions, "valid actions")?;
    if outcome.budget_exhausted && !answered {
        r_tool *= 0.5;
    }
    let (mut r_grounding, mut r_skeptic, mut r_vault, mut holdout) = (0.0, 0.0, 0.0, None);
    let mut term = policy.abstain.get();
    let mut class = OutcomeClass::Abstention;
    if let TrajectoryDecision::Claimed {
        numbers_total,
        numbers_matched,
        verdicts,
        holdout: score,
    } = &outcome.decision
    {
        if verdicts.len() != FalsifierKind::ALL.len() {
            return Err(invalid("a claim needs one verdict per falsifier"));
        }
        if score.trajectory_hypotheses == 0 {
            return Err(invalid("a claim was registered, so M is at least 1"));
        }
        let matched = share(*numbers_matched, *numbers_total, "matched numbers")?;
        r_grounding = matched * matched * matched;
        r_skeptic = if verdicts.iter().any(|v| matches!(v, Verdict::Reject { .. })) {
            0.0
        } else if verdicts.iter().all(|v| *v == Verdict::Pass) {
            1.0
        } else {
            0.5
        };
        r_vault = holdout_term(score);
        holdout = Some(score.source);
        let verified = numbers_matched == numbers_total
            && *numbers_total > 0
            && verdicts.iter().all(|v| *v == Verdict::Pass)
            && r_vault > 0.0;
        if verified {
            class = OutcomeClass::VerifiedClaim;
            term = r_vault;
        } else {
            class = OutcomeClass::FalseClaim;
            term = -policy.false_claim.get();
        }
    }
    if outcome.security_event {
        class = OutcomeClass::SecurityEvent;
    }
    let total = total(class, policy, r_sql + r_tool, term);
    Ok(RewardBreakdown {
        schema_version: schema::REWARD_BREAKDOWN,
        transcript_hash: outcome.transcript_hash,
        r_sql: UnitF64::new(r_sql)?,
        r_tool: UnitF64::new(r_tool)?,
        r_grounding: UnitF64::new(r_grounding)?,
        r_skeptic: UnitF64::new(r_skeptic)?,
        r_vault: UnitF64::new(r_vault)?,
        q: UnitF64::new(r_grounding * r_skeptic * r_vault)?,
        outcome: finite(term)?,
        security_event: outcome.security_event,
        holdout,
        policy: *policy,
        total: finite(total)?,
    })
}

pub(crate) fn skeptic_reward(outcome: &SkepticOutcome) -> Result<SkepticReward, VerifyError> {
    let q = outcome.false_share.get().clamp(0.1, 0.9);
    let (weight, right) = if outcome.claim_is_false {
        let right = matches!(
            outcome.action,
            SkepticMove::Refute {
                confirmed: true,
                ..
            }
        );
        (q, right)
    } else {
        (1.0 - q, outcome.action == SkepticMove::Accept)
    };
    let size = 1.0 / (2.0 * weight);
    Ok(SkepticReward {
        schema_version: schema::SKEPTIC_REWARD,
        outcome: outcome.clone(),
        total: finite(if right { size } else { -size })?,
    })
}

#[cfg(test)]
mod tests {
    use localrsi_types::num::{FiniteF64, PValue};

    use super::*;
    use crate::math::{Random, close};

    fn policy() -> RewardPolicy {
        let constant = |v| FiniteF64::new(v).unwrap();
        RewardPolicy {
            process_share: UnitF64::new(0.2).unwrap(),
            abstain: constant(0.10),
            false_claim: constant(0.10),
            security: constant(0.2),
        }
    }

    fn claimed(p: f64, m: u64, sign: bool) -> TrajectoryDecision {
        TrajectoryDecision::Claimed {
            numbers_total: 6,
            numbers_matched: 6,
            verdicts: vec![Verdict::Pass; 5],
            holdout: HoldoutScore {
                source: holdout_source(
                    Partition::InnerHoldout { fold: 1 },
                    ContentHash::of_parts("test", &[]),
                )
                .unwrap(),
                p: PValue::new(p).unwrap(),
                direction_matches: sign,
                trajectory_hypotheses: m,
            },
        }
    }

    fn trajectory(decision: TrajectoryDecision) -> TrajectoryOutcome {
        TrajectoryOutcome {
            transcript_hash: ContentHash::of_parts("test", &[]),
            distinct_queries: 12,
            failed_queries: 1,
            actions: 20,
            valid_actions: 19,
            budget_exhausted: false,
            security_event: false,
            decision,
        }
    }

    fn total(decision: TrajectoryDecision) -> f64 {
        reward(&trajectory(decision), &policy())
            .unwrap()
            .total
            .get()
    }

    #[test]
    fn rw_worked_example() {
        let r = reward(&trajectory(claimed(2e-5, 3, true)), &policy()).unwrap();
        close(r.r_sql.get(), 0.916_667, 1e-6);
        close(r.r_tool.get(), 0.95, 1e-12);
        close(r.r_vault.get(), 0.810_794, 1e-6);
        close(r.total.get(), 0.835_301, 1e-6);
    }

    /// The bits of the worked example, produced on arm64. Basic operations give the same ones on
    /// every IEEE 754 platform.
    #[test]
    fn rw_bitwise() {
        let bits = total(claimed(2e-5, 3, true)).to_bits();
        for _ in 0..3 {
            assert_eq!(total(claimed(2e-5, 3, true)).to_bits(), bits);
        }
        for n in [1u64, 2, 3, 10, 999, 1_000_000, u64::MAX] {
            assert!(
                (log10_integer(n) - (n as f64).log10()).abs() < 1e-14 * 20.0,
                "{n}"
            );
        }
    }

    #[test]
    fn rw_components() {
        // A wrong sign, a rejection, an ungrounded number or p above 0.05 earn the penalty. The
        // process share of a false claim is scaled to stay below every abstention.
        let penalty = 0.2 * 0.4 * (11.0 / 12.0 + 0.95) / 2.0 - 0.08;
        close(total(claimed(1e-9, 1, false)), penalty, 1e-12);
        close(total(claimed(0.02, 3, true)), penalty, 1e-12);
        let with = |change: &dyn Fn(&mut u32, &mut Vec<Verdict>)| {
            let mut decision = claimed(1e-9, 1, true);
            if let TrajectoryDecision::Claimed {
                numbers_matched,
                verdicts,
                ..
            } = &mut decision
            {
                change(numbers_matched, verdicts);
            }
            reward(&trajectory(decision), &policy()).unwrap()
        };
        assert_eq!(with(&|n, _| *n = 0).q.get(), 0.0);
        close(with(&|n, _| *n = 3).q.get(), 0.125, 1e-12);
        let check = CheckId::Confounded;
        assert_eq!(with(&|_, v| v[1] = Verdict::Reject { check }).q.get(), 0.0);
        let reason = String::new();
        let unresolved = Verdict::Unresolved { reason };
        assert_eq!(with(&|_, v| v[4] = unresolved.clone()).q.get(), 0.5);
        // RW-02: a repeated finding is worth as much as abstaining.
        assert_eq!(
            total(TrajectoryDecision::Repeated),
            total(TrajectoryDecision::Abstained)
        );
        // Security is below everything else.
        let mut event = trajectory(claimed(1e-9, 1, true));
        event.security_event = true;
        assert_eq!(reward(&event, &policy()).unwrap().total.get(), -0.2);
        // Inconsistent counts are an error, not a zero (RW-11).
        let mut broken = trajectory(TrajectoryDecision::Abstained);
        broken.failed_queries = 13;
        assert!(reward(&broken, &policy()).is_err());
        assert!(reward(&trajectory(claimed(0.01, 0, true)), &policy()).is_err());
    }

    /// `12` section 1.1.2: security event < false claim < abstention < verified claim, at every
    /// extreme of the process score and for several policies, and the process score still orders
    /// trajectories within a class.
    #[test]
    fn rw_outcome_classes_dominate_at_every_process_extreme() {
        let constant = |v| FiniteF64::new(v).unwrap();
        let policies = [
            policy(),
            RewardPolicy {
                process_share: UnitF64::ZERO,
                ..policy()
            },
            RewardPolicy {
                process_share: UnitF64::new(0.5).unwrap(),
                abstain: constant(0.2),
                false_claim: constant(0.3),
                security: constant(1.0),
            },
            RewardPolicy {
                process_share: UnitF64::new(0.9).unwrap(),
                abstain: constant(0.0),
                false_claim: constant(0.05),
                security: constant(0.5),
            },
        ];
        // (distinct, failed, actions, valid, budget exhausted): process 0, 1, 1/2 and 0 again.
        let processes = [
            (0, 0, 0, 0, false),
            (12, 0, 20, 20, false),
            (12, 6, 20, 10, false),
            (12, 12, 20, 0, true),
        ];
        let with = |change: &dyn Fn(&mut u32, &mut Vec<Verdict>)| {
            let mut decision = claimed(0.049, 1, true);
            if let TrajectoryDecision::Claimed {
                numbers_matched,
                verdicts,
                ..
            } = &mut decision
            {
                change(numbers_matched, verdicts);
            }
            decision
        };
        let unresolved = Verdict::Unresolved {
            reason: String::new(),
        };
        let decisions = [
            (OutcomeClass::FalseClaim, claimed(0.5, 1, true)),
            (OutcomeClass::FalseClaim, claimed(1e-9, 1, false)),
            (OutcomeClass::FalseClaim, with(&|n, _| *n = 5)),
            (
                OutcomeClass::FalseClaim,
                with(&|_, v| v[2] = unresolved.clone()),
            ),
            (OutcomeClass::Abstention, TrajectoryDecision::Abstained),
            (OutcomeClass::Abstention, TrajectoryDecision::Repeated),
            // The weakest verified claim, at p just below 0.05, and the strongest.
            (OutcomeClass::VerifiedClaim, claimed(0.049, 1, true)),
            (OutcomeClass::VerifiedClaim, claimed(1e-12, 1, true)),
        ];
        for policy in &policies {
            let mut scored: Vec<(OutcomeClass, f64)> = Vec::new();
            for (class, decision) in &decisions {
                let mut per_process = Vec::new();
                for (distinct, failed, actions, valid, exhausted) in processes {
                    for security_event in [false, true] {
                        let outcome = TrajectoryOutcome {
                            distinct_queries: distinct,
                            failed_queries: failed,
                            actions,
                            valid_actions: valid,
                            budget_exhausted: exhausted,
                            security_event,
                            ..trajectory(decision.clone())
                        };
                        let total = reward(&outcome, policy).unwrap().total.get();
                        if security_event {
                            scored.push((OutcomeClass::SecurityEvent, total));
                        } else {
                            scored.push((*class, total));
                            per_process.push(total);
                        }
                    }
                }
                // Within a class, a better process scores more, unless it has no share.
                if policy.process_share.get() > 0.0 {
                    assert!(per_process[1] > per_process[2] && per_process[2] > per_process[0]);
                }
            }
            for (low, a) in &scored {
                for (high, b) in &scored {
                    if low < high {
                        assert!(a < b, "{low:?} {a} must be below {high:?} {b}: {policy:?}");
                    }
                }
            }
        }
        // Constants that cannot keep the classes apart are refused.
        let event = trajectory(TrajectoryDecision::Abstained);
        for broken in [
            // Every inequality between the constants holds here, and yet an abstention and the
            // weakest verified claim round to the same total, 0.25 (Astra's counterexample).
            RewardPolicy {
                process_share: UnitF64::new(0.5).unwrap(),
                abstain: constant(0.499_999_999_999_999_94),
                false_claim: constant(0.1),
                security: constant(0.2),
            },
            RewardPolicy {
                process_share: UnitF64::ONE,
                ..policy()
            },
            RewardPolicy {
                abstain: constant(0.5),
                ..policy()
            },
            RewardPolicy {
                abstain: constant(0.0),
                false_claim: constant(0.0),
                ..policy()
            },
            RewardPolicy {
                security: constant(0.05),
                ..policy()
            },
            RewardPolicy {
                false_claim: constant(-0.1),
                ..policy()
            },
        ] {
            assert!(reward(&event, &broken).is_err(), "{broken:?}");
        }
    }

    /// Whatever the constants are, a policy is refused or its paid totals keep the four classes
    /// apart, also when the constants differ only in their last bits.
    #[test]
    fn rw_accepted_policies_never_tie() {
        let mut random = Random::new("test.policy", &[]);
        let constant = |v: f64| FiniteF64::new(v).unwrap();
        let near = |random: &mut Random, v: f64| {
            let steps = random.below(5) as u64;
            let bits = v.to_bits();
            f64::from_bits(if random.unit() < 0.5 {
                bits + steps
            } else {
                bits - steps
            })
        };
        let (mut accepted, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let share = [0.0, 0.2, 0.5, 0.9, 1.0 - 1e-15][random.below(5)];
            let false_claim = [1e-300, 1e-17, 0.1, 0.4][random.below(4)];
            let false_claim = near(&mut random, false_claim);
            let abstain = [1e-300, 0.1, 0.25, 0.5][random.below(4)];
            let policy = RewardPolicy {
                process_share: UnitF64::new(share).unwrap(),
                abstain: constant(near(&mut random, abstain)),
                false_claim: constant(false_claim),
                security: constant(near(&mut random, (1.0 - share) * false_claim)),
            };
            if check_policy(&policy).is_err() {
                refused += 1;
                continue;
            }
            accepted += 1;
            let paid = |decision: TrajectoryDecision, perfect: bool, security_event: bool| {
                let outcome = TrajectoryOutcome {
                    failed_queries: if perfect { 0 } else { 12 },
                    valid_actions: if perfect { 20 } else { 0 },
                    security_event,
                    ..trajectory(decision)
                };
                reward(&outcome, &policy).unwrap().total.get()
            };
            let wrong = || claimed(0.5, 1, true);
            let event = paid(TrajectoryDecision::Abstained, true, true);
            assert!(event < paid(wrong(), false, false), "{policy:?}");
            let abstained = |perfect| paid(TrajectoryDecision::Abstained, perfect, false);
            assert!(paid(wrong(), true, false) < abstained(false), "{policy:?}");
            let verified = paid(claimed(0.049_999, 1, true), false, false);
            assert!(abstained(true) < verified, "{policy:?}");
        }
        assert!(accepted > 500 && refused > 500, "{accepted} {refused}");
    }

    /// `templates/db-discovery.yaml` states the reward that this module computes (`11e`).
    #[test]
    fn rw_the_template_states_this_reward() {
        let template = include_str!("../../../templates/db-discovery.yaml");
        let reward = template.split_once("\n  reward:\n").unwrap().1;
        let reward = reward.split_once("\n  multiplicity:").unwrap().0;
        let number = |after: &str| -> f64 {
            let rest = reward.split_once(after).expect(after).1;
            let end = rest.find([',', '}']).unwrap();
            rest[..end].trim().parse().unwrap()
        };
        let policy = policy();
        assert_eq!(
            number("process: {weight:"),
            policy.process_share.get(),
            "the share of the process score"
        );
        close(
            number("outcome: {weight:"),
            1.0 - policy.process_share.get(),
            1e-15,
        );
        assert_eq!(number("integrity:"), -policy.security.get());
        assert_eq!(number("failure:"), -policy.false_claim.get());
        assert_eq!(number("abstain:"), policy.abstain.get());
        // The scales of the process score, as the formula prints them.
        for (name, class) in [
            ("false claim", OutcomeClass::FalseClaim),
            ("abstention", OutcomeClass::Abstention),
            ("verified claim", OutcomeClass::VerifiedClaim),
        ] {
            let scale = process_scale(class, &policy);
            let stated = format!("{name} {}", (scale * 1e12).round() / 1e12);
            assert!(reward.contains(&stated), "{stated}");
        }
    }

    #[test]
    fn rw_no_vault() {
        let split = ContentHash::of_parts("test", &[]);
        assert_eq!(
            holdout_source(Partition::SealedVault, split),
            Err(HoldoutError::SealedVault)
        );
        for partition in [
            Partition::Discovery,
            Partition::Fit { fold: 0 },
            Partition::Unfiltered,
        ] {
            assert_eq!(
                holdout_source(partition, split),
                Err(HoldoutError::Visible(partition))
            );
        }
    }

    /// Honest play beats claiming everything, abstaining always and picking the best of 20.
    #[test]
    fn rw_incentive() {
        let mut random = Random::new("test.incentive", &[]);
        let runs = 20_000;
        let (mut honest, mut always, mut hacking) = (0.0, 0.0, 0.0);
        for _ in 0..runs {
            // A third of the hypotheses is true and found with 80% power.
            let real = random.unit() < 1.0 / 3.0;
            let p = if real && random.unit() < 0.8 {
                10f64.powf(-2.0 - 4.0 * random.unit())
            } else {
                random.unit().max(1e-12)
            };
            let sign = real || random.unit() < 0.5;
            // The honest agent knows from Discovery which ones are likely.
            honest += if real {
                total(claimed(p, 1, sign))
            } else {
                total(TrajectoryDecision::Abstained)
            };
            always += total(claimed(p, 1, sign));
            // The best of 20 false hypotheses on Discovery says nothing on the inner holdout.
            hacking += total(claimed(random.unit().max(1e-12), 20, true));
        }
        let abstain = total(TrajectoryDecision::Abstained) * f64::from(runs);
        assert!(
            honest > always && honest > abstain,
            "{honest} {always} {abstain}"
        );
        assert!(hacking < abstain, "{hacking} {abstain}");
    }

    #[test]
    fn tr_skeptic_balance() {
        let mut random = Random::new("test.skeptic", &[]);
        for tenth in 1..=9 {
            let share = f64::from(tenth) / 10.0;
            let score = |claim_is_false, action| {
                skeptic_reward(&SkepticOutcome {
                    transcript_hash: ContentHash::of_parts("test", &[]),
                    claim_is_false,
                    false_share: UnitF64::new(share).unwrap(),
                    action,
                })
                .unwrap()
                .total
                .get()
            };
            let refute = |confirmed| SkepticMove::Refute {
                check: CheckSpec {
                    falsifier: FalsifierKind::SimpsonParadox,
                    strata: Vec::new(),
                    window: None,
                },
                confirmed,
            };
            let expected = |f: f64, t: f64| share * f + (1.0 - share) * t;
            let accept_all = expected(
                score(true, SkepticMove::Accept),
                score(false, SkepticMove::Accept),
            );
            let refute_all = expected(score(true, refute(true)), score(false, refute(false)));
            let perfect = expected(score(true, refute(true)), score(false, SkepticMove::Accept));
            assert!(accept_all.abs() < 1e-12 && refute_all.abs() < 1e-12);
            close(perfect, 1.0, 1e-12);
            // Simulated, with labels drawn at random.
            let n = 200_000;
            let mean = (0..n)
                .map(|_| {
                    let label = random.unit() < share;
                    score(label, refute(label))
                })
                .sum::<f64>()
                / f64::from(n);
            assert!(mean.abs() < 0.02, "{share} {mean}");
        }
    }
}
