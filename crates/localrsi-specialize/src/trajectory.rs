//! Verified trajectories, and what Tier 1 learns from them (`05` section 10.3).

use std::collections::{BTreeMap, BTreeSet};

use localrsi_types::{
    error::SwarmError,
    id::{ContentHash, HypothesisId},
    inference::ChatMessage,
    redact::Redacted,
    verify::{RewardBreakdown, TrajectoryDecision, TrajectoryOutcome},
};
use serde::{Deserialize, Serialize};

use crate::math::{Random, insufficient};

/// Fewest trajectories and databases for RFT. Fewer end with exit code 4.
const RFT_MIN: usize = 200;
const RFT_MIN_DATABASES: usize = 5;
const PER_TASK: usize = 4;
/// `R_w - R_l`.
const DPO_GAP: f64 = 0.2;

/// Token IDs of one whole conversation. `mask` is `true` for tokens that the model wrote.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TokenRow {
    pub tokens: Vec<u32>,
    pub mask: Vec<bool>,
    /// 0 where the mask is `false`.
    pub logprobs: Vec<f32>,
}

impl TokenRow {
    #[must_use]
    pub fn model_tokens(&self) -> usize {
        self.mask.iter().filter(|m| **m).count()
    }
}

/// What a synthetic database knows about a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskTruth {
    /// There is something to find.
    Signal,
    /// Declining is the right answer.
    Null,
}

/// One finished and scored trajectory. The reward comes from the verifier, on the inner holdout or
/// on planted truth; the type of its source cannot name the Sealed Vault (FR-074).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedTrajectory {
    pub task: String,
    /// Trajectories with the same prompt.
    pub group: u64,
    pub database: ContentHash,
    pub truth: Option<TaskTruth>,
    /// Whether the claim matches planted truth. `None` on real data or without a claim.
    pub claim_is_true: Option<bool>,
    pub hypothesis: Option<HypothesisId>,
    /// Hash of the queries, in order.
    pub sql_hash: ContentHash,
    pub adapter_version: u64,
    pub messages: Vec<ChatMessage>,
    pub row: TokenRow,
    pub outcome: TrajectoryOutcome,
    pub reward: RewardBreakdown,
}

impl VerifiedTrajectory {
    #[must_use]
    pub fn total(&self) -> f64 {
        self.reward.total.get()
    }

    #[must_use]
    pub fn abstained(&self) -> bool {
        matches!(self.outcome.decision, TrajectoryDecision::Abstained)
    }

    /// Every verifier passed: grounded, not refuted, and confirmed on the holdout.
    #[must_use]
    pub fn passed(&self) -> bool {
        let r = &self.reward;
        !r.security_event
            && match self.outcome.decision {
                TrajectoryDecision::Claimed { .. } => {
                    r.r_grounding.get() == 1.0
                        && r.r_skeptic.get() == 1.0
                        && r.r_vault.get() > 0.0
                        && self.claim_is_true != Some(false)
                }
                TrajectoryDecision::Abstained => self.truth == Some(TaskTruth::Null),
                TrajectoryDecision::Repeated => false,
            }
    }

    pub(crate) fn id(&self) -> [u8; 16] {
        let mut out = [0; 16];
        let hash = ContentHash::of_parts(
            "localrsi.trajectory.v1",
            &[&self.outcome.transcript_hash.0, &self.group.to_le_bytes()],
        );
        out.copy_from_slice(&hash.0[..16]);
        out
    }
}

/// Best first; ties by transcript, so the choice never depends on arrival order.
fn by_reward(a: &&VerifiedTrajectory, b: &&VerifiedTrajectory) -> std::cmp::Ordering {
    b.total()
        .total_cmp(&a.total())
        .then(a.outcome.transcript_hash.cmp(&b.outcome.transcript_hash))
        .then(a.group.cmp(&b.group))
}

/// The RFT set: trajectories that passed every verifier, without repeats, and with 10% to 25%
/// justified abstentions.
pub fn select_rft(
    all: &[VerifiedTrajectory],
    seed: u64,
) -> Result<Vec<&VerifiedTrajectory>, SwarmError> {
    let mut passed: Vec<&VerifiedTrajectory> = all.iter().filter(|t| t.passed()).collect();
    passed.sort_by(by_reward);
    let mut hypotheses = BTreeSet::new();
    let mut per_task: BTreeMap<&str, BTreeSet<ContentHash>> = BTreeMap::new();
    let (mut claims, mut declined) = (vec![], vec![]);
    for t in passed {
        if t.hypothesis.is_some_and(|h| hypotheses.contains(&h)) {
            continue;
        }
        let queries = per_task.entry(&t.task).or_default();
        if queries.len() >= PER_TASK || !queries.insert(t.sql_hash) {
            continue;
        }
        hypotheses.extend(t.hypothesis);
        if t.abstained() {
            &mut declined
        } else {
            &mut claims
        }
        .push(t);
    }
    if declined.is_empty() {
        return Err(insufficient(
            "RFT: correct abstentions on synthetic null tasks",
            1,
            0,
        ));
    }
    // d / (c + d) <= 25% and >= 10%.
    let mut random = Random::new("localrsi.rft_balance.v1", &[&seed.to_le_bytes()]);
    random.shuffle(&mut declined);
    declined.truncate((claims.len() / 3).max(1));
    claims.truncate(declined.len() * 9);
    let mut out = claims;
    out.append(&mut declined);
    let databases = out
        .iter()
        .map(|t| t.database)
        .collect::<BTreeSet<_>>()
        .len();
    if out.len() < RFT_MIN {
        return Err(insufficient(
            "RFT: verified trajectories",
            RFT_MIN as u64,
            out.len() as u64,
        ));
    }
    if databases < RFT_MIN_DATABASES {
        return Err(insufficient(
            "RFT: databases",
            RFT_MIN_DATABASES as u64,
            databases as u64,
        ));
    }
    random.shuffle(&mut out);
    Ok(out)
}

/// `(chosen, rejected)` for one prompt.
pub type Pair<'a> = (&'a VerifiedTrajectory, &'a VerifiedTrajectory);

/// DPO pairs: the same prompt, a reward gap of at least 0.2, and lengths within a factor of 2, so
/// that length is not what separates them. Each trajectory is used once, so no single good answer
/// dominates the set.
#[must_use]
pub fn dpo_pairs(all: &[VerifiedTrajectory]) -> Vec<Pair<'_>> {
    let mut groups: BTreeMap<u64, Vec<&VerifiedTrajectory>> = BTreeMap::new();
    for t in all.iter().filter(|t| t.row.model_tokens() > 0) {
        groups.entry(t.group).or_default().push(t);
    }
    let mut out = vec![];
    for mut group in groups.into_values() {
        group.sort_by(by_reward);
        let mut used = vec![false; group.len()];
        let mut pairs = 0;
        for w in 0..group.len() {
            if pairs == PER_TASK || used[w] || !group[w].passed() {
                continue;
            }
            // The worst partner first: the clearest contrast.
            let partner = (w + 1..group.len()).rev().find(|l| {
                let (a, b) = (group[w].row.model_tokens(), group[*l].row.model_tokens());
                !used[*l]
                    && group[w].total() - group[*l].total() >= DPO_GAP
                    && a.max(b) <= 2 * a.min(b)
            });
            if let Some(l) = partner {
                (used[w], used[l]) = (true, true);
                pairs += 1;
                out.push((group[w], group[l]));
            }
        }
    }
    out
}

/// One JSON document per line: the content-addressed blob that a later RFT job reads.
pub fn encode(all: &[VerifiedTrajectory]) -> Result<Vec<u8>, SwarmError> {
    let mut out = vec![];
    for t in all {
        serde_json::to_writer(&mut out, t).map_err(corrupt)?;
        out.push(b'\n');
    }
    Ok(out)
}

pub fn decode(bytes: &[u8]) -> Result<Vec<VerifiedTrajectory>, SwarmError> {
    serde_json::Deserializer::from_slice(bytes)
        .into_iter()
        .collect::<Result<_, _>>()
        .map_err(corrupt)
}

fn corrupt(error: serde_json::Error) -> SwarmError {
    localrsi_types::error::StoreError::Corrupt(error).into()
}

/// Joins the turns of one conversation into one row. `turns[k]` is the encoded prompt of turn `k`
/// and what the model answered.
///
/// A chat template may rewrite history, for example by dropping earlier reasoning. The model then
/// never saw its old tokens at that place, so they stay context and only later turns are trained.
#[must_use]
pub(crate) fn join_turns(turns: &[(Vec<u32>, Vec<u32>, Vec<f32>)]) -> TokenRow {
    let mut row = TokenRow::default();
    for (prompt, tokens, logprobs) in turns {
        if prompt.len() >= row.tokens.len() && prompt.starts_with(&row.tokens) {
            let known = row.tokens.len();
            row.tokens.extend(&prompt[known..]);
            row.mask.resize(prompt.len(), false);
            row.logprobs.resize(prompt.len(), 0.0);
        } else {
            row = TokenRow {
                tokens: prompt.clone(),
                mask: vec![false; prompt.len()],
                logprobs: vec![0.0; prompt.len()],
            };
        }
        row.tokens.extend(tokens);
        row.mask.resize(row.tokens.len(), true);
        row.logprobs.extend(logprobs);
    }
    row
}

/// Identifies a conversation without repeating it.
#[must_use]
pub(crate) fn transcript_hash(
    messages: &[ChatMessage],
    answers: &[Redacted<String>],
) -> ContentHash {
    let mut parts: Vec<&[u8]> = messages
        .iter()
        .map(|m| m.content.get().as_bytes())
        .collect();
    parts.extend(answers.iter().map(|a| a.get().as_bytes()));
    ContentHash::of_parts("localrsi.training_transcript.v1", &parts)
}

#[cfg(test)]
pub(crate) mod tests {
    use localrsi_types::{
        num::{FiniteF64, PValue, UnitF64},
        verify::{HoldoutScore, HoldoutSource, RewardPolicy, Verdict},
    };

    use super::*;

    pub(crate) fn policy() -> RewardPolicy {
        let constant = |v| FiniteF64::new(v).unwrap();
        RewardPolicy {
            process_share: UnitF64::new(0.2).unwrap(),
            abstain: constant(0.1),
            false_claim: constant(0.1),
            security: constant(0.2),
        }
    }

    /// `q > 0` is a verified claim; `q = 0` a refuted one; `None` abstains on a null task.
    pub(crate) fn sample(
        id: u64,
        group: u64,
        database: u64,
        q: Option<f64>,
        tokens: usize,
    ) -> VerifiedTrajectory {
        let hash = |tag: &str, v: u64| ContentHash::of_parts(tag, &[&v.to_le_bytes()]);
        let unit = |v| UnitF64::new(v).unwrap();
        let decision = match q {
            None => TrajectoryDecision::Abstained,
            Some(q) => TrajectoryDecision::Claimed {
                numbers_total: 2,
                numbers_matched: 2,
                verdicts: vec![Verdict::Pass; 5],
                holdout: HoldoutScore {
                    source: HoldoutSource::InnerHoldout {
                        split_hash: hash("s", 0),
                        fold: 0,
                    },
                    p: PValue::new(if q > 0.0 { 1e-4 } else { 0.9 }).unwrap(),
                    direction_matches: q > 0.0,
                    trajectory_hypotheses: 1,
                },
            },
        };
        let outcome_term = q.map_or(0.1, |q| if q > 0.0 { q } else { -0.1 });
        VerifiedTrajectory {
            task: format!("task-{group}"),
            group,
            database: hash("db", database),
            truth: q.is_none().then_some(TaskTruth::Null),
            claim_is_true: None,
            hypothesis: q.map(|_| HypothesisId::derive(&[&id.to_le_bytes()])),
            sql_hash: hash("sql", id),
            adapter_version: 0,
            messages: vec![],
            row: TokenRow {
                tokens: vec![7; tokens + 3],
                mask: (0..tokens + 3).map(|i| i >= 3).collect(),
                logprobs: vec![0.0; tokens + 3],
            },
            outcome: TrajectoryOutcome {
                transcript_hash: hash("t", id),
                distinct_queries: 1,
                failed_queries: 0,
                actions: 2,
                valid_actions: 2,
                budget_exhausted: false,
                security_event: false,
                decision,
            },
            reward: RewardBreakdown {
                schema_version: 1,
                transcript_hash: hash("t", id),
                r_sql: unit(1.0),
                r_tool: unit(1.0),
                r_grounding: unit(if q.is_some() { 1.0 } else { 0.0 }),
                r_skeptic: unit(if q.is_some() { 1.0 } else { 0.0 }),
                r_vault: unit(q.unwrap_or(0.0)),
                q: unit(q.unwrap_or(0.0)),
                outcome: FiniteF64::new(outcome_term).unwrap(),
                security_event: false,
                holdout: None,
                policy: policy(),
                total: FiniteF64::new(0.2 + 0.8 * outcome_term).unwrap(),
            },
        }
    }

    fn pool(claims: u64, declined: u64, databases: u64) -> Vec<VerifiedTrajectory> {
        (0..claims + declined)
            .map(|i| sample(i, i, i % databases, (i < claims).then_some(0.9), 20))
            .collect()
    }

    #[test]
    fn rft_keeps_only_what_every_verifier_passed() {
        let mut all = pool(300, 60, 6);
        all[0].reward.r_grounding = UnitF64::new(0.5).unwrap();
        all[1].reward.r_skeptic = UnitF64::new(0.5).unwrap();
        all[2].reward.r_vault = UnitF64::ZERO;
        all[3].reward.security_event = true;
        all[4].claim_is_true = Some(false);
        all[5].hypothesis = all[6].hypothesis;
        // Declining where there was something to find is no example to follow.
        all[300].truth = Some(TaskTruth::Signal);
        let chosen = select_rft(&all, 1).unwrap();
        assert_eq!(chosen.iter().filter(|t| !t.abstained()).count(), 294);
        assert_eq!(chosen.iter().filter(|t| t.abstained()).count(), 59);
        assert!(chosen.iter().all(|t| t.passed()));
    }

    #[test]
    fn rft_balances_abstentions() {
        for (claims, declined) in [(200, 200), (900, 30)] {
            let all = pool(claims, declined, 6);
            let chosen = select_rft(&all, 1).unwrap();
            let share =
                chosen.iter().filter(|t| t.abstained()).count() as f64 / chosen.len() as f64;
            assert!((0.10..=0.25).contains(&share), "{share}");
        }
    }

    #[test]
    fn rft_refuses_too_little_data_with_exit_code_4() {
        for all in [pool(100, 20, 6), pool(300, 60, 4), pool(300, 0, 6)] {
            let error = select_rft(&all, 1).err().unwrap();
            assert_eq!(crate::preflight::exit_code(&error), 4, "{error}");
        }
    }

    #[test]
    fn dpo_pairs_share_a_prompt_and_differ_by_more_than_length() {
        let all = [
            sample(0, 1, 0, Some(0.9), 20),
            sample(1, 1, 0, Some(0.0), 90), // too long for a fair comparison
            sample(2, 1, 0, Some(0.0), 30),
            sample(3, 2, 0, Some(0.9), 20),
            sample(4, 2, 0, Some(0.8), 20), // gap of 0.08
            sample(5, 3, 0, Some(0.0), 20), // no winner
            sample(6, 3, 0, Some(0.0), 20),
        ];
        let pairs = dpo_pairs(&all);
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].0, pairs[0].1), (&all[0], &all[2]));
    }

    #[test]
    fn blobs_round_trip() {
        let all = pool(3, 1, 2);
        assert_eq!(decode(&encode(&all).unwrap()).unwrap(), all);
        assert!(decode(b"{\"task\":1}\n").is_err());
    }

    #[test]
    fn turns_join_and_rewritten_history_stays_context() {
        let lp = |n: usize| vec![-0.5; n];
        let row = join_turns(&[
            (vec![1, 2], vec![3, 4], lp(2)),
            (vec![1, 2, 3, 4, 9], vec![5], lp(1)),
        ]);
        assert_eq!(row.tokens, [1, 2, 3, 4, 9, 5]);
        assert_eq!(row.mask, [false, false, true, true, false, true]);
        assert_eq!(row.logprobs, [0.0, 0.0, -0.5, -0.5, 0.0, -0.5]);
        let row = join_turns(&[
            (vec![1, 2], vec![3, 4], lp(2)),
            (vec![1, 2, 9], vec![5], lp(1)),
        ]);
        assert_eq!(
            (row.tokens, row.mask),
            (vec![1, 2, 9, 5], vec![false, false, false, true])
        );
    }
}
