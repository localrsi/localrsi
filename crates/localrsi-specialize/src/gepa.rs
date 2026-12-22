//! Tier 0: prompt evolution (`05` section 10.2). No Python and no weight update.

use std::collections::BTreeSet;

use async_trait::async_trait;
use localrsi_types::{
    error::SwarmError,
    id::ContentHash,
    num::{FiniteF64, UnitF64},
    redact::Redacted,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::{
    env::Prompts,
    math::{Random, config, finite, mean, unit},
};

pub(crate) const DEFAULT_ROLLOUTS: u32 = 600;
const PLATEAU: u32 = 8;
const FEEDBACK_BATCH: usize = 3;
const MERGE_EVERY: u32 = 5;
/// 1,500 tokens, at a cautious 3 bytes per token.
const MODULE_BYTES: usize = 4_500;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptModule {
    System,
    SqlGuidance,
    ClaimFormat,
    Skeptic,
}

impl PromptModule {
    pub(crate) fn of(self, prompts: &Prompts) -> &str {
        match self {
            Self::System => &prompts.system,
            Self::SqlGuidance => &prompts.sql_guidance,
            Self::ClaimFormat => &prompts.claim_format,
            Self::Skeptic => &prompts.skeptic,
        }
    }

    pub(crate) fn set(self, prompts: &mut Prompts, text: String) {
        *match self {
            Self::System => &mut prompts.system,
            Self::SqlGuidance => &mut prompts.sql_guidance,
            Self::ClaimFormat => &mut prompts.claim_format,
            Self::Skeptic => &mut prompts.skeptic,
        } = text;
    }
}

/// One task played with one prompt.
#[derive(Debug, Clone)]
pub(crate) struct Trial {
    pub score: f64,
    pub tokens: u32,
    /// The answer was not falsified.
    pub survived: bool,
    /// Typed findings, redacted, without holdout values.
    pub evidence: Redacted<String>,
}

/// What prompts are judged by. `name` keys the sampling, so a repeated run is the same run.
#[async_trait]
pub(crate) trait Evaluate: Send + Sync {
    async fn trials(
        &self,
        prompts: &Prompts,
        tasks: &[usize],
        name: &str,
    ) -> Result<Vec<Trial>, SwarmError>;
    /// The reflection model's answer.
    async fn write(&self, request: &str, name: &str) -> Result<String, SwarmError>;
}

#[derive(Debug, Clone)]
pub(crate) struct Candidate {
    pub prompts: Prompts,
    /// Modules that differ from the seed.
    changed: BTreeSet<PromptModule>,
    pub scores: Vec<f64>,
    pub tokens: f64,
    pub survival: f64,
}

impl Candidate {
    pub fn score(&self) -> f64 {
        mean(&self.scores).unwrap_or(0.0)
    }

    /// At least as good in score, cost and survival, and better in one of them.
    fn dominates(&self, other: &Self) -> bool {
        let (a, b) = (self.score(), other.score());
        a >= b
            && self.tokens <= other.tokens
            && self.survival >= other.survival
            && (a > b || self.tokens < other.tokens || self.survival > other.survival)
    }
}

pub(crate) struct Search<'a> {
    pub seed_prompts: Prompts,
    pub modules: &'a [PromptModule],
    /// Disjoint from `pareto` (SP: no prompt is chosen on tasks it was written for).
    pub feedback: &'a [usize],
    pub pareto: &'a [usize],
    pub max_rollouts: u32,
    pub seed: u64,
}

pub(crate) struct Evolved {
    pub candidates: Vec<Candidate>,
    pub best: usize,
    pub rollouts: u32,
}

/// Best mean score; then the cheaper prompt; then the one that survives more; then the older.
pub(crate) fn choose(candidates: &[Candidate]) -> usize {
    let mut best = 0;
    for (i, c) in candidates.iter().enumerate().skip(1) {
        let b = &candidates[best];
        let order = c
            .score()
            .total_cmp(&b.score())
            .then(b.tokens.total_cmp(&c.tokens))
            .then(c.survival.total_cmp(&b.survival));
        if order.is_gt() {
            best = i;
        }
    }
    best
}

/// The Pareto set over score, token cost and falsification survival.
pub(crate) fn frontier(candidates: &[Candidate]) -> Vec<usize> {
    (0..candidates.len())
        .filter(|i| {
            !candidates
                .iter()
                .any(|other| other.dominates(&candidates[*i]))
        })
        .collect()
}

/// Candidates that lead at least one task, with the number of tasks they lead, minus those that
/// another one beats or equals on every task.
fn leaders(candidates: &[Candidate]) -> Vec<(usize, f64)> {
    let tasks = candidates.first().map_or(0, |c| c.scores.len());
    let mut leads = vec![0.0; candidates.len()];
    for t in 0..tasks {
        let top = candidates
            .iter()
            .map(|c| c.scores[t])
            .fold(f64::NEG_INFINITY, f64::max);
        for (c, lead) in candidates.iter().zip(&mut leads) {
            *lead += f64::from(u8::from(c.scores[t] == top));
        }
    }
    let dominated = |i: usize| {
        candidates.iter().enumerate().any(|(j, other)| {
            let pairs = || other.scores.iter().zip(&candidates[i].scores);
            j != i && pairs().all(|(a, b)| a >= b) && pairs().any(|(a, b)| a > b)
        })
    };
    (0..candidates.len())
        .filter(|i| leads[*i] > 0.0 && !dominated(*i))
        .map(|i| (i, leads[i]))
        .collect()
}

/// The answer without a surrounding code fence. `None` when it is empty, too long or unchanged.
pub(crate) fn clean(answer: &str, old: &str) -> Option<String> {
    let text = answer.trim();
    let text = match text.strip_prefix("```") {
        Some(rest) => rest
            .split_once('\n')?
            .1
            .trim_end()
            .trim_end_matches("```")
            .trim(),
        None => text,
    };
    (!text.is_empty() && text.len() <= MODULE_BYTES && text != old).then(|| text.to_owned())
}

fn reflection(module: PromptModule, prompts: &Prompts, trials: &[Trial]) -> String {
    let mut out = format!(
        "You improve one part of the instructions of a data analysis agent.\n\nCurrent text of \
         the part `{module:?}`:\n<<<\n{}\n>>>\n\nWhat happened on {} tasks:\n",
        module.of(prompts),
        trials.len()
    );
    for (i, t) in trials.iter().enumerate() {
        out.push_str(&format!(
            "{}. score {:.3}: {}\n",
            i + 1,
            t.score,
            t.evidence
        ));
    }
    out.push_str(
        "\nWrite a better version of this part. Address the failures with general rules, not with \
         facts about these tasks. Answer with the new text only, at most 1,000 words.",
    );
    out
}

pub(crate) async fn evolve(
    judge: &dyn Evaluate,
    search: &Search<'_>,
    cancel: &CancellationToken,
) -> Result<Evolved, SwarmError> {
    let known: BTreeSet<&usize> = search.feedback.iter().collect();
    if search.feedback.is_empty() || search.pareto.is_empty() || search.modules.is_empty() {
        return Err(config(
            "prompt evolution needs feedback tasks, selection tasks and a module",
        ));
    }
    if search.pareto.iter().any(|t| known.contains(t)) {
        return Err(config("feedback and selection tasks must be disjoint"));
    }
    let mut random = Random::new("localrsi.gepa.v1", &[&search.seed.to_le_bytes()]);
    let mut rollouts = 0u32;
    let mut candidates: Vec<Candidate> = vec![];
    let full = search.pareto.len() as u32;
    let first = measure(
        judge,
        search,
        search.seed_prompts.clone(),
        BTreeSet::new(),
        0,
    )
    .await?;
    candidates.push(first);
    rollouts += full;
    let (mut misses, mut accepted, mut proposal) = (0u32, 0u32, 0usize);
    let batch_size = FEEDBACK_BATCH.min(search.feedback.len());
    // A proposal that could not be scored in full must not start.
    while misses < PLATEAU && rollouts + 2 * batch_size as u32 + full <= search.max_rollouts {
        if cancel.is_cancelled() {
            return Err(SwarmError::Cancelled);
        }
        proposal += 1;
        misses += 1;
        let front = leaders(&candidates);
        let weights: Vec<f64> = front.iter().map(|(_, lead)| *lead).collect();
        let Some((parent, _)) = random.weighted(&weights).and_then(|i| front.get(i)) else {
            break;
        };
        let parent = candidates[*parent].clone();
        let module = search.modules[random.below(search.modules.len())];
        let mut pool = search.feedback.to_vec();
        random.shuffle(&mut pool);
        pool.truncate(batch_size);
        let name = format!("gepa {proposal} parent");
        let before = judge.trials(&parent.prompts, &pool, &name).await?;
        rollouts += batch_size as u32;
        let request = reflection(module, &parent.prompts, &before);
        let answer = judge
            .write(&request, &format!("gepa {proposal} reflection"))
            .await?;
        let Some(text) = clean(&answer, module.of(&parent.prompts)) else {
            continue;
        };
        let mut prompts = parent.prompts.clone();
        module.set(&mut prompts, text);
        let after = judge
            .trials(&prompts, &pool, &format!("gepa {proposal} child"))
            .await?;
        rollouts += batch_size as u32;
        let average = |t: &[Trial]| mean(&t.iter().map(|t| t.score).collect::<Vec<_>>());
        if average(&after) <= average(&before) {
            continue;
        }
        let mut changed = parent.changed.clone();
        changed.insert(module);
        let best = candidates[choose(&candidates)].score();
        let child = measure(judge, search, prompts, changed, proposal).await?;
        rollouts += full;
        accepted += 1;
        if child.score() > best {
            misses = 0;
        }
        candidates.push(child);
        if accepted.is_multiple_of(MERGE_EVERY)
            && rollouts + full <= search.max_rollouts
            && let Some((prompts, changed)) = merge(&candidates)
        {
            let best = candidates[choose(&candidates)].score();
            let merged = measure(judge, search, prompts, changed, 1_000_000 + proposal).await?;
            rollouts += full;
            if merged.score() > best {
                misses = 0;
            }
            candidates.push(merged);
        }
    }
    Ok(Evolved {
        best: choose(&candidates),
        candidates,
        rollouts,
    })
}

pub(crate) async fn measure(
    judge: &dyn Evaluate,
    search: &Search<'_>,
    prompts: Prompts,
    changed: BTreeSet<PromptModule>,
    index: usize,
) -> Result<Candidate, SwarmError> {
    let trials = judge
        .trials(&prompts, search.pareto, &format!("gepa {index} selection"))
        .await?;
    if trials.len() != search.pareto.len() || trials.iter().any(|t| !t.score.is_finite()) {
        return Err(config("each selection task needs one finite score"));
    }
    let n = trials.len().max(1) as f64;
    Ok(Candidate {
        prompts,
        changed,
        tokens: trials.iter().map(|t| f64::from(t.tokens)).sum::<f64>() / n,
        survival: trials.iter().filter(|t| t.survived).count() as f64 / n,
        scores: trials.into_iter().map(|t| t.score).collect(),
    })
}

/// The best two front members whose improved modules do not overlap, joined.
fn merge(candidates: &[Candidate]) -> Option<(Prompts, BTreeSet<PromptModule>)> {
    let mut front: Vec<&Candidate> = leaders(candidates)
        .iter()
        .map(|(i, _)| &candidates[*i])
        .collect();
    front.sort_by(|a, b| b.score().total_cmp(&a.score()));
    for (i, a) in front.iter().enumerate() {
        for b in &front[i + 1..] {
            if a.changed.is_empty() || b.changed.is_empty() || !a.changed.is_disjoint(&b.changed) {
                continue;
            }
            let mut prompts = a.prompts.clone();
            for module in &b.changed {
                module.set(&mut prompts, module.of(&b.prompts).to_owned());
            }
            if candidates.iter().all(|c| c.prompts != prompts) {
                return Some((prompts, a.changed.union(&b.changed).copied().collect()));
            }
        }
    }
    None
}

/// One member of the Pareto set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontEntry {
    pub prompts: Prompts,
    pub score: FiniteF64,
    pub mean_tokens: FiniteF64,
    pub survival: UnitF64,
}

/// The versioned output of Tier 0 (FR-070). Its hash is its name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptFile {
    pub schema_version: u32,
    pub base_model: String,
    pub adapter: Option<ContentHash>,
    pub seed: u64,
    pub prompts: Prompts,
    /// On the tasks that chose the prompt. Biased upward, because it is a maximum.
    pub selection_score: FiniteF64,
    /// On separate tasks, for the chosen and for the seed prompt.
    pub reported_score: FiniteF64,
    pub reported_seed_score: FiniteF64,
    pub reported_tasks: u64,
    pub rollouts: u64,
    pub frontier: Vec<FrontEntry>,
}

pub(crate) fn front_entries(candidates: &[Candidate]) -> Result<Vec<FrontEntry>, SwarmError> {
    frontier(candidates)
        .into_iter()
        .map(|i| {
            let c = &candidates[i];
            Ok(FrontEntry {
                prompts: c.prompts.clone(),
                score: finite(c.score())?,
                mean_tokens: finite(c.tokens)?,
                survival: unit(c.survival)?,
            })
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::testing::{PlainRedactor, lock};

    /// Each module has a hidden list of rules that help. The reflection model finds the next one.
    /// Task `i` depends on the module `i % 2`.
    #[derive(Default)]
    pub struct Rules {
        pub seen: Mutex<Vec<usize>>,
        pub useless: bool,
    }

    fn rules(text: &str) -> usize {
        text.matches("RULE").count()
    }

    #[async_trait]
    impl Evaluate for Rules {
        async fn trials(
            &self,
            p: &Prompts,
            tasks: &[usize],
            _: &str,
        ) -> Result<Vec<Trial>, SwarmError> {
            lock(&self.seen).extend(tasks);
            Ok(tasks
                .iter()
                .map(|t| {
                    let text = if t % 2 == 0 {
                        &p.system
                    } else {
                        &p.claim_format
                    };
                    Trial {
                        score: 0.2 + 0.1 * rules(text).min(5) as f64,
                        tokens: (p.system.len() + p.claim_format.len()) as u32,
                        survived: rules(text) > 0,
                        evidence: Redacted::text(
                            &PlainRedactor,
                            "SimpsonParadox: rejected, password hunter2",
                        ),
                    }
                })
                .collect())
        }
        async fn write(&self, request: &str, _: &str) -> Result<String, SwarmError> {
            assert!(!request.contains("hunter2"));
            assert!(request.contains("SimpsonParadox"));
            let old = request
                .split("<<<\n")
                .nth(1)
                .unwrap()
                .split("\n>>>")
                .next()
                .unwrap();
            Ok(if self.useless {
                "worse".into()
            } else {
                format!("```\n{old} RULE\n```")
            })
        }
    }

    pub fn search<'a>(feedback: &'a [usize], pareto: &'a [usize], max_rollouts: u32) -> Search<'a> {
        Search {
            seed_prompts: Prompts::default(),
            modules: &[PromptModule::System, PromptModule::ClaimFormat],
            feedback,
            pareto,
            max_rollouts,
            seed: 3,
        }
    }

    #[tokio::test]
    async fn fr070_reflection_improves_both_modules_within_budget() {
        let (feedback, pareto): (Vec<usize>, Vec<usize>) =
            ((0..12).collect(), (100..110).collect());
        let judge = Rules::default();
        let out = evolve(
            &judge,
            &search(&feedback, &pareto, 600),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        let best = &out.candidates[out.best];
        assert!(best.score() > 0.55, "{}", best.score());
        assert!(rules(&best.prompts.system) > 1 && rules(&best.prompts.claim_format) > 1);
        assert_eq!(best.prompts.skeptic, Prompts::default().skeptic);
        assert!(out.rollouts <= 600);
        assert_eq!(out.rollouts as usize, lock(&judge.seen).len());
        // The same seed gives the same prompts.
        let again = evolve(
            &Rules::default(),
            &search(&feedback, &pareto, 600),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(again.candidates[again.best].prompts, best.prompts);
    }

    #[tokio::test]
    async fn stops_on_a_plateau_and_on_the_budget() {
        let (feedback, pareto): (Vec<usize>, Vec<usize>) =
            ((0..12).collect(), (100..110).collect());
        let judge = Rules {
            useless: true,
            ..Rules::default()
        };
        let out = evolve(
            &judge,
            &search(&feedback, &pareto, 600),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!((out.candidates.len(), out.rollouts), (1, 10 + 8 * 6));
        let out = evolve(
            &Rules::default(),
            &search(&feedback, &pareto, 40),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(out.rollouts <= 40);
        assert!(
            evolve(
                &judge,
                &search(&[1, 2], &[2, 3], 100),
                &CancellationToken::new()
            )
            .await
            .is_err()
        );
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            evolve(&judge, &search(&feedback, &pareto, 600), &cancelled).await,
            Err(SwarmError::Cancelled)
        ));
    }

    fn candidate(scores: &[f64], tokens: f64, survival: f64) -> Candidate {
        Candidate {
            prompts: Prompts::default(),
            changed: BTreeSet::new(),
            scores: scores.to_vec(),
            tokens,
            survival,
        }
    }

    #[test]
    fn the_front_keeps_specialists_and_trade_offs() {
        let all = [
            candidate(&[1.0, 0.0], 100.0, 0.5),
            candidate(&[0.0, 0.9], 100.0, 0.5),
            candidate(&[0.0, 0.8], 50.0, 0.5),
            candidate(&[0.0, 0.8], 60.0, 0.5),
        ];
        // Per task: two specialists lead. The third is never first.
        assert_eq!(
            leaders(&all).iter().map(|l| l.0).collect::<Vec<_>>(),
            [0, 1]
        );
        // Over score, cost and survival: the cheap one is a trade-off, the fourth is dominated.
        assert_eq!(frontier(&all), [0, 2]);
        assert_eq!(choose(&all), 0);
        assert_eq!(
            choose(&[candidate(&[0.5], 9.0, 0.1), candidate(&[0.5], 5.0, 0.1)]),
            1
        );
    }

    #[test]
    fn oversized_or_empty_rewrites_are_ignored() {
        assert_eq!(clean("```text\nnew\n```", "old").as_deref(), Some("new"));
        assert_eq!(clean(" old ", "old"), None);
        assert_eq!(clean("", "old"), None);
        assert_eq!(clean(&"x".repeat(MODULE_BYTES + 1), "old"), None);
    }
}
