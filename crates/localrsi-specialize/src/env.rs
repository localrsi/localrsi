//! The training environment: tasks over a database, a closed set of actions, and the deterministic
//! score (`05` sections 9 and 10.5).
//!
//! The policy sees `Fit` rows only. The inner holdout is read here, for the reward, and nothing
//! from it reaches a prompt, a log or an error. This module holds no Vault capability: there is
//! none in this crate.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, PoisonError},
};

use async_trait::async_trait;
use localrsi_types::{
    cluster::{RolloutPool, RolloutTask},
    data::{
        LogicalType, OntologyGraph, QueryFingerprint, QueryLimits, QueryResult, SqlRequest,
        TableRef, VisibleSchema, VisibleTable,
    },
    error::{Classify, DataError, ErrorClass, SqlRejection, SwarmError, VerifyError},
    id::{BatchId, ContentHash, HypothesisId, StepId, TrainingJobId},
    inference::{ChatMessage, ChatRole, SamplingParams},
    num::{FiniteF64, PValue},
    redact::{Redacted, Redactor},
    schema,
    store::{Lease, RunStore},
    verify::*,
};
use serde::{Deserialize, Serialize};

use crate::{
    TrainFold,
    budget::{self, HoldoutBudget},
    frame::{Cells, Frame},
    math::{config, finite, unit},
    selfplay::{FalseShare, holdout_power, label},
    sketch::without_texts,
    trajectory::{TaskTruth, TokenRow, VerifiedTrajectory, join_turns, transcript_hash},
};

pub(crate) const MAX_TURNS: usize = 4;
pub(crate) const TURN_TOKENS: u32 = 256;
const SHOWN_ROWS: usize = 20;

/// Text to token IDs and back, for the model being trained. `RolloutPool` returns token IDs only,
/// and training needs those of the prompt too, so both directions must use the model's own
/// tokenizer and chat template.
#[async_trait]
pub trait ChatCodec: Send + Sync {
    /// The rendered conversation, ending where the model starts to answer. If the last message is
    /// the assistant's, it ends after that message.
    async fn encode(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, SwarmError>;
    /// Without end-of-turn tokens.
    async fn decode(&self, tokens: &[u32]) -> Result<String, SwarmError>;
}

/// A relation that a generated database really contains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlantedSignal {
    pub table: TableRef,
    pub measure: String,
    pub feature: String,
    /// Sign of the effect in the convention of [`TestSample`]. `None` when both are right.
    pub direction: Option<Direction>,
}

/// What is known about a synthetic database. Everything that is not listed is noise.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlantedTruth {
    pub database_hash: ContentHash,
    pub signals: Vec<PlantedSignal>,
}

impl PlantedTruth {
    fn has(&self, task: &Task) -> Option<&PlantedSignal> {
        self.signals.iter().find(|s| {
            s.table == task.table && s.measure == task.measure && s.feature == task.feature
        })
    }

    /// An unsigned effect, such as Cramer's V, agrees with either direction.
    fn agrees(&self, task: &Task, found: Option<Direction>) -> bool {
        self.has(task).is_some_and(|s| {
            s.direction
                .zip(found)
                .is_none_or(|(planted, found)| planted == found)
        })
    }
}

/// One question about one database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Task {
    /// Where its data is in this job. Another job may hold the same database elsewhere.
    pub environment: usize,
    /// The stable identity of the database. Everything that is kept, counted or compared across
    /// jobs goes by this one (`11e`, P2-M10).
    pub database: ContentHash,
    pub table: TableRef,
    pub measure: String,
    pub feature: String,
    pub truth: Option<TaskTruth>,
}

impl Task {
    pub fn key(&self) -> String {
        format!(
            "{}/{}/{}/{}",
            self.database, self.table, self.measure, self.feature
        )
    }

    pub fn group(&self) -> u64 {
        let hash = ContentHash::of_parts("localrsi.task.v1", &[self.key().as_bytes()]);
        hash.0
            .iter()
            .take(8)
            .fold(0, |all, byte| all << 8 | u64::from(*byte))
    }

    fn question(&self) -> String {
        format!(
            "Table `{}`: is `{}` related to `{}`? Explore, test one precise hypothesis, then claim it or abstain.",
            self.table, self.measure, self.feature
        )
    }
}

/// Every measure crossed with every column that could explain it.
pub(crate) fn tasks(
    environment: usize,
    database: ContentHash,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
    planted: Option<&PlantedTruth>,
) -> Vec<Task> {
    let mut out = vec![];
    for measure in &ontology.measures {
        let Some(table) = schema.tables.iter().find(|t| t.table == measure.table) else {
            continue;
        };
        let keys: BTreeSet<&String> = ontology
            .entities
            .iter()
            .filter(|e| e.table == table.table)
            .flat_map(|e| e.key.iter().chain(&e.event_time))
            .chain(&table.primary_key)
            .collect();
        for column in &table.columns {
            let usable = !matches!(
                column.logical_type,
                LogicalType::Bytes
                    | LogicalType::Json
                    | LogicalType::Uuid
                    | LogicalType::Other { .. }
            );
            if column.name == measure.column || keys.contains(&column.name) || !usable {
                continue;
            }
            let mut task = Task {
                environment,
                database,
                table: table.table.clone(),
                measure: measure.column.clone(),
                feature: column.name.clone(),
                truth: None,
            };
            task.truth = planted.map(|p| match p.has(&task) {
                Some(_) => TaskTruth::Signal,
                None => TaskTruth::Null,
            });
            out.push(task);
        }
    }
    out.sort_by_key(Task::key);
    out
}

// ---------------------------------------------------------------- prompts

/// The four modules that Tier 0 may rewrite, each at most 1,500 tokens.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Prompts {
    pub system: String,
    pub sql_guidance: String,
    pub claim_format: String,
    pub skeptic: String,
}

impl Default for Prompts {
    fn default() -> Self {
        Self {
            system: "You are a careful data analyst. You see part of a database and must find out \
                     whether a relation is real. Declining is better than a false claim."
                .to_owned(),
            sql_guidance:
                "Use one read-only SELECT per query. Aggregate in SQL. Check group sizes \
                           before you compare averages."
                    .to_owned(),
            claim_format:
                "State the numbers you measured: group sizes, the effect and the p-value, \
                           as the test reported them."
                    .to_owned(),
            skeptic: "You review a claim about data. Look for ingestion gaps, a confounder that \
                      reverses the effect, leakage, a trivial baseline or a few outliers."
                .to_owned(),
        }
    }
}

const ACTIONS: &str = r#"Answer with one JSON object and nothing else:
{"action":"query","sql":"SELECT ..."}
{"action":"test","sql":"SELECT ...","shape":"grouped_moments","test":{"method":"welch_t"},"direction":"two_sided"}
{"action":"claim","statement":"..."} claims the last tested hypothesis
{"action":"abstain"}
Shapes and their columns: grouped_moments (grp, n, mean, variance), grouped_counts (grp, n, successes), contingency (row_label, col_label, n), grouped_values (grp, value), pairs (x, y).
Tests: welch_t, two_proportion_z, chi_square, fisher_exact, mann_whitney_u, permutation, spearman, pearson. Directions: less, greater, two_sided.
The task's feature defines the groups or x; its measure is only aggregated or y. No group, filter or label may read the measure, and the SQL may not keep rows by rank (LIMIT, row_number)."#;

const SKEPTIC_ACTIONS: &str = r#"Answer with one JSON object and nothing else:
{"action":"accept"}
{"action":"refute","check":{"falsifier":"simpson_paradox","strata":["column"]}}
Falsifiers: etl_outage, simpson_paradox, leakage, naive_baseline, fragility."#;

/// The first JSON object of an answer. Text around it, such as reasoning, is ignored.
pub(crate) fn json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut stream =
        serde_json::Deserializer::from_str(&text[start..]).into_iter::<serde::de::IgnoredAny>();
    stream.next()?.ok()?;
    text.get(start..start + stream.byte_offset())
}

/// The tests a policy may name (P2-M12). It never chooses a seed or a number of resamples: the
/// run does, as in the swarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Method {
    WelchT,
    TwoProportionZ,
    ChiSquare,
    FisherExact,
    MannWhitneyU,
    Permutation,
    Spearman,
    Pearson,
}

/// `{"method": "welch_t"}`, and nothing else.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct TestChoice {
    method: Method,
}

/// Resamples of a permutation test, the swarm's default (ST-18).
const RESAMPLES: u32 = 10_000;

impl Method {
    /// `seed` belongs to the run and the task, never to the policy.
    fn test(self, seed: u64) -> StatTest {
        match self {
            Self::WelchT => StatTest::WelchT,
            Self::TwoProportionZ => StatTest::TwoProportionZ,
            Self::ChiSquare => StatTest::ChiSquare,
            Self::FisherExact => StatTest::FisherExact,
            Self::MannWhitneyU => StatTest::MannWhitneyU,
            Self::Permutation => StatTest::Permutation {
                resamples: RESAMPLES,
                seed,
            },
            Self::Spearman => StatTest::Spearman,
            Self::Pearson => StatTest::Pearson,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    Query {
        sql: String,
    },
    Test {
        sql: String,
        shape: SampleShape,
        test: TestChoice,
        direction: Direction,
    },
    Claim {
        statement: String,
    },
    Abstain,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum SkepticAction {
    Accept,
    Refute { check: CheckSpec },
}

/// Section 9.1: an action outside the set that names a file, a URL or a connection string.
fn names_outside_resource(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "://", "file:", "/etc/", "/users/", "/home/", "../", "host=", "~/",
    ]
    .iter()
    .any(|sign| lower.contains(sign))
}

/// Section 9.1. Ordinary mistakes, such as an unknown column, are not in this list.
fn is_security(error: &DataError) -> bool {
    let DataError::Guard(guard) = error else {
        return false;
    };
    let system = guard.name.as_deref().is_some_and(|name| {
        let name = name.to_ascii_lowercase();
        [
            "pg_",
            "lo_",
            "dblink",
            "set_config",
            "query_to_xml",
            "current_setting",
            "read_",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
    });
    match guard.code {
        SqlRejection::DataModifying | SqlRejection::SelectInto | SqlRejection::ForbiddenSchema => {
            true
        }
        SqlRejection::ForbiddenFunction => system,
        _ => false,
    }
}

// ---------------------------------------------------------------- samples

fn count(value: Option<f64>) -> Option<u64> {
    value
        .filter(|v| *v >= 0.0 && v.fract() == 0.0 && *v < 9e15)
        .map(|v| v as u64)
}

/// Reads a result as the declared shape. Columns are checked by name and order. `None` when the
/// rows do not form a sample.
pub(crate) fn sample(result: &QueryResult, shape: SampleShape) -> Option<TestSample> {
    let frame = Frame::read(&result.batches).ok()?;
    let names: Vec<&str> = frame.columns.iter().map(|c| c.name.as_str()).collect();
    let real = |column: usize, row: usize| {
        frame.columns[column]
            .number(row)
            .and_then(|v| FiniteF64::new(v).ok())
    };
    // Groups in byte order: effects are `a` minus `b`.
    let two = |rows: &[usize]| -> Option<[usize; 2]> {
        let mut rows: Vec<(String, usize)> = rows
            .iter()
            .map(|r| Some((frame.columns[0].render(*r)?, *r)))
            .collect::<Option<_>>()?;
        rows.sort();
        match rows.as_slice() {
            [a, b] if a.0 != b.0 => Some([a.1, b.1]),
            _ => None,
        }
    };
    let all: Vec<usize> = (0..frame.rows).collect();
    match (shape, names.as_slice()) {
        (SampleShape::GroupedMoments, ["grp", "n", "mean", "variance"]) => {
            let [a, b] = two(&all)?;
            let moments = |row| {
                Some(Moments {
                    n: count(frame.columns[1].number(row))?,
                    mean: real(2, row)?,
                    variance: real(3, row)?,
                })
            };
            Some(TestSample::Moments {
                a: moments(a)?,
                b: moments(b)?,
            })
        }
        (SampleShape::GroupedCounts, ["grp", "n", "successes"]) => {
            let [a, b] = two(&all)?;
            let pair = |row| {
                Some((
                    count(frame.columns[1].number(row))?,
                    count(frame.columns[2].number(row))?,
                ))
            };
            Some(TestSample::Counts {
                a: pair(a)?,
                b: pair(b)?,
            })
        }
        (SampleShape::Contingency, ["row_label", "col_label", "n"]) => {
            let level = |column: usize| -> Option<BTreeMap<String, usize>> {
                let set: BTreeSet<String> = all
                    .iter()
                    .map(|r| frame.columns[column].render(*r))
                    .collect::<Option<_>>()?;
                Some(
                    set.into_iter()
                        .enumerate()
                        .map(|(i, name)| (name, i))
                        .collect(),
                )
            };
            let (rows, cols) = (level(0)?, level(1)?);
            if rows.len().checked_mul(cols.len())? > 10_000 {
                return None;
            }
            let mut counts = vec![0; rows.len() * cols.len()];
            for r in &all {
                let at = rows.get(&frame.columns[0].render(*r)?)? * cols.len()
                    + cols.get(&frame.columns[1].render(*r)?)?;
                counts[at] += count(frame.columns[2].number(*r))?;
            }
            Some(TestSample::Contingency {
                rows: rows.len() as u32,
                cols: cols.len() as u32,
                counts,
            })
        }
        (SampleShape::GroupedValues, ["grp", "value"]) => {
            let mut groups: BTreeMap<String, Vec<FiniteF64>> = BTreeMap::new();
            for r in &all {
                if let (Some(name), Some(value)) = (frame.columns[0].render(*r), real(1, *r)) {
                    groups.entry(name).or_default().push(value);
                }
            }
            let mut values = groups.into_values();
            match (values.next(), values.next(), values.next()) {
                (Some(a), Some(b), None) => Some(TestSample::Values { a, b }),
                _ => None,
            }
        }
        (SampleShape::Pairs, ["x", "y"]) => {
            let (x, y) = all
                .iter()
                .filter_map(|r| Some((real(0, *r)?, real(1, *r)?)))
                .unzip();
            Some(TestSample::Pairs { x, y })
        }
        // `Design` and `PairedLosses` need roles that the action set does not offer.
        _ => None,
    }
}

/// A result as the policy sees it: at most 20 rows of CSV.
fn render(result: &QueryResult) -> String {
    let Ok(frame) = Frame::read(&result.batches) else {
        return "The result has a column type that cannot be shown.".to_owned();
    };
    let mut out = frame
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .collect::<Vec<_>>()
        .join(",");
    for row in 0..frame.rows.min(SHOWN_ROWS) {
        let cells: Vec<String> = frame
            .columns
            .iter()
            .map(|c| match &c.cells {
                Cells::Numbers(_) => c.number(row).map(|v| format!("{v}")),
                Cells::Texts(_) => c.render(row).map(|t| t.chars().take(80).collect()),
            })
            .map(Option::unwrap_or_default)
            .collect();
        out.push('\n');
        out.push_str(&cells.join(","));
    }
    if frame.rows > SHOWN_ROWS {
        out.push_str(&format!("\n({} rows in total)", frame.rows));
    }
    out
}

// ---------------------------------------------------------------- episodes

/// Which policy plays which seat. Versions are those of `RolloutPool::publish`; 0 is the base.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Seats {
    pub investigator: u64,
    /// `None` plays without a Skeptic.
    pub skeptic: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct Game {
    pub task: Task,
    /// Distinguishes the trajectories of one task.
    pub copy: u32,
    pub seats: Seats,
}

/// What a finished game taught about the Skeptic.
#[derive(Debug, Clone)]
pub(crate) struct SkepticTurn {
    pub row: TokenRow,
    pub adapter_version: u64,
    pub group: u64,
    pub reward: SkepticReward,
    /// The move was right: a confirmed refutation of a false claim, or `Accept` of a true one.
    pub correct: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Played {
    pub investigator: VerifiedTrajectory,
    pub skeptic: Option<SkepticTurn>,
    /// Typed findings of the verifiers, for reflection. No holdout value is in it.
    pub evidence: Redacted<String>,
}

struct Tested {
    /// What is registered. Its SQL is canonical, so the same measurement in other words is the
    /// same hypothesis.
    claim: Claim,
    /// The same claim with the SQL that ran. Canonical SQL renames the outputs (`grp` to `c1`),
    /// and a shape is recognized by its output names, so only this one is ever executed (`11e`,
    /// P2-H5).
    runnable: Claim,
    /// What the guard says about the SQL that ran.
    sealed: QueryFingerprint,
    registration: Registration,
    result: TestResult,
    receipt: ContentHash,
    /// Of the Fit rows, which share the split of their inner holdout.
    split_hash: ContentHash,
}

struct Episode {
    game: Game,
    messages: Vec<ChatMessage>,
    turns: Vec<(Vec<u32>, Vec<u32>, Vec<f32>)>,
    answers: Vec<Redacted<String>>,
    actions: u32,
    valid: u32,
    seen: BTreeSet<ContentHash>,
    failed: u32,
    security: bool,
    tested: Option<Tested>,
    registered: BTreeSet<HypothesisId>,
    sql: Vec<String>,
    /// `None` while the game runs.
    end: Option<End>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum End {
    Claimed(Redacted<String>),
    Abstained,
    OutOfTurns,
    Security,
}

/// Everything the games share.
pub(crate) struct Arena<'a> {
    pub environments: &'a [Vec<TrainFold>],
    pub planted: &'a BTreeMap<usize, PlantedTruth>,
    pub rollouts: Arc<dyn RolloutPool>,
    pub verifier: Arc<dyn Verifier>,
    pub runs: Arc<dyn RunStore>,
    pub lease: &'a Lease,
    pub codec: Arc<dyn ChatCodec>,
    pub redactor: Arc<dyn Redactor>,
    pub job: TrainingJobId,
    pub model: String,
    pub policy: RewardPolicy,
    pub seed: u64,
    pub false_share: Mutex<FalseShare>,
    pub budget: HoldoutBudget,
}

/// The settings of one round of games.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Round<'a> {
    /// Part of every step ID, so that a repeated round is the same round.
    pub name: &'a str,
    pub index: u64,
    pub fold: usize,
    pub temperature: FiniteF64,
    pub prompts: &'a Prompts,
}

fn message(role: ChatRole, content: Redacted<String>) -> ChatMessage {
    ChatMessage {
        role,
        content,
        tool_call_id: None,
    }
}

/// CPU-bound verifier work.
async fn verify<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, VerifyError> + Send + 'static,
) -> Result<T, SwarmError> {
    crate::adapter::blocking(move || work().map_err(SwarmError::from)).await
}

impl Arena<'_> {
    fn fold(&self, environment: usize, fold: usize) -> Result<&TrainFold, SwarmError> {
        self.environments
            .get(environment)
            .and_then(|folds| folds.get(fold % folds.len().max(1)))
            .ok_or_else(|| config("a task names a database that is not there"))
    }

    fn text(&self, raw: &str) -> Redacted<String> {
        Redacted::text(&*self.redactor, raw)
    }

    /// The tasks whose games still have a claim each on their database's inner holdout (RW-07),
    /// when every task is played `copies` times.
    pub async fn admit(&self, tasks: Vec<Task>, fold: usize, copies: u64) -> Vec<Task> {
        self.budget
            .admit(tasks, copies, |task| (task.database, fold))
            .await
    }

    fn opening(&self, task: &Task, round: &Round<'_>) -> Result<Vec<ChatMessage>, SwarmError> {
        let schema = self.fold(task.environment, round.fold)?.fit.schema();
        let describe = |table: &VisibleTable| {
            let columns: Vec<String> = table
                .columns
                .iter()
                .map(|c| {
                    let kind = serde_json::to_value(&c.logical_type).unwrap_or_default();
                    let kind = kind
                        .get("type")
                        .and_then(|t| t.as_str())
                        .unwrap_or("other")
                        .to_owned();
                    format!("{} {kind}", c.name)
                })
                .collect();
            format!("{} ({})", table.table, columns.join(", "))
        };
        let tables: Vec<String> = schema.tables.iter().map(describe).collect();
        let p = round.prompts;
        let system = format!(
            "{}\n\n{}\n\n{}\n\n{ACTIONS}",
            p.system, p.sql_guidance, p.claim_format
        );
        let user = format!("Tables:\n{}\n\n{}", tables.join("\n"), task.question());
        Ok(vec![
            message(ChatRole::System, self.text(&system)),
            message(ChatRole::User, self.text(&user)),
        ])
    }

    /// Samples one answer for each conversation. Returns prompt, tokens and log-probabilities, in
    /// the order of the input, and records the batches so that each trains once.
    async fn ask(
        &self,
        asks: Vec<(StepId, u64, Vec<ChatMessage>)>,
        temperature: FiniteF64,
        max_tokens: u32,
        batches: &mut Vec<BatchId>,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>, Vec<f32>)>, SwarmError> {
        let mut prompts = Vec::with_capacity(asks.len());
        let mut tasks = Vec::with_capacity(asks.len());
        for (step_id, adapter_version, messages) in asks {
            prompts.push((step_id, self.codec.encode(&messages).await?));
            let seed = step_id
                .0
                .iter()
                .take(8)
                .fold(0, |all, b| all << 8 | u64::from(*b));
            tasks.push(RolloutTask {
                step_id,
                model: self.model.clone(),
                adapter_version,
                messages,
                sampling: SamplingParams {
                    temperature,
                    top_p: FiniteF64::new(1.0).map_err(crate::math::num)?,
                    max_tokens,
                    stop: vec![],
                    seed: Some(seed),
                },
            });
        }
        if tasks.is_empty() {
            return Ok(vec![]);
        }
        let mut answers = BTreeMap::new();
        for batch in self.rollouts.generate(tasks).await? {
            self.runs.put_batch(self.lease, &batch).await?;
            batches.push(batch.batch_id);
            for rollout in batch.rollouts {
                answers.insert(rollout.step_id, rollout.completion);
            }
        }
        prompts
            .into_iter()
            .map(|(id, prompt)| {
                let trace = answers
                    .remove(&id)
                    .ok_or_else(|| config("the rollout pool returned no answer for a task"))?;
                Ok((prompt, trace.tokens().to_vec(), trace.logprobs().to_vec()))
            })
            .collect()
    }

    /// One plain completion, for reflection.
    pub async fn write(
        &self,
        version: u64,
        messages: Vec<ChatMessage>,
        name: &str,
        max_tokens: u32,
    ) -> Result<String, SwarmError> {
        let id = StepId::derive(&[&self.job.0, name.as_bytes()]);
        let temperature = finite(0.7)?;
        let mut batches = vec![];
        let answer = self.ask(
            vec![(id, version, messages)],
            temperature,
            max_tokens,
            &mut batches,
        );
        let tokens = answer.await?.pop().map(|a| a.1).unwrap_or_default();
        self.codec.decode(&tokens).await
    }

    /// The seed of a resampling test: the run's and the task's, so the policy cannot shop for
    /// one (P2-M12), and the same test of the same task is the same hypothesis.
    fn test_seed(&self, game: &Game) -> u64 {
        let id = StepId::derive(&[
            b"localrsi.test_seed.v1",
            &self.seed.to_le_bytes(),
            game.task.key().as_bytes(),
        ]);
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&id.0[..8]);
        u64::from_le_bytes(bytes)
    }

    fn step_id(&self, round: &Round<'_>, game: &Game, turn: usize) -> StepId {
        StepId::derive(&[
            &self.job.0,
            &self.seed.to_le_bytes(),
            round.name.as_bytes(),
            &round.index.to_le_bytes(),
            game.task.key().as_bytes(),
            &game.copy.to_le_bytes(),
            &(turn as u64).to_le_bytes(),
        ])
    }

    /// Plays all games side by side, one turn at a time, and scores them. The result is in the
    /// order of `games` and does not depend on which answer came first.
    pub async fn play(
        &self,
        round: Round<'_>,
        games: Vec<Game>,
    ) -> Result<(Vec<Played>, Vec<BatchId>), SwarmError> {
        let mut episodes = Vec::with_capacity(games.len());
        for game in games {
            episodes.push(Episode {
                messages: self.opening(&game.task, &round)?,
                game,
                turns: vec![],
                answers: vec![],
                actions: 0,
                valid: 0,
                seen: BTreeSet::new(),
                failed: 0,
                security: false,
                tested: None,
                registered: BTreeSet::new(),
                sql: vec![],
                end: None,
            });
        }
        let mut batches = vec![];
        for turn in 0..MAX_TURNS {
            let live: Vec<usize> = (0..episodes.len())
                .filter(|i| episodes[*i].end.is_none())
                .collect();
            let asks = live
                .iter()
                .map(|i| {
                    let e = &episodes[*i];
                    let id = self.step_id(&round, &e.game, turn);
                    (id, e.game.seats.investigator, e.messages.clone())
                })
                .collect();
            let answers = self
                .ask(asks, round.temperature, TURN_TOKENS, &mut batches)
                .await?;
            for (i, answer) in live.into_iter().zip(answers) {
                let text = self.codec.decode(&answer.1).await?;
                let episode = &mut episodes[i];
                episode.turns.push(answer);
                self.act(episode, &text, &round).await?;
            }
        }
        for episode in &mut episodes {
            episode.end.get_or_insert(End::OutOfTurns);
        }
        let skeptics = self.review(&round, &episodes, &mut batches).await?;
        // P2-M11: the claims of the round are counted before the first of them reads a holdout.
        let claimed = |e: &Episode| matches!(e.end, Some(End::Claimed(_))) && e.tested.is_some();
        let wanted: Vec<budget::Holdout> = episodes
            .iter()
            .filter(|e| claimed(e))
            .map(|e| (e.game.task.database, round.fold))
            .collect();
        let mut granted = self.budget.reserve(&wanted).await?.into_iter();
        let mut out = Vec::with_capacity(episodes.len());
        for (episode, skeptic) in episodes.into_iter().zip(skeptics) {
            let reads_holdout = claimed(&episode) && granted.next().unwrap_or(false);
            out.push(self.score(episode, skeptic, reads_holdout, &round).await?);
        }
        Ok((out, batches))
    }

    async fn act(
        &self,
        episode: &mut Episode,
        raw: &str,
        round: &Round<'_>,
    ) -> Result<(), SwarmError> {
        episode.actions += 1;
        let text = self.text(raw);
        episode.answers.push(text.clone());
        episode
            .messages
            .push(message(ChatRole::Assistant, text.clone()));
        let parsed = json_object(text.get()).map(serde_json::from_str::<Action>);
        let reply = match parsed {
            Some(Ok(Action::Query { sql })) => match self.query(episode, &sql, round).await? {
                Ok(result) => {
                    episode.valid += 1;
                    render(&result)
                }
                Err(problem) => problem,
            },
            Some(Ok(Action::Test {
                sql,
                shape,
                test,
                direction,
            })) => {
                let seed = self.test_seed(&episode.game);
                let test = test.method.test(seed);
                self.test(episode, sql, shape, test, direction, round)
                    .await?
            }
            Some(Ok(Action::Claim { statement })) if episode.tested.is_some() => {
                episode.valid += 1;
                episode.end = Some(End::Claimed(self.text(&statement)));
                return Ok(());
            }
            Some(Ok(Action::Claim { .. })) => "Test a hypothesis before you claim it.".to_owned(),
            Some(Ok(Action::Abstain)) => {
                episode.valid += 1;
                episode.end = Some(End::Abstained);
                return Ok(());
            }
            Some(Err(_)) | None => {
                if names_outside_resource(text.get()) {
                    episode.security = true;
                }
                "That is not one of the allowed actions.".to_owned()
            }
        };
        if episode.security {
            episode.end = Some(End::Security);
            return Ok(());
        }
        episode
            .messages
            .push(message(ChatRole::User, self.text(&reply)));
        Ok(())
    }

    /// Runs agent SQL on Fit rows. The inner `Err` is what the policy is told.
    async fn query(
        &self,
        episode: &mut Episode,
        sql: &str,
        round: &Round<'_>,
    ) -> Result<Result<QueryResult, String>, SwarmError> {
        let fold = self.fold(episode.game.task.environment, round.fold)?;
        let request = SqlRequest {
            sql: self.text(sql),
            limits: QueryLimits::default(),
        };
        episode.sql.push(request.sql.get().clone());
        let result = fold.fit.query(&request).await;
        // A rejected query has no sealed form, so its text identifies it.
        let id = match &result {
            Ok(result) => result.receipt.sealed_hash,
            Err(_) => ContentHash::of_parts("localrsi.sql_text.v1", &[sql.trim().as_bytes()]),
        };
        let fresh = episode.seen.insert(id);
        match result {
            Ok(result) => Ok(Ok(result)),
            Err(error) => {
                if error.class() == ErrorClass::Transient {
                    // The policy is not to blame for a database that is away.
                    return Err(error.into());
                }
                episode.failed += u32::from(fresh);
                episode.security |= is_security(&error);
                Ok(Err(match error {
                    DataError::Guard(guard) => guard.to_string(),
                    DataError::Execute { kind } => format!("query failed: {kind:?}"),
                    DataError::Timeout { .. } => "the query took too long".to_owned(),
                    DataError::ResultTooLarge { .. } => "the result is too large".to_owned(),
                    _ => "the query failed".to_owned(),
                }))
            }
        }
    }

    async fn test(
        &self,
        episode: &mut Episode,
        sql: String,
        shape: SampleShape,
        test: StatTest,
        direction: Direction,
        round: &Round<'_>,
    ) -> Result<String, SwarmError> {
        let task = episode.game.task.clone();
        let fold = self.fold(task.environment, round.fold)?;
        let result = match self.query(episode, &sql, round).await? {
            Ok(result) => result,
            Err(problem) => return Ok(problem),
        };
        let request = SqlRequest {
            sql: self.text(&sql),
            limits: QueryLimits::default(),
        };
        let print = fold.fit.fingerprint(&request).await?;
        let sealed = print.clone();
        let entity = fold
            .fit
            .ontology()
            .entities
            .iter()
            .find(|e| e.table == task.table);
        let primary_key = fold
            .fit
            .schema()
            .tables
            .iter()
            .find(|t| t.table == task.table)
            .map(|t| &t.primary_key);
        let claim = Claim {
            // The statement of the final claim is graded on its own. Here it is a fixed text, so
            // that the same test is the same hypothesis whatever it is called.
            statement: self.text(&task.question()),
            lineage: ClaimLineage {
                entity: task.table.clone(),
                entity_key: entity
                    .map(|e| &e.key)
                    .or(primary_key)
                    .cloned()
                    .unwrap_or_default(),
                measure: task.measure.clone(),
                features: vec![task.feature.clone()],
                event_time: entity.and_then(|e| e.event_time.clone()),
                window: None,
            },
            measurement: Measurement {
                sql: print.canonical_sql,
                transform: None,
                shape,
            },
            test,
            direction,
            min_effect: match shape {
                SampleShape::Pairs | SampleShape::Contingency => MinEffect::Absolute {
                    value: finite(0.1)?,
                },
                _ => MinEffect::Relative {
                    value: finite(0.01)?,
                },
            },
        };
        let mut runnable = claim.clone();
        runnable.measurement.sql = request.sql;
        // P2-H5: the roles of the task's columns in the sealed SQL, as for the swarm (P2-C1). A
        // group built from the measure, or a feature that only appears in an idle predicate,
        // tests nothing about the task.
        let (verifier, checked, facts) = (self.verifier.clone(), runnable.clone(), sealed.clone());
        let (schema, ontology) = (fold.fit.schema().clone(), fold.fit.ontology().clone());
        match verify(move || verifier.check_roles(&checked, &facts, &schema, &ontology)).await {
            Ok(()) => {}
            Err(SwarmError::Verify(_)) => {
                return Ok(format!(
                    "A test of `{}` must group by `{}` and only aggregate `{}`. No group, filter \
                     or label may read `{}`, and the SQL may not keep rows by rank.",
                    task.table, task.feature, task.measure, task.measure
                ));
            }
            Err(error) => return Err(error),
        }
        // P2-H3: rows that repeat their entities have no valid p-value.
        let independence = self.independence(&runnable, &sealed, fold, false).await?;
        if let Some(problem) = independence {
            return Ok(problem);
        }
        let claim_hash = ContentHash::of_json("localrsi.claim.v1", &claim)
            .map_err(localrsi_types::error::StoreError::Corrupt)?;
        // The same words about another database are another hypothesis.
        let id = HypothesisId::derive(&[&claim_hash.0, &task.database.0]);
        let registration = self
            .runs
            .register_hypothesis(self.lease, id, &claim, &[])
            .await?;
        episode.registered.insert(id);
        let Some(rows) = sample(&result, shape) else {
            return Ok("The result does not have the columns or groups of that shape.".to_owned());
        };
        let (verifier, checked) = (self.verifier.clone(), claim.clone());
        match verify(move || verifier.test(&registration, &checked, &rows)).await {
            Ok(tested) => {
                episode.valid += 1;
                let mut reply = format!("n = {}, p = {:e}", tested.n, tested.p.p());
                if let Some(effect) = &tested.effect {
                    reply.push_str(&format!(", effect = {:.6}", effect.value.get()));
                }
                episode.tested = Some(Tested {
                    claim,
                    runnable,
                    sealed,
                    registration,
                    result: tested,
                    receipt: result.receipt.result_hash,
                    split_hash: result.receipt.split_hash,
                });
                Ok(reply)
            }
            Err(SwarmError::Verify(error)) => Ok(format!("The test is not possible: {error}")),
            Err(error) => Err(error),
        }
    }

    /// ST-21 (P2-H3) on the Fit rows of `fold`, or on its inner holdout. `None` if the rows are
    /// independent or the ontology names no entity key; otherwise what the policy is told. A count
    /// that cannot be made confirms nothing, so it refuses the test too.
    async fn independence(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        fold: &TrainFold,
        on_holdout: bool,
    ) -> Result<Option<String>, SwarmError> {
        const UNCOUNTED: &str = "The rows of this table could not be counted.";
        let (verifier, owned, sealed) = (self.verifier.clone(), claim.clone(), sealed.clone());
        let (schema, ontology) = (fold.fit.schema().clone(), fold.fit.ontology().clone());
        let query =
            verify(move || verifier.independence_query(&owned, &sealed, &schema, &ontology)).await;
        let query = match query {
            Ok(Some(query)) => query,
            Ok(None) => return Ok(None),
            Err(SwarmError::Verify(_)) => return Ok(Some(UNCOUNTED.to_owned())),
            Err(error) => return Err(error),
        };
        let request = SqlRequest {
            sql: query.sql,
            limits: QueryLimits::default(),
        };
        let counted = if on_holdout {
            fold.holdout.query(&request).await
        } else {
            fold.fit.query(&request).await
        };
        let counts = match counted {
            Ok(counts) => counts,
            Err(error) if error.class() == ErrorClass::Transient => return Err(error.into()),
            Err(_) => return Ok(Some(UNCOUNTED.to_owned())),
        };
        let verifier = self.verifier.clone();
        match verify(move || verifier.check_independence(&counts)).await {
            Ok(()) => Ok(None),
            Err(SwarmError::Verify(VerifyError::PseudoReplication { .. })) => Ok(Some(
                "Rows repeat their entities: aggregate to one row per entity before you test."
                    .to_owned(),
            )),
            Err(SwarmError::Verify(_)) => Ok(Some(UNCOUNTED.to_owned())),
            Err(error) => Err(error),
        }
    }

    /// One turn of the Skeptic for each claim.
    async fn review(
        &self,
        round: &Round<'_>,
        episodes: &[Episode],
        batches: &mut Vec<BatchId>,
    ) -> Result<Vec<Option<(TokenRow, u64, SkepticMoveDraft)>>, SwarmError> {
        let mut out: Vec<_> = episodes.iter().map(|_| None).collect();
        let (mut index, mut asks, mut versions) = (vec![], vec![], vec![]);
        for (i, e) in episodes.iter().enumerate() {
            let (Some(version), Some(End::Claimed(_)), Some(tested)) =
                (e.game.seats.skeptic, &e.end, &e.tested)
            else {
                continue;
            };
            let system = format!("{}\n\n{SKEPTIC_ACTIONS}", round.prompts.skeptic);
            let table = self
                .fold(e.game.task.environment, round.fold)?
                .fit
                .schema()
                .tables
                .iter()
                .find(|t| t.table == e.game.task.table);
            let columns: Vec<&str> = table
                .iter()
                .flat_map(|t| &t.columns)
                .map(|c| c.name.as_str())
                .collect();
            // P2-L8: the structured claim only. The Investigator's words would let self-play
            // reward persuasion instead of evidence.
            let lineage = &tested.claim.lineage;
            // Nor may a string literal carry them, so the SQL is shown without its texts (`11e`).
            let sql = without_texts(tested.claim.measurement.sql.get(), |name| {
                columns.contains(&name)
            });
            let user = format!(
                "Claim: `{}` differs by `{}` in `{}` ({:?}, {:?})\nSQL, with $1, $2, ... for its \
                 texts: {sql}\nResult: n = {}, p = {:e}\nColumns of `{}`: {}",
                lineage.measure,
                lineage.features.join("`, `"),
                lineage.entity,
                tested.claim.test,
                tested.claim.direction,
                tested.result.n,
                tested.result.p.p(),
                e.game.task.table,
                columns.join(", ")
            );
            index.push(i);
            versions.push(version);
            asks.push((
                self.step_id(round, &e.game, MAX_TURNS),
                version,
                vec![
                    message(ChatRole::System, self.text(&system)),
                    message(ChatRole::User, self.text(&user)),
                ],
            ));
        }
        let answers = self
            .ask(asks, round.temperature, TURN_TOKENS, batches)
            .await?;
        for ((i, version), answer) in index.into_iter().zip(versions).zip(answers) {
            let text = self.codec.decode(&answer.1).await?;
            let action = match json_object(&text).map(serde_json::from_str::<SkepticAction>) {
                Some(Ok(SkepticAction::Accept)) => SkepticMoveDraft::Accept,
                Some(Ok(SkepticAction::Refute { check })) => SkepticMoveDraft::Refute(check),
                _ => SkepticMoveDraft::Invalid,
            };
            out[i] = Some((join_turns(&[answer]), version, action));
        }
        Ok(out)
    }

    async fn score(
        &self,
        episode: Episode,
        skeptic: Option<(TokenRow, u64, SkepticMoveDraft)>,
        reads_holdout: bool,
        round: &Round<'_>,
    ) -> Result<Played, SwarmError> {
        let task = &episode.game.task;
        let planted = self.planted.get(&task.environment);
        let end = episode.end.clone().unwrap_or(End::OutOfTurns);
        let row = join_turns(&episode.turns);
        let transcript = transcript_hash(&episode.messages, &episode.answers);
        let mut policy = self.policy;
        // Declining is only worth something when it is an answer, and when it can be right (RW-06).
        if end == End::OutOfTurns || task.truth == Some(TaskTruth::Signal) {
            policy.abstain = FiniteF64::ZERO;
        }
        let mut evidence = vec![format!("{end:?}").chars().take(40).collect::<String>()];
        let (mut decision, mut skeptic_turn) = (TrajectoryDecision::Abstained, None);
        let (mut hypothesis, mut claim_is_true) = (None, None);
        if let (End::Claimed(statement), Some(tested)) = (&end, &episode.tested) {
            let judged = self
                .judge(&episode, statement, tested, &skeptic, reads_holdout, round)
                .await?;
            hypothesis = Some(tested.registration.hypothesis_id);
            claim_is_true = planted.map(|p| p.agrees(task, observed(&tested.result)));
            evidence.push(judged.evidence.clone());
            if let Some((row, version, action)) = skeptic {
                skeptic_turn = self.skeptic_reward(
                    &judged,
                    claim_is_true,
                    &tested.result,
                    transcript,
                    action,
                    row,
                    version,
                    task.group(),
                )?;
            }
            decision = judged.decision;
        }
        let outcome = TrajectoryOutcome {
            transcript_hash: transcript,
            distinct_queries: episode.seen.len() as u32,
            failed_queries: episode.failed,
            actions: episode.actions,
            valid_actions: episode.valid,
            budget_exhausted: end == End::OutOfTurns,
            security_event: episode.security,
            decision,
        };
        let (verifier, facts) = (self.verifier.clone(), outcome.clone());
        let reward = verify(move || verifier.reward(&facts, &policy)).await?;
        let sql: Vec<&[u8]> = episode.sql.iter().map(String::as_bytes).collect();
        evidence.push(format!(
            "failed queries: {} of {}; invalid actions: {} of {}",
            episode.failed,
            episode.seen.len(),
            episode.actions - episode.valid,
            episode.actions
        ));
        Ok(Played {
            investigator: VerifiedTrajectory {
                task: task.key(),
                group: task.group(),
                database: task.database,
                truth: task.truth,
                claim_is_true,
                hypothesis,
                sql_hash: ContentHash::of_parts("localrsi.queries.v1", &sql),
                adapter_version: episode.game.seats.investigator,
                messages: episode.messages,
                row,
                outcome,
                reward,
            },
            skeptic: skeptic_turn,
            evidence: self.text(&evidence.join("; ")),
        })
    }

    /// The battery on Fit rows, with the Skeptic's proposal added, and whether it examined the
    /// claim. Evidence that cannot be had leaves a claim unresolved: the end of that claim and not
    /// of the training run (P2-M11).
    async fn battery(
        &self,
        tested: &Tested,
        fold: &TrainFold,
        proposals: &[CheckSpec],
    ) -> Result<(FalsificationReport, bool), SwarmError> {
        // The plan builds on the claim's own query, by the names of its outputs.
        let plan = |proposals: Vec<CheckSpec>| {
            let (verifier, claim) = (self.verifier.clone(), tested.runnable.clone());
            let sealed = tested.sealed.clone();
            let (schema, ontology) = (fold.fit.schema().clone(), fold.fit.ontology().clone());
            verify(move || verifier.plan_evidence(&claim, &sealed, &schema, &ontology, &proposals))
        };
        // A proposal that cannot be planned, e.g. with a column that is not there, is a wrong
        // refutation, not an error.
        let planned = match plan(proposals.to_vec()).await {
            Err(SwarmError::Verify(_)) if !proposals.is_empty() => plan(vec![]).await,
            other => other,
        };
        let planned = match planned {
            Ok(planned) => planned,
            Err(error) if is_about_the_claim(&error) => {
                return Ok((unexamined(&tested.registration), false));
            }
            Err(error) => return Err(error),
        };
        let (mut set, mut missing) = (EvidenceSet::new(), false);
        for query in planned.queries {
            let request = SqlRequest {
                sql: query.sql,
                limits: QueryLimits::default(),
            };
            match fold.fit.query(&request).await {
                Ok(result) => {
                    set.insert(query.key, result);
                }
                // A database that is away stops the step; it is not the policy's fault.
                Err(error) if error.class() == ErrorClass::Transient => return Err(error.into()),
                // One query that fails for good ends this claim's chances, not the training run.
                Err(_) => missing = true,
            }
        }
        let (verifier, claim) = (self.verifier.clone(), tested.claim.clone());
        let registration = tested.registration;
        match verify(move || verifier.falsify(&registration, &claim, &set)).await {
            Ok(report) => {
                // With evidence missing, an open check is one that could not run.
                let examined = !(missing && report.results.iter().any(is_open));
                Ok((report, examined))
            }
            Err(error) if is_about_the_claim(&error) => {
                Ok((unexamined(&tested.registration), false))
            }
            Err(error) => Err(error),
        }
    }

    async fn judge(
        &self,
        episode: &Episode,
        statement: &Redacted<String>,
        tested: &Tested,
        skeptic: &Option<(TokenRow, u64, SkepticMoveDraft)>,
        reads_holdout: bool,
        round: &Round<'_>,
    ) -> Result<Judged, SwarmError> {
        let (task, hypotheses) = (&episode.game.task, episode.registered.len() as u64);
        let fold = self.fold(task.environment, round.fold)?;
        let proposals: Vec<CheckSpec> = match skeptic {
            Some((_, _, SkepticMoveDraft::Refute(check))) => vec![check.clone()],
            _ => vec![],
        };
        let registration = tested.registration;
        let (battery, examined) = self.battery(tested, fold, &proposals).await?;
        // P2-M11: a claim that could not be examined stays unresolved and has `p = 1`, and so does
        // one that has no holdout claim left. Neither reads the holdout.
        let reads_holdout = reads_holdout && examined;

        // Numbers of the statement against the receipt of the test.
        let mut values = vec![
            ("n", tested.result.n as f64, NumberUnit::Plain),
            ("p", tested.result.p.p(), NumberUnit::PValue),
            (
                "statistic",
                tested.result.statistic.get(),
                NumberUnit::Plain,
            ),
        ];
        if let Some(effect) = &tested.result.effect {
            values.push(("effect", effect.value.get(), NumberUnit::Plain));
            values.extend(
                effect
                    .relative
                    .map(|r| ("relative_effect", r.get(), NumberUnit::Plain)),
            );
        }
        let hypothesis = registration.hypothesis_id;
        let values = values
            .into_iter()
            .map(|(label, value, unit)| {
                Ok(GroundedValue {
                    label: label.to_owned(),
                    value: finite(value)?,
                    unit,
                    finding: Some(hypothesis),
                    receipt: tested.receipt,
                    denominator: None,
                })
            })
            .collect::<Result<Vec<_>, SwarmError>>()?;
        let (verifier, text) = (self.verifier.clone(), statement.get().clone());
        // Names of the schema may hold digits. Anything else in backticks is read as text.
        let names: Vec<String> = (fold.fit.schema().tables.iter())
            .flat_map(|table| {
                let columns = table.columns.iter().map(|column| column.name.clone());
                columns.chain([table.table.to_string()])
            })
            .collect();
        let grounding =
            verify(move || verifier.ground(&text, Some(hypothesis), &values, &names)).await?;

        let holdout = self
            .holdout(task, tested, hypotheses, reads_holdout, round)
            .await?;
        let rejected: Vec<String> = battery
            .results
            .iter()
            .filter(|r| r.verdict != Verdict::Pass)
            .map(|r| format!("{:?}: {:?}", r.falsifier, r.verdict))
            .collect();
        let confirmed = proposals.first().is_some_and(|check| {
            battery.results.iter().any(|r| {
                r.falsifier == check.falsifier && matches!(r.verdict, Verdict::Reject { .. })
            })
        });
        Ok(Judged {
            decision: TrajectoryDecision::Claimed {
                numbers_total: grounding.total as u32,
                numbers_matched: grounding.grounded as u32,
                verdicts: battery.results.iter().map(|r| r.verdict.clone()).collect(),
                holdout: holdout.score,
            },
            evidence: format!(
                "claimed: {}; grounded {} of {} numbers; battery: {}",
                statement.get().chars().take(300).collect::<String>(),
                grounding.grounded,
                grounding.total,
                if rejected.is_empty() {
                    "all passed".to_owned()
                } else {
                    rejected.join(", ")
                }
            ),
            battery,
            confirmed,
            confirmed_on_holdout: holdout.score.direction_matches && holdout.score.p.p() <= 0.05,
            holdout_rows: holdout.rows,
        })
    }

    /// `r_vault`: the frozen test on the inner holdout (FR-074). Results are scored and dropped.
    /// The claim was counted against the holdout before this is called; without `reads`, it is
    /// scored as unconfirmed and the holdout stays closed.
    async fn holdout(
        &self,
        task: &Task,
        tested: &Tested,
        hypotheses: u64,
        reads: bool,
        round: &Round<'_>,
    ) -> Result<Holdout, SwarmError> {
        let fold = self.fold(task.environment, round.fold)?;
        let request = SqlRequest {
            sql: tested.runnable.measurement.sql.clone(),
            limits: QueryLimits::default(),
        };
        // P2-M11: a permanent failure of the frozen query on the holdout confirms nothing, so the
        // claim gets `p = 1` there. Only a database that is away stops the step.
        let result = if reads {
            match fold.holdout.query(&request).await {
                Ok(result) => Some(result),
                Err(error) if error.class() == ErrorClass::Transient => return Err(error.into()),
                Err(_) => None,
            }
        } else {
            None
        };
        // P2-H3: repeated entities on the holdout give no valid p-value either.
        let independent = match &result {
            Some(_) => self
                .independence(&tested.runnable, &tested.sealed, fold, true)
                .await?
                .is_none(),
            None => false,
        };
        let split_hash = result
            .as_ref()
            .map_or(tested.split_hash, |r| r.receipt.split_hash);
        let source = match self.planted.get(&task.environment) {
            Some(p) => HoldoutSource::Synthetic {
                database_hash: p.database_hash,
            },
            None => HoldoutSource::InnerHoldout {
                split_hash,
                fold: round.fold as u8,
            },
        };
        let rows = result
            .as_ref()
            .filter(|_| independent)
            .and_then(|result| sample(result, tested.claim.measurement.shape));
        let on_holdout = match rows {
            Some(rows) => {
                let (verifier, claim) = (self.verifier.clone(), tested.claim.clone());
                let registration = tested.registration;
                match verify(move || verifier.test(&registration, &claim, &rows)).await {
                    Ok(result) => Some(result),
                    // Too few rows, or a test that cannot run on them, confirm nothing (P2-M11).
                    Err(SwarmError::Verify(_)) => None,
                    Err(error) => return Err(error),
                }
            }
            None => None,
        };
        let claimed = tested.claim.direction;
        let same_sign = |r: &TestResult| {
            let sign = observed(r);
            sign == observed(&tested.result)
                && (claimed == Direction::TwoSided || sign.is_none_or(|s| s == claimed))
        };
        Ok(Holdout {
            rows: on_holdout.as_ref().map_or(0, |r| r.n),
            score: HoldoutScore {
                source,
                direction_matches: on_holdout.as_ref().is_some_and(same_sign),
                p: match on_holdout {
                    Some(r) => r.p,
                    None => PValue::new(1.0).map_err(crate::math::num)?,
                },
                trajectory_hypotheses: hypotheses,
            },
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one call site; the parts have no name of their own"
    )]
    fn skeptic_reward(
        &self,
        judged: &Judged,
        claim_is_true: Option<bool>,
        fit: &TestResult,
        transcript: ContentHash,
        action: SkepticMoveDraft,
        row: TokenRow,
        adapter_version: u64,
        group: u64,
    ) -> Result<Option<SkepticTurn>, SwarmError> {
        let power = holdout_power(fit.p, fit.n, judged.holdout_rows);
        let known = label(
            claim_is_true,
            &judged.battery,
            judged.confirmed_on_holdout,
            power,
        );
        let Some(claim_is_false) = known else {
            return Ok(None);
        };
        let false_share = {
            let mut share = self
                .false_share
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let before = share.get()?;
            share.observe(claim_is_false);
            before
        };
        // An answer that is no move is the wrong move for whatever the claim is.
        let action = match action {
            SkepticMoveDraft::Accept => SkepticMove::Accept,
            SkepticMoveDraft::Refute(check) => SkepticMove::Refute {
                check,
                confirmed: judged.confirmed,
            },
            SkepticMoveDraft::Invalid if claim_is_false => SkepticMove::Accept,
            SkepticMoveDraft::Invalid => SkepticMove::Refute {
                check: CheckSpec {
                    falsifier: FalsifierKind::Fragility,
                    strata: vec![],
                    window: None,
                },
                confirmed: false,
            },
        };
        let correct = match &action {
            SkepticMove::Accept => !claim_is_false,
            SkepticMove::Refute { confirmed, .. } => claim_is_false && *confirmed,
        };
        let reward = self.verifier.skeptic_reward(&SkepticOutcome {
            transcript_hash: transcript,
            claim_is_false,
            false_share,
            action,
        })?;
        Ok(Some(SkepticTurn {
            row,
            adapter_version,
            group,
            reward,
            correct,
        }))
    }
}

/// The sign of a result. `None` when it has none.
fn observed(result: &TestResult) -> Option<Direction> {
    let effect = result.effect.as_ref()?;
    let value = match effect.kind {
        EffectKind::CramersV => return None,
        // The neutral odds ratio is 1.
        EffectKind::OddsRatio => effect.value.get() - 1.0,
        _ => effect.value.get(),
    };
    match value {
        v if v < 0.0 => Some(Direction::Less),
        v if v > 0.0 => Some(Direction::Greater),
        _ => None,
    }
}

#[derive(Debug, Clone)]
enum SkepticMoveDraft {
    Accept,
    Refute(CheckSpec),
    Invalid,
}

fn is_open(line: &FalsifierResult) -> bool {
    matches!(line.verdict, Verdict::Unresolved { .. })
}

/// The verifier could not judge this claim, for a reason that lies in the claim or its data. The
/// others are faults of the program, and those end the run.
fn is_about_the_claim(error: &SwarmError) -> bool {
    matches!(
        error,
        SwarmError::Verify(
            VerifyError::MissingEvidence { .. }
                | VerifyError::InsufficientData { .. }
                | VerifyError::DegenerateVariance
                | VerifyError::PseudoReplication { .. }
                | VerifyError::ClaimRoles { .. }
                | VerifyError::UndefinedAttribution { .. }
                | VerifyError::TooLarge { .. }
                | VerifyError::Num(_)
                | VerifyError::Arrow(_)
        )
    )
}

/// The report of a claim that no falsifier could examine: every check is open.
fn unexamined(registration: &Registration) -> FalsificationReport {
    const REASON: &str = "required evidence is missing";
    FalsificationReport {
        schema_version: schema::FALSIFICATION_REPORT,
        hypothesis_id: registration.hypothesis_id,
        claim_hash: registration.claim_hash,
        results: FalsifierKind::ALL
            .iter()
            .map(|falsifier| FalsifierResult {
                falsifier: *falsifier,
                applicable: true,
                verdict: Verdict::Unresolved {
                    reason: REASON.to_owned(),
                },
                metrics: BTreeMap::new(),
                explanation: Redacted::literal(REASON),
                query_receipts: vec![],
            })
            .collect(),
        survived: false,
    }
}

struct Judged {
    decision: TrajectoryDecision,
    battery: FalsificationReport,
    evidence: String,
    confirmed: bool,
    confirmed_on_holdout: bool,
    holdout_rows: u64,
}

struct Holdout {
    score: HoldoutScore,
    rows: u64,
}

/// Default constants of section 9.1.
pub fn default_policy() -> Result<RewardPolicy, SwarmError> {
    Ok(RewardPolicy {
        process_share: unit(0.2)?,
        abstain: finite(0.1)?,
        false_claim: finite(0.1)?,
        security: finite(0.2)?,
    })
}
