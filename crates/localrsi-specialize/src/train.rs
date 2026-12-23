//! `localrsi train`: Tiers 1 to 3 from preflight to promotion.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use localrsi_types::{
    cluster::{AdapterBroadcast, RolloutPool},
    error::SwarmError,
    hardware::{HardwareProfile, TierPlan},
    id::{BatchId, ContentHash, TrainingJobId},
    inference::LoraAdapterRef,
    num::FiniteF64,
    redact::Redactor,
    schema,
    specialize::{GrpoSpec, TrainMethod, TrainRequest},
    store::ReceiptKind,
    swarm::{RunPhase, RunReceipt},
    verify::{RewardPolicy, TrajectoryDecision},
};
use tokio_util::sync::CancellationToken;

use crate::{
    TrainDeps,
    adapter::{AdapterStore, blocking, promote, write_atomic},
    batch::{Row, row_id},
    budget::HoldoutBudget,
    env::{
        Arena, ChatCodec, Game, PlantedTruth, Played, Prompts, Round, Seats, Task, default_policy,
        tasks,
    },
    math::{Random, config, finite, insufficient},
    online::{Online, Player, Policies, Rollouts, STATE, Sampled, SelfPlay, rate, summary},
    preflight::{check_measured, check_tier, tier_of},
    promote::{MIN_TASKS, Pairing, PromotionReport, report},
    receipt::{Closing, Ledger},
    selfplay::{FalseShare, Role, balanced_accuracy},
    tier1::{Passes, Validate},
    trajectory::{TaskTruth, VerifiedTrajectory, decode, dpo_pairs, encode, select_rft},
};

const RFT_EPOCHS: u64 = 3;
/// Trajectories per task when Tier 1 collects its own.
const COLLECT: u32 = 8;
const DPO_MIN_PAIRS: usize = 50;
const VALIDATION_TASKS: usize = 40;
/// TR-06 resamples databases: with fewer, the interval has no spread (`11b`, P2-M10).
pub(crate) const MIN_HELD_OUT_DATABASES: usize = 5;
/// What Tier 1 collected, in the run directory.
const TRAJECTORIES: &str = "trajectories.jsonl";
/// Games played side by side, so that a large round does not hold every conversation in memory.
const CHUNK: usize = 256;

/// Parts of a training run that the frozen contracts do not carry (see [`TrainDeps::context`]).
pub struct TrainContext {
    pub redactor: Arc<dyn Redactor>,
    pub codec: Arc<dyn ChatCodec>,
    pub hardware: HardwareProfile,
    pub tiers: TierPlan,
    /// The project directory. Adapter paths are relative to it.
    pub project_dir: PathBuf,
    /// The run's directory inside the project, where the worker writes.
    pub run_dir: PathBuf,
    /// By index into `TrainDeps::environments`. At least a fifth of all tasks come from these.
    pub planted: BTreeMap<usize, PlantedTruth>,
    pub prompts: Prompts,
    /// For self-play: the Skeptic's first adapter.
    pub skeptic_adapter: Option<LoraAdapterRef>,
    /// Stable identities of the databases that have no planted truth, by index into
    /// `TrainDeps::environments`: the dataset fingerprint of the run they come from. Required, and
    /// recorded as the ancestry of every adapter (`11b`, P2-M10). Two entries with one identity are
    /// one database (`11e`, P2-M10).
    pub databases: BTreeMap<usize, ContentHash>,
}

/// The identity of a training database across jobs: its planted hash, or the one the caller gave.
/// Its place in the job says nothing about it, so there is no other.
pub(crate) fn identity(
    context: &TrainContext,
    environment: usize,
) -> Result<ContentHash, SwarmError> {
    let planted = context.planted.get(&environment).map(|p| p.database_hash);
    planted
        .or_else(|| context.databases.get(&environment).copied())
        .ok_or_else(|| {
            config(format!(
                "training database {environment} has no stable identity"
            ))
        })
}

/// Trajectories written before `11e` name a real database by its place in their job. Such a name
/// can be any database here, a held-out one too.
fn is_place(database: ContentHash) -> bool {
    static PLACES: LazyLock<BTreeSet<ContentHash>> = LazyLock::new(|| {
        (0..4_096u64)
            .map(|at| ContentHash::of_parts("localrsi.environment.v1", &[&at.to_le_bytes()]))
            .collect()
    });
    PLACES.contains(&database)
}

/// Which task is used for what. The three sets share no task, and `held_out` shares no database
/// with the others or with the ancestry of the starting adapters.
#[derive(Debug, Clone, Default)]
pub(crate) struct Curriculum {
    pub synthetic: Vec<Task>,
    pub real: Vec<Task>,
    pub validation: Vec<Task>,
    pub held_out: Vec<Task>,
    /// Identities of every database that is not held out: what this job trains on.
    pub trained: BTreeSet<ContentHash>,
}

impl Curriculum {
    /// At least `held_out` tasks on at least `databases` databases are held out. `excluded` are
    /// databases that a starting adapter was trained on: they may be trained on again, but never
    /// held out (`11b`, P2-M10).
    ///
    /// What is divided are databases, not entries of the job: the same database imported through
    /// several runs is one, on one side only and counted once (`11e`, P2-M10).
    pub fn new(
        deps: &TrainDeps,
        seed: u64,
        held_out: usize,
        databases: usize,
        excluded: &BTreeSet<ContentHash>,
    ) -> Result<Self, SwarmError> {
        let planted = &deps.context.planted;
        if deps.environments.iter().any(|folds| folds.len() != 4) {
            return Err(config("every training database needs its four folds"));
        }
        let mut places: BTreeMap<ContentHash, usize> = BTreeMap::new();
        for at in 0..deps.environments.len() {
            let database = identity(&deps.context, at)?;
            let place = places.entry(database).or_insert(at);
            // Of two entries, the one whose truth is known says more.
            if planted.contains_key(&at) && !planted.contains_key(place) {
                *place = at;
            }
        }
        if places.len() < deps.environments.len() {
            tracing::info!(
                imported = deps.environments.len(),
                databases = places.len(),
                "some runs are about the same database; each database is used once"
            );
        }
        let all: Vec<(ContentHash, usize, Vec<Task>)> = places
            .into_iter()
            .map(|(database, at)| {
                let fit = &deps.environments[at][0].fit;
                let tasks = tasks(at, database, fit.schema(), fit.ontology(), planted.get(&at));
                (database, at, tasks)
            })
            .collect();
        let mut order: Vec<usize> = (0..all.len()).collect();
        Random::new("localrsi.curriculum.v1", &[&seed.to_le_bytes()]).shuffle(&mut order);
        let mut out = Self::default();
        let mut held = 0;
        for (database, at, tasks) in order.iter().map(|i| &all[*i]) {
            let wanted = out.held_out.len() < held_out || held < databases;
            if wanted && held < all.len() / 2 && !excluded.contains(database) {
                out.held_out.extend(tasks.iter().cloned());
                held += 1;
                continue;
            }
            out.trained.insert(*database);
            if planted.contains_key(at) {
                out.synthetic.extend(tasks.iter().cloned());
            } else {
                out.real.extend(tasks.iter().cloned());
            }
        }
        if out.held_out.len() < held_out {
            // An adapter that cannot be judged cannot be promoted, so training it is waste.
            return Err(insufficient(
                "tasks on databases held out from training",
                held_out as u64,
                out.held_out.len() as u64,
            ));
        }
        if held < databases {
            return Err(insufficient(
                "databases held out from training and from the starting adapter's ancestry",
                databases as u64,
                held as u64,
            ));
        }
        if out.synthetic.is_empty() {
            return Err(insufficient(
                "training: synthetic databases with planted truth",
                1,
                0,
            ));
        }
        // By hash, so that the choice does not depend on the order of databases.
        for pool in [&mut out.synthetic, &mut out.real] {
            pool.sort_by_key(|t| {
                ContentHash::of_parts(
                    "localrsi.task_order.v1",
                    &[&seed.to_le_bytes(), t.key().as_bytes()],
                )
            });
            let take = (pool.len() / 5).min(VALIDATION_TASKS / 2);
            out.validation.extend(pool.drain(..take));
        }
        Ok(out)
    }

    /// Tasks of one step: a synthetic share rounded up, the rest real. Without real databases all
    /// are synthetic.
    fn step(&self, seed: u64, step: u64, groups: usize, share: f64) -> Vec<Task> {
        let synthetic = if self.real.is_empty() {
            groups
        } else {
            ((groups as f64 * share).ceil() as usize).min(groups)
        };
        let mut random = Random::new(
            "localrsi.step_tasks.v1",
            &[&seed.to_le_bytes(), &step.to_le_bytes()],
        );
        let mut pick = |pool: &[Task], n: usize| -> Vec<Task> {
            let mut left: Vec<usize> = (0..pool.len()).collect();
            let mut out = vec![];
            for _ in 0..n.min(pool.len()) {
                out.push(pool[left.swap_remove(random.below(left.len()))].clone());
            }
            out
        };
        let mut out = pick(&self.synthetic, synthetic);
        out.extend(pick(&self.real, groups - synthetic));
        out
    }

    pub fn training(&self) -> impl Iterator<Item = &Task> {
        self.synthetic.iter().chain(&self.real)
    }
}

/// Plays the training games on the databases of the job.
pub(crate) struct Table<'a> {
    pub arena: Arena<'a>,
    pub curriculum: Curriculum,
    prompts: &'a Prompts,
    seed: u64,
    group_size: u32,
    groups: usize,
    temperature: FiniteF64,
    synthetic_share: f64,
}

impl<'a> Table<'a> {
    /// Reads the holdout claims that this run has made so far, or starts their count.
    pub async fn new(
        deps: &'a TrainDeps,
        job: TrainingJobId,
        model: &str,
        seed: u64,
        curriculum: Curriculum,
        policy: RewardPolicy,
    ) -> Result<Self, SwarmError> {
        let context = &deps.context;
        let started = [STATE, TRAJECTORIES]
            .iter()
            .any(|file| context.run_dir.join(file).exists());
        let budget = HoldoutBudget::open(&context.run_dir, started).await?;
        Ok(Self {
            arena: Arena {
                environments: &deps.environments,
                planted: &context.planted,
                rollouts: deps.rollouts.clone(),
                verifier: deps.verifier.clone(),
                runs: deps.runs.clone(),
                lease: &deps.lease,
                codec: context.codec.clone(),
                redactor: context.redactor.clone(),
                job,
                model: model.to_owned(),
                policy,
                seed,
                false_share: Mutex::new(FalseShare::default()),
                budget,
            },
            curriculum,
            prompts: &context.prompts,
            seed,
            group_size: COLLECT,
            groups: 1,
            temperature: FiniteF64::ZERO,
            synthetic_share: 0.2,
        })
    }

    pub async fn play(
        &self,
        prompts: &Prompts,
        name: &str,
        index: u64,
        fold: usize,
        temperature: FiniteF64,
        games: Vec<Game>,
    ) -> Result<(Vec<Played>, Vec<BatchId>), SwarmError> {
        let (mut out, mut batches) = (Vec::with_capacity(games.len()), vec![]);
        let mut games = games.into_iter().peekable();
        while games.peek().is_some() {
            let chunk: Vec<Game> = games.by_ref().take(CHUNK).collect();
            let round = Round {
                name,
                index,
                fold,
                temperature,
                prompts,
            };
            let (played, used) = self.arena.play(round, chunk).await?;
            out.extend(played);
            batches.extend(used);
        }
        Ok((out, batches))
    }

    /// Epoch `k` uses inner holdout `k mod 4` (section 9.6).
    fn fold(&self, step: u64) -> usize {
        let tasks = self.curriculum.training().count().max(1) as u64;
        ((step * self.groups as u64 / tasks) % 4) as usize
    }

    /// Whether every one of `tasks` can still be scored on the first inner holdout. A mean over
    /// claims of which some were not scored cannot be compared with an earlier one.
    async fn can_score(&self, tasks: &[Task]) -> bool {
        self.arena.admit(tasks.to_vec(), 0, 1).await.len() == tasks.len()
    }

    /// Greedy rewards on fixed tasks, one per task.
    async fn exam(
        &self,
        name: &str,
        exam: &[Task],
        policies: Policies,
    ) -> Result<Vec<Played>, SwarmError> {
        let games = exam
            .iter()
            .map(|task| Game {
                task: task.clone(),
                copy: 0,
                seats: Seats {
                    investigator: policies.investigator,
                    skeptic: policies.skeptic,
                },
            })
            .collect();
        Ok(self
            .play(self.prompts, name, 0, 0, FiniteF64::ZERO, games)
            .await?
            .0)
    }
}

fn reward_of(role: Role, played: &Played) -> Option<f64> {
    match role {
        Role::Investigator => Some(played.investigator.total()),
        Role::Skeptic => played.skeptic.as_ref().map(|s| s.reward.total.get()),
    }
}

#[async_trait]
impl Player for Table<'_> {
    fn games(&self, _role: Role) -> usize {
        self.groups * self.group_size as usize
    }

    async fn rollouts(
        &self,
        role: Role,
        step: u64,
        policies: &[Policies],
    ) -> Result<Rollouts, SwarmError> {
        let fold = self.fold(step);
        let share = role.synthetic_share(self.synthetic_share);
        let picked = self.curriculum.step(self.seed, step, self.groups, share);
        let wanted = !picked.is_empty();
        // P2-M11: a task is played only if its whole group still has claims on the holdout of this
        // fold. With none left, every database of the step is used up.
        let picked = self
            .arena
            .admit(picked, fold, u64::from(self.group_size))
            .await;
        let games: Vec<Game> = picked
            .iter()
            .flat_map(|task| (0..self.group_size).map(move |copy| (task, copy)))
            .zip(policies)
            .map(|((task, copy), p)| Game {
                task: task.clone(),
                copy,
                seats: Seats {
                    investigator: p.investigator,
                    skeptic: p.skeptic,
                },
            })
            .collect();
        let (played, batches) = self
            .play(self.prompts, "train", step, fold, self.temperature, games)
            .await?;
        let mut out = Rollouts {
            batches,
            exhausted: wanted && picked.is_empty(),
            ..Rollouts::default()
        };
        let (mut actions, mut valid, mut signal, mut declined) = (0u32, 0u32, 0, 0);
        for p in played {
            let t = &p.investigator;
            actions += t.outcome.actions;
            valid += t.outcome.valid_actions;
            if t.truth == Some(TaskTruth::Signal) {
                signal += 1;
                declined += usize::from(t.abstained());
            }
            match role {
                Role::Investigator => out.sampled.push(Sampled {
                    reward: t.total(),
                    claim: matches!(t.outcome.decision, TrajectoryDecision::Claimed { .. })
                        .then(|| (t.reward.q.get(), t.claim_is_true)),
                    row: Row {
                        id: t.id(),
                        group: t.group,
                        tokens: t.row.clone(),
                        adapter_version: t.adapter_version,
                        chosen: None,
                        scored: None,
                    },
                }),
                Role::Skeptic => {
                    // Unlabelled claims have no Skeptic turn and are left out.
                    let Some(s) = p.skeptic else { continue };
                    out.sampled.push(Sampled {
                        reward: s.reward.total.get(),
                        claim: None,
                        row: Row {
                            // P2-M9: the Skeptic's own tokens, never the Investigator's ID.
                            id: row_id(Role::Skeptic, s.group, &s.row),
                            group: s.group,
                            tokens: s.row,
                            adapter_version: s.adapter_version,
                            chosen: None,
                            scored: None,
                        },
                    });
                }
            }
        }
        if role == Role::Investigator {
            out.invalid_action_rate = rate((actions - valid) as usize, actions as usize);
            out.abstention_rate = rate(declined, signal);
        }
        Ok(out)
    }

    async fn validate(&self, role: Role, policies: Policies) -> Result<Vec<f64>, SwarmError> {
        if !self.can_score(&self.curriculum.validation).await {
            return Ok(vec![]);
        }
        let played = self
            .exam("validation", &self.curriculum.validation, policies)
            .await?;
        Ok(played.iter().filter_map(|p| reward_of(role, p)).collect())
    }

    async fn skeptic_accuracy(&self, policies: Policies) -> Result<Option<f64>, SwarmError> {
        let synthetic: Vec<Task> = self
            .curriculum
            .validation
            .iter()
            .filter(|t| t.truth.is_some())
            .cloned()
            .collect();
        if !self.can_score(&synthetic).await {
            return Ok(None);
        }
        let played = self.exam("skeptic", &synthetic, policies).await?;
        let answers: Vec<(bool, bool)> = played
            .iter()
            .filter_map(|p| p.skeptic.as_ref())
            .map(|s| (s.reward.outcome.claim_is_false, s.correct))
            .collect();
        // An Investigator that only makes true claims leaves nothing to measure.
        Ok(balanced_accuracy(&answers).ok())
    }
}

fn check(request: &TrainRequest) -> Result<(), SwarmError> {
    schema::check(
        "train request",
        request.schema_version,
        schema::TRAIN_REQUEST,
    )
    .map_err(|e| config(e.to_string()))?;
    let h = &request.hyper;
    if request.lora.rank == 0 || h.batch_size == 0 || h.gradient_accumulation == 0 {
        return Err(config(
            "rank, batch size and gradient accumulation must be at least 1",
        ));
    }
    if h.learning_rate.get() <= 0.0 || request.memory_limit_bytes == 0 {
        return Err(config(
            "the learning rate and the memory limit must be positive",
        ));
    }
    let grpo = |g: &GrpoSpec| {
        if g.group_size < 4 {
            return Err(config("a group of fewer than 4 has too noisy a mean"));
        }
        if g.clip_ratio.get() <= 0.0 || g.token_budget == 0 || h.max_steps == 0 {
            return Err(config(
                "clip ratio, token budget and steps must be positive",
            ));
        }
        if g.synthetic_share.get() < 0.2 {
            return Err(config(
                "at least 20% of the tasks must have planted truth (FR-073)",
            ));
        }
        Ok(())
    };
    match &request.method {
        TrainMethod::Grpo { grpo: g } => grpo(g),
        TrainMethod::SelfPlay {
            grpo: g,
            swap_every_steps,
            opponent_snapshots,
        } => {
            if *swap_every_steps == 0 || *opponent_snapshots == 0 {
                return Err(config("self-play needs steps per turn and past opponents"));
            }
            grpo(g)
        }
        TrainMethod::Dpo { beta } => {
            if beta.get() <= 0.0 {
                return Err(config("the DPO beta must be positive"));
            }
            // N-8: the reference is this adapter on the same base, frozen.
            match request.init_adapter {
                Some(_) => Ok(()),
                None => Err(config(
                    "DPO starts from an RFT adapter, which is also its reference",
                )),
            }
        }
        TrainMethod::Distill { .. } if request.dataset_hash.is_none() => {
            Err(config("distillation needs the trajectories of its teacher"))
        }
        TrainMethod::Rft | TrainMethod::Distill { .. } => Ok(()),
    }
}

/// The request the worker measures and trains with. Self-play is two GRPO jobs that alternate, so
/// the worker holds one adapter and one optimizer at a time.
fn worker_request(request: &TrainRequest) -> TrainRequest {
    let mut out = request.clone();
    if let TrainMethod::SelfPlay { grpo, .. } = out.method {
        out.method = TrainMethod::Grpo { grpo };
    }
    out
}

/// The candidate of each trained role. `None` when nothing beat the starting policy.
type Candidates = BTreeMap<Role, Option<LoraAdapterRef>>;

pub(crate) async fn run(
    request: TrainRequest,
    deps: TrainDeps,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    let ledger = Ledger {
        runs: deps.runs.clone(),
        lease: deps.lease.clone(),
    };
    let result = job(&request, &deps, &ledger, &cancel).await;
    if let Err(error) = &result {
        ledger.abandon(error).await;
    }
    result
}

async fn job(
    request: &TrainRequest,
    deps: &TrainDeps,
    ledger: &Ledger,
    cancel: &CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    check(request)?;
    let context = &deps.context;
    let store = AdapterStore::new(context.project_dir.clone());
    // Cheap checks first: tier, data, parent adapter, then the measured step (FR-069).
    check_tier(
        &context.tiers,
        tier_of(&request.method),
        &request.base_model,
    )?;
    let mut excluded = BTreeSet::new();
    for adapter in request.init_adapter.iter().chain(&context.skeptic_adapter) {
        if adapter.base_model != request.base_model
            || adapter.base_weights_hash != request.base_weights_hash
        {
            return Err(config("the starting adapter belongs to another base model"));
        }
        let (files, adapter) = (store.clone(), adapter.clone());
        let ancestry = blocking(move || {
            files.verify(&adapter)?;
            files.ancestry(adapter.adapter_hash)
        })
        .await?;
        // P2-M10: without it, no database can be shown to be held out from the parent.
        let ancestry = ancestry.ok_or_else(|| {
            config(
                "the starting adapter has no recorded training databases; train it again with \
                 this version, or start from the base model",
            )
        })?;
        excluded.extend(ancestry);
    }
    let curriculum = Curriculum::new(
        deps,
        request.seed,
        MIN_TASKS,
        MIN_HELD_OUT_DATABASES,
        &excluded,
    )?;
    if !deps.trainer.supports(&request.method) {
        return Err(localrsi_types::error::TrainerError::Unsupported {
            capability: format!("{:?}", tier_of(&request.method)),
        }
        .into());
    }

    let (policy, grpo) = match &request.method {
        TrainMethod::Grpo { grpo } | TrainMethod::SelfPlay { grpo, .. } => {
            (grpo.reward, Some(*grpo))
        }
        _ => (default_policy()?, None),
    };
    let mut table = Table::new(
        deps,
        request.job_id,
        &request.base_model,
        request.seed,
        curriculum,
        policy,
    )
    .await?;
    table.temperature = finite(0.9)?;
    if let Some(g) = grpo {
        table.group_size = g.group_size;
        // Five groups are the fewest that can hold a fifth of synthetic tasks and still be mixed.
        table.groups = (request.hyper.batch_size * request.hyper.gradient_accumulation)
            .div_ceil(g.group_size)
            .max(5) as usize;
        table.temperature = g.temperature;
        table.synthetic_share = g.synthetic_share.get();
    }
    let databases = (0..deps.environments.len())
        .map(|at| identity(context, at))
        .collect::<Result<BTreeSet<ContentHash>, _>>()?;
    let parts: Vec<&[u8]> = databases.iter().map(|d| d.0.as_slice()).collect();
    let split = [b"four folds".as_slice(), &request.seed.to_le_bytes()].concat();
    ledger
        .seal(
            ContentHash::of_parts("localrsi.train_databases.v1", &parts),
            ContentHash::of_parts("localrsi.train_split.v1", &[&split]),
        )
        .await?;
    ledger.enter(RunPhase::Profile).await?;
    let worker = worker_request(request);
    let measured = deps.trainer.preflight(&worker).await?;
    check_measured(&worker, &measured)?;

    ledger.enter(RunPhase::Scout).await?;
    let candidates = match &request.method {
        TrainMethod::Rft | TrainMethod::Dpo { .. } | TrainMethod::Distill { .. } => {
            let (candidates, seen) = offline(request, deps, ledger, &table, &store, cancel).await?;
            // Trajectories of other runs may be about databases that this job does not have.
            excluded.extend(seen);
            candidates
        }
        TrainMethod::Grpo { grpo } | TrainMethod::SelfPlay { grpo, .. } => {
            let self_play = match &request.method {
                TrainMethod::SelfPlay {
                    swap_every_steps,
                    opponent_snapshots,
                    ..
                } => Some(SelfPlay {
                    swap_every: *swap_every_steps,
                    snapshots: *opponent_snapshots,
                    skeptic_parent: context.skeptic_adapter.clone(),
                }),
                _ => None,
            };
            let online = Online {
                trainer: deps.trainer.clone(),
                pool: deps.rollouts.clone(),
                player: &table,
                store: store.clone(),
                ledger: ledger.clone(),
                request: request.clone(),
                grpo: *grpo,
                self_play,
                run_dir: context.run_dir.clone(),
                cancel: cancel.clone(),
            };
            let state = online.run().await?;
            state
                .learners
                .into_iter()
                .map(|(role, l)| (role, l.best.and_then(|b| b.adapter)))
                .collect()
        }
    };
    ledger.enter(RunPhase::Challenge).await?;
    let active = decide(request, deps, ledger, &table, &store, candidates, &excluded).await?;
    ledger
        .close(
            Closing {
                adapter_hash: active,
                ..Closing::default()
            },
            context.hardware.clone(),
        )
        .await
}

// ---------------------------------------------------------------- Tier 1

fn trajectory_row(t: &VerifiedTrajectory, group: u64, chosen: Option<bool>) -> Row {
    Row {
        id: t.id(),
        group,
        tokens: t.row.clone(),
        adapter_version: t.adapter_version,
        chosen,
        scored: None,
    }
}

/// Verified trajectories: those named by the request, those of an earlier attempt, or new ones.
async fn trajectories(
    request: &TrainRequest,
    deps: &TrainDeps,
    table: &Table<'_>,
    version: u64,
) -> Result<Vec<VerifiedTrajectory>, SwarmError> {
    if let Some(hash) = request.dataset_hash {
        return decode(&deps.runs.blob(hash).await?);
    }
    let file = deps.context.run_dir.join(TRAJECTORIES);
    let saved = file.clone();
    if let Some(bytes) = blocking(move || Ok(std::fs::read(saved).ok())).await? {
        return decode(&bytes);
    }
    let mut all = vec![];
    for fold in 0..4u32 {
        // Each fold sees every task, with a quarter of the copies.
        let tasks = table.curriculum.training().cloned().collect();
        let copies = COLLECT / 4;
        let games = table
            .arena
            .admit(tasks, fold as usize, u64::from(copies))
            .await
            .iter()
            .flat_map(|task| {
                (0..copies).map(move |copy| Game {
                    task: task.clone(),
                    copy: fold * copies + copy,
                    seats: Seats {
                        investigator: version,
                        skeptic: None,
                    },
                })
            })
            .collect();
        let round = u64::from(fold);
        let (played, _) = table
            .play(
                table.prompts,
                "collect",
                round,
                fold as usize,
                table.temperature,
                games,
            )
            .await?;
        all.extend(played.into_iter().map(|p| p.investigator));
    }
    let bytes = encode(&all)?;
    blocking(move || write_atomic(&file, &bytes)).await?;
    Ok(all)
}

/// Makes one adapter available to the rollout pool.
pub(crate) async fn serve(
    pool: &dyn RolloutPool,
    job: TrainingJobId,
    adapter: Option<&LoraAdapterRef>,
    version: u64,
) -> Result<u64, SwarmError> {
    let Some(adapter) = adapter else { return Ok(0) };
    pool.publish(AdapterBroadcast {
        schema_version: schema::ADAPTER_BROADCAST,
        job_id: job,
        adapter: LoraAdapterRef {
            version,
            ..adapter.clone()
        },
        chunk_bytes: 256 * 1024,
        chunks: adapter.size_bytes.div_ceil(256 * 1024) as u32,
        oldest_accepted: 0,
    })
    .await?;
    Ok(version)
}

/// Tier 1. Also returns the databases of the trajectories it trained on: they are ancestry of the
/// result like those of the job itself (P2-M10).
async fn offline(
    request: &TrainRequest,
    deps: &TrainDeps,
    ledger: &Ledger,
    table: &Table<'_>,
    store: &AdapterStore,
    cancel: &CancellationToken,
) -> Result<(Candidates, BTreeSet<ContentHash>), SwarmError> {
    let parent = serve(
        &*deps.rollouts,
        request.job_id,
        request.init_adapter.as_ref(),
        1,
    )
    .await?;
    let all = trajectories(request, deps, table, parent).await?;
    if all.iter().any(|t| is_place(t.database)) {
        return Err(config(
            "the trajectories name their databases by position, so none can be shown to be held \
             out from them; collect them again with this version",
        ));
    }
    // Held-out and validation tasks must not come back in through trajectories of other runs.
    let reserved: BTreeSet<ContentHash> = table
        .curriculum
        .held_out
        .iter()
        .map(|t| t.database)
        .collect();
    let validation: BTreeSet<String> = table.curriculum.validation.iter().map(Task::key).collect();
    let all: Vec<VerifiedTrajectory> = all
        .into_iter()
        .filter(|t| !reserved.contains(&t.database) && !validation.contains(&t.task))
        .collect();
    let seen = all.iter().map(|t| t.database).collect();
    let (rows, passes) = if matches!(request.method, TrainMethod::Dpo { .. }) {
        let pairs = dpo_pairs(&all);
        if pairs.len() < DPO_MIN_PAIRS {
            return Err(insufficient(
                "DPO: pairs",
                DPO_MIN_PAIRS as u64,
                pairs.len() as u64,
            ));
        }
        let rows = pairs
            .iter()
            .enumerate()
            .flat_map(|(i, (w, l))| {
                [
                    trajectory_row(w, i as u64, Some(true)),
                    trajectory_row(l, i as u64, Some(false)),
                ]
            })
            .collect::<Vec<_>>();
        (rows, 1)
    } else {
        let chosen = select_rft(&all, request.seed)?;
        (
            chosen
                .iter()
                .map(|t| trajectory_row(t, t.group, None))
                .collect(),
            RFT_EPOCHS,
        )
    };
    let passes = Passes {
        trainer: &*deps.trainer,
        ledger,
        store,
        request: request.clone(),
        passes,
    };
    let exam = Exam {
        table,
        job: request.job_id,
        pool: &*deps.rollouts,
        parent,
        last: AtomicU64::new(1),
    };
    let trained = passes.run(&rows, &exam, cancel).await?;
    Ok((BTreeMap::from([(Role::Investigator, trained.best)]), seen))
}

/// Validation rewards of one adapter after another.
struct Exam<'a> {
    table: &'a Table<'a>,
    job: TrainingJobId,
    pool: &'a dyn RolloutPool,
    parent: u64,
    last: AtomicU64,
}

#[async_trait]
impl Validate for Exam<'_> {
    async fn score(&self, adapter: Option<&LoraAdapterRef>) -> Result<f64, SwarmError> {
        let version = match adapter {
            Some(adapter) => {
                let next = self.last.fetch_add(1, Ordering::Relaxed) + 1;
                serve(self.pool, self.job, Some(adapter), next).await?
            }
            None => self.parent,
        };
        let policies = Policies {
            investigator: version,
            skeptic: None,
        };
        let scores = self.table.validate(Role::Investigator, policies).await?;
        Ok(summary(&scores).map_or(f64::NEG_INFINITY, |s| s.0))
    }
}

// ---------------------------------------------------------------- promotion

/// TR-06 for each trained role. Returns the adapter that is active for the base model afterwards.
async fn decide(
    request: &TrainRequest,
    deps: &TrainDeps,
    ledger: &Ledger,
    table: &Table<'_>,
    store: &AdapterStore,
    candidates: Candidates,
    parents: &BTreeSet<ContentHash>,
) -> Result<Option<ContentHash>, SwarmError> {
    let active = deps.project.active_adapter(&request.base_model).await?;
    // P2-M10: what every candidate of this job has seen, its parents' databases included.
    let ancestry: BTreeSet<ContentHash> = table
        .curriculum
        .trained
        .iter()
        .chain(parents)
        .copied()
        .collect();
    // Versions of a job only grow, and training used fewer than two per step and role.
    let mut version = 1_000_000 + request.hyper.max_steps * 4;
    let mut next = || {
        version += 1;
        version
    };
    let mut result = active.as_ref().map(|a| a.adapter_hash);
    let pool = &*deps.rollouts;
    let trained = candidates.get(&Role::Investigator).cloned().flatten();
    for (role, candidate) in candidates {
        let Some(candidate) = candidate else {
            tracing::info!(
                ?role,
                "no promotion: nothing beat the starting policy on validation"
            );
            continue;
        };
        let (files, hash, seen) = (store.clone(), candidate.adapter_hash, ancestry.clone());
        blocking(move || files.record_ancestry(hash, &seen)).await?;
        deps.project.put_adapter(request.job_id, &candidate).await?;
        let new = serve(pool, request.job_id, Some(&candidate), next()).await?;
        // The Skeptic is judged on claims of the Investigator it will meet.
        let (new, old, incumbent) = match role {
            Role::Investigator => {
                let old = serve(pool, request.job_id, active.as_ref(), next()).await?;
                let seat = |v| Policies {
                    investigator: v,
                    skeptic: None,
                };
                (seat(new), seat(old), active.as_ref())
            }
            Role::Skeptic => {
                let parent = deps.context.skeptic_adapter.as_ref();
                let old = serve(pool, request.job_id, parent, next()).await?;
                let claims = serve(
                    pool,
                    request.job_id,
                    trained.as_ref().or(active.as_ref()),
                    next(),
                )
                .await?;
                let seat = |v| Policies {
                    investigator: claims,
                    skeptic: Some(v),
                };
                (seat(new), seat(old), parent)
            }
        };
        // Both sides need every claim scored, so a task takes part only if there are two left.
        let held_out = table.curriculum.held_out.clone();
        let tasks = &table.arena.admit(held_out, 0, 2).await;
        // The name keys the sampling, so both sides of a pair share everything but the adapter.
        let ours = table.exam("promotion candidate", tasks, new).await?;
        let theirs = table.exam("promotion active", tasks, old).await?;
        let pairs: Vec<Pairing> = ours
            .iter()
            .zip(&theirs)
            .filter_map(|(a, b)| {
                Some(Pairing {
                    database: a.investigator.database,
                    candidate: reward_of(role, a)?,
                    active: reward_of(role, b)?,
                })
            })
            .collect();
        let databases = pairs.iter().map(|p| p.database).collect::<BTreeSet<_>>();
        if pairs.len() < MIN_TASKS || databases.len() < MIN_HELD_OUT_DATABASES {
            tracing::info!(
                ?role,
                tasks = pairs.len(),
                databases = databases.len(),
                "no promotion: too few comparable tasks or held-out databases"
            );
            continue;
        }
        let name = match role {
            Role::Investigator => "investigator",
            Role::Skeptic => "skeptic",
        };
        let mut verdict: PromotionReport = report(
            name,
            candidate.adapter_hash,
            incumbent.map(|a| a.adapter_hash),
            &pairs,
            request.seed,
        )?;
        verdict.training_databases = ancestry.iter().copied().collect();
        let receipt = ledger
            .put(ReceiptKind::AdapterPromotion, 1, &verdict)
            .await?;
        // The registry has one active adapter per base model. That place is the Investigator's; a
        // Skeptic that won stays a candidate, with its receipt as proof.
        if verdict.promoted && role == Role::Investigator {
            promote(store, &*deps.project, &candidate, receipt).await?;
            result = Some(candidate.adapter_hash);
        }
    }
    Ok(result)
}

#[cfg(test)]
#[path = "train_tests.rs"]
pub(crate) mod tests;
