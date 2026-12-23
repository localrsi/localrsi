//! The coordinator of Tiers 2 and 3: rollouts, advantages, one optimizer step, controllers,
//! checkpoints (`05` sections 10.4 and 10.5).

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
};

use async_trait::async_trait;
use futures_util::{StreamExt, future::join};
use localrsi_types::{
    cluster::{AdapterBroadcast, ClusterMode, RolloutPool},
    error::{SwarmError, TrainerError},
    id::{BatchId, ContentHash, TrainingJobId},
    inference::LoraAdapterRef,
    schema,
    specialize::{
        GrpoSpec, TrainEvent, TrainMethod, TrainMetrics, TrainRequest, TrainerBackend,
        TrainingCheckpoint,
    },
    store::ReceiptKind,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::{
    adapter::{AdapterStore, blocking, write_atomic},
    batch::{Row, publish},
    grpo::{
        Dropped, KlController, MAX_ADAPTER_LAG, SigmaRun, StepSignals, StopMonitor, StopRule,
        admit, advantages, reward_audit,
    },
    math::{config, finite, mean, population_std, unit},
    receipt::{Ledger, corrupt},
    selfplay::{Role, SkepticHealth, Snapshots, active},
};

const VALIDATE_EVERY: u64 = 25;
const AUDIT_EVERY: u64 = 50;
const AUDIT_TOP: usize = 20;
/// The state of the coordinator, in the run directory.
pub(crate) const STATE: &str = "train_state.json";

/// Adapter versions for the two seats of a game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Policies {
    pub investigator: u64,
    pub skeptic: Option<u64>,
}

/// One scored trajectory, before its advantage is known.
#[derive(Debug, Clone)]
pub(crate) struct Sampled {
    pub row: Row,
    pub reward: f64,
    /// For the reward audit: `q`, and whether the claim is true on planted truth.
    pub claim: Option<(f64, Option<bool>)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Rollouts {
    pub sampled: Vec<Sampled>,
    pub batches: Vec<BatchId>,
    pub invalid_action_rate: Option<f64>,
    pub abstention_rate: Option<f64>,
    /// Every task picked for the step was on a database whose inner holdout has given all its
    /// claims (section 9.6). Nothing more can be learned there (`11b`, P2-M11).
    pub exhausted: bool,
}

/// Where trajectories and their rewards come from.
#[async_trait]
pub(crate) trait Player: Send + Sync {
    /// `opponent(game)` is the frozen adapter of the other seat.
    async fn rollouts(
        &self,
        role: Role,
        step: u64,
        policies: &[Policies],
    ) -> Result<Rollouts, SwarmError>;
    /// Number of games of one step.
    fn games(&self, role: Role) -> usize;
    /// Rewards on fixed tasks that are never trained on.
    async fn validate(&self, role: Role, policies: Policies) -> Result<Vec<f64>, SwarmError>;
    /// Balanced accuracy on the fixed synthetic set.
    async fn skeptic_accuracy(&self, policies: Policies) -> Result<Option<f64>, SwarmError>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Best {
    pub score: f64,
    /// `None` is the policy the job started from.
    pub adapter: Option<LoraAdapterRef>,
}

/// One adapter in training, with everything needed to continue after a crash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Learner {
    parent: Option<LoraAdapterRef>,
    checkpoint: Option<TrainingCheckpoint>,
    current: Option<LoraAdapterRef>,
    pub best: Option<Best>,
    /// `best` as it was when a reward audit last passed: learned from checked rewards only.
    #[serde(default)]
    audited: Option<Best>,
    sigma: SigmaRun,
    kl: KlController,
    monitor: StopMonitor,
    dropped: Dropped,
    snapshots: Snapshots,
}

impl Learner {
    fn new(parent: Option<LoraAdapterRef>, grpo: &GrpoSpec, snapshots: u32) -> Self {
        Self {
            checkpoint: None,
            current: parent.clone(),
            best: None,
            audited: None,
            sigma: SigmaRun::default(),
            kl: KlController::new(grpo.kl_beta.get(), grpo.kl_target.get()),
            monitor: StopMonitor::default(),
            dropped: Dropped::default(),
            snapshots: Snapshots::new(snapshots, parent.clone()),
            parent,
        }
    }
}

/// Written atomically after every step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct State {
    schema_version: u32,
    job: TrainingJobId,
    /// Steps that are done, over both roles.
    pub step: u64,
    pub learners: BTreeMap<Role, Learner>,
    health: SkepticHealth,
    pub stopped: Option<StopRule>,
    /// Batches of the last step, until the store has marked them as used.
    pending: Vec<BatchId>,
    /// Claims since the last reward audit: reward, `q`, and whether planted truth agrees.
    recent: Vec<(f64, f64, Option<bool>)>,
    /// Steps up to this one have been through a reward audit.
    #[serde(default)]
    audited: u64,
    /// Adapters this job wrote and has not deleted.
    imported: BTreeSet<ContentHash>,
}

#[derive(Serialize)]
struct StepReceipt<'a> {
    schema_version: u32,
    job: TrainingJobId,
    role: Role,
    step: u64,
    metrics: &'a TrainMetrics,
    sigma: f64,
    dropped: Dropped,
    warnings: &'a [StopRule],
    stop: Option<StopRule>,
    adapter: ContentHash,
    batch: ContentHash,
}

pub(crate) struct SelfPlay {
    pub swap_every: u32,
    pub snapshots: u32,
    pub skeptic_parent: Option<LoraAdapterRef>,
}

pub(crate) struct Online<'a> {
    pub trainer: Arc<dyn TrainerBackend>,
    pub pool: Arc<dyn RolloutPool>,
    pub player: &'a dyn Player,
    pub store: AdapterStore,
    pub ledger: Ledger,
    pub request: TrainRequest,
    pub grpo: GrpoSpec,
    pub self_play: Option<SelfPlay>,
    pub run_dir: PathBuf,
    pub cancel: CancellationToken,
}

/// Gives each adapter that is used a version of this process's rollout pool.
#[derive(Default)]
struct Versions {
    known: BTreeMap<ContentHash, u64>,
    last: u64,
}

/// Runs the trainer until its final checkpoint, and stores every checkpoint on the way.
pub(crate) async fn drive(
    trainer: &dyn TrainerBackend,
    ledger: &Ledger,
    request: TrainRequest,
    resume: Option<TrainingCheckpoint>,
    cancel: &CancellationToken,
) -> Result<TrainingCheckpoint, SwarmError> {
    let base = request.base_weights_hash;
    // The trainer hashes the weights it loaded. Others than the job names are another model
    // (`11e`, M-4).
    let on_base = |checkpoint: TrainingCheckpoint| {
        if checkpoint.adapter.base_weights_hash == base {
            Ok(checkpoint)
        } else {
            let reason = "the trainer loaded other base weights than the job names".to_owned();
            Err(SwarmError::from(TrainerError::Checkpoint { reason }))
        }
    };
    let mut events = trainer.train(request, resume).await?;
    loop {
        let event = tokio::select! {
            event = events.next() => event,
            // Dropping the stream stops the worker after its step (FR-076).
            () = cancel.cancelled() => return Err(SwarmError::Cancelled),
        };
        match event {
            Some(Ok(TrainEvent::Progress { step, metrics })) => {
                tracing::debug!(step, loss = metrics.loss.map(|l| l.get()), "training");
            }
            Some(Ok(TrainEvent::Checkpoint { checkpoint })) => {
                let checkpoint = on_base(*checkpoint)?;
                ledger
                    .runs
                    .put_checkpoint(&ledger.lease, &checkpoint)
                    .await?;
            }
            Some(Ok(TrainEvent::Throttled { reason })) => {
                tracing::warn!(reason, "training is throttled");
            }
            Some(Ok(TrainEvent::Finished { checkpoint })) => return on_base(*checkpoint),
            Some(Err(error)) => return Err(error.into()),
            None => {
                let reason = "the trainer ended without a final checkpoint".to_owned();
                return Err(TrainerError::Checkpoint { reason }.into());
            }
        }
    }
}

/// Mean and standard error.
pub(crate) fn summary(scores: &[f64]) -> Option<(f64, f64)> {
    let n = scores.len() as f64;
    mean(scores).map(|m| (m, population_std(scores) / (n - 1.0).max(1.0).sqrt()))
}

impl Online<'_> {
    fn state_file(&self) -> PathBuf {
        self.run_dir.join(STATE)
    }

    async fn load(&self) -> Result<Option<State>, SwarmError> {
        let (path, job) = (self.state_file(), self.request.job_id);
        blocking(move || {
            let bytes = match std::fs::read(path) {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(error) => {
                    let reason = format!("read training state: {}", error.kind());
                    return Err(TrainerError::Checkpoint { reason }.into());
                }
            };
            let state: State = serde_json::from_slice(&bytes).map_err(corrupt)?;
            if state.job != job || state.schema_version != 1 {
                return Err(config("the run directory holds the state of another job"));
            }
            Ok(Some(state))
        })
        .await
    }

    async fn save(&self, state: &State) -> Result<(), SwarmError> {
        let (path, bytes) = (
            self.state_file(),
            serde_json::to_vec(state).map_err(corrupt)?,
        );
        blocking(move || write_atomic(&path, &bytes)).await
    }

    fn fresh(&self) -> State {
        let games = self.self_play.as_ref();
        let snapshots = games.map_or(1, |g| g.snapshots);
        let parent = self.request.init_adapter.clone();
        let mut learners = BTreeMap::from([(
            Role::Investigator,
            Learner::new(parent, &self.grpo, snapshots),
        )]);
        if let Some(games) = games {
            let skeptic = Learner::new(games.skeptic_parent.clone(), &self.grpo, snapshots);
            learners.insert(Role::Skeptic, skeptic);
        }
        State {
            schema_version: 1,
            job: self.request.job_id,
            step: 0,
            learners,
            health: SkepticHealth::default(),
            stopped: None,
            pending: vec![],
            recent: vec![],
            audited: 0,
            imported: BTreeSet::new(),
        }
    }

    async fn version(
        &self,
        versions: &mut Versions,
        adapter: Option<&LoraAdapterRef>,
    ) -> Result<u64, SwarmError> {
        let Some(adapter) = adapter else { return Ok(0) };
        if let Some(version) = versions.known.get(&adapter.adapter_hash) {
            return Ok(*version);
        }
        let version = versions.last + 1;
        let chunk_bytes = 256 * 1024u32;
        self.pool
            .publish(AdapterBroadcast {
                schema_version: schema::ADAPTER_BROADCAST,
                job_id: self.request.job_id,
                adapter: LoraAdapterRef {
                    version,
                    ..adapter.clone()
                },
                chunk_bytes,
                chunks: adapter.size_bytes.div_ceil(u64::from(chunk_bytes)) as u32,
                // Opponents of self-play are old on purpose.
                oldest_accepted: match self.self_play {
                    Some(_) => 0,
                    None => version.saturating_sub(MAX_ADAPTER_LAG),
                },
            })
            .await?;
        versions.last = version;
        versions.known.insert(adapter.adapter_hash, version);
        Ok(version)
    }

    /// The seats of every game of a step: the active adapter against latest or past opponents.
    async fn seats(
        &self,
        state: &State,
        role: Role,
        step: u64,
        versions: &mut Versions,
    ) -> Result<Vec<Policies>, SwarmError> {
        let own = state.learners.get(&role).and_then(|l| l.current.as_ref());
        let own = self.version(versions, own).await?;
        let mut out = vec![];
        for game in 0..self.player.games(role) {
            let opponent = match state.learners.get(&role.other()) {
                Some(other) => {
                    let adapter = other
                        .snapshots
                        .opponent(self.request.seed, step, game as u64);
                    Some(self.version(versions, adapter).await?)
                }
                None => None,
            };
            out.push(match role {
                Role::Investigator => Policies {
                    investigator: own,
                    skeptic: opponent,
                },
                Role::Skeptic => Policies {
                    investigator: opponent.unwrap_or(0),
                    skeptic: Some(own),
                },
            });
        }
        Ok(out)
    }

    async fn latest(&self, state: &State, versions: &mut Versions) -> Result<Policies, SwarmError> {
        let current = |role| state.learners.get(&role).map(|l| l.current.as_ref());
        Ok(Policies {
            investigator: self
                .version(versions, current(Role::Investigator).flatten())
                .await?,
            skeptic: match current(Role::Skeptic) {
                Some(adapter) => Some(self.version(versions, adapter).await?),
                None => None,
            },
        })
    }

    async fn validate(
        &self,
        state: &mut State,
        role: Role,
        versions: &mut Versions,
    ) -> Result<Option<(f64, f64)>, SwarmError> {
        let policies = self.latest(state, versions).await?;
        let Some(result) = summary(&self.player.validate(role, policies).await?) else {
            return Ok(None);
        };
        if let Some(learner) = state.learners.get_mut(&role)
            && learner.best.as_ref().is_none_or(|b| result.0 > b.score)
        {
            // Before the first step this is the parent. It wins ties, so training has to earn it.
            let trained = learner.checkpoint.is_some();
            let adapter = if trained {
                learner.current.clone()
            } else {
                None
            };
            learner.best = Some(Best {
                score: result.0,
                adapter,
            });
        }
        Ok(Some(result))
    }

    /// Trains until the last step, a stop rule, or cancellation. Continues where an earlier
    /// process ended. Every way out with a result ends in [`Self::close`], so no policy is offered
    /// for promotion before the rewards it learned from were audited (`11e`, P2-M8).
    pub async fn run(&self) -> Result<State, SwarmError> {
        let mut state = match self.load().await? {
            Some(state) => state,
            None => self.fresh(),
        };
        self.settle(&mut state).await?;
        let mut versions = Versions::default();
        for role in [Role::Investigator, Role::Skeptic] {
            let new = state.stopped.is_none()
                && state.learners.get(&role).is_some_and(|l| l.best.is_none());
            if new && let Some(result) = self.validate(&mut state, role, &mut versions).await? {
                let signals = StepSignals {
                    validation: Some(result),
                    ..StepSignals::default()
                };
                if let Some(learner) = state.learners.get_mut(&role) {
                    learner.monitor.observe(&signals);
                }
            }
        }
        // One pass ahead while the trainer works, when others generate (Mode A).
        let ahead = self.pool.mode() == Some(ClusterMode::AsyncLan) && self.self_play.is_none();
        let mut waiting: Option<Rollouts> = None;
        while state.step < self.request.hyper.max_steps && state.stopped.is_none() {
            if self.cancel.is_cancelled() {
                return Err(SwarmError::Cancelled);
            }
            let role = self.role(state.step);
            let rollouts = match waiting.take() {
                Some(rollouts) => rollouts,
                None => {
                    let seats = self.seats(&state, role, state.step, &mut versions).await?;
                    self.player.rollouts(role, state.step, &seats).await?
                }
            };
            // Staleness is counted from the version that is current now, also if nobody asked for it.
            let current = state.learners.get(&role).and_then(|l| l.current.clone());
            self.version(&mut versions, current.as_ref()).await?;
            let next = state.step + 1;
            if ahead && next < self.request.hyper.max_steps {
                let seats = self.seats(&state, role, next, &mut versions).await?;
                let known = Versions {
                    known: versions.known.clone(),
                    last: versions.last,
                };
                let train = self.step(&mut state, role, rollouts, &known);
                let (trained, generated) =
                    join(train, self.player.rollouts(role, next, &seats)).await;
                trained?;
                waiting = Some(generated?);
            } else {
                self.step(&mut state, role, rollouts, &versions).await?;
            }
            if state.stopped == Some(StopRule::HoldoutsExhausted) {
                // No step was trained, so there is nothing new to validate.
                self.settle(&mut state).await?;
                break;
            }
            self.after(&mut state, role, &mut versions).await?;
        }
        self.close(&mut state).await?;
        Ok(state)
    }

    /// Audits what no audit has seen yet: the steps and claims of a run that stopped between two
    /// audits, also when its process ended before this was done.
    async fn close(&self, state: &mut State) -> Result<(), SwarmError> {
        if state.step == state.audited && state.recent.is_empty() {
            return Ok(());
        }
        audit(state);
        tracing::info!(stopped = ?state.stopped, step = state.step, "last reward audit");
        self.save(state).await?;
        self.clean(state).await
    }

    fn role(&self, step: u64) -> Role {
        self.self_play
            .as_ref()
            .map_or(Role::Investigator, |g| active(step, g.swap_every))
    }

    /// Sampling, advantages and one optimizer step.
    async fn step(
        &self,
        state: &mut State,
        role: Role,
        rollouts: Rollouts,
        versions: &Versions,
    ) -> Result<(), SwarmError> {
        let step = state.step;
        let learner = state
            .learners
            .get_mut(&role)
            .ok_or_else(|| config("this role is not trained"))?;
        let current = learner
            .current
            .as_ref()
            .and_then(|a| versions.known.get(&a.adapter_hash))
            .copied()
            .unwrap_or(0);
        let Rollouts {
            sampled,
            batches,
            invalid_action_rate,
            abstention_rate,
            exhausted,
        } = rollouts;
        for s in &sampled {
            if let Some((q, truth)) = s.claim {
                state.recent.push((s.reward, q, truth));
            }
        }
        let kept: Vec<Sampled> = sampled
            .into_iter()
            .filter(|s| {
                admit(
                    current,
                    MAX_ADAPTER_LAG,
                    s.row.adapter_version,
                    None,
                    &mut learner.dropped,
                )
            })
            .filter(|s| s.row.tokens.model_tokens() > 0)
            .collect();
        if kept.is_empty() {
            if exhausted {
                // P2-M11: an ordinary end. The loop stops and the best checkpoint is judged.
                tracing::info!(
                    step,
                    "every inner holdout has given its claims; training ends"
                );
                state.stopped = Some(StopRule::HoldoutsExhausted);
                state.pending = batches;
                return self.save(state).await;
            }
            return Err(config("no rollout of this step can be trained on"));
        }
        let rewards: Vec<f64> = kept.iter().map(|s| s.reward).collect();
        let groups: Vec<u64> = kept.iter().map(|s| s.row.group).collect();
        let scaled = advantages(&rewards, &groups, &mut learner.sigma)?;
        let rows: Vec<Row> = kept
            .into_iter()
            .zip(&scaled.values)
            .map(|(s, a)| Row {
                scored: Some((s.reward, *a)),
                ..s.row
            })
            .collect();
        let data = publish(&rows)?;
        let beta = finite(learner.kl.beta)?;
        let request = TrainRequest {
            // Each role is a job of its own for the worker, which holds one adapter at a time.
            job_id: TrainingJobId::derive(&[&self.request.job_id.0, &[role as u8]]),
            method: TrainMethod::Grpo {
                grpo: GrpoSpec {
                    kl_beta: beta,
                    ..self.grpo
                },
            },
            init_adapter: learner.parent.clone(),
            dataset_hash: Some(data.hash),
            ..self.request.clone()
        };
        let resume = learner.checkpoint.clone();
        let trained = drive(&*self.trainer, &self.ledger, request, resume, &self.cancel).await;
        let mut checkpoint = match trained {
            Ok(checkpoint) => checkpoint,
            Err(SwarmError::Trainer(TrainerError::Diverged { .. })) => {
                tracing::error!(step, "training diverged; the best checkpoint is restored");
                state.stopped = Some(StopRule::Diverged);
                state.pending = batches;
                return self.save(state).await;
            }
            Err(error) => return Err(error),
        };
        let measured = checkpoint.metrics;
        let share = |v: Option<f64>| v.map(unit).transpose();
        checkpoint.metrics = TrainMetrics {
            reward_mean: mean(&rewards).map(finite).transpose()?,
            reward_std: Some(finite(population_std(&rewards))?),
            kl_beta: Some(beta),
            zero_variance_groups: Some(unit(scaled.zero_variance_groups)?),
            invalid_action_rate: share(invalid_action_rate)?,
            abstention_rate: share(abstention_rate)?,
            ..measured
        };
        if let Some(kl) = measured.kl {
            learner.kl.observe(kl.get());
        }
        let (store, source) = (self.store.clone(), checkpoint.adapter.clone());
        let adapter = blocking(move || store.import(&source, step + 1)).await?;
        state.imported.insert(adapter.adapter_hash);
        learner.current = Some(adapter.clone());
        learner.checkpoint = Some(checkpoint.clone());
        let verdicts = learner.monitor.observe(&StepSignals {
            kl: measured.kl.map(|v| v.get()),
            zero_variance_groups: Some(scaled.zero_variance_groups),
            invalid_action_rate,
            token_entropy: measured.token_entropy.map(|v| v.get()),
            abstention_rate,
            validation: None,
        });
        let receipt = StepReceipt {
            schema_version: 1,
            job: self.request.job_id,
            role,
            step: step + 1,
            metrics: &checkpoint.metrics,
            sigma: learner.sigma.scale(),
            dropped: learner.dropped,
            warnings: &verdicts.warnings,
            stop: verdicts.stop,
            adapter: adapter.adapter_hash,
            batch: data.hash,
        };
        self.ledger.put(ReceiptKind::Reward, 1, &receipt).await?;
        state.stopped = verdicts.stop;
        state.step = step + 1;
        state.pending = batches;
        Ok(())
    }

    /// Validation, audits, snapshots and the durable end of a step.
    async fn after(
        &self,
        state: &mut State,
        role: Role,
        versions: &mut Versions,
    ) -> Result<(), SwarmError> {
        let step = state.step;
        let turn_ends = step == self.request.hyper.max_steps
            || self
                .self_play
                .as_ref()
                .is_some_and(|g| step.is_multiple_of(u64::from(g.swap_every.max(1))));
        if state.stopped.is_none() && (step.is_multiple_of(VALIDATE_EVERY) || turn_ends) {
            let validation = self.validate(state, role, versions).await?;
            let signals = StepSignals {
                validation,
                ..StepSignals::default()
            };
            if let Some(learner) = state.learners.get_mut(&role) {
                state.stopped = learner.monitor.observe(&signals).stop;
            }
        }
        if turn_ends
            && let Some(learner) = state.learners.get_mut(&role)
            && let Some(current) = learner.current.clone()
        {
            learner.snapshots.push(current);
        }
        if turn_ends && role == Role::Skeptic {
            let policies = self.latest(state, versions).await?;
            if let Some(accuracy) = self.player.skeptic_accuracy(policies).await?
                && state.health.observe(accuracy)
            {
                state.stopped = state.stopped.or(Some(StopRule::SkepticCollapse));
            }
        }
        let due = step.is_multiple_of(AUDIT_EVERY) || step == self.request.hyper.max_steps;
        if due && step > state.audited {
            audit(state);
        }
        if let Some(rule) = state.stopped {
            tracing::warn!(
                ?rule,
                step,
                "training stopped by a limit; the best checkpoint is kept"
            );
        }
        // State first: if the process ends here, `settle` repeats the rest.
        self.save(state).await?;
        self.settle(state).await?;
        self.clean(state).await
    }

    /// Brings the store up to the state file: the checkpoint, and which batches it has used.
    async fn settle(&self, state: &mut State) -> Result<(), SwarmError> {
        if state.pending.is_empty() {
            return Ok(());
        }
        let role = self.role(state.step.saturating_sub(1));
        let adapter = |role| state.learners.get(&role).and_then(|l| l.current.clone());
        if let Some(own) = state.learners.get(&role).and_then(|l| l.checkpoint.clone()) {
            let checkpoint = TrainingCheckpoint {
                job_id: self.request.job_id,
                step: state.step,
                adapter: adapter(Role::Investigator).unwrap_or_else(|| own.adapter.clone()),
                skeptic_adapter: adapter(Role::Skeptic),
                ..own
            };
            self.ledger
                .runs
                .put_checkpoint(&self.ledger.lease, &checkpoint)
                .await?;
        }
        let runs = &self.ledger.runs;
        runs.consume_batches(&self.ledger.lease, &state.pending, state.step)
            .await?;
        state.pending.clear();
        self.save(state).await
    }

    /// 200 steps of 30 MB adapters would fill a disk. Keeps those that something still names.
    async fn clean(&self, state: &mut State) -> Result<(), SwarmError> {
        let mut keep: BTreeSet<ContentHash> = BTreeSet::new();
        for learner in state.learners.values() {
            let adapter = |b: &'_ Option<Best>| b.as_ref().and_then(|b| b.adapter.clone());
            let (best, audited) = (adapter(&learner.best), adapter(&learner.audited));
            let named = [
                learner.parent.as_ref(),
                learner.current.as_ref(),
                best.as_ref(),
                audited.as_ref(),
            ];
            keep.extend(named.into_iter().flatten().map(|a| a.adapter_hash));
            keep.extend(learner.snapshots.all().map(|a| a.adapter_hash));
        }
        let old: Vec<ContentHash> = state.imported.difference(&keep).copied().collect();
        state.imported.retain(|hash| keep.contains(hash));
        let store = self.store.clone();
        blocking(move || old.into_iter().try_for_each(|hash| store.discard(hash))).await
    }
}

/// RW-09 on the claims since the last audit. A broken reward makes everything learned from it
/// worthless. Too few claims to check say nothing about earlier steps, so then only what was
/// learned since the last passed audit is given up, and nothing if no step was trained since.
fn audit(state: &mut State) {
    let trained = state.step > state.audited;
    let verdict = reward_audit(&audited(&state.recent))
        .filter(|rule| trained || *rule != StopRule::AuditUnchecked);
    for learner in state.learners.values_mut() {
        match verdict {
            None => learner.audited = learner.best.clone(),
            Some(StopRule::AuditUnchecked) => learner.best = learner.audited.clone(),
            Some(_) => (learner.best, learner.audited) = (None, None),
        }
    }
    state.stopped = verdict.or(state.stopped);
    state.audited = state.step;
    state.recent.clear();
}

/// The claims a reward audit checks: those with planted truth, highest reward first, at most
/// [`AUDIT_TOP`] (`11b`, P2-M8). Claims on real databases have no truth to check, so they are left
/// out before the top is taken, not after.
pub(crate) fn audited(recent: &[(f64, f64, Option<bool>)]) -> Vec<(f64, Option<bool>)> {
    let mut checked: Vec<&(f64, f64, Option<bool>)> =
        recent.iter().filter(|r| r.2.is_some()).collect();
    checked.sort_by(|a, b| b.0.total_cmp(&a.0));
    checked
        .into_iter()
        .take(AUDIT_TOP)
        .map(|r| (r.1, r.2))
        .collect()
}

/// `None` when there is nothing to take a share of.
#[must_use]
pub(crate) fn rate(part: usize, whole: usize) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grpo::{AUDIT_MIN_CHECKED, StopRule, reward_audit};

    /// `11b`, P2-M8: real-database claims with the highest rewards no longer push the checked
    /// ones out of the top 20.
    #[test]
    fn p2_m8_the_audit_keeps_claims_with_truth_before_it_takes_the_top() {
        let mut recent: Vec<(f64, f64, Option<bool>)> = vec![(0.99, 0.9, None); 30];
        assert!(audited(&recent).is_empty());
        assert_eq!(
            reward_audit(&audited(&recent)),
            Some(StopRule::AuditUnchecked)
        );
        recent.extend((0..AUDIT_MIN_CHECKED).map(|i| (0.5 + i as f64 / 100.0, 0.7, Some(true))));
        recent.push((0.1, 0.6, Some(false)));
        let top = audited(&recent);
        assert_eq!(top.len(), AUDIT_MIN_CHECKED + 1);
        assert!(top.iter().all(|(_, truth)| truth.is_some()));
        assert_eq!(reward_audit(&top), Some(StopRule::RewardHacking));
        // Highest reward first, and at most twenty.
        let many: Vec<_> = (0..40).map(|i| (f64::from(i), 0.5, Some(true))).collect();
        let top = audited(&many);
        assert_eq!(top.len(), AUDIT_TOP);
        assert_eq!(reward_audit(&top), None);
    }
}
