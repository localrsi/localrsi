//! `localrsi train`: Tier 0 prompt evolution and Tiers 1 to 3 LoRA training (FR-070 to FR-077),
//! on one machine or with rollouts on paired nodes (`--cluster lan`, FR-080). Mode B
//! (`--cluster jaccl`) checks the Thunderbolt 5 mesh, writes its hostfile and then refuses: no
//! trainer of this version adds gradients across Macs (FR-083).
//!
//! Environments are the Discovery side of earlier runs, sealed again with their four inner folds,
//! and TrapBench signal databases with planted truth. The Vault ticket of every source is
//! dropped unopened: a training run makes zero Vault reads (FR-074).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use async_trait::async_trait;
use localrsi_cluster::jaccl::MeshPlan;
use localrsi_data_fabric as fabric;
use localrsi_sandbox::WorkerSandbox;
use localrsi_specialize::{
    AdapterStore, ChatCodec, PlantedSignal, PlantedTruth, PromptRequest, Prompts, TrainContext,
    TrainDeps, TrainFold,
};
use localrsi_types::{
    cluster::RolloutPool,
    data::TableRef,
    error::SwarmError,
    hardware::{HardwareProfile, ResearchTier, TierPlan},
    id::{ContentHash, RunId, TrainingJobId},
    inference::{ChatMessage, ChatRole, LoraAdapterRef, ModelDescriptor},
    num::{FiniteF64, UnitF64},
    sandbox::SandboxExecutor,
    schema,
    specialize::{GrpoSpec, LoraSpec, TrainHyper, TrainMethod, TrainRequest, TrainerBackend},
    store::NewRun,
    swarm::{RunConfig, RunStatus, SplitPreference},
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    app::{App, executable, workers_dir, write_atomic},
    bench::trapbench::{self, Scale},
    cli::{ClusterArg, Exit, TierArg, TrainArgs},
    discover,
    exit::refuse,
    model, opening, weights,
};

/// Signal scenarios used as planted environments, skin by skin.
const PLANTED: [&str; 25] = [
    "S1-1", "S2-1", "S3-1", "S4-1", "S5-1", "S1-2", "S2-2", "S3-2", "S4-2", "S5-2", "S1-3", "S2-3",
    "S3-3", "S4-3", "S5-3", "S1-4", "S2-4", "S3-4", "S4-4", "S5-4", "S1-5", "S2-5", "S3-5", "S4-5",
    "S5-5",
];

/// The planted environments of a job with `real` databases of its own. Promotion needs 200 tasks
/// on five databases held out from training, and at most half of all are held out (`11b`,
/// P2-M10). A planted database has 36 tasks or more, so six are enough, also when every real one
/// is held out and has almost none.
fn planted_scenarios(real: usize) -> &'static [&'static str] {
    &PLANTED[..(12 + real).min(PLANTED.len())]
}
const GRPO_STEPS: u64 = 100;

fn finite(value: f64) -> anyhow::Result<FiniteF64> {
    Ok(FiniteF64::new(value)?)
}

fn unit(value: f64) -> anyhow::Result<UnitF64> {
    Ok(UnitF64::new(value)?)
}

/// The highest tier the plan allows, or the one asked for.
fn tier(arg: TierArg, plan: &TierPlan) -> ResearchTier {
    match arg {
        TierArg::Zero => ResearchTier::Tier0Gepa,
        TierArg::One => ResearchTier::Tier1Rft,
        TierArg::Two => ResearchTier::Tier2Grpo,
        TierArg::Three => ResearchTier::Tier3SelfPlay,
        TierArg::Auto => [
            ResearchTier::Tier3SelfPlay,
            ResearchTier::Tier2Grpo,
            ResearchTier::Tier1Rft,
        ]
        .into_iter()
        .find(|tier| !plan.blocked.iter().any(|b| b.tier == *tier))
        .unwrap_or(ResearchTier::Tier0Gepa),
    }
}

const fn tier_name(tier: ResearchTier) -> &'static str {
    match tier {
        ResearchTier::Tier0Gepa => "0 (prompt evolution)",
        ResearchTier::Tier1Rft => "1 (RFT)",
        ResearchTier::Tier2Grpo => "2 (GRPO)",
        ResearchTier::Tier3SelfPlay => "3 (self-play)",
        _ => "4 (cluster)",
    }
}

/// What a training run needs of the machine it runs on. Tests bring their own.
struct Machine {
    hardware: HardwareProfile,
    plan: TierPlan,
    trainer: Arc<dyn TrainerBackend>,
}

impl Machine {
    async fn detect(app: &App) -> anyhow::Result<Self> {
        let (hardware, plan) = crate::probe::detect().await?;
        let sidecars = fabric::ProcessSidecarHost::new(workers_dir(), app.redactor.clone());
        Ok(Self {
            hardware,
            plan,
            trainer: localrsi_specialize::sidecar_trainer(Arc::new(sidecars)),
        })
    }
}

pub async fn run(app: &App, args: TrainArgs) -> anyhow::Result<Exit> {
    if args.rollback {
        return rollback(app, &args).await;
    }
    if args.cluster == Some(ClusterArg::Jaccl) {
        // Without the mesh this refuses with exit 5 (FR-083).
        return mode_b(app, &crate::cluster::mesh(app, None).await?);
    }
    train(app, args, Machine::detect(app)).await
}

/// What `--cluster jaccl` does with a checked mesh: writes its hostfile and refuses. `rlvr-mlx`
/// cannot add gradients across Macs, and to train on this one alone is not what was asked for
/// (`11`, M-3).
fn mode_b(app: &App, plan: &MeshPlan) -> anyhow::Result<Exit> {
    let hostfile = crate::cluster::write_hostfile(app, plan)?;
    Err(refuse(
        Exit::Policy,
        format!(
            "the Thunderbolt 5 mesh of {} Macs is ready, and its hostfile is {}. Nothing was \
             trained: data-parallel training over the mesh (Mode B) is not in this version. \
             `--cluster lan` spreads the rollouts over the paired Macs and trains on this one",
            plan.ranks,
            hostfile.display()
        ),
    ))
}

/// Starts or resumes one job. The machine is asked only after the stored job is known to be the
/// one that was started.
async fn train(
    app: &App,
    args: TrainArgs,
    machine: impl Future<Output = anyhow::Result<Machine>>,
) -> anyhow::Result<Exit> {
    // `--resume` continues the stored job with its own runs, tier, model and backend (`11`, M-4).
    let stored = match &args.resume {
        Some(id) => Some(stored_job(app, id).await?),
        None => None,
    };
    let backend = match &stored {
        Some(job) => job.launch.backend.args()?,
        None => args.backend.clone(),
    };
    model::check_egress(app, &backend)?;
    let Machine {
        hardware,
        plan,
        trainer,
    } = machine.await?;
    let tier = match &stored {
        Some(job) => tier_of_number(job.launch.tier)?,
        None => tier(args.tier, &plan),
    };
    let model_key = match &stored {
        Some(job) => job.launch.backend.model.clone(),
        None => args.model.clone(),
    }
    .or_else(|| plan.swarm_model.clone())
    .ok_or_else(|| refuse(Exit::Preflight, "no model fits this machine; pass --model"))?;
    let priced = model::check_spend(&backend, &model_key)?;
    if tier != ResearchTier::Tier0Gepa {
        localrsi_specialize::check_tier(&plan, tier, &model_key).map_err(|error| {
            refuse(
                Exit::Preflight,
                format!(
                    "tier {} does not fit this machine: {error}",
                    tier_name(tier)
                ),
            )
        })?;
    }
    let launch = match &stored {
        Some(job) => job.launch.clone(),
        None => TrainLaunch {
            schema_version: TRAIN_LAUNCH_SCHEMA,
            from_runs: args.from_runs.clone(),
            tier: tier_number(tier),
            backend: model::BackendChoice::new(&backend, Some(&model_key)),
            from_base: args.from_base,
        },
    };
    if launch.from_runs.is_empty() {
        return Err(refuse(Exit::Usage, "train needs --from-runs"));
    }
    let sandbox: Arc<dyn SandboxExecutor> = Arc::new(WorkerSandbox::for_gate(executable()?));
    // Before any model or file: every run must still give the split it was sealed with (`11`,
    // C-1). Its folds are sealed later, under `runs/<run>/folds`.
    let mut reopened = Vec::new();
    for run in &launch.from_runs {
        reopened.push(reopen_run(app, run, &sandbox).await?);
    }
    let base = base_of_job(app, tier, &model_key).await?;
    let backends = model::connect_base(
        app,
        &backend,
        Some(&model_key),
        Some(&hardware),
        Some(&plan),
        // The placeholder of a prompt-only job is no weights hash that an adapter could have.
        (tier != ResearchTier::Tier0Gepa).then_some(base),
    )
    .await?;
    let descriptor = backends.primary.descriptor().clone();
    // Paired nodes load adapters themselves. Here the server has to, or the first adapter could
    // not be judged, and the run would end after all of its rollouts.
    if tier != ResearchTier::Tier0Gepa
        && args.cluster != Some(ClusterArg::Lan)
        && !descriptor.capabilities.lora_hot_swap
    {
        return Err(refuse(
            Exit::Preflight,
            format!(
                "the model server cannot load adapters, so tier {} could not judge what it trains",
                tier_name(tier)
            ),
        ));
    }
    let request = match stored {
        Some(job) => {
            same_model(&job.request, &descriptor, base)?;
            job.request
        }
        None => {
            let project = crate::cluster::project_store(app).await?;
            let active = project.active_adapter(&descriptor.id).await?;
            let init = starting_adapter(tier, active, launch.from_base, base)?;
            request(app, &launch, tier, &descriptor, base, &plan, init)?
        }
    };
    let run_id = run_of(request.job_id);
    let seed = request.seed;
    let run_dir = app.run_dir(run_id);
    app.private_dir(&run_dir)?;
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let record = stores
        .runs
        .create_run(&NewRun {
            run_id,
            config: RunConfig::Train {
                config: Box::new(request.clone()),
            },
            config_hash: ContentHash::of_json(CONFIG_DOMAIN, &request)?,
            code_version: env!("CARGO_PKG_VERSION").to_owned(),
        })
        .await?;
    // Prompt evolution trains nothing, so its run has no closing receipt in the store; the file is
    // written last.
    let closed = record.status == RunStatus::Completed || tier == ResearchTier::Tier0Gepa;
    if record.status == RunStatus::Completed
        && let Some(stored) = stores.closing_receipt(run_id).await?
    {
        // Without its file a run that is complete was trained again (`11f`, H-1).
        opening::restore(&run_dir, &serde_json::from_str(&stored)?)?;
    }
    if closed && run_dir.join("receipt.json").exists() {
        app.note(format!("training run {run_id} is complete"));
        return Ok(Exit::Success);
    }
    if priced && run_dir.join(TRAIN_LAUNCH).exists() {
        return Err(model::refuse_restart(run_id));
    }
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;
    // Only now: the run exists and is ours (`11e`, M-4).
    launch.keep(&run_dir)?;
    app.note(format!(
        "training run {run_id}: continue it with `localrsi train --resume {run_id}`"
    ));

    let mut environments = Vec::new();
    let mut planted = BTreeMap::new();
    let mut databases = BTreeMap::new();
    for run in reopened {
        databases.insert(environments.len(), run.dataset);
        environments.push(sealed_folds(run.open, run.split).await?);
    }
    for scenario in planted_scenarios(environments.len()) {
        let (folds, truth) = planted_environment(app, seed, &run_dir, scenario, &sandbox).await?;
        planted.insert(environments.len(), truth);
        environments.push(folds);
    }
    app.note(format!(
        "tier {}: {} environments with 4 inner folds each, 0 Vault reads",
        tier_name(tier),
        environments.len()
    ));

    let endpoint = descriptor
        .endpoint
        .clone()
        .ok_or_else(|| refuse(Exit::Preflight, "training needs a local llama.cpp endpoint"))?;
    let codec: Arc<dyn ChatCodec> = Arc::new(LlamaCodec::new(&endpoint)?);
    let rollouts: Arc<dyn RolloutPool> = match args.cluster {
        Some(ClusterArg::Lan) => {
            let project = crate::cluster::project_store(app).await?;
            let coordinator = localrsi_cluster::Coordinator::bind(
                localrsi_cluster::CoordinatorConfig {
                    bind: crate::cluster::bind_address()?,
                    identity_dir: crate::cluster::identity_dir(app),
                    job_id: request.job_id,
                    max_staleness: crate::cluster::MAX_STALENESS,
                },
                project,
                app.clock.clone(),
            )
            .await?
            .with_redactor(app.redactor.clone())
            .with_batch_sink(Arc::new(localrsi_cluster::RunStoreSink {
                runs: stores.runs.clone(),
                lease: lease.clone(),
            }));
            app.note("Mode A: rollouts go to paired nodes (`localrsi cluster join` on each)");
            Arc::new(coordinator)
        }
        _ => localrsi_specialize::local_rollouts(backends.primary.clone()),
    };
    let deps = TrainDeps {
        runs: stores.runs.clone(),
        lease,
        environments,
        rollouts,
        trainer,
        verifier: Arc::new(localrsi_verifier::StandardVerifier),
        project: stores.project.clone(),
        context: TrainContext {
            redactor: app.redactor.clone(),
            codec,
            hardware,
            tiers: plan,
            project_dir: app.project.clone(),
            run_dir: run_dir.clone(),
            planted,
            databases,
            prompts: Prompts::default(),
            skeptic_adapter: None,
        },
    };
    let outcome = if tier == ResearchTier::Tier0Gepa {
        let (hash, file) = localrsi_specialize::evolve_prompts(
            PromptRequest::new(model_key.clone(), seed),
            &deps,
            app.cancel.clone(),
        )
        .await
        .map_err(|error| failed(&error))?;
        let summary = json!({"tier": 0, "prompts_hash": hash, "prompts": file});
        write_atomic(
            &run_dir.join("receipt.json"),
            &serde_json::to_vec_pretty(&summary)?,
        )?;
        summary
    } else {
        let receipt = localrsi_specialize::train(request, deps, app.cancel.clone())
            .await
            .map_err(|error| failed(&error))?;
        write_atomic(
            &run_dir.join("receipt.json"),
            &serde_json::to_vec_pretty(&receipt)?,
        )?;
        serde_json::to_value(&receipt)?
    };
    app.emit(&outcome)?;
    app.say(format!(
        "Training run {run_id}: tier {} done, receipt {}",
        tier_name(tier),
        run_dir.join("receipt.json").display()
    ));
    Ok(Exit::Success)
}

fn failed(error: &SwarmError) -> anyhow::Error {
    let exit = match localrsi_specialize::exit_code(error) {
        2 => Exit::Usage,
        4 => Exit::AuditBlocked,
        5 => Exit::Preflight,
        _ => Exit::Failure,
    };
    refuse(exit, error.to_string())
}

/// `runs/<train_id>/train-launch.json`: what the command line said that the request does not
/// hold, so that `--resume` continues the same job (`11`, M-4). Never a key or a connection string.
/// The job ID in the request is derived from it, so it cannot change under a stored job
/// (`11e`, M-4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct TrainLaunch {
    schema_version: u32,
    from_runs: Vec<String>,
    /// 0 to 3.
    tier: u8,
    backend: model::BackendChoice,
    from_base: bool,
}

const TRAIN_LAUNCH: &str = "train-launch.json";
/// 2: the job ID binds the whole launch and the whole request.
const TRAIN_LAUNCH_SCHEMA: u32 = 2;

impl TrainLaunch {
    fn read(run_dir: &Path) -> anyhow::Result<Option<Self>> {
        let path = run_dir.join(TRAIN_LAUNCH);
        let text = match std::fs::read(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let launch: Self = serde_json::from_slice(&text)?;
        schema::check("train launch", launch.schema_version, TRAIN_LAUNCH_SCHEMA)?;
        Ok(Some(launch))
    }

    /// Writes the file once. A stored launch is never replaced.
    fn keep(&self, run_dir: &Path) -> anyhow::Result<()> {
        match Self::read(run_dir)? {
            Some(stored) if stored == *self => Ok(()),
            Some(_) => Err(refuse(
                Exit::Policy,
                "the run directory holds the launch of another training job",
            )),
            None => write_atomic(
                &run_dir.join(TRAIN_LAUNCH),
                &serde_json::to_vec_pretty(self)?,
            ),
        }
    }
}

const fn tier_number(tier: ResearchTier) -> u8 {
    match tier {
        ResearchTier::Tier0Gepa => 0,
        ResearchTier::Tier1Rft => 1,
        ResearchTier::Tier2Grpo => 2,
        _ => 3,
    }
}

fn tier_of_number(number: u8) -> anyhow::Result<ResearchTier> {
    match number {
        0 => Ok(ResearchTier::Tier0Gepa),
        1 => Ok(ResearchTier::Tier1Rft),
        2 => Ok(ResearchTier::Tier2Grpo),
        3 => Ok(ResearchTier::Tier3SelfPlay),
        _ => Err(refuse(
            Exit::Usage,
            "the training run names an unknown tier",
        )),
    }
}

/// A training job as it was started.
struct StoredJob {
    request: TrainRequest,
    launch: TrainLaunch,
}

/// The request and launch of training run `id`, for `--resume` (`11`, M-4). Refused with the
/// policy exit unless both are the ones that the run ID was derived from (`11e`, M-4). Reads only.
async fn stored_job(app: &App, id: &str) -> anyhow::Result<StoredJob> {
    let run_id: RunId = id
        .parse()
        .map_err(|_| refuse(Exit::Usage, format!("`{id}` is not a run ID")))?;
    let run_dir = app.run_dir(run_id);
    if !run_dir.join("state.db").exists() {
        return Err(refuse(
            Exit::Usage,
            format!("there is no training run {run_id}"),
        ));
    }
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let record = stores.runs.run(run_id).await?;
    let RunConfig::Train { config } = record.run.config else {
        return Err(refuse(
            Exit::Usage,
            format!("run {run_id} is not a training run"),
        ));
    };
    let launch = TrainLaunch::read(&run_dir)?.ok_or_else(|| {
        refuse(
            Exit::Usage,
            format!(
                "training run {run_id} was started by an older version and cannot be resumed; \
                 start it again with --from-runs"
            ),
        )
    })?;
    let job = job_id(&launch, &config)?;
    let stored = ContentHash::of_json(CONFIG_DOMAIN, &*config)?;
    if job != config.job_id || run_of(job) != run_id || stored != record.run.config_hash {
        return Err(refuse(
            Exit::Policy,
            format!(
                "the stored launch or request of training run {run_id} is not the one it was \
                 started with, so it is not resumed; start again with --from-runs"
            ),
        ));
    }
    Ok(StoredJob {
        request: *config,
        launch,
    })
}

/// The base of a job: the weights that the trainer will load from this machine. Tier 0 changes no
/// weights and needs none, so its jobs name a placeholder (`11e`, M-4).
async fn base_of_job(app: &App, tier: ResearchTier, model: &str) -> anyhow::Result<ContentHash> {
    if tier == ResearchTier::Tier0Gepa {
        return Ok(weights::prompt_only(model));
    }
    let found = weights::base_weights(&app.project, model).await?;
    found.ok_or_else(|| {
        refuse(
            Exit::Preflight,
            format!(
                "the weights of `{model}` are not on this machine, and tier {} trains them: put \
                 the model's `config.json` and safetensors files in `models/{model}` of the \
                 project (tier 0 needs no weights)",
                tier_name(tier)
            ),
        )
    })
}

/// A resumed job trains the model it started with.
fn same_model(
    request: &TrainRequest,
    descriptor: &ModelDescriptor,
    base: ContentHash,
) -> anyhow::Result<()> {
    if descriptor.id != request.base_model || base != request.base_weights_hash {
        return Err(refuse(
            Exit::Usage,
            format!(
                "the training run started on `{}`, whose weights on this machine are now others",
                request.base_model
            ),
        ));
    }
    Ok(())
}

/// Tiers 2 and 3 start from the project's active adapter for the base, which promotion
/// certified, unless `--from-base` is given (`11`, M-4). Tiers 0 and 1 start from the base.
fn starting_adapter(
    tier: ResearchTier,
    active: Option<LoraAdapterRef>,
    from_base: bool,
    base_weights_hash: ContentHash,
) -> anyhow::Result<Option<LoraAdapterRef>> {
    if matches!(tier, ResearchTier::Tier0Gepa | ResearchTier::Tier1Rft) || from_base {
        return Ok(None);
    }
    match active {
        Some(adapter) if adapter.base_weights_hash == base_weights_hash => Ok(Some(adapter)),
        Some(adapter) => Err(refuse(
            Exit::Usage,
            format!(
                "the active adapter of `{}` was trained on other weights; train tier 1 again, or \
                 pass --from-base",
                adapter.base_model
            ),
        )),
        None => Err(refuse(
            Exit::Usage,
            format!(
                "tier {} starts from a certified tier 1 adapter and this project has none for \
                 this model: run `localrsi train --tier 1` first, or pass --from-base",
                tier_name(tier)
            ),
        )),
    }
}

const CONFIG_DOMAIN: &str = "localrsi.config.v1";

/// The job is all that was asked for: the whole launch and the whole request, so other runs,
/// another tier, backend, seed, base or starting adapter are another job (`11`, `11e`, M-4). The
/// memory limit is left out, because it is a fact of the machine and not of the job.
fn job_id(launch: &TrainLaunch, request: &TrainRequest) -> anyhow::Result<TrainingJobId> {
    let unnamed = TrainRequest {
        job_id: TrainingJobId([0; 16]),
        memory_limit_bytes: 0,
        ..request.clone()
    };
    let launch = ContentHash::of_json("localrsi.train_launch.v2", launch)?;
    let request = ContentHash::of_json("localrsi.train_request.v1", &unnamed)?;
    Ok(TrainingJobId::derive(&[
        b"localrsi train",
        &launch.0,
        &request.0,
    ]))
}

fn run_of(job: TrainingJobId) -> RunId {
    RunId::derive(&[b"train", &job.0])
}

fn request(
    app: &App,
    launch: &TrainLaunch,
    tier: ResearchTier,
    descriptor: &ModelDescriptor,
    base_weights_hash: ContentHash,
    plan: &TierPlan,
    init_adapter: Option<LoraAdapterRef>,
) -> anyhow::Result<TrainRequest> {
    let grpo = || -> anyhow::Result<GrpoSpec> {
        Ok(GrpoSpec {
            group_size: 8,
            clip_ratio: finite(0.2)?,
            kl_target: finite(0.01)?,
            kl_beta: finite(0.02)?,
            token_budget: 1_024,
            temperature: finite(0.9)?,
            synthetic_share: unit(0.5)?,
            reward: localrsi_specialize::default_policy()?,
        })
    };
    let method = match tier {
        ResearchTier::Tier2Grpo => TrainMethod::Grpo { grpo: grpo()? },
        ResearchTier::Tier3SelfPlay => TrainMethod::SelfPlay {
            grpo: grpo()?,
            swap_every_steps: 25,
            opponent_snapshots: 8,
        },
        // Tier 0 trains nothing; the launch names the tier.
        _ => TrainMethod::Rft,
    };
    let online = !matches!(method, TrainMethod::Rft);
    let mut request = TrainRequest {
        schema_version: schema::TRAIN_REQUEST,
        job_id: TrainingJobId([0; 16]),
        method,
        base_model: descriptor.id.clone(),
        base_weights_hash,
        init_adapter,
        lora: LoraSpec {
            rank: 16,
            alpha: finite(16.0)?,
            target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
                .map(str::to_owned)
                .to_vec(),
        },
        hyper: TrainHyper {
            learning_rate: finite(if online { 5e-6 } else { 1e-4 })?,
            batch_size: 4,
            gradient_accumulation: if online { 8 } else { 2 },
            max_sequence_tokens: descriptor.context_tokens.min(4_096),
            max_steps: if online { GRPO_STEPS } else { 0 },
            checkpoint_every_ms: 600_000,
        },
        dataset_hash: None,
        seed: app.seed,
        memory_limit_bytes: plan.training_budget_bytes,
        max_spend: None,
    };
    request.job_id = job_id(launch, &request)?;
    Ok(request)
}

/// A finished run opened again with the split it was sealed with, and refused when the source
/// changed since (`11`, C-1). Its folds go under `runs/<run>/folds`: the partition files of the
/// run itself are never written again.
async fn reopen_run(
    app: &App,
    run: &str,
    sandbox: &Arc<dyn SandboxExecutor>,
) -> anyhow::Result<discover::Reopened> {
    let run_id: RunId = run
        .parse()
        .map_err(|_| refuse(Exit::Usage, format!("`{run}` is not a run ID")))?;
    let files = app.run_dir(run_id).join("folds");
    discover::reopen(app, run_id, &files, fabric_deps(app, sandbox)).await
}

fn fabric_deps(app: &App, sandbox: &Arc<dyn SandboxExecutor>) -> fabric::FabricDeps {
    fabric::FabricDeps {
        redactor: app.redactor.clone(),
        sandbox: sandbox.clone(),
        clock: app.clock.clone(),
        memo: None,
        memo_memory_bytes: 16 << 20,
    }
}

/// The Discovery side with its four inner folds. The Vault ticket is dropped unopened.
async fn sealed_folds(
    open: fabric::OpenSource,
    split: localrsi_types::data::VaultSplitSpec,
) -> anyhow::Result<Vec<TrainFold>> {
    let sealed = open.seal(split, true).await?;
    // `sealed.vault` is dropped here, unopened.
    Ok(sealed
        .folds
        .into_iter()
        .map(|fold| TrainFold {
            fit: fold.fit,
            holdout: fold.holdout,
        })
        .collect())
}

/// A TrapBench signal database and what it really contains.
async fn planted_environment(
    app: &App,
    seed: u64,
    run_dir: &Path,
    scenario: &'static str,
    sandbox: &Arc<dyn SandboxExecutor>,
) -> anyhow::Result<(Vec<TrainFold>, PlantedTruth)> {
    let db = tokio::task::spawn_blocking(move || trapbench::generate(seed, scenario, Scale::Smoke))
        .await?
        .map_err(|error| refuse(Exit::Failure, error.to_string()))?;
    let dir = run_dir.join("synthetic").join(scenario);
    let data = dir.join("data");
    app.private_dir(&data)?;
    db.write_csv(&data)?;
    let ontology = dir.join("ontology.yaml");
    write_atomic(&ontology, crate::bench::b1::ontology(&db).as_bytes())?;
    let source = fabric::SourceConfig {
        name: scenario.to_owned(),
        location: fabric::SourceLocation::Files(vec![std::path::absolute(&data)?]),
        snapshot: false,
        withheld: Vec::new(),
        ontology_yaml: Some(std::fs::read_to_string(&ontology)?),
        run_dir: dir.clone(),
    };
    let split = match db.split {
        trapbench::SplitKind::Temporal => SplitPreference::Temporal,
        trapbench::SplitKind::Entity => SplitPreference::Entity,
    };
    let open = fabric::open(source, fabric_deps(app, sandbox)).await?;
    let split = open.propose_split(seed, split)?;
    let folds = sealed_folds(open, split).await?;
    let signals = db
        .planted
        .iter()
        .flat_map(|claim| claim.predicate.iter())
        .map(|condition| PlantedSignal {
            table: TableRef {
                schema: None,
                name: db.outcome_table.clone(),
            },
            measure: db.outcome_column.clone(),
            feature: condition.column.clone(),
            direction: None,
        })
        .collect();
    let truth = PlantedTruth {
        database_hash: ContentHash::of_parts(
            "localrsi.trapbench.db.v1",
            &[db.csv_sha256().as_bytes()],
        ),
        signals,
    };
    Ok((folds, truth))
}

/// FR-077: the adapter that was active before the current one.
async fn rollback(app: &App, args: &TrainArgs) -> anyhow::Result<Exit> {
    let project = crate::cluster::project_store(app).await?;
    let model = args
        .model
        .clone()
        .ok_or_else(|| refuse(Exit::Usage, "--rollback needs --model, the base model"))?;
    let store = AdapterStore::new(app.project.clone());
    let active = localrsi_specialize::rollback(&store, &*project, &model, None)
        .await
        .map_err(|error| failed(&error))?;
    app.emit(&active)?;
    app.say(format!(
        "{model}: active adapter is now {} (version {})",
        active.adapter_hash, active.version
    ));
    Ok(Exit::Success)
}

// ---------------------------------------------------------------- tokenizer

/// The model server's own chat template and tokenizer: `/apply-template`, `/tokenize` and
/// `/detokenize` of llama.cpp. The tokens are the ones the server samples from.
pub(crate) struct LlamaCodec {
    client: reqwest::Client,
    base: String,
}

impl LlamaCodec {
    pub(crate) fn new(endpoint: &str) -> anyhow::Result<Self> {
        let base = base_of(endpoint);
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?;
        Ok(Self { client, base })
    }

    async fn post(
        &self,
        path: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, SwarmError> {
        let unavailable = |what: &str| SwarmError::Config {
            reason: format!("the tokenizer endpoint {path} {what}"),
        };
        let response = self
            .client
            .post(format!("{}{path}", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|_| unavailable("cannot be reached"))?;
        if !response.status().is_success() {
            return Err(unavailable("refused the request"));
        }
        response
            .json()
            .await
            .map_err(|_| unavailable("answered with something that is not JSON"))
    }

    async fn tokens(&self, text: &str, special: bool) -> Result<Vec<u32>, SwarmError> {
        let answer = self
            .post(
                "/tokenize",
                json!({"content": text, "add_special": special, "parse_special": true}),
            )
            .await?;
        Ok(answer["tokens"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect())
    }
}

/// The server root of an OpenAI-compatible endpoint.
fn base_of(endpoint: &str) -> String {
    endpoint
        .trim_end_matches('/')
        .trim_end_matches("/v1")
        .to_owned()
}

const fn role(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

#[async_trait]
impl ChatCodec for LlamaCodec {
    async fn encode(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, SwarmError> {
        // The template ends where the model answers; a final assistant message is appended.
        let (head, last) = match messages.split_last() {
            Some((last, head)) if last.role == ChatRole::Assistant => (head, Some(last)),
            _ => (messages, None),
        };
        let rendered: Vec<_> = head
            .iter()
            .map(|m| json!({"role": role(m.role), "content": m.content.get()}))
            .collect();
        let prompt = self
            .post("/apply-template", json!({"messages": rendered}))
            .await?;
        let mut tokens = self
            .tokens(prompt["prompt"].as_str().unwrap_or_default(), true)
            .await?;
        if let Some(last) = last {
            tokens.extend(self.tokens(last.content.get(), false).await?);
        }
        Ok(tokens)
    }

    async fn decode(&self, tokens: &[u32]) -> Result<String, SwarmError> {
        let answer = self.post("/detokenize", json!({"tokens": tokens})).await?;
        Ok(answer["content"].as_str().unwrap_or_default().to_owned())
    }
}

#[cfg(test)]
#[path = "train_tests.rs"]
mod jobs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_names_follow_the_tier_numbers() {
        assert!(tier_name(ResearchTier::Tier0Gepa).starts_with('0'));
        assert!(tier_name(ResearchTier::Tier3SelfPlay).starts_with('3'));
    }

    /// M-3: Mode B writes the hostfile where `cluster jaccl launch` does, names that path, and
    /// refuses. It does not go on as training on one Mac.
    #[test]
    fn m3_mode_b_writes_the_hostfile_and_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("p");
        let cli = [
            "localrsi",
            "--project",
            project.to_str().unwrap(),
            "train",
            "--from-runs",
            "00000000000000000000000000000000",
            "--cluster",
            "jaccl",
        ];
        let cli = <crate::cli::Cli as clap::Parser>::try_parse_from(cli).unwrap();
        let app = App::new(cli.global, tokio_util::sync::CancellationToken::new());
        let plan = MeshPlan {
            hostfile_json: r#"[{"ssh": "mac-a.local"}, {"ssh": "mac-b.local"}]"#.to_owned(),
            ranks: 2,
            launch_args: vec![],
        };
        let error = mode_b(&app, &plan).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        let hostfile = project.join("cluster").join("jaccl-hosts.json");
        let text = error.to_string();
        assert!(text.contains(&hostfile.display().to_string()), "{text}");
        assert!(text.contains("not in this version"), "{text}");
        let written = std::fs::read_to_string(&hostfile).unwrap();
        assert_eq!(written, plan.hostfile_json);
    }

    fn adapter(weights: u8) -> LoraAdapterRef {
        LoraAdapterRef {
            schema_version: 1,
            adapter_hash: ContentHash([7; 32]),
            version: 3,
            base_model: "base".to_owned(),
            base_weights_hash: ContentHash([weights; 32]),
            rank: 16,
            target_modules: vec!["q_proj".to_owned()],
            size_bytes: 1,
            path: "adapters/x".to_owned(),
        }
    }

    /// M-4: tiers 2 and 3 start from the certified active adapter, or from the base with
    /// `--from-base`; without either they are refused.
    #[test]
    fn m4_tier_2_starts_from_the_active_adapter_unless_from_base() {
        let weights = ContentHash([1; 32]);
        for tier in [ResearchTier::Tier2Grpo, ResearchTier::Tier3SelfPlay] {
            let start = starting_adapter(tier, Some(adapter(1)), false, weights).unwrap();
            assert_eq!(start, Some(adapter(1)));
            let start = starting_adapter(tier, Some(adapter(1)), true, weights).unwrap();
            assert_eq!(start, None);
            assert_eq!(starting_adapter(tier, None, true, weights).unwrap(), None);
            let error = starting_adapter(tier, None, false, weights).unwrap_err();
            assert_eq!(crate::exit::exit_of(&error), Exit::Usage, "{error}");
            assert!(error.to_string().contains("--from-base"), "{error}");
            let error = starting_adapter(tier, Some(adapter(2)), false, weights).unwrap_err();
            assert!(error.to_string().contains("other weights"), "{error}");
        }
        for tier in [ResearchTier::Tier0Gepa, ResearchTier::Tier1Rft] {
            let start = starting_adapter(tier, Some(adapter(1)), false, weights).unwrap();
            assert_eq!(start, None);
        }
    }

    fn launch() -> TrainLaunch {
        TrainLaunch {
            schema_version: TRAIN_LAUNCH_SCHEMA,
            from_runs: vec!["run".to_owned()],
            tier: tier_number(ResearchTier::Tier2Grpo),
            backend: model::BackendChoice {
                provider: "local".to_owned(),
                endpoint: Some("http://127.0.0.1:8080".to_owned()),
                api_key_env: None,
                max_dollars: None,
                price_in: None,
                price_out: None,
                hybrid_frontier: None,
                model: Some("m".to_owned()),
            },
            from_base: true,
        }
    }

    /// M-4: the launch is kept once. It round-trips, and another one never replaces it.
    #[test]
    fn m4_the_launch_of_a_training_run_is_kept_once() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(TrainLaunch::read(dir.path()).unwrap(), None);
        launch().keep(dir.path()).unwrap();
        launch().keep(dir.path()).unwrap();
        assert_eq!(TrainLaunch::read(dir.path()).unwrap(), Some(launch()));
        let other = TrainLaunch {
            from_runs: vec!["other".to_owned()],
            ..launch()
        };
        let error = other.keep(dir.path()).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        assert_eq!(TrainLaunch::read(dir.path()).unwrap(), Some(launch()));
    }

    /// M-4: every part of the launch and of the request is part of the job.
    #[test]
    fn m4_everything_that_was_asked_for_changes_the_job() {
        let request = TrainRequest {
            schema_version: schema::TRAIN_REQUEST,
            job_id: TrainingJobId([0; 16]),
            method: TrainMethod::Rft,
            base_model: "m".to_owned(),
            base_weights_hash: ContentHash([1; 32]),
            init_adapter: None,
            lora: LoraSpec {
                rank: 16,
                alpha: finite(16.0).unwrap(),
                target_modules: vec!["q_proj".to_owned()],
            },
            hyper: TrainHyper {
                learning_rate: finite(1e-4).unwrap(),
                batch_size: 4,
                gradient_accumulation: 2,
                max_sequence_tokens: 4_096,
                max_steps: 0,
                checkpoint_every_ms: 600_000,
            },
            dataset_hash: None,
            seed: 7,
            memory_limit_bytes: 1 << 30,
            max_spend: None,
        };
        type Change<'a> = &'a dyn Fn(&mut TrainLaunch, &mut TrainRequest);
        let id = |change: Change| {
            let (mut launch, mut request) = (launch(), request.clone());
            change(&mut launch, &mut request);
            job_id(&launch, &request).unwrap()
        };
        let job = id(&|_, _| {});
        let changes: [Change; 11] = [
            &|l, _| l.from_runs.push("another".to_owned()),
            &|l, _| l.tier = 1,
            &|l, _| l.from_base = false,
            &|l, _| l.backend.endpoint = None,
            &|l, _| l.backend.model = Some("n".to_owned()),
            &|_, r| r.seed = 8,
            &|_, r| r.base_model = "n".to_owned(),
            &|_, r| r.base_weights_hash = ContentHash([2; 32]),
            &|_, r| r.init_adapter = Some(adapter(1)),
            &|_, r| r.hyper.batch_size = 8,
            &|_, r| r.lora.rank = 8,
        ];
        for (number, change) in changes.into_iter().enumerate() {
            assert_ne!(id(change), job, "change {number}");
        }
        // The name itself, and how much memory this machine has, are not.
        assert_eq!(id(&|_, r| r.job_id = TrainingJobId([9; 16])), job);
        assert_eq!(id(&|_, r| r.memory_limit_bytes = 2 << 30), job);
    }

    /// TR-06: at most half of the databases are held out, and six planted ones are among them even
    /// when every real one is. Six give 200 tasks.
    #[test]
    fn m4_enough_planted_databases_can_be_held_out() {
        for real in 1..=13 {
            let planted = planted_scenarios(real);
            assert!((planted.len() + real) / 2 >= 6 + real, "{real}");
            // A tier that starts from the adapter of a smaller job knows its databases.
            assert!(planted.starts_with(planted_scenarios(real - 1)));
        }
        assert_eq!(planted_scenarios(100).len(), PLANTED.len());
    }

    #[test]
    fn tiers_and_their_numbers_agree() {
        for tier in [
            ResearchTier::Tier0Gepa,
            ResearchTier::Tier1Rft,
            ResearchTier::Tier2Grpo,
            ResearchTier::Tier3SelfPlay,
        ] {
            assert_eq!(tier_of_number(tier_number(tier)).unwrap(), tier);
        }
        assert!(tier_of_number(4).is_err());
    }

    #[test]
    fn codec_base_drops_the_api_path() {
        assert_eq!(
            base_of("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080"
        );
        assert_eq!(base_of("http://127.0.0.1:8080"), "http://127.0.0.1:8080");
    }
}
