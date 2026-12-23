//! `localrsi train`: Tier 0 prompt evolution and Tiers 1 to 3 LoRA training (FR-070 to FR-077),
//! on one machine or with rollouts on paired nodes (`--cluster lan`, FR-080). Mode B
//! (`--cluster jaccl`) starts only after the Thunderbolt 5 mesh preflight (FR-083).
//!
//! Environments are the Discovery side of earlier runs, sealed again with their four inner folds,
//! and five TrapBench signal databases with planted truth. The Vault ticket of every source is
//! dropped unopened: a training run makes zero Vault reads (FR-074).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use async_trait::async_trait;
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
    hardware::{ResearchTier, TierPlan},
    id::{ContentHash, RunId, TrainingJobId},
    inference::{ChatMessage, ChatRole},
    num::{FiniteF64, UnitF64},
    sandbox::SandboxExecutor,
    schema,
    specialize::{GrpoSpec, LoraSpec, TrainHyper, TrainMethod, TrainRequest},
    store::NewRun,
    swarm::{RunConfig, RunStatus, SplitPreference},
};
use serde_json::json;

use crate::{
    app::{App, executable, workers_dir, write_atomic},
    bench::trapbench::{self, Scale},
    cli::{ClusterArg, Exit, TierArg, TrainArgs},
    discover::{self, Launch},
    exit::refuse,
    model,
};

/// Signal scenarios used as planted environments, one per skin.
const PLANTED: [&str; 5] = ["S1-1", "S2-1", "S3-1", "S4-1", "S5-1"];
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

pub async fn run(app: &App, args: TrainArgs) -> anyhow::Result<Exit> {
    if args.rollback {
        return rollback(app, &args).await;
    }
    if args.cluster == Some(ClusterArg::Jaccl) {
        // Mode B needs the mesh first; without RDMA this refuses with exit 5 (FR-083).
        let plan = crate::cluster::mesh(app, None).await?;
        let hostfile = app.project.join("cluster").join("jaccl-hostfile.json");
        plan.write_hostfile(&hostfile)?;
        app.note(format!(
            "Thunderbolt 5 mesh ready; hostfile {}. Mode B runs the trainer on every node: start \
             it with `localrsi cluster jaccl launch`",
            hostfile.display()
        ));
    }
    model::check_egress(app, &args.backend)?;
    let (hardware, plan) = crate::probe::detect().await?;
    let tier = tier(args.tier, &plan);
    let model_key = args
        .model
        .clone()
        .or_else(|| plan.swarm_model.clone())
        .ok_or_else(|| refuse(Exit::Preflight, "no model fits this machine; pass --model"))?;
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
    if args.from_runs.is_empty() && args.resume.is_none() {
        return Err(refuse(Exit::Usage, "train needs --from-runs"));
    }
    let backends = model::connect(
        app,
        &args.backend,
        Some(&model_key),
        Some(&hardware),
        Some(&plan),
    )
    .await?;
    let descriptor = backends.primary.descriptor().clone();
    let request = request(app, &args, tier, &descriptor, &plan)?;
    let run_id = RunId::derive(&[b"train", &request.job_id.0]);
    let run_dir = app.run_dir(run_id);
    std::fs::create_dir_all(&run_dir)?;
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let record = stores
        .runs
        .create_run(&NewRun {
            run_id,
            config: RunConfig::Train {
                config: Box::new(request.clone()),
            },
            config_hash: ContentHash::of_json("localrsi.config.v1", &request)?,
            code_version: env!("CARGO_PKG_VERSION").to_owned(),
        })
        .await?;
    if record.status == RunStatus::Completed && run_dir.join("receipt.json").exists() {
        app.note(format!("training run {run_id} is complete"));
        return Ok(Exit::Success);
    }
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;

    let sandbox: Arc<dyn SandboxExecutor> = Arc::new(WorkerSandbox::for_gate(executable()?));
    let mut environments = Vec::new();
    let mut planted = BTreeMap::new();
    for run in &args.from_runs {
        environments.push(environment_of_run(app, run, &sandbox).await?);
    }
    for scenario in PLANTED {
        let (folds, truth) = planted_environment(app, &run_dir, scenario, &sandbox).await?;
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
    let sidecars: Arc<dyn localrsi_types::sidecar::SidecarHost> = Arc::new(
        fabric::ProcessSidecarHost::new(workers_dir(), app.redactor.clone()),
    );
    let deps = TrainDeps {
        runs: stores.runs.clone(),
        lease,
        environments,
        rollouts,
        trainer: localrsi_specialize::sidecar_trainer(sidecars),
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
            prompts: Prompts::default(),
            skeptic_adapter: None,
        },
    };
    let outcome = if tier == ResearchTier::Tier0Gepa {
        let (hash, file) = localrsi_specialize::evolve_prompts(
            PromptRequest::new(model_key.clone(), app.seed),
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

fn request(
    app: &App,
    args: &TrainArgs,
    tier: ResearchTier,
    descriptor: &localrsi_types::inference::ModelDescriptor,
    plan: &TierPlan,
) -> anyhow::Result<TrainRequest> {
    let base_weights_hash = descriptor.weights_hash.ok_or_else(|| {
        refuse(
            Exit::Preflight,
            format!(
                "the weights of `{}` are not on this machine; training needs local weights",
                descriptor.id
            ),
        )
    })?;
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
    let (method, label): (TrainMethod, &[u8]) = match tier {
        ResearchTier::Tier1Rft => (TrainMethod::Rft, b"rft"),
        ResearchTier::Tier2Grpo => (TrainMethod::Grpo { grpo: grpo()? }, b"grpo"),
        ResearchTier::Tier3SelfPlay => (
            TrainMethod::SelfPlay {
                grpo: grpo()?,
                swap_every_steps: 25,
                opponent_snapshots: 8,
            },
            b"self-play",
        ),
        // Tier 0 trains nothing; the record names the base it evolved prompts for.
        _ => (TrainMethod::Rft, b"tier 0"),
    };
    let online = !matches!(method, TrainMethod::Rft);
    let mut sources: Vec<&[u8]> = vec![label, descriptor.id.as_bytes()];
    sources.extend(args.from_runs.iter().map(String::as_bytes));
    let seed = app.seed.to_le_bytes();
    sources.push(&seed);
    Ok(TrainRequest {
        schema_version: schema::TRAIN_REQUEST,
        job_id: TrainingJobId::derive(&sources),
        method,
        base_model: descriptor.id.clone(),
        base_weights_hash,
        init_adapter: None,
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
    })
}

/// The Discovery side of a finished run with its four inner folds. The Vault ticket is dropped.
async fn environment_of_run(
    app: &App,
    run: &str,
    sandbox: &Arc<dyn SandboxExecutor>,
) -> anyhow::Result<Vec<TrainFold>> {
    let run_id: RunId = run
        .parse()
        .map_err(|_| refuse(Exit::Usage, format!("`{run}` is not a run ID")))?;
    let run_dir = app.run_dir(run_id);
    let launch = Launch::read(&run_dir)?;
    let config = discover::stored_config(app, run_id).await?;
    let source = discover::source_config(&launch, discover::dsn_for(&launch)?, &run_dir)?;
    sealed_folds(app, source, config.seed, config.split, sandbox).await
}

async fn sealed_folds(
    app: &App,
    source: fabric::SourceConfig,
    seed: u64,
    split: SplitPreference,
    sandbox: &Arc<dyn SandboxExecutor>,
) -> anyhow::Result<Vec<TrainFold>> {
    let open = fabric::open(
        source,
        fabric::FabricDeps {
            redactor: app.redactor.clone(),
            sandbox: sandbox.clone(),
            clock: app.clock.clone(),
            memo: None,
            memo_memory_bytes: 16 << 20,
        },
    )
    .await?;
    let split = open.propose_split(seed, split)?;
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
    run_dir: &Path,
    scenario: &'static str,
    sandbox: &Arc<dyn SandboxExecutor>,
) -> anyhow::Result<(Vec<TrainFold>, PlantedTruth)> {
    let seed = app.seed;
    let db = tokio::task::spawn_blocking(move || trapbench::generate(seed, scenario, Scale::Smoke))
        .await?
        .map_err(|error| refuse(Exit::Failure, error.to_string()))?;
    let dir = run_dir.join("synthetic").join(scenario);
    let data = dir.join("data");
    std::fs::create_dir_all(&data)?;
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
    let folds = sealed_folds(app, source, seed, split, sandbox).await?;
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
struct LlamaCodec {
    client: reqwest::Client,
    base: String,
}

impl LlamaCodec {
    fn new(endpoint: &str) -> anyhow::Result<Self> {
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
mod tests {
    use super::*;

    #[test]
    fn tier_names_follow_the_tier_numbers() {
        assert!(tier_name(ResearchTier::Tier0Gepa).starts_with('0'));
        assert!(tier_name(ResearchTier::Tier3SelfPlay).starts_with('3'));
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
