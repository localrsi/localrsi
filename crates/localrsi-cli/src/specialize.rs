//! `specialize` (PRD section 2.5, FR-060 to FR-070): audit, plan, then the S0 to S8 pipeline.
//!
//! The audit runs before any model and without Python. A blocking leakage hazard ends the run with
//! exit 4, a hardware preflight failure with exit 5.

use std::sync::Arc;

use localrsi_data_fabric as fabric;
use localrsi_specialize::ChatCodec;
use localrsi_types::{
    hardware::{HardwareProfile, TierPlan},
    id::ContentHash,
    inference::InferenceBackend,
    schema,
    specialize::{SpecializeConfig, SpecializeRoute, TaskKind},
    store::NewRun,
    swarm::{BudgetSpec, RunConfig, RunPhase, RunReceipt, SplitPreference},
    verify::Verifier,
};

use crate::{
    app::{App, workers_dir, write_atomic},
    cli::{Exit, RouteArg, SpecializeArgs},
    discover::{Launch, MEMO_BYTES, SourceRecord},
    exit::refuse,
    model::{self, BackendChoice},
    opening::{self, Slot},
};

/// Below this many labeled rows, text tasks stay at prompt optimization (FR-065).
const MIN_RFT_EXAMPLES: u32 = 200;

fn task(name: &str) -> anyhow::Result<TaskKind> {
    serde_json::from_value(serde_json::Value::String(name.to_lowercase())).map_err(|_| {
        refuse(
            Exit::Usage,
            format!(
                "unknown task `{name}`: binary, multiclass, regression, forecasting, extraction or generation"
            ),
        )
    })
}

const fn route(route: RouteArg) -> Option<SpecializeRoute> {
    match route {
        RouteArg::Auto => None,
        RouteArg::Gepa => Some(SpecializeRoute::Gepa),
        RouteArg::Rft => Some(SpecializeRoute::Rft),
        RouteArg::Grpo => Some(SpecializeRoute::Grpo),
        RouteArg::Tabular => Some(SpecializeRoute::Tabular),
    }
}

pub fn config(app: &App, args: &SpecializeArgs) -> anyhow::Result<SpecializeConfig> {
    let source = args.data.to_string_lossy().into_owned();
    if source.contains("://") {
        return Err(refuse(
            Exit::Usage,
            "specialize reads a file; export the table first",
        ));
    }
    Ok(SpecializeConfig {
        schema_version: schema::SPECIALIZE_CONFIG,
        seed: app.seed,
        source,
        target: args.target.clone(),
        group: args.group.iter().cloned().collect(),
        time: args.time.clone(),
        task: args.task.as_deref().map(task).transpose()?,
        route: route(args.route),
        min_rft_examples: MIN_RFT_EXAMPLES,
        audit_only: args.audit_only,
        accepted_licenses: if args.accept_license {
            args.model.iter().cloned().collect()
        } else {
            Vec::new()
        },
        budget: BudgetSpec {
            max_spend: model::max_spend(&args.backend)?,
            ..BudgetSpec::default()
        },
    })
}

fn config_hash(config: &SpecializeConfig) -> anyhow::Result<ContentHash> {
    let run = RunConfig::Specialize {
        config: Box::new(config.clone()),
    };
    Ok(ContentHash::of_json("localrsi.config.v1", &run)?)
}

/// A model is needed only for the text routes.
const fn needs_model(args: &SpecializeArgs) -> bool {
    !args.audit_only
        && (args.model.is_some()
            || matches!(args.route, RouteArg::Gepa | RouteArg::Rft | RouteArg::Grpo))
}

pub async fn run(app: &App, args: SpecializeArgs) -> anyhow::Result<Exit> {
    if needs_model(&args) {
        model::check_egress(app, &args.backend)?;
    }
    let config = config(app, &args)?;
    let (hardware, plan) = crate::probe::detect().await?;
    let named = args.model.as_ref().or(plan.swarm_model.as_ref());
    let priced = match named.filter(|_| needs_model(&args)) {
        Some(model) => model::check_spend(&args.backend, model)?,
        None => false,
    };
    let data = std::path::absolute(&args.data)?;
    let launch = Launch {
        schema_version: 1,
        name: data
            .file_stem()
            .map_or_else(|| "data".to_owned(), |s| s.to_string_lossy().into_owned()),
        source: SourceRecord::Files {
            paths: vec![data.clone()],
        },
        snapshot: false,
        accept_split: false,
        accept_writable_role: false,
        allow_private_net: false,
        ca_cert: None,
        ontology: None,
        backend: BackendChoice::new(&args.backend, args.model.as_deref()),
        routes: Vec::new(),
    };
    // `--group` and `--time` are placements of their own: with a group no entity has rows on both
    // sides of the Vault, with a time the Vault holds the latest rows, and with both flags both
    // hold. The fabric counts entities on both sides and refuses any (`11b` and `11e`, P2-H1).
    let pins = fabric::SplitPins {
        group: config.group.first().cloned(),
        time: config.time.clone(),
    };
    let slot = Slot::take(app)?;
    let source = fabric::SourceConfig {
        name: launch.name.clone(),
        location: fabric::SourceLocation::Files(vec![data]),
        snapshot: false,
        withheld: Vec::new(),
        ontology_yaml: None,
        run_dir: slot.dir().to_owned(),
    };
    // The data names the run, so it is opened first (`11`, H-1).
    let opened = slot.open(app, source, pins, MEMO_BYTES).await?;
    let config_hash = config_hash(&config)?;
    let run_id = opening::run_id(config_hash, config.seed, 1, opened.identity());
    let run_dir = app.run_dir(run_id);

    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let record = stores
        .runs
        .create_run(&NewRun {
            run_id,
            config: RunConfig::Specialize {
                config: Box::new(config.clone()),
            },
            config_hash,
            code_version: env!("CARGO_PKG_VERSION").to_owned(),
        })
        .await?;
    let (open, slot) = opened.enter(&run_dir, stores.memo.clone());
    let dataset = open.catalog().dataset_fingerprint;
    let asked = opening::Asked {
        run_id,
        config_hash,
        dataset,
    };
    if let Some(receipt) = opening::finished(&run_dir, &record, &asked)? {
        app.note(format!(
            "run {run_id} is complete; its receipt is unchanged"
        ));
        return finish(app, &receipt, &config);
    }
    // From `Profile` on a model may have been asked.
    if priced && record.phase >= RunPhase::Profile {
        return Err(model::refuse_restart(run_id));
    }
    launch.write(&run_dir)?;
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;
    if record.phase == RunPhase::Connect {
        stores
            .runs
            .advance_phase(&lease, RunPhase::Connect, RunPhase::Seal)
            .await?;
    }
    // The pins decide whenever a flag is given; this is the choice without them.
    let preference = if config.time.is_some() {
        SplitPreference::Temporal
    } else if !config.group.is_empty() {
        SplitPreference::Entity
    } else {
        SplitPreference::Auto
    };
    let split = open.propose_split(config.seed, preference)?;
    let overlap = open.entity_overlap(&split).await?;
    let overlap = overlap
        .into_iter()
        .map(|entry| localrsi_specialize::VaultOverlap {
            column: entry.column,
            rows: entry.rows,
            distinct: entry.distinct,
            shared: entry.shared,
        })
        .collect::<Vec<_>>();
    let sealed = open.seal(split, false).await?;
    drop(slot);
    stores
        .inherit_lineages(sealed.report.lineage, &sealed.former_lineages)
        .await?;
    let rows = &sealed.populations;
    stores
        .inherit_populations(sealed.report.lineage, rows, fabric::same_population)
        .await?;
    app.note(format!(
        "vault isolation: {:?}; {} Discovery rows, {} Vault rows, {} quarantined",
        sealed.report.isolation,
        sealed.report.discovery_rows,
        sealed.report.vault_rows,
        sealed.report.quarantined_rows
    ));
    app.note(format!(
        "entities in development and in the Vault: {}",
        localrsi_specialize::describe_vault_overlap(&config.group, &overlap)
    ));

    let text = if needs_model(&args) {
        Some(text_backend(app, &args, &hardware, &plan).await?)
    } else {
        None
    };
    let verifier: Arc<dyn Verifier> = Arc::new(localrsi_verifier::StandardVerifier);
    let sidecars: Arc<dyn localrsi_types::sidecar::SidecarHost> = Arc::new(
        fabric::ProcessSidecarHost::new(workers_dir(), app.redactor.clone()),
    );
    let trainer = localrsi_specialize::sidecar_trainer(sidecars.clone());
    // The ticket moves into the gate here; the pipeline sees it only as `dyn VaultGate`.
    let gate = Arc::new(localrsi_swarm::Gate::new(
        sealed.vault,
        stores.clone(),
        lease.clone(),
        verifier.clone(),
    ));
    let receipt = localrsi_specialize::specialize(
        config.clone(),
        localrsi_specialize::SpecializeDeps {
            runs: stores.runs.clone(),
            lease,
            discovery: sealed.discovery,
            backend: text.as_ref().map(|text| text.backend.clone()),
            sidecars,
            trainer,
            verifier,
            tiers: plan,
            context: localrsi_specialize::SpecializeContext {
                redactor: app.redactor.clone(),
                codec: text.as_ref().and_then(|text| text.codec.clone()),
                base_weights: text.as_ref().and_then(|text| text.base_weights),
                hardware,
                split: sealed.report,
                dataset_fingerprint: dataset,
                vault_overlap: overlap,
                project_dir: app.project.clone(),
                run_dir: run_dir.clone(),
            },
        },
        gate,
        app.cancel.clone(),
    )
    .await?;
    write_atomic(
        &run_dir.join("receipt.json"),
        &serde_json::to_vec_pretty(&receipt)?,
    )?;
    finish(app, &receipt, &config)
}

/// The model of the text routes, bound as `train` binds it.
pub(crate) struct TextBackend {
    pub(crate) backend: Arc<dyn InferenceBackend>,
    /// The hash of the base weights on this machine, from their files.
    pub(crate) base_weights: Option<ContentHash>,
    /// The model server's own chat template and tokenizer.
    pub(crate) codec: Option<Arc<dyn ChatCodec>>,
}

/// Connects the model of the text routes (P5-C2a-fix3 #9). A route that may fine-tune hashes the
/// base weights on this machine, the hash that the trainer will name, and connects the server
/// bound to it, so that the router refuses adapters of another base (`11e`, M-4). The tokenizer is
/// the server's. Without the weights the run stays at prompts; `--route rft` or `--route grpo`
/// is refused before the run starts, as `train` refuses a tier that needs them.
pub(crate) async fn text_backend(
    app: &App,
    args: &SpecializeArgs,
    hardware: &HardwareProfile,
    plan: &TierPlan,
) -> anyhow::Result<TextBackend> {
    let trains = matches!(args.route, RouteArg::Rft | RouteArg::Grpo);
    let tunes = trains || args.route == RouteArg::Auto;
    let name = args.model.clone().or_else(|| plan.swarm_model.clone());
    let base_weights = match (&name, tunes) {
        (Some(name), true) => crate::weights::base_weights(&app.project, name).await?,
        _ => None,
    };
    if trains && base_weights.is_none() {
        let name = name.as_deref().unwrap_or("the model");
        return Err(refuse(
            Exit::Preflight,
            format!(
                "the weights of `{name}` are not on this machine, and this route trains them: put \
                 the model's `config.json` and safetensors files in `models/{name}` of the project \
                 (`--route gepa` needs no weights)"
            ),
        ));
    }
    let backends = model::connect_base(
        app,
        &args.backend,
        args.model.as_deref(),
        Some(hardware),
        Some(plan),
        base_weights,
    )
    .await?;
    let backend = backends.primary;
    let endpoint = backend.descriptor().endpoint.clone();
    let codec: Option<Arc<dyn ChatCodec>> = match (base_weights, endpoint) {
        (Some(_), Some(endpoint)) => Some(Arc::new(crate::train::LlamaCodec::new(&endpoint)?)),
        (Some(_), None) if trains => {
            return Err(refuse(
                Exit::Preflight,
                "training needs a local llama.cpp endpoint",
            ));
        }
        _ => None,
    };
    Ok(TextBackend {
        backend,
        base_weights,
        codec,
    })
}

fn finish(app: &App, receipt: &RunReceipt, config: &SpecializeConfig) -> anyhow::Result<Exit> {
    app.emit(receipt)?;
    let what = if config.audit_only {
        "audit passed; no blocking hazard"
    } else {
        "specialization finished"
    };
    app.say(format!(
        "run {}: {what}; receipt {} (adapter {})",
        receipt.run_id,
        receipt.receipt_hash,
        receipt
            .adapter_hash
            .map_or_else(|| "none".to_owned(), |hash| hash.to_string())
    ));
    Ok(Exit::Success)
}
