//! `specialize` (PRD section 2.5, FR-060 to FR-070): audit, plan, then the S0 to S8 pipeline.
//!
//! The audit runs before any model and without Python. A blocking leakage hazard ends the run with
//! exit 4, a hardware preflight failure with exit 5.

use std::sync::Arc;

use localrsi_data_fabric as fabric;
use localrsi_sandbox::WorkerSandbox;
use localrsi_types::{
    id::{ContentHash, RunId},
    inference::InferenceBackend,
    sandbox::SandboxExecutor,
    schema,
    specialize::{SpecializeConfig, SpecializeRoute, TaskKind},
    store::NewRun,
    swarm::{BudgetSpec, RunConfig, RunPhase, RunReceipt, RunStatus, SplitPreference},
    verify::Verifier,
};

use crate::{
    app::{App, executable, workers_dir, write_atomic},
    cli::{Exit, RouteArg, SpecializeArgs},
    discover::{Launch, SourceRecord},
    exit::refuse,
    model::{self, BackendChoice},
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

pub fn run_id_of(config: &SpecializeConfig) -> anyhow::Result<(RunId, ContentHash)> {
    let hash = ContentHash::of_json(
        "localrsi.config.v1",
        &RunConfig::Specialize {
            config: Box::new(config.clone()),
        },
    )?;
    let seed = config.seed.to_le_bytes();
    Ok((RunId::derive(&[&hash.0, &seed, &1u32.to_le_bytes()]), hash))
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
    let (run_id, config_hash) = run_id_of(&config)?;
    let (hardware, plan) = crate::probe::detect().await?;
    let run_dir = app.run_dir(run_id);
    std::fs::create_dir_all(&run_dir)?;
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
    launch.write(&run_dir)?;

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
    if record.status == RunStatus::Completed && run_dir.join("receipt.json").exists() {
        app.note(format!(
            "run {run_id} is complete; its receipt is unchanged"
        ));
        return finish(app, &crate::discover::read_receipt(&run_dir)?, &config);
    }
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;
    let gate_sandbox: Arc<dyn SandboxExecutor> = Arc::new(WorkerSandbox::for_gate(executable()?));
    // `--group` and `--time` are placements of their own: with a group no entity has rows on both
    // sides of the Vault, with a time the Vault holds the latest rows, and with both flags both
    // hold. The fabric counts entities on both sides and refuses any (`11b` and `11e`, P2-H1).
    let pins = fabric::SplitPins {
        group: config.group.first().cloned(),
        time: config.time.clone(),
    };
    let open = fabric::open_pinned(
        fabric::SourceConfig {
            name: launch.name.clone(),
            location: fabric::SourceLocation::Files(vec![data]),
            snapshot: false,
            withheld: Vec::new(),
            ontology_yaml: None,
            run_dir: run_dir.clone(),
        },
        pins,
        fabric::FabricDeps {
            redactor: app.redactor.clone(),
            sandbox: gate_sandbox,
            clock: app.clock.clone(),
            memo: Some(stores.memo.clone()),
            memo_memory_bytes: 64 << 20,
        },
    )
    .await?;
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

    let backend: Option<Arc<dyn InferenceBackend>> = if needs_model(&args) {
        let backends = model::connect(
            app,
            &args.backend,
            args.model.as_deref(),
            Some(&hardware),
            Some(&plan),
        )
        .await?;
        Some(backends.primary)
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
            backend,
            sidecars,
            trainer,
            verifier,
            tiers: plan,
            context: localrsi_specialize::SpecializeContext {
                redactor: app.redactor.clone(),
                codec: None,
                hardware,
                split: sealed.report,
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
