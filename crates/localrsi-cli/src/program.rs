//! `compile` and `watch` (PRD section 2.7, FR-085 to FR-089). Nothing here connects a model.

use std::{num::NonZeroUsize, path::Path, sync::Arc};

use anyhow::Context;
use localrsi_data_fabric as fabric;
use localrsi_sandbox::WorkerSandbox;
use localrsi_swarm::{ProgramDeps, Stores};

use localrsi_types::{
    id::{ProgramId, RunId},
    program::CompiledProgram,
    sandbox::SandboxExecutor,
    swarm::HypothesisStatus,
    verify::Verifier,
};
use serde::{Deserialize, Serialize};

use crate::{
    app::{App, executable, write_atomic},
    cli::{CompileArgs, Exit, WatchArgs},
    discover::{self, Launch},
    exit::refuse,
};

const WINDOW: u32 = 50;

/// `programs/<program_id>.json`: where a program reads its data. No connection string.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProgramSource {
    schema_version: u32,
    program_id: ProgramId,
    run_id: RunId,
    launch: Launch,
}

fn source_path(app: &App, program: ProgramId) -> std::path::PathBuf {
    app.project.join("programs").join(format!("{program}.json"))
}

pub async fn compile(app: &App, args: CompileArgs) -> anyhow::Result<Exit> {
    if let Some(file) = &args.check {
        return check(app, file);
    }
    let (Some(run), Some(finding)) = (&args.run_id, &args.finding) else {
        return Err(refuse(Exit::Usage, "compile needs a run ID and --finding"));
    };
    let run_id: RunId = run
        .parse()
        .map_err(|_| refuse(Exit::Usage, "not a run ID"))?;
    let run_dir = app.run_dir(run_id);
    let receipt = discover::read_receipt(&run_dir)?;
    let launch = Launch::read(&run_dir)?;
    let config = discover::stored_config(app, run_id).await?;
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let certified = stores
        .runs
        .hypotheses(run_id, Some(HypothesisStatus::Certified))
        .await?;
    let Some(candidate) = certified
        .into_iter()
        .find(|candidate| candidate.finding.as_deref() == Some(finding.as_str()))
    else {
        return Err(refuse(
            Exit::Policy,
            format!("{finding} is not a certified finding of run {run_id} (FR-085)"),
        ));
    };
    let certificates = stores.runs.certificates(run_id).await?;
    let certificate = certificates
        .iter()
        .find(|certificate| certificate.hypothesis_id == candidate.hypothesis_id)
        .ok_or_else(|| refuse(Exit::Policy, format!("{finding} has no certificate")))?;
    let draft = localrsi_swarm::compile_program(&candidate, certificate, &receipt)?;
    // Column types and drift guards come from the Discovery partition of the run (FR-087).
    let discovery = reopen_discovery(app, &config, run_id, &launch).await?;
    let program = localrsi_swarm::complete_program(&draft, &discovery, None).await?;
    drop(discovery);
    stores.project.put_program(&program).await?;
    let yaml = localrsi_swarm::program_to_yaml(&program)?;
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| format!("{}.localrsi.yaml", finding.to_lowercase()).into());
    write_atomic(&output, yaml.as_bytes())?;
    let record = ProgramSource {
        schema_version: 1,
        program_id: program.program_id,
        run_id,
        launch,
    };
    write_atomic(
        &source_path(app, program.program_id),
        &serde_json::to_vec_pretty(&record)?,
    )?;
    app.emit(&serde_json::json!({
        "program_id": program.program_id,
        "finding": program.finding,
        "output": output,
        "inputs": program.body.inputs.len(),
        "drift_guards": program.body.drift.len(),
    }))?;
    app.say(format!(
        "Compiled {finding} into {} (program {}, {} inputs, {} drift guards)",
        output.display(),
        program.program_id,
        program.body.inputs.len(),
        program.body.drift.len()
    ));
    Ok(Exit::Success)
}

/// The sealed Discovery side of a finished run. Sealing again finds the partition files by the
/// split hash; the Vault ticket that comes with it is dropped unopened.
async fn reopen_discovery(
    app: &App,
    config: &localrsi_types::swarm::SwarmConfig,
    run_id: RunId,
    launch: &Launch,
) -> anyhow::Result<localrsi_types::data::DiscoveryHandle> {
    let source = discover::source_config(launch, discover::dsn_for(launch)?, &app.run_dir(run_id))?;
    let sandbox: Arc<dyn SandboxExecutor> = Arc::new(WorkerSandbox::for_gate(executable()?));
    let open = fabric::open(
        source,
        fabric::FabricDeps {
            redactor: app.redactor.clone(),
            sandbox,
            clock: app.clock.clone(),
            memo: None,
            memo_memory_bytes: 16 << 20,
        },
    )
    .await?;
    let split = open.propose_split(config.seed, config.split)?;
    // The Vault ticket that comes with it is dropped unopened.
    Ok(open.seal(split, false).await?.discovery)
}

fn read_program(file: &Path) -> anyhow::Result<CompiledProgram> {
    let text = std::fs::read_to_string(file)
        .with_context(|| format!("{} cannot be read", file.display()))?;
    localrsi_swarm::program_from_yaml(&text).map_err(|error| refuse(Exit::Usage, error.to_string()))
}

fn check(app: &App, file: &Path) -> anyhow::Result<Exit> {
    let program = read_program(file)?;
    app.emit(&serde_json::json!({
        "valid": true,
        "program_id": program.program_id,
        "finding": program.finding,
        "nodes": program.body.nodes.len(),
        "inputs": program.body.inputs.len(),
        "drift_guards": program.body.drift.len(),
        "predicts": program.body.prediction.is_some(),
    }))?;
    app.say(format!(
        "{}: valid program {} for {} ({} nodes, {} inputs, {} drift guards)",
        file.display(),
        program.program_id,
        program.finding,
        program.body.nodes.len(),
        program.body.inputs.len(),
        program.body.drift.len()
    ));
    Ok(Exit::Success)
}

fn read_source(app: &App, program: ProgramId) -> anyhow::Result<ProgramSource> {
    let path = source_path(app, program);
    let text = std::fs::read_to_string(&path).map_err(|_| {
        refuse(
            Exit::Usage,
            format!(
                "program {program} was not compiled in this project ({} is missing)",
                path.display()
            ),
        )
    })?;
    Ok(serde_json::from_str(&text)?)
}

pub async fn watch(app: &App, args: WatchArgs) -> anyhow::Result<Exit> {
    let program = read_program(&args.program)?;
    let source = read_source(app, program.program_id)?;
    // A run of its own holds the ledger lock, so two watchers of one program cannot interleave.
    let watcher = RunId::derive(&[b"watch", &program.program_id.0]);
    let stores = localrsi_swarm::open_sqlite(&app.project, watcher, app.clock.clone()).await?;
    if args.ledger {
        return ledger(app, &stores, &program).await;
    }
    let dsn = discover::dsn_for(&source.launch)?;
    let scratch = app
        .project
        .join("programs")
        .join(program.program_id.to_string());
    let data = fabric::open_production(
        discover::source_config(&source.launch, dsn, &scratch)?,
        fabric::FabricDeps {
            redactor: app.redactor.clone(),
            sandbox: Arc::new(WorkerSandbox::new(executable()?, NonZeroUsize::MIN)),
            clock: app.clock.clone(),
            memo: None,
            memo_memory_bytes: 16 << 20,
        },
    )
    .await?;
    let verifier: Arc<dyn Verifier> = Arc::new(localrsi_verifier::StandardVerifier);
    let sandbox: Arc<dyn SandboxExecutor> = Arc::new(
        WorkerSandbox::new(executable()?, NonZeroUsize::MIN).with_redactor(app.redactor.clone()),
    );
    let deps = ProgramDeps {
        source: data,
        sandbox,
        verifier,
        predictions: stores.predictions.clone(),
        clock: app.clock.clone(),
    };
    stores.project.put_program(&program).await?;
    if let Some(cron) = &args.cron {
        let zone = std::env::var("TZ").unwrap_or_else(|_| "UTC".to_owned());
        app.note(format!(
            "watching {} on `{cron}` ({zone}); no model is used",
            program.finding
        ));
        localrsi_swarm::watch(
            program,
            cron,
            &zone,
            deps,
            stores.project.clone(),
            app.cancel.clone(),
        )
        .await?;
        return Ok(Exit::Success);
    }
    // `--once`, also the default.
    let now = localrsi_types::time::Clock::now(&*app.clock);
    let ran = localrsi_swarm::run_program(&program, now, &deps).await?;
    stores
        .project
        .record_program_run(program.program_id, now, ran.calibration.health)
        .await?;
    let alert = !ran.fired.is_empty();
    app.emit(&serde_json::json!({
        "program_id": program.program_id,
        "finding": program.finding,
        "as_of_ms": now.0,
        "fired": ran.fired,
        "alert": alert,
        "prediction": ran.prediction,
        "calibration": ran.calibration,
        "llm_tokens": 0,
    }))?;
    if alert {
        app.say(format!(
            "ALERT {}: {} (0 model tokens)",
            program.finding,
            ran.fired.join(", ")
        ));
        Ok(Exit::WatchAlert)
    } else {
        app.say(format!(
            "{}: no rule fired, health {:?} (0 model tokens)",
            program.finding, ran.calibration.health
        ));
        Ok(Exit::Success)
    }
}

async fn ledger(app: &App, stores: &Stores, program: &CompiledProgram) -> anyhow::Result<Exit> {
    let calibration = stores
        .predictions
        .calibration(program.program_id, WINDOW)
        .await?;
    let chain = stores.predictions.verify_chain(program.program_id).await?;
    let last_run = match stores.project.program(program.program_id).await {
        Ok(record) => record.last_run.map(|at| at.0),
        Err(_) => None,
    };
    app.emit(&serde_json::json!({
        "program_id": program.program_id,
        "finding": program.finding,
        "calibration": calibration,
        "chain_intact": chain.is_none(),
        "chain_first_bad_seq": chain,
        "last_run_ms": last_run,
    }))?;
    app.say(format!(
        "{}: {} scored, {} pending, coverage {}, health {:?}, ledger chain {}",
        program.finding,
        calibration.scored,
        calibration.pending,
        calibration
            .coverage
            .map_or_else(|| "n/a".to_owned(), |c| format!("{:.3}", c.get())),
        calibration.health,
        match chain {
            Some(seq) => format!("BROKEN at #{seq}"),
            None => "intact".to_owned(),
        }
    ));
    Ok(Exit::Success)
}
