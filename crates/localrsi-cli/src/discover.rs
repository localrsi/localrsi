//! `discover`, from `Connect` to `Report`, with `--resume` and `--replay` (PRD section 2.4).

use std::{
    collections::HashMap,
    io::IsTerminal,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Context;
use localrsi_data_fabric as fabric;
use localrsi_sandbox::WorkerSandbox;
use localrsi_swarm::{Route, SpendMeter};
use localrsi_types::{
    control::SnapshotSource,
    data::{SchemaCatalog, VaultIsolation, VaultSplitSpec, VisibleSchema},
    hardware::{HardwareProfile, TierPlan},
    id::{ContentHash, RunId, StepId},
    inference::{EgressClass, ModelDescriptor, TokenPrice},
    num::{MicroUsd, UnitF64},
    redact::Redacted,
    sandbox::{SandboxExecutor, SandboxLimits},
    schema,
    store::NewRun,
    swarm::{
        AgentLimits, BudgetSpec, ControlPolicy, RunConfig, RunPhase, RunReceipt, SplitPreference,
        SwarmConfig, SwarmEvent, SwarmEventKind,
    },
    time::{Clock, UnixMillis},
    verify::{Correction, Verifier},
};
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, oneshot};

use crate::{
    app::{App, executable, write_atomic},
    cli::{DiscoverArgs, Exit, FdrMethodArg, IsolationArg, SplitArg, TemplateArg},
    crashes::RunCrashes,
    exit::refuse,
    host::{Footprint, HostMonitor},
    model::{self, BackendChoice, Recorded, RecordedSpend},
    opening::{self, Opened, Slot},
};

const LAUNCH: &str = "launch.json";
pub const LAUNCH_SCHEMA: u32 = 1;
/// Environment variable with the connection string when a Postgres run is resumed or
/// replayed. The string is never written to disk.
pub const DSN_VARIABLE: &str = "LOCALRSI_DSN";
const SCOUT_WORKERS: usize = 4;
/// SQL results of a run that are kept in memory.
pub const MEMO_BYTES: u64 = 64 << 20;

/// How the memory of a run is counted and bounded.
#[derive(Debug, Clone, Copy)]
pub struct Memory {
    /// The swarm itself before the source opens; everything else that is resident then counts as
    /// data plane (`08` section 7.3). `None` measures it at that moment. A harness that runs many
    /// swarms in one process passes [`Footprint::NOTHING`], so that what it holds itself is not
    /// governed as swarm memory.
    pub own: Option<Footprint>,
    pub memo_bytes: u64,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            own: None,
            memo_bytes: MEMO_BYTES,
        }
    }
}

/// Where the data is. A connection string is never stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceRecord {
    Files { paths: Vec<PathBuf> },
    Postgres,
}

/// Route settings, so a replay schedules like the run it replays.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RouteRecord {
    pub max_lanes: u32,
    pub cost_milli: u32,
    pub falsify: bool,
    /// Without it, the price of the model in the receipt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price: Option<TokenPrice>,
}

/// What the command line said that the run configuration does not hold. `runs/<id>/launch.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Launch {
    pub schema_version: u32,
    pub name: String,
    pub source: SourceRecord,
    pub snapshot: bool,
    pub accept_split: bool,
    pub accept_writable_role: bool,
    pub allow_private_net: bool,
    pub ca_cert: Option<PathBuf>,
    pub ontology: Option<PathBuf>,
    pub backend: BackendChoice,
    #[serde(default)]
    pub routes: Vec<RouteRecord>,
}

impl Launch {
    pub fn read(run_dir: &Path) -> anyhow::Result<Self> {
        let path = run_dir.join(LAUNCH);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("{} is missing: no such run", path.display()))?;
        let launch: Self = serde_json::from_str(&text)?;
        localrsi_types::schema::check("launch", launch.schema_version, LAUNCH_SCHEMA)?;
        Ok(launch)
    }

    pub fn write(&self, run_dir: &Path) -> anyhow::Result<()> {
        write_atomic(&run_dir.join(LAUNCH), &serde_json::to_vec_pretty(self)?)
    }
}

pub async fn run(app: &App, args: DiscoverArgs) -> anyhow::Result<Exit> {
    match args.template {
        Some(TemplateArg::PretrainResearch) => return crate::template::pretrain(app, &args).await,
        Some(TemplateArg::ClassicalMl) => return crate::template::classical_ml(app, &args).await,
        Some(template @ (TemplateArg::LoraResearch | TemplateArg::RlEnv)) => {
            return Err(refuse(
                Exit::Usage,
                format!(
                    "template `{}` is a contract for v0.2 and does not run in this build",
                    template.name()
                ),
            ));
        }
        Some(TemplateArg::DbDiscovery) | None => {}
    }
    if let Some(run) = &args.replay {
        return replay(app, run).await;
    }
    if let Some(run) = &args.resume {
        return resume(app, run).await;
    }
    fresh(app, args).await
}

pub(crate) fn correction(args: &DiscoverArgs) -> Correction {
    match (args.fwer, args.fdr_method) {
        (true, _) => Correction::Holm,
        (false, FdrMethodArg::Bh) => Correction::BenjaminiHochberg,
        (false, FdrMethodArg::By) => Correction::BenjaminiYekutieli,
    }
}

/// `--max-hours` as milliseconds.
fn wall_ms(hours: f64) -> anyhow::Result<u64> {
    let ms = hours * 3_600_000.0;
    if !(ms.is_finite() && (1.0..=1e15).contains(&ms)) {
        return Err(refuse(Exit::Usage, "--max-hours must be positive"));
    }
    Ok(ms as u64)
}

pub fn swarm_config(app: &App, args: &DiscoverArgs, model: String) -> anyhow::Result<SwarmConfig> {
    let alpha = UnitF64::new(args.fdr)
        .ok()
        .filter(|alpha| alpha.get() > 0.0 && alpha.get() < 1.0)
        .ok_or_else(|| refuse(Exit::Usage, "--fdr must be between 0 and 1"))?;
    let redactor = &*app.redactor;
    Ok(SwarmConfig {
        schema_version: schema::SWARM_CONFIG,
        seed: app.seed,
        trajectories: args.trajectories,
        islands: 8,
        migration_interval: 64,
        skeptics_per_candidate: 2,
        archive_max_cells: 10_000,
        split: match args.split {
            SplitArg::Auto => SplitPreference::Auto,
            SplitArg::Temporal => SplitPreference::Temporal,
            SplitArg::Entity => SplitPreference::Entity,
        },
        min_isolation: match args.min_isolation {
            IsolationArg::Physical => VaultIsolation::Physical,
            IsolationArg::DatabaseRole => VaultIsolation::DatabaseRole,
            IsolationArg::Rewriter => VaultIsolation::Rewriter,
        },
        correction: correction(args),
        alpha,
        // The screen keeps at most 64 (MT-12).
        max_finalists: args.max_finalists.min(64),
        agent: AgentLimits::default(),
        query: Default::default(),
        sandbox: SandboxLimits::default(),
        budget: BudgetSpec {
            max_wall_ms: Some(wall_ms(args.max_hours)?),
            max_spend: model::max_spend(&args.backend)?,
            ..BudgetSpec::default()
        },
        egress: app.egress,
        model,
        focus: args
            .focus
            .as_deref()
            .map(|focus| Redacted::text(redactor, focus)),
        control: ControlPolicy::default(),
    })
}

fn config_hash(config: &SwarmConfig) -> anyhow::Result<ContentHash> {
    let run = RunConfig::Discover {
        config: Box::new(config.clone()),
    };
    Ok(ContentHash::of_json("localrsi.config.v1", &run)?)
}

/// The ID of a new discovery. `--resume` and `--replay` carry the ID and never derive it.
pub fn run_id_of(config: &SwarmConfig, source: &Opened) -> anyhow::Result<RunId> {
    let hash = config_hash(config)?;
    Ok(opening::run_id(hash, config.seed, 0, source.identity()))
}

/// Opens the source of a run that has no name yet.
pub async fn open_source(
    app: &App,
    launch: &Launch,
    dsn: Option<String>,
    memory: Memory,
) -> anyhow::Result<Opened> {
    let slot = Slot::take(app)?;
    let config = source_config(launch, dsn, slot.dir())?;
    let pins = fabric::SplitPins::default();
    slot.open(app, config, pins, memory.memo_bytes).await
}

fn is_postgres(source: &str) -> bool {
    source.starts_with("postgres://") || source.starts_with("postgresql://")
}

/// The operator-visible name of a source. Never the connection string.
fn source_name(source: &str) -> String {
    if is_postgres(source) {
        return "postgres".to_owned();
    }
    Path::new(source)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "data".to_owned())
}

async fn fresh(app: &App, args: DiscoverArgs) -> anyhow::Result<Exit> {
    // Egress first: a cloud preset without consent is refused before anything is read or
    // resolved (FR-038).
    model::check_egress(app, &args.backend)?;
    let Some(source) = args.source.clone() else {
        return Err(refuse(Exit::Usage, "discover needs a source"));
    };
    let (hardware, plan) = crate::probe::detect().await?;
    let model_key = args
        .model
        .clone()
        .or_else(|| plan.swarm_model.clone())
        .unwrap_or_else(|| "unnamed".to_owned());
    model::check_spend(&args.backend, &model_key)?;
    let config = swarm_config(app, &args, model_key.clone())?;
    let record = if is_postgres(&source) {
        SourceRecord::Postgres
    } else {
        SourceRecord::Files {
            paths: vec![absolute(Path::new(&source))?],
        }
    };
    let launch = Launch {
        schema_version: LAUNCH_SCHEMA,
        name: source_name(&source),
        source: record,
        snapshot: args.snapshot,
        accept_split: args.accept_split,
        accept_writable_role: args.accept_writable_role,
        allow_private_net: args.allow_private_net,
        ca_cert: args.ca_cert.as_deref().map(absolute).transpose()?,
        ontology: args.ontology.as_deref().map(absolute).transpose()?,
        backend: BackendChoice::new(&args.backend, Some(&model_key)),
        routes: Vec::new(),
    };
    if is_postgres(&source) && !args.snapshot {
        app.note(
            "Vault isolation on a live server is `rewriter`: one database holds both sides and the \
             query rewriter separates them. `--snapshot` copies the Discovery side out first for \
             `physical` isolation, and is recommended.",
        );
    }
    let dsn = is_postgres(&source).then_some(source);
    let memory = Memory::default();
    let opened = open_source(app, &launch, dsn, memory).await?;
    let run_id = run_id_of(&config, &opened)?;
    let receipt = execute(
        app,
        run_id,
        config,
        launch,
        Mode::Live {
            hardware: Box::new(hardware),
            plan: Box::new(plan),
        },
        Source::Opened(Box::new(opened)),
        memory,
    )
    .await?;
    finish(app, &receipt)
}

fn absolute(path: &Path) -> anyhow::Result<PathBuf> {
    Ok(std::path::absolute(path)?)
}

async fn resume(app: &App, run: &str) -> anyhow::Result<Exit> {
    let run_id: RunId = run
        .parse()
        .map_err(|_| refuse(Exit::Usage, "not a run ID"))?;
    let launch = Launch::read(&app.run_dir(run_id))?;
    let config = stored_config(app, run_id).await?;
    if config.egress > app.egress {
        return Err(refuse(
            Exit::Policy,
            "the run was started with more egress than this command allows",
        ));
    }
    if let Some(model) = &launch.backend.model {
        model::check_spend(&launch.backend.args()?, model)?;
    }
    let (hardware, plan) = crate::probe::detect().await?;
    let dsn = dsn_for(&launch)?;
    let receipt = execute(
        app,
        run_id,
        config,
        launch,
        Mode::Live {
            hardware: Box::new(hardware),
            plan: Box::new(plan),
        },
        Source::Launch(dsn),
        Memory::default(),
    )
    .await?;
    finish(app, &receipt)
}

pub fn dsn_for(launch: &Launch) -> anyhow::Result<Option<String>> {
    match launch.source {
        SourceRecord::Files { .. } => Ok(None),
        SourceRecord::Postgres => match std::env::var(DSN_VARIABLE) {
            Ok(dsn) => Ok(Some(dsn)),
            Err(_) => Err(refuse(
                Exit::Usage,
                format!("the connection string is never stored: set {DSN_VARIABLE}"),
            )),
        },
    }
}

/// The configuration that the run was created with, from `state.db`.
pub async fn stored_config(app: &App, run_id: RunId) -> anyhow::Result<SwarmConfig> {
    Ok(discovery_record(app, run_id).await?.0)
}

/// The configuration of a discovery and what its store recorded.
async fn discovery_record(
    app: &App,
    run_id: RunId,
) -> anyhow::Result<(SwarmConfig, localrsi_types::store::RunRecord)> {
    if !app.run_dir(run_id).join("state.db").exists() {
        return Err(refuse(Exit::Usage, format!("there is no run {run_id}")));
    }
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let record = stores.runs.run(run_id).await?;
    match &record.run.config {
        RunConfig::Discover { config } => Ok(((**config).clone(), record)),
        _ => Err(refuse(
            Exit::Usage,
            format!("run {run_id} is not a discovery"),
        )),
    }
}

/// `runs/<id>/split.json`: the split the run was sealed with. Every later command seals with it
/// instead of proposing a split again (`11`, C-1).
const SPLIT: &str = "split.json";
const SPLIT_SCHEMA: u32 = 1;

#[derive(Serialize, Deserialize)]
struct StoredSplit {
    schema_version: u32,
    split: VaultSplitSpec,
}

fn write_split(run_dir: &Path, split: &VaultSplitSpec) -> anyhow::Result<()> {
    let stored = StoredSplit {
        schema_version: SPLIT_SCHEMA,
        split: split.clone(),
    };
    write_atomic(&run_dir.join(SPLIT), &serde_json::to_vec_pretty(&stored)?)
}

fn read_split(run_dir: &Path) -> anyhow::Result<Option<VaultSplitSpec>> {
    let path = run_dir.join(SPLIT);
    let text = match std::fs::read(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let stored: StoredSplit = serde_json::from_slice(&text)?;
    localrsi_types::schema::check("split", stored.schema_version, SPLIT_SCHEMA)?;
    Ok(Some(stored.split))
}

/// The split to seal with, chosen before anything is sealed or written.
///
/// A run that was sealed before must meet the same data (its dataset fingerprint) and the same
/// split (its split hash) again. Otherwise rows of its Sealed Vault could be on the Discovery
/// side now, and reach training, drift guards or agents: refused with the policy exit (`11`,
/// C-1). The stored split is used, so a change of ontology file or planner cannot move it.
fn split_for(
    open: &fabric::OpenSource,
    run_dir: &Path,
    config: &SwarmConfig,
    record: &localrsi_types::store::RunRecord,
) -> anyhow::Result<VaultSplitSpec> {
    let Some(sealed) = record.split_hash else {
        return Ok(open.propose_split(config.seed, config.split)?);
    };
    let changed = |why: &str| {
        refuse(
            Exit::Policy,
            format!(
                "the source no longer gives the split this run was sealed with: {why}. Nothing \
                 was sealed again; start a new run on the data as it is now"
            ),
        )
    };
    if record.dataset_fingerprint != Some(open.catalog().dataset_fingerprint) {
        return Err(changed("its data changed since"));
    }
    let split = match read_split(run_dir)? {
        Some(split) => split,
        None => open.propose_split(config.seed, config.split)?,
    };
    if fabric::split_hash(&split)? != sealed {
        return Err(changed("its split differs"));
    }
    Ok(split)
}

/// A sealed discovery, opened again for another command.
pub struct Reopened {
    pub open: fabric::OpenSource,
    /// The split the run was sealed with.
    pub split: VaultSplitSpec,
    /// The data the run was sealed on, which is the data now.
    pub dataset: ContentHash,
}

/// Opens the source of the finished discovery `run_id` again, with the split it was sealed with
/// (`11`, C-1). Partition files go under `files_dir`. Refused with the policy exit when the run
/// was never sealed, or when its data or split changed since; then nothing is written.
pub async fn reopen(
    app: &App,
    run_id: RunId,
    files_dir: &Path,
    deps: fabric::FabricDeps,
) -> anyhow::Result<Reopened> {
    let (_, record) = discovery_record(app, run_id).await?;
    reopen_recorded(app, &record, files_dir, deps).await
}

/// [`reopen`] with the record of the run, for a command that holds its store open already.
pub async fn reopen_recorded(
    app: &App,
    record: &localrsi_types::store::RunRecord,
    files_dir: &Path,
    deps: fabric::FabricDeps,
) -> anyhow::Result<Reopened> {
    let run_id = record.run.run_id;
    let RunConfig::Discover { config } = &record.run.config else {
        return Err(refuse(
            Exit::Usage,
            format!("run {run_id} is not a discovery"),
        ));
    };
    let run_dir = app.run_dir(run_id);
    let launch = Launch::read(&run_dir)?;
    let (Some(dataset), Some(_)) = (record.dataset_fingerprint, record.split_hash) else {
        return Err(refuse(
            Exit::Policy,
            format!("run {run_id} was never sealed, so it has no Discovery side to use"),
        ));
    };
    let source = source_config(&launch, dsn_for(&launch)?, files_dir)?;
    let open = fabric::open(source, deps).await?;
    let split = split_for(&open, &run_dir, config, record)?;
    Ok(Reopened {
        open,
        split,
        dataset,
    })
}

pub enum Mode {
    /// Connect the configured backend.
    Live {
        hardware: Box<HardwareProfile>,
        plan: Box<TierPlan>,
    },
    /// Use these routes. No model is connected. A replay passes the key of the run it replays,
    /// so every prompt and step ID is the recorded one (CP-21).
    Given {
        routes: Vec<Route>,
        meter: Option<Arc<dyn SpendMeter>>,
        nonce_key: Option<[u8; 32]>,
        /// Gets the snapshots of the swarm before it starts. For a harness that watches it.
        observer: Option<oneshot::Sender<Arc<dyn SnapshotSource>>>,
    },
}

pub fn source_config(
    launch: &Launch,
    dsn: Option<String>,
    run_dir: &Path,
) -> anyhow::Result<fabric::SourceConfig> {
    let location = match (&launch.source, dsn) {
        (SourceRecord::Files { paths }, _) => fabric::SourceLocation::Files(paths.clone()),
        (SourceRecord::Postgres, Some(dsn)) => {
            let mut parsed = fabric::Dsn::parse(dsn)?;
            if launch.allow_private_net {
                parsed = parsed.allow_private_networks();
            }
            if launch.accept_writable_role {
                parsed = parsed.accept_writable_role();
            }
            if let Some(file) = &launch.ca_cert {
                parsed = parsed.with_ca_certificate(std::fs::read(file)?);
            }
            fabric::SourceLocation::Postgres(parsed)
        }
        (SourceRecord::Postgres, None) => {
            return Err(refuse(
                Exit::Usage,
                "a Postgres run needs its connection string",
            ));
        }
    };
    let ontology_yaml = match &launch.ontology {
        Some(file) => Some(std::fs::read_to_string(file)?),
        None => None,
    };
    Ok(fabric::SourceConfig {
        name: launch.name.clone(),
        location,
        snapshot: launch.snapshot,
        withheld: Vec::new(),
        ontology_yaml,
        run_dir: run_dir.to_owned(),
    })
}

fn isolation_name(isolation: VaultIsolation) -> &'static str {
    match isolation {
        VaultIsolation::Physical => "physical",
        VaultIsolation::DatabaseRole => "database_role",
        VaultIsolation::Rewriter => "rewriter",
    }
}

/// Where [`execute`] gets the source.
pub enum Source {
    /// A new run: opened already, because the data names the run.
    Opened(Box<Opened>),
    /// A run that has a name: opened from its launch record, with the connection string of a
    /// server.
    Launch(Option<String>),
}

/// Connect to Report. Every phase that the store already recorded is skipped, so a resumed run
/// continues where it stopped (CP-11).
pub async fn execute(
    app: &App,
    run_id: RunId,
    config: SwarmConfig,
    mut launch: Launch,
    mode: Mode,
    source: Source,
    memory: Memory,
) -> anyhow::Result<RunReceipt> {
    let project = app.project.clone();
    let run_dir = project.join("runs").join(run_id.to_string());
    app.private_dir(&run_dir)?;
    let clock: Arc<dyn Clock> = app.clock.clone();
    let redactor = app.redactor.clone();
    let verifier: Arc<dyn Verifier> = Arc::new(localrsi_verifier::StandardVerifier);

    let stores = localrsi_swarm::open_sqlite(&project, run_id, clock.clone()).await?;
    let launched = config_hash(&config)?;
    let record = stores
        .runs
        .create_run(&NewRun {
            run_id,
            config: RunConfig::Discover {
                config: Box::new(config.clone()),
            },
            config_hash: launched,
            code_version: env!("CARGO_PKG_VERSION").to_owned(),
        })
        .await?;
    let before_open = memory.own.or_else(|| match &source {
        Source::Opened(opened) => opened.before,
        Source::Launch(_) => Footprint::now(),
    });
    let (open, slot) = match source {
        Source::Opened(opened) => opened.enter(&run_dir, stores.memo.clone()),
        Source::Launch(dsn) => {
            let config = source_config(&launch, dsn, &run_dir)?;
            let deps = opening::deps(app, Some(stores.memo.clone()), memory.memo_bytes)?;
            (fabric::open(config, deps).await?, None)
        }
    };
    let dataset = open.catalog().dataset_fingerprint;
    let asked = opening::Asked {
        run_id: opening::run_id(launched, config.seed, 0, open.identity()),
        config_hash: launched,
        dataset,
    };
    if let Some(receipt) = opening::finished(&run_dir, &stores, &record, &asked).await? {
        // Refused if the split in the directory, or that of the source, is not the sealed one.
        split_for(&open, &run_dir, &config, &record)?;
        opening::restore(&run_dir, &receipt)?;
        app.note(format!(
            "run {run_id} is complete; its receipt is unchanged"
        ));
        return Ok(receipt);
    }
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;
    let workers = NonZeroUsize::new(SCOUT_WORKERS).unwrap_or(NonZeroUsize::MIN);
    let crashes = localrsi_swarm::ProgramCrashes::new(&stores, lease.clone());
    let scouts: Arc<dyn SandboxExecutor> = Arc::new(
        WorkerSandbox::new(executable()?, workers)
            .with_redactor(redactor.clone())
            .with_surroundings(config.seed, UnixMillis(0))
            .with_crash_log(Arc::new(RunCrashes(crashes))),
    );
    if record.phase == RunPhase::Connect {
        stores
            .runs
            .advance_phase(&lease, RunPhase::Connect, RunPhase::Seal)
            .await?;
    }
    let split = split_for(&open, &run_dir, &config, &record)?;
    let catalog = open.catalog().clone();
    let sealed = open.seal(split.clone(), false).await?;
    // The copies of the raw source are gone with it.
    drop(slot);
    let report = sealed.report.clone();
    opening::inherit(app, &stores, &sealed).await?;
    // Strongest level first in the ordering.
    if report.isolation > config.min_isolation {
        return Err(refuse(
            Exit::Policy,
            format!(
                "vault isolation `{}` is weaker than `--min-isolation`",
                isolation_name(report.isolation)
            ),
        ));
    }
    let divided = report.discovery_rows + report.vault_rows;
    if divided > 0 && !launch.accept_split {
        let share = report.discovery_rows as f64 / divided as f64;
        if !(0.55..=0.65).contains(&share) {
            return Err(refuse(
                Exit::Policy,
                format!(
                    "the Discovery share is {:.1}%, outside 55% to 65%: check the split or pass \
                     `--accept-split` (FR-020)",
                    share * 100.0
                ),
            ));
        }
    }
    match record.split_hash {
        None => {
            write_split(&run_dir, &split)?;
            stores.runs.seal(&lease, dataset, report.split_hash).await?;
        }
        Some(stored) if stored == report.split_hash => {}
        Some(_) => {
            return Err(refuse(
                Exit::Policy,
                "the source no longer gives the split this run was sealed with",
            ));
        }
    }
    app.note(format!(
        "run {run_id}: vault isolation {}, {} Discovery and {} Vault rows",
        isolation_name(report.isolation),
        report.discovery_rows,
        report.vault_rows
    ));
    let withheld = withheld(&catalog, sealed.discovery.schema());
    if !withheld.is_empty() {
        app.note(format!(
            "withheld from agents: {}. No claim can name them. To study one of them, release it \
             with `clear:` in the ontology file",
            withheld.join(", ")
        ));
    }

    let mut nonce_key = [0u8; 32];
    let mut watched_by = None;
    let (routes, meter, fleet) = match mode {
        Mode::Given {
            routes,
            meter,
            nonce_key: recorded,
            observer,
        } => {
            watched_by = observer;
            match recorded {
                Some(recorded) => nonce_key = recorded,
                None => getrandom::fill(&mut nonce_key)?,
            }
            (routes, meter, localrsi_tui::FleetContext::default())
        }
        Mode::Live { hardware, plan } => {
            getrandom::fill(&mut nonce_key)?;
            let model = launch.backend.model.clone();
            let args = launch.backend.args()?;
            let backends =
                model::connect(app, &args, model.as_deref(), Some(&*hardware), Some(&*plan))
                    .await?;
            let fleet = localrsi_tui::FleetContext {
                hardware: Some(*hardware),
                plan: Some(*plan),
                project: Some(stores.project.clone()),
            };
            (backends.routes, Some(backends.meter), fleet)
        }
    };
    launch.routes = routes
        .iter()
        .map(|route| RouteRecord {
            max_lanes: route.max_lanes,
            cost_milli: route.cost_milli,
            falsify: route.falsify,
            price: route.price,
        })
        .collect();
    launch.write(&run_dir)?;
    // The ticket moves into the gate here. No other value in this function can reach the vault,
    // and nothing is open yet.
    let gate = localrsi_swarm::Gate::new(
        sealed.vault,
        stores.clone(),
        lease.clone(),
        verifier.clone(),
    );
    let (events, observer) = broadcast::channel::<SwarmEvent>(1024);
    let (snapshots, snapshot_source) = localrsi_swarm::snapshot_channel(run_id);
    if let Some(observer) = watched_by {
        let _ = observer.send(Arc::clone(&snapshot_source));
    }
    let (control, commands) = localrsi_swarm::command_channel();
    // A test of this crate that runs in a terminal must not wait for somebody to press a key.
    let live = !cfg!(test) && std::io::stdout().is_terminal() && !app.json;
    // The view follows the run, not only the keyboard. The guard also ends it when this future is
    // dropped.
    let shutdown = app.cancel.child_token();
    let _closed = shutdown.clone().drop_guard();
    let progress = tokio::spawn(progress(events.subscribe(), app.json || live));
    let view = live.then(|| {
        tokio::spawn(localrsi_tui::run_with(
            run_id,
            stores.runs.clone(),
            Some(localrsi_tui::LiveView {
                events: observer,
                snapshots: snapshot_source,
                control,
                shutdown: Box::pin(shutdown.clone().cancelled_owned()),
            }),
            fleet,
        ))
    });
    // Boxed, like every caller of `execute`: the state machine of a run is large.
    let result = Box::pin(localrsi_swarm::discover(
        config,
        localrsi_swarm::SwarmDeps {
            stores,
            lease,
            discovery: sealed.discovery,
            routes,
            meter,
            sandbox: scouts,
            verifier,
            redactor,
            clock,
            host: Arc::new(HostMonitor::new(sealed.data_plane, before_open)),
            nonce_key,
            events,
            snapshots,
            commands,
        },
        gate,
        app.cancel.clone(),
    ))
    .await;
    progress.abort();
    if let Some(view) = view {
        // A finished run stays on the screen until the operator leaves it. One that was cancelled
        // or has failed gives the terminal back, so that its message can be read.
        if result.is_err() {
            shutdown.cancel();
        }
        view.await??;
    }
    match result {
        Ok(receipt) => Ok(receipt),
        Err(localrsi_types::error::SwarmError::Cancelled) => Err(refuse(
            Exit::Failure,
            format!("run {run_id} paused; continue with `localrsi discover --resume {run_id}`"),
        )),
        Err(error) => Err(error.into()),
    }
}

/// Phase changes on stderr, unless the observatory draws the screen.
async fn progress(mut events: broadcast::Receiver<SwarmEvent>, quiet: bool) {
    loop {
        match events.recv().await {
            Ok(event) => {
                if quiet {
                    continue;
                }
                match event.kind {
                    SwarmEventKind::PhaseEntered { phase } => eprintln!("phase {phase:?}"),
                    SwarmEventKind::FinalistsFrozen {
                        finalists, m_run, ..
                    } => eprintln!("frozen {finalists} finalists, M = {m_run}"),
                    _ => {}
                }
            }
            Err(broadcast::error::RecvError::Lagged(_)) => {}
            Err(broadcast::error::RecvError::Closed) => return,
        }
    }
}

pub fn read_receipt(run_dir: &Path) -> anyhow::Result<RunReceipt> {
    let path = run_dir.join("receipt.json");
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("{} is missing", path.display()))?;
    Ok(serde_json::from_str(&text)?)
}

fn finish(app: &App, receipt: &RunReceipt) -> anyhow::Result<Exit> {
    app.emit(receipt)?;
    let run_dir = app.run_dir(receipt.run_id);
    let mut lines = vec![
        format!("Run                {}", receipt.run_id),
        format!("Hypotheses tested  {} (M of this run)", receipt.m_run),
    ];
    if let Some(summary) = &receipt.certification {
        lines.push(format!(
            "Finalists frozen   {}  (prior M on this Vault: {}, look {})",
            summary.finalists, summary.m_prior, summary.look
        ));
        lines.push(format!(
            "Certified          {}  (alpha {} over denominator {})",
            summary.certified,
            summary.alpha_look.get(),
            summary.denominator
        ));
        if let Some(effect) = summary.detectable_effect {
            lines.push(format!(
                "Nothing certified; the Vault had 80% power for a standardized effect of {}",
                effect.get()
            ));
        }
    } else {
        lines.push("Certified          0 (no finalist reached the Vault)".to_owned());
    }
    lines.push(format!("Rejected           {}", receipt.rejected.len()));
    lines.push(format!(
        "Report             {}",
        run_dir.join("report.md").display()
    ));
    app.say(lines.join("\n"));
    Ok(Exit::Success)
}

/// Fields that a replay must reproduce exactly (NFR-029).
#[derive(Debug, Clone, PartialEq, Serialize)]
struct Replayed {
    m_run: u64,
    freeze_hash: Option<ContentHash>,
    split_hash: ContentHash,
    dataset_fingerprint: ContentHash,
    certified: Vec<ContentHash>,
    rejected: Vec<ContentHash>,
    certification: Option<localrsi_types::verify::CertificationSummary>,
}

impl From<&RunReceipt> for Replayed {
    fn from(receipt: &RunReceipt) -> Self {
        Self {
            m_run: receipt.m_run,
            freeze_hash: receipt.freeze_hash,
            split_hash: receipt.split_hash,
            dataset_fingerprint: receipt.dataset_fingerprint,
            certified: receipt.certified.clone(),
            rejected: receipt.rejected.clone(),
            certification: receipt.certification.clone(),
        }
    }
}

#[derive(Serialize)]
pub struct ReplayReport {
    schema_version: u32,
    run_id: RunId,
    pub identical: bool,
    original: Replayed,
    replayed: Replayed,
    model_calls: u64,
}

/// The first record of `transcripts.jsonl` (`08`, section 2.6).
#[derive(Deserialize)]
struct TranscriptHeader {
    record: String,
    nonce_key: ContentHash,
}

/// The run's 32-byte key of INJ-01 markers, from the header.
fn recorded_nonce(transcripts: &Path) -> anyhow::Result<[u8; 32]> {
    use std::io::BufRead as _;
    let file = std::io::BufReader::new(std::fs::File::open(transcripts)?);
    let first = file
        .lines()
        .map_while(Result::ok)
        .find(|line| !line.trim().is_empty())
        .unwrap_or_default();
    match serde_json::from_str::<TranscriptHeader>(&first) {
        Ok(header) if header.record == "header" => Ok(header.nonce_key.0),
        _ => Err(refuse(
            Exit::Usage,
            "transcripts.jsonl does not start with its header",
        )),
    }
}

/// A `step` record of `transcripts.jsonl`, or what other kinds have of it.
#[derive(Deserialize)]
struct TranscriptStep {
    step_id: Option<StepId>,
    spend: Option<MicroUsd>,
}

/// What each step cost. Empty for a run without a priced model, and for one that was recorded
/// before the transcript had it.
fn recorded_spend(transcripts: &Path) -> anyhow::Result<HashMap<StepId, MicroUsd>> {
    use std::io::BufRead as _;
    let mut steps = HashMap::new();
    for line in std::io::BufReader::new(std::fs::File::open(transcripts)?).lines() {
        // The backend of the replay checks every line and says which one is wrong.
        if let Ok(TranscriptStep {
            step_id: Some(step),
            spend: Some(spend),
        }) = serde_json::from_str(&line?)
        {
            steps.insert(step, spend);
        }
    }
    Ok(steps)
}

/// FR-096: the whole run again from `transcripts.jsonl`, with no model call. It runs in a
/// scratch project with a copy of the Vault ledger, so it is the same look and charges nothing.
async fn replay(app: &App, run: &str) -> anyhow::Result<Exit> {
    let run_id: RunId = run
        .parse()
        .map_err(|_| refuse(Exit::Usage, "not a run ID"))?;
    let report = replay_run(app, run_id, Memory::default()).await?;
    app.emit(&report)?;
    if report.identical {
        app.say(format!(
            "Replay of {run_id}: identical (M = {}, {} certified, {} rejected), 0 model calls",
            report.replayed.m_run,
            report.replayed.certified.len(),
            report.replayed.rejected.len()
        ));
        Ok(Exit::Success)
    } else {
        Err(refuse(
            Exit::Failure,
            format!("replay of {run_id} differs from the recorded run; see replay.json"),
        ))
    }
}

/// Replays `run_id` and writes `replay.json` next to its receipt. Prints nothing.
pub async fn replay_run(app: &App, run_id: RunId, memory: Memory) -> anyhow::Result<ReplayReport> {
    let run_dir = app.run_dir(run_id);
    let original = read_receipt(&run_dir)?;
    let launch = Launch::read(&run_dir)?;
    let transcripts = run_dir.join("transcripts.jsonl");
    if !transcripts.exists() {
        return Err(refuse(Exit::Usage, "the run has no transcripts.jsonl"));
    }
    let config = match &original.config {
        RunConfig::Discover { config } => (**config).clone(),
        _ => return Err(refuse(Exit::Usage, "the run is not a discovery")),
    };
    let scratch = app.project.join("replays").join(run_id.to_string());
    if scratch.exists() {
        std::fs::remove_dir_all(&scratch)?;
    }
    app.private_dir(&scratch)?;
    localrsi_swarm::copy_vault_ledger(&app.project, &scratch).await?;
    let nonce_key = recorded_nonce(&transcripts)?;
    let recorded = localrsi_inference::replay(&transcripts)?;
    let descriptor: ModelDescriptor = original
        .model
        .clone()
        .ok_or_else(|| refuse(Exit::Usage, "the receipt names no model"))?;
    let known = descriptor.price;
    let spend = recorded_spend(&transcripts)?;
    let metered = !spend.is_empty();
    let spend = Arc::new(RecordedSpend::new(spend));
    let backend: Arc<dyn localrsi_types::inference::InferenceBackend> = Arc::new(Recorded::new(
        descriptor,
        recorded,
        app.redactor.clone(),
        spend.clone(),
    ));
    let routes = if launch.routes.is_empty() {
        vec![RouteRecord {
            max_lanes: 16,
            cost_milli: 1_000,
            falsify: true,
            price: None,
        }]
    } else {
        launch.routes.clone()
    };
    let routes = routes
        .into_iter()
        .map(|route| Route {
            backend: backend.clone(),
            adapter: None,
            max_lanes: route.max_lanes,
            cost_milli: route.cost_milli,
            falsify: route.falsify,
            // The run went through with it, so it was known.
            price: route.price.or(Some(known)),
        })
        .collect();
    let scratch_app = App {
        seed: config.seed,
        json: app.json,
        project: scratch.clone(),
        egress: EgressClass::None,
        config: None,
        cancel: app.cancel.clone(),
        clock: app.clock.clone(),
        redactor: app.redactor.clone(),
    };
    let dsn = dsn_for(&launch)?;
    let mut replay_launch = launch.clone();
    replay_launch.backend.provider = "local".to_owned();
    let receipt = execute(
        &scratch_app,
        run_id,
        config,
        replay_launch,
        Mode::Given {
            routes,
            meter: metered.then_some(spend as Arc<dyn SpendMeter>),
            nonce_key: Some(nonce_key),
            observer: None,
        },
        Source::Launch(dsn),
        memory,
    )
    .await?;
    let report = ReplayReport {
        schema_version: 1,
        run_id,
        identical: Replayed::from(&original) == Replayed::from(&receipt),
        original: Replayed::from(&original),
        replayed: Replayed::from(&receipt),
        model_calls: 0,
    };
    write_atomic(
        &run_dir.join("replay.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

/// `localrsi tui [run_id]`: the newest run when none is named.
pub async fn tui(app: &App, run: Option<String>) -> anyhow::Result<Exit> {
    let run_id: RunId = match run {
        Some(run) => run
            .parse()
            .map_err(|_| refuse(Exit::Usage, "not a run ID"))?,
        None => newest_run(&app.runs_dir())?,
    };
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone())
        .await
        .map_err(|error| match error {
            localrsi_types::error::StoreError::LeaseHeld { .. } => refuse(
                Exit::Policy,
                "another process owns this run; its own observatory shows it live",
            ),
            other => other.into(),
        })?;
    let (hardware, plan) = crate::probe::detect().await?;
    let fleet = localrsi_tui::FleetContext {
        hardware: Some(hardware),
        plan: Some(plan),
        project: Some(stores.project.clone()),
    };
    localrsi_tui::run_with(run_id, stores.runs.clone(), None, fleet).await?;
    Ok(Exit::Success)
}

/// Columns of visible tables that agents do not see: personal data, what the ontology file
/// withholds, and under a split by time whatever changes after its row was made (VLT-05). For the
/// operator only. An agent cannot tell them from columns that do not exist (SQL-35).
fn withheld(catalog: &SchemaCatalog, visible: &VisibleSchema) -> Vec<String> {
    let mut names = Vec::new();
    for table in &catalog.tables {
        let Some(seen) = visible.tables.iter().find(|t| t.table == table.table) else {
            continue;
        };
        for column in &table.columns {
            if !seen.columns.iter().any(|c| c.name == column.name) {
                names.push(format!("{}.{}", table.table, column.name));
            }
        }
    }
    names
}

pub fn newest_run(runs: &Path) -> anyhow::Result<RunId> {
    let mut newest: Option<(std::time::SystemTime, RunId)> = None;
    for entry in std::fs::read_dir(runs).map_err(|_| refuse(Exit::Usage, "there is no run yet"))? {
        let entry = entry?;
        let Ok(run) = entry.file_name().to_string_lossy().parse::<RunId>() else {
            continue;
        };
        let modified = entry.metadata()?.modified()?;
        if newest.is_none_or(|(time, _)| modified > time) {
            newest = Some((modified, run));
        }
    }
    newest
        .map(|(_, run)| run)
        .ok_or_else(|| refuse(Exit::Usage, "there is no run yet"))
}
