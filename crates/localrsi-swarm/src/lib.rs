//! Scheduler, stores, archive, vault gate, program compiler and runner.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{path::Path, sync::Arc};

use async_trait::async_trait;
use localrsi_sql_vault::VaultTicket;
use localrsi_types::{
    control::*,
    data::*,
    error::*,
    hardware::HostPort,
    id::RunId,
    inference::{InferenceBackend, LoraAdapterRef},
    num::MicroUsd,
    program::*,
    redact::Redactor,
    sandbox::SandboxExecutor,
    schema,
    store::*,
    swarm::*,
    time::*,
    verify::*,
};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;

mod core;
#[doc(hidden)]
pub mod link_check;
#[doc(hidden)]
pub mod soak;
#[doc(hidden)]
pub mod store;

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

/// Every durable store of one run.
#[derive(Clone)]
pub struct Stores {
    pub runs: Arc<dyn RunStore>,
    pub vault_ledger: Arc<dyn VaultLedger>,
    pub memo: Arc<dyn MemoStore>,
    pub predictions: Arc<dyn PredictionLedger>,
    pub project: Arc<dyn ProjectStore>,
}

/// Opens `runs/<run_id>/state.db`, `vault-ledger.db`, `memo.db` and `project.db` below
/// `project_dir`, running migrations and taking the file lock on the run.
pub async fn open_sqlite(
    project_dir: &Path,
    run_id: RunId,
    _clock: Arc<dyn Clock>,
) -> Result<Stores, StoreError> {
    let databases = Arc::new(store::sqlite::Databases::open(project_dir, run_id).await?);
    Ok(Stores {
        runs: databases.clone(),
        vault_ledger: databases.clone(),
        memo: databases.clone(),
        predictions: databases.clone(),
        project: databases,
    })
}

/// Implements [`VaultGate`]. The only owner of the vault.
pub struct Gate {
    _ticket: Box<dyn VaultTicket>,
    _stores: Stores,
    _lease: Lease,
    _verifier: Arc<dyn Verifier>,
}

impl Gate {
    /// Opens nothing. The vault is opened inside `certify` and `compare`, after the charge.
    #[must_use]
    pub fn new(
        ticket: Box<dyn VaultTicket>,
        stores: Stores,
        lease: Lease,
        verifier: Arc<dyn Verifier>,
    ) -> Self {
        Self {
            _ticket: ticket,
            _stores: stores,
            _lease: lease,
            _verifier: verifier,
        }
    }
}

#[async_trait]
impl VaultGate for Gate {
    async fn certify(&self, _frozen: &FrozenFinalists) -> Result<Certification, SwarmError> {
        Err(todo("Gate::certify").into())
    }

    async fn compare(
        &self,
        _frozen: &FrozenComparison,
        _candidate: &dyn Predictor,
        _baseline: &dyn Predictor,
    ) -> Result<PairedComparison, SwarmError> {
        Err(todo("Gate::compare").into())
    }
}

/// One place that can generate text.
pub struct Route {
    pub backend: Arc<dyn InferenceBackend>,
    pub adapter: Option<LoraAdapterRef>,
    /// Upper bound: `min(TierPlan::slots, measured knee)`, or the worker's lanes.
    pub max_lanes: u32,
    /// Relative cost of a decoded token, in thousandths, from the probe receipt (CP-63).
    pub cost_milli: u32,
    /// `false` keeps Skeptics off this route.
    pub falsify: bool,
}

pub struct SwarmDeps {
    pub stores: Stores,
    pub lease: Lease,
    pub discovery: DiscoveryHandle,
    /// 1 to 8, in a fixed order.
    pub routes: Vec<Route>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub verifier: Arc<dyn Verifier>,
    pub redactor: Arc<dyn Redactor>,
    pub clock: Arc<dyn Clock>,
    pub host: Arc<dyn HostPort>,
    /// 32 bytes from the operating system. Used when the run is created, then read from the log.
    pub nonce_key: [u8; 32],
    pub events: broadcast::Sender<SwarmEvent>,
    pub snapshots: SnapshotWriter,
    pub commands: CommandInbox,
}

/// Both halves are created by the composition root.
pub fn snapshot_channel(run_id: RunId) -> (SnapshotWriter, Arc<dyn SnapshotSource>) {
    let (sender, receiver) = watch::channel(Arc::new(SwarmSnapshot {
        schema_version: schema::SWARM_SNAPSHOT,
        run_id,
        seq: 0,
        at: UnixMillis(0),
        phase: RunPhase::Connect,
        status: RunStatus::Running,
        epoch: 0,
        m_run: 0,
        candidates: 0,
        survived: 0,
        refuted: 0,
        near_rejections: 0,
        tokens: 0,
        spend: MicroUsd(0),
        diversity_milli: 0,
        governed_bytes: 0,
        memory: MemoryLevel::Normal,
        islands: vec![],
        routes: vec![],
        pools: PoolView::default(),
        agents: vec![],
    }));
    (
        SnapshotWriter { sender },
        Arc::new(LatestSnapshot(receiver)),
    )
}

/// The 32 control places of the coordinator's ingress leave 16 for the operator (`08`, 7.2).
const COMMAND_CAPACITY: usize = 16;

pub fn command_channel() -> (Arc<dyn ControlPort>, CommandInbox) {
    let (sender, receiver) = mpsc::channel(COMMAND_CAPACITY);
    (
        Arc::new(CommandSender(sender)),
        CommandInbox {
            _receiver: receiver,
        },
    )
}

pub struct SnapshotWriter {
    sender: watch::Sender<Arc<SwarmSnapshot>>,
}

impl SnapshotWriter {
    /// Readers keep the snapshot they have; the next `latest` returns the new one.
    pub(crate) fn update(&self, change: impl FnOnce(&mut SwarmSnapshot)) {
        self.sender
            .send_modify(|snapshot| change(Arc::make_mut(snapshot)));
    }
}

struct LatestSnapshot(watch::Receiver<Arc<SwarmSnapshot>>);

impl SnapshotSource for LatestSnapshot {
    /// The borrow ends inside this function, so a slow reader cannot block the writer (CP-115).
    fn latest(&self) -> Arc<SwarmSnapshot> {
        Arc::clone(&self.0.borrow())
    }
}

type PendingCommand = (CommandEnvelope, oneshot::Sender<CommandAck>);

pub struct CommandInbox {
    _receiver: mpsc::Receiver<PendingCommand>,
}

struct CommandSender(mpsc::Sender<PendingCommand>);

#[async_trait]
impl ControlPort for CommandSender {
    async fn submit(&self, envelope: CommandEnvelope) -> CommandAck {
        const BUSY: CommandAck = CommandAck::Refused {
            reason: CommandRefusal::Busy,
        };
        let (answer, answered) = oneshot::channel();
        if self.0.try_send((envelope, answer)).is_err() {
            return BUSY;
        }
        answered.await.unwrap_or(BUSY)
    }
}

/// Phases `Profile` to `Report`. Resumes from the stored phase. `gate` is dropped unused if the
/// run ends early, and is not reachable from any agent task.
pub async fn discover(
    _config: SwarmConfig,
    _deps: SwarmDeps,
    _gate: Gate,
    _cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    Err(todo("swarm::discover").into())
}

/// Fails unless the certificate's verdict is `Certified`.
pub fn compile_program(
    _candidate: &HypothesisCandidate,
    _certificate: &VaultCertificate,
    _receipt: &RunReceipt,
) -> Result<CompiledProgram, ProgramError> {
    Err(todo("swarm::compile_program").into())
}

pub struct ProgramDeps {
    /// Scope `Production`.
    pub source: Arc<dyn DataSource>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub verifier: Arc<dyn Verifier>,
    pub predictions: Arc<dyn PredictionLedger>,
    pub clock: Arc<dyn Clock>,
}

pub struct ProgramRun {
    /// Actions of the rules that fired, in node order.
    pub fired: Vec<String>,
    pub prediction: Option<PredictionRecord>,
    /// After scoring everything that was due.
    pub calibration: CalibrationSummary,
}

/// Checks schema drift, scores due predictions, executes the graph, records a new prediction.
pub async fn run_program(
    _program: &CompiledProgram,
    _as_of: UnixMillis,
    _deps: &ProgramDeps,
) -> Result<ProgramRun, SwarmError> {
    Err(todo("swarm::run_program").into())
}

/// `watch`: `run_program` on a cron schedule until cancelled. A missed run executes once on
/// wake, and an overlapping run is skipped and logged (FR-088). `time_zone` is an IANA name.
pub async fn watch(
    _program: CompiledProgram,
    _cron: &str,
    _time_zone: &str,
    _deps: ProgramDeps,
    _project: Arc<dyn ProjectStore>,
    _cancel: CancellationToken,
) -> Result<(), SwarmError> {
    Err(todo("swarm::watch").into())
}
