//! Scheduler, stores, archive, vault gate, program compiler and runner.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{path::Path, sync::Arc};

use async_trait::async_trait;
pub use gate::Gate;
use localrsi_types::{
    control::*,
    data::*,
    error::*,
    hardware::HostPort,
    id::{ContentHash, RunId, StepId},
    inference::{BackendKind, InferenceBackend, LoraAdapterRef, TokenPrice},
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
pub use program::{complete_program, program_from_yaml, program_to_yaml};
pub use store::control::Grounding;
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;

mod core;
mod discover;
mod frame;
mod gate;
#[doc(hidden)]
pub mod link_check;
mod program;
mod report;
mod runtime;
mod scheduler;
mod search;
#[cfg(test)]
mod sim;
#[doc(hidden)]
pub mod soak;
mod sql;
#[doc(hidden)]
pub mod store;

/// Every durable store of one run.
#[derive(Clone)]
pub struct Stores {
    pub runs: Arc<dyn RunStore>,
    pub vault_ledger: Arc<dyn VaultLedger>,
    pub memo: Arc<dyn MemoStore>,
    pub predictions: Arc<dyn PredictionLedger>,
    pub project: Arc<dyn ProjectStore>,
    /// The coordinator's own view of `runs`.
    control: Arc<dyn store::control::ControlStore>,
}

impl Stores {
    /// How many numbers the report of a run cites, and how many of them have a receipt, before a
    /// sentence is left out for a number without one (FR-056, NFR-021).
    pub async fn grounding(&self, run: RunId) -> Result<Grounding, StoreError> {
        self.control.grounding(run).await
    }

    /// The JSON of the receipt that closed `run`. This is the receipt; the file in the directory of
    /// the run is a copy that anybody can move or change (`11f`, H-1).
    pub async fn closing_receipt(&self, run: RunId) -> Result<Option<String>, StoreError> {
        let stored = self.control.run_receipt(run).await?;
        Ok(stored.map(|receipt| receipt.body_json))
    }

    /// Records in `vault-ledger.db` which lineages an earlier version gave to the data that
    /// `lineage` now names. Their charges then count in `M` and in the looks. No charge is
    /// rewritten. Call it before the Vault Gate charges (VLT-51; `11`, H-2).
    pub async fn inherit_lineages(
        &self,
        lineage: ContentHash,
        former: &[ContentHash],
    ) -> Result<(), StoreError> {
        self.control.inherit_lineages(lineage, former).await
    }

    /// Joins `lineage` to every other lineage in `vault-ledger.db` whose rows `rule` finds to be the
    /// same or cannot tell apart, in both directions, and keeps `sketches` for the ones to come. A
    /// lineage is made of column names, so without this a new column would start `M` and the looks
    /// again (VLT-51, VLT-55; `11f`, H-2). Call it before the Vault Gate charges.
    pub async fn inherit_populations(
        &self,
        lineage: ContentHash,
        sketches: &[Vec<u8>],
        rule: PopulationRule,
    ) -> Result<Inherited, StoreError> {
        let control = &self.control;
        control.inherit_populations(lineage, sketches, rule).await
    }
}

/// What two sketches say about the rows behind them, the strongest last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Population {
    Other,
    /// Nobody can tell. The charges are carried over.
    NotExcluded,
    Same,
}

/// How sketches are compared. Whoever makes them knows.
#[derive(Debug, Clone, Copy)]
pub struct PopulationRule {
    /// Goes into the ledger with every link.
    pub version: u32,
    pub compare: fn(&[u8], &[u8]) -> Population,
}

/// Lineages with other columns whose charges count for this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inherited {
    pub same_rows: u64,
    pub not_excluded: u64,
}

/// Opens `runs/<run_id>/state.db`, `vault-ledger.db`, `memo.db` and `project.db` below
/// `project_dir`, running migrations and taking the file lock on the run.
pub async fn open_sqlite(
    project_dir: &Path,
    run_id: RunId,
    clock: Arc<dyn Clock>,
) -> Result<Stores, StoreError> {
    let databases = store::sqlite::Databases::open(project_dir, run_id).await?;
    let databases = Arc::new(databases.with_clock(clock));
    Ok(Stores {
        runs: databases.clone(),
        vault_ledger: databases.clone(),
        memo: databases.clone(),
        predictions: databases.clone(),
        project: databases.clone(),
        control: databases,
    })
}

pub use store::sqlite::copy_vault_ledger;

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
    /// What a turn is reserved at. `None` takes the price of the descriptor, where 0 on a
    /// `RemoteApi` means that nobody knows it: such a route is refused (`11`, H-3).
    pub price: Option<TokenPrice>,
}

impl Route {
    pub(crate) fn known_price(&self) -> Option<TokenPrice> {
        let model = self.backend.descriptor();
        let stated = model.backend != BackendKind::RemoteApi || !is_free(model.price);
        self.price.or_else(|| stated.then_some(model.price))
    }
}

pub(crate) const fn is_free(price: TokenPrice) -> bool {
    price.prompt.0 == 0 && price.completion.0 == 0
}

/// Counts the real dollars of a run, over all of its routes (ARC-40). The run store records what
/// the meter says, and tells it on a resume.
pub trait SpendMeter: Send + Sync {
    /// Called once, before the first turn: what the run has spent, and what the turns whose end
    /// nobody saw can have cost.
    fn carry_over(&self, spent: MicroUsd);
    /// Called once, before the first turn. From then on every try that a provider may bill has to
    /// be in `attempts` before its request is sent: a retry inside of a router, and a fallback to
    /// another model too (`11f`, H-4).
    fn record_in(&self, attempts: AttemptLedger);
    /// A turn of `step` begins. Returns [`Self::step_cost`], which the meter must not forget from
    /// here to [`Self::settle_step`], however many other steps there are.
    fn open_step(&self, step: StepId) -> MicroUsd;
    /// What `step` has cost in this process, over all tries and models. A turn that broke off
    /// counts with all that was reserved for it.
    fn step_cost(&self, step: StepId) -> MicroUsd;
    /// The cost of `step` is on disk. Nobody asks for it again.
    fn settle_step(&self, step: StepId);
}

/// The durable tries of the model turns of one run, in micro-dollars. A run that is resumed counts
/// the ones whose turn has no end in the log against its cap.
#[derive(Clone)]
pub struct AttemptLedger {
    store: Arc<dyn store::control::ControlStore>,
    lease: Lease,
}

impl AttemptLedger {
    #[must_use]
    pub fn new(stores: &Stores, lease: Lease) -> Self {
        Self {
            store: Arc::clone(&stores.control),
            lease,
        }
    }

    /// Returns the ID of the try once it survives a crash. No other try of the run ever gets it.
    /// After an error nothing may be sent.
    pub async fn reserve(&self, step: StepId, most: MicroUsd) -> Result<u64, StoreError> {
        self.store.reserve_attempt(&self.lease, step, most).await
    }

    /// What the try did cost, and 0 if it was not billed. Without this it counts with `most`.
    pub async fn settle(&self, attempt: u64, cost: MicroUsd) -> Result<(), StoreError> {
        self.store.settle_attempt(&self.lease, attempt, cost).await
    }
}

/// How many worker processes each program of one run has killed. A run that is resumed goes on with
/// the numbers of the process before (FR-032; `11f`, P2-L2).
#[derive(Clone)]
pub struct ProgramCrashes {
    store: Arc<dyn store::control::ControlStore>,
    lease: Lease,
}

impl ProgramCrashes {
    #[must_use]
    pub fn new(stores: &Stores, lease: Lease) -> Self {
        Self {
            store: Arc::clone(&stores.control),
            lease,
        }
    }

    pub async fn of(&self, code: ContentHash) -> Result<u32, StoreError> {
        self.store.crashes(self.lease.run_id, code).await
    }

    /// Adds one, and returns the number with it once it survives a crash of the machine.
    pub async fn add(&self, code: ContentHash) -> Result<u32, StoreError> {
        self.store.count_crash(&self.lease, code).await
    }
}

pub struct SwarmDeps {
    pub stores: Stores,
    pub lease: Lease,
    pub discovery: DiscoveryHandle,
    /// 1 to 8, in a fixed order.
    pub routes: Vec<Route>,
    /// `None` prices the tokens that the server reports, and a turn that broke off with all that
    /// was reserved for it.
    pub meter: Option<Arc<dyn SpendMeter>>,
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
    (Arc::new(CommandSender(sender)), CommandInbox { receiver })
}

pub struct SnapshotWriter {
    sender: watch::Sender<Arc<SwarmSnapshot>>,
}

impl SnapshotWriter {
    /// Without a reader no snapshot is built (CP-114).
    pub(crate) fn is_watched(&self) -> bool {
        self.sender.receiver_count() > 0
    }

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

pub(crate) type PendingCommand = (CommandEnvelope, oneshot::Sender<CommandAck>);

pub struct CommandInbox {
    receiver: mpsc::Receiver<PendingCommand>,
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
    config: SwarmConfig,
    deps: SwarmDeps,
    gate: Gate,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    discover::drive(config, deps.into(), gate, cancel).await
}

/// Fails unless the certificate's verdict is `Certified`. The input types are unknown at this
/// point: see [`complete_program`].
pub fn compile_program(
    candidate: &HypothesisCandidate,
    certificate: &VaultCertificate,
    receipt: &RunReceipt,
) -> Result<CompiledProgram, ProgramError> {
    program::compile(candidate, certificate, receipt)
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
///
/// Schema drift is an error that names the columns. A program that predicts must be in the project
/// (`ProjectStore::put_program`), because its predictions refer to it.
pub async fn run_program(
    program: &CompiledProgram,
    as_of: UnixMillis,
    deps: &ProgramDeps,
) -> Result<ProgramRun, SwarmError> {
    match program::run(program, as_of, &deps.into()).await? {
        program::Executed::Ran(run) => Ok(*run),
        program::Executed::Drifted(reason) => Err(SwarmError::Config { reason }),
    }
}

/// `watch`: `run_program` on a cron schedule until cancelled. A missed run executes once on
/// wake, and an overlapping run is skipped and logged (FR-088). `time_zone` is an IANA name.
pub async fn watch(
    program: CompiledProgram,
    cron: &str,
    time_zone: &str,
    deps: ProgramDeps,
    project: Arc<dyn ProjectStore>,
    cancel: CancellationToken,
) -> Result<(), SwarmError> {
    let watch = program::Watch::new(program, cron, time_zone)?;
    program::watch(watch, &(&deps).into(), &*project, &cancel).await
}
