//! Inputs and outputs of the reducer (spec `08`, section 2.5).
//!
//! Events hold hashes and numbers, never text, so a row of `control_log` cannot leak a prompt.
//! Verifier values are floats. They are converted to fixed point here, once, on entry (CP-22).

use std::fmt;

use localrsi_types::{
    control::{BreakerState, CommandAck, CommandActor, ControlCommand},
    error::{ErrorClass, QueryFailure, SandboxLimitKind, SqlRejection, StoreError, SwarmError},
    id::{AgentId, ContentHash, HypothesisId, StepId},
    num::UnitF64,
    swarm::{AgentPhase, HypothesisStatus, RunPhase, RunStatus, StepKind, StopReason},
    time::UnixMillis,
    verify::{CheckId, Direction, Effect as TestEffect, EffectKind, StatTest, TestResult},
};
use serde::{Deserialize, Serialize};

use super::{
    arena::{Archetype, SlotState},
    fsm::Trigger,
    state::RunHeader,
};
use crate::search::blackboard::CardFact;

/// Names one dispatched effect. A completion with another generation or turn is stale (CP-07).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub(crate) struct TurnKey {
    pub(crate) slot: u32,
    pub(crate) generation: u32,
    pub(crate) turn: u32,
}

/// The position in the log and the time are part of the input, so the reducer needs no clock.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stamped {
    pub(crate) lsn: u64,
    pub(crate) at: UnixMillis,
    #[serde(flatten)]
    pub(crate) event: ControlEvent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "body", rename_all = "snake_case")]
pub(crate) enum ControlEvent {
    RunOpened {
        header: Box<RunHeader>,
    },
    Admitted {
        slot: u32,
        agent: AgentId,
        archetype: Archetype,
        island: u8,
        /// Ordinal among all agents of the run. Keys the agent's random streams.
        stream: u32,
    },
    Granted {
        key: TurnKey,
        lane: u16,
        visible_epoch: u32,
    },
    TurnStarted {
        key: TurnKey,
    },
    /// The call of a turn has ended well and its lane is free. Its answer is still being read, which
    /// can take milliseconds for a claim, and [`Self::TurnEnded`] brings it (NFR-011).
    CallEnded {
        key: TurnKey,
        usage: Usage,
        decode_ms: u32,
    },
    TurnEnded {
        key: TurnKey,
        outcome: Box<TurnOutcome>,
    },
    ToolEnded {
        key: TurnKey,
        outcome: Box<ToolOutcome>,
    },
    TimerFired {
        timer: TimerKey,
    },
    /// [`TimerKey::Reaper`] was due and the task of the turn is gone. `lost` is what its tries can
    /// have cost beyond the reservation of the step (`11f`, H-4).
    Reaped {
        key: TurnKey,
        lost: u64,
    },
    Backend {
        route: u8,
        change: BackendChange,
    },
    Host {
        reading: HostReading,
    },
    Operator {
        id: u64,
        actor: CommandActor,
        command: Box<ControlCommand>,
    },
    Stop {
        scope: StopScope,
        reason: StopReason,
    },
    EpochClosed {
        epoch: u32,
        trigger: CloseTrigger,
        inputs: CloseInputs,
    },
    PhaseAdvanced {
        to: RunPhase,
    },
    /// First event of a process that continues an existing log.
    Recovered {
        run_epoch: u64,
        /// What the tries of a turn can have cost whose end nobody saw, by step (`11f`, H-4).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attempts: Vec<(StepId, u64)>,
    },
}

impl ControlEvent {
    /// Column `control_log.kind`.
    pub(crate) const fn kind(&self) -> &'static str {
        match self {
            Self::RunOpened { .. } => "run_opened",
            Self::Admitted { .. } => "admitted",
            Self::Granted { .. } => "granted",
            Self::TurnStarted { .. } => "turn_started",
            Self::CallEnded { .. } => "call_ended",
            Self::TurnEnded { .. } => "turn_ended",
            Self::ToolEnded { .. } => "tool_ended",
            Self::TimerFired { .. } => "timer_fired",
            Self::Reaped { .. } => "reaped",
            Self::Backend { .. } => "backend",
            Self::Host { .. } => "host",
            Self::Operator { .. } => "operator",
            Self::Stop { .. } => "stop",
            Self::EpochClosed { .. } => "epoch_closed",
            Self::PhaseAdvanced { .. } => "phase_advanced",
            Self::Recovered { .. } => "recovered",
        }
    }

    /// CP-15: commits that must survive power loss.
    pub(crate) const fn is_barrier(&self) -> bool {
        matches!(
            self,
            Self::RunOpened { .. } | Self::EpochClosed { .. } | Self::PhaseAdvanced { .. }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct Usage {
    pub(crate) prompt: u32,
    pub(crate) cached: u32,
    pub(crate) completion: u32,
}

impl Usage {
    pub(crate) const fn total(self) -> u64 {
        self.prompt as u64 + self.completion as u64
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TurnOutcome {
    pub(crate) usage: Usage,
    pub(crate) spend: u64,
    /// Blob of the model's message. All zero when there is none.
    pub(crate) output: ContentHash,
    pub(crate) output_bytes: u32,
    /// From the first token to the end. The rest of the turn was prefill.
    pub(crate) decode_ms: u32,
    pub(crate) result: TurnResult,
}

impl TurnOutcome {
    pub(crate) fn failed(class: ErrorClass, fault: Fault, usage: Usage) -> Self {
        Self {
            usage,
            spend: 0,
            output: ContentHash([0; 32]),
            output_bytes: 0,
            decode_ms: 0,
            result: TurnResult::Error {
                class,
                fault,
                retry_after_ms: 0,
            },
        }
    }

    pub(crate) const fn cancelled(usage: Usage, spend: u64) -> Self {
        Self {
            usage,
            spend,
            output: ContentHash([0; 32]),
            output_bytes: 0,
            decode_ms: 0,
            result: TurnResult::Cancelled,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(crate) enum TurnResult {
    Query,
    Transform,
    Claim(ClaimFacts),
    Check {
        /// Index in `FalsifierKind::ALL`.
        falsifier: u8,
    },
    Answer,
    Invalid {
        security: bool,
        /// The guard refused the SQL of a claim, or the action names something that the agent
        /// cannot see. `None` if the text was no valid action.
        cause: Option<SqlRejection>,
    },
    Error {
        class: ErrorClass,
        fault: Fault,
        retry_after_ms: u32,
    },
    Cancelled,
}

/// What a failed model call says about the backend (section 8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Fault {
    /// The backend is fine. The request was at fault.
    Request,
    Connect,
    Stall,
    Deadline,
    Server,
    Stream,
    OutOfMemory,
    RateLimited,
    /// 401, 403 or 400: the route cannot work at all.
    Refused,
}

/// A proposed claim, reduced to keys. Computed from the sealed query's fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ClaimFacts {
    pub(crate) hypothesis: HypothesisId,
    pub(crate) claim_hash: ContentHash,
    pub(crate) sketch: u64,
    pub(crate) coarse: u32,
    pub(crate) entity: u16,
    pub(crate) measure: u16,
    pub(crate) method: Method,
    pub(crate) direction: Direction,
    /// `u` of section 4.2, with the transform term.
    pub(crate) complexity: u16,
    pub(crate) transform: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ToolOutcome {
    /// Blob of the result. The agent sees it once its turn is complete. All zero on an error.
    pub(crate) message: ContentHash,
    pub(crate) message_bytes: u32,
    pub(crate) elapsed_ms: u32,
    /// The memo answered, or an identical query was already running.
    pub(crate) memo: bool,
    /// Recorded, because it depends on load and the agent is told (CP-20a).
    pub(crate) deadline: bool,
    pub(crate) result: ToolResult,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tool", rename_all = "snake_case")]
pub(crate) enum ToolResult {
    Queried {
        sealed: ContentHash,
        /// Groups in the result that the claim does not name (MT-04).
        implicit: u32,
        /// Two tables whose join returned under 1% of the smaller side, and the share in
        /// thousandths.
        dead_join: Option<(u16, u16, u16)>,
        /// The stored `QueryReceipt`.
        receipt: ContentHash,
    },
    Transformed,
    Tested(Evidence),
    Checked {
        /// `None` when the battery did not confirm the proposal (CP-74).
        confirmed: Option<CheckId>,
        card: Option<CardFact>,
        receipt: ContentHash,
    },
    Error {
        class: ErrorClass,
        /// A sandbox worker died. Only this and process death raise `attempt` (CP-121).
        worker_died: bool,
        cause: Cause,
    },
}

/// Why a tool failed, as far as the agent may know: a code, never a text of the database (SQL-60).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Cause {
    #[default]
    Other,
    Sql(SqlRejection),
    Query(QueryFailure),
    ResultTooLarge,
    /// The result does not have the columns of the test.
    Columns,
    TooFewRows,
    NoVariance,
    RepeatedEntities,
    TransformSource,
    TransformFailed,
    TransformLimit(SandboxLimitKind),
    TransformOutput,
}

/// Verdict of one battery, without text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BatteryVerdict {
    #[default]
    Pass,
    NotApplicable,
    Unresolved,
    Reject(CheckId),
}

/// Result of a test and its standard battery, in fixed point.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Evidence {
    /// `-log10(p)` in thousandths.
    pub(crate) log10p_milli: u32,
    /// Q16.16.
    pub(crate) effect_q16: i32,
    /// The unrounded effect band of `03`, in thousandths.
    pub(crate) band_milli: u32,
    /// `p <= 0.05` and the effect reaches `min_effect` in the claimed direction.
    pub(crate) supported: bool,
    pub(crate) battery: [BatteryVerdict; 5],
    pub(crate) card: Option<CardFact>,
    pub(crate) receipt: ContentHash,
}

impl Evidence {
    pub(crate) fn passed(&self) -> bool {
        self.battery
            .iter()
            .all(|line| matches!(line, BatteryVerdict::Pass | BatteryVerdict::NotApplicable))
    }

    pub(crate) fn rejected(&self) -> Option<CheckId> {
        self.battery.iter().find_map(|line| match line {
            BatteryVerdict::Reject(check) => Some(*check),
            _ => None,
        })
    }
}

/// In the order of their tags, so an index sorts like `CellKey::method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub(crate) enum Method {
    ChiSquare,
    FisherExact,
    MannWhitneyU,
    OlsSlope,
    PairedSkill,
    Pearson,
    Permutation,
    Spearman,
    TwoProportionZ,
    WelchT,
}

/// The five analysis families of section 4.1.
pub(crate) const FAMILIES: u8 = 5;

impl Method {
    pub(crate) const ALL: [Self; 10] = [
        Self::ChiSquare,
        Self::FisherExact,
        Self::MannWhitneyU,
        Self::OlsSlope,
        Self::PairedSkill,
        Self::Pearson,
        Self::Permutation,
        Self::Spearman,
        Self::TwoProportionZ,
        Self::WelchT,
    ];

    pub(crate) const fn of(test: &StatTest) -> Self {
        match test {
            StatTest::WelchT => Self::WelchT,
            StatTest::TwoProportionZ => Self::TwoProportionZ,
            StatTest::ChiSquare => Self::ChiSquare,
            StatTest::FisherExact => Self::FisherExact,
            StatTest::MannWhitneyU => Self::MannWhitneyU,
            StatTest::Spearman => Self::Spearman,
            StatTest::Pearson => Self::Pearson,
            StatTest::OlsSlope => Self::OlsSlope,
            StatTest::Permutation { .. } => Self::Permutation,
            StatTest::PairedSkill { .. } => Self::PairedSkill,
        }
    }

    pub(crate) fn from_index(index: u8) -> Option<Self> {
        Self::ALL.get(usize::from(index)).copied()
    }

    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Self::ChiSquare => "chi_square",
            Self::FisherExact => "fisher_exact",
            Self::MannWhitneyU => "mann_whitney_u",
            Self::OlsSlope => "ols_slope",
            Self::PairedSkill => "paired_skill",
            Self::Pearson => "pearson",
            Self::Permutation => "permutation",
            Self::Spearman => "spearman",
            Self::TwoProportionZ => "two_proportion_z",
            Self::WelchT => "welch_t",
        }
    }

    /// 0 group difference, 1 proportion, 2 association, 3 trend, 4 prediction.
    pub(crate) const fn family(self) -> u8 {
        match self {
            Self::WelchT | Self::MannWhitneyU | Self::Permutation => 0,
            Self::TwoProportionZ | Self::FisherExact | Self::ChiSquare => 1,
            Self::Spearman | Self::Pearson => 2,
            Self::OlsSlope => 3,
            Self::PairedSkill => 4,
        }
    }
}

/// Fixed-point view of a test result: `(-log10 p in thousandths, effect Q16.16, band in
/// thousandths)`.
pub(crate) fn digest(result: &TestResult) -> (u32, i32, u32) {
    let log10p = saturate(-result.p.log10_p() * 1000.0, f64::from(u32::MAX)) as u32;
    let effect = result.effect.as_ref();
    let value = effect.map_or(0.0, |effect| effect.value.get() * 65_536.0);
    let q16 = value.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    (log10p, q16, effect.map_or(0, band_milli))
}

/// `CellKey::effect_band` before rounding: `5 |standardized|`, `20 |value|` for effects bounded
/// by 1, `5 |ln value|` for odds ratios.
fn band_milli(effect: &TestEffect) -> u32 {
    let value = effect.value.get();
    let band = match (effect.standardized, effect.kind) {
        (Some(standardized), _) => 5.0 * standardized.get().abs(),
        (None, EffectKind::OddsRatio) if value > 0.0 => 5.0 * value.ln().abs(),
        (None, EffectKind::OddsRatio) => 9.0,
        (None, _) => 20.0 * value.abs(),
    };
    saturate(band * 1000.0, 9_999.0) as u32
}

/// For sorting without floats.
pub(crate) fn millionths(value: UnitF64) -> u32 {
    (value.get() * 1e6) as u32
}

fn saturate(value: f64, limit: f64) -> f64 {
    value.max(0.0).min(limit)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "timer", rename_all = "snake_case")]
pub(crate) enum TimerKey {
    Backoff {
        key: TurnKey,
    },
    WarmExpired {
        key: TurnKey,
    },
    /// `stamp` is the lane's use count, so a late timer cannot free a lane that moved on (CP-25).
    Linger {
        lane: u16,
        stamp: u32,
    },
    /// CP-37: no `TurnEnded` within 2 s of a cancel.
    Reaper {
        key: TurnKey,
    },
    Breaker {
        route: u8,
        opening: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "change", rename_all = "snake_case")]
pub(crate) enum BackendChange {
    /// `InferenceBackend::slots` changed.
    Slots {
        lanes: u32,
    },
    /// Answer to a probe.
    Health {
        ok: bool,
    },
    Restarted,
    /// At least one node has loaded this version (section 9.2).
    AdapterReady {
        version: u64,
        adapter: ContentHash,
    },
}

/// `HostSample`, reduced to what the rules of sections 7.3 and 8.4 compare. `None` is "the
/// platform cannot tell", and the rule is off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct HostReading {
    /// `max(ledger, rss - data_plane)`. `None` keeps the last level.
    pub(crate) governed_bytes: Option<u64>,
    pub(crate) free_disk_bytes: Option<u64>,
    pub(crate) swap_used_bytes: Option<u64>,
    /// 0 nominal, 1 fair, 2 serious, 3 critical.
    pub(crate) thermal: Option<u8>,
    /// Percent, only while on battery.
    pub(crate) battery: Option<u8>,
    /// The clock jumped: the machine slept.
    pub(crate) slept: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub(crate) enum StopScope {
    Run,
    Scouts,
    Island { island: u8 },
    Agent { slot: u32, generation: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CloseTrigger {
    Turns,
    Time,
    Idle,
    Phase,
    Operator,
    Memory,
}

impl CloseTrigger {
    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Self::Turns => "turns",
            Self::Time => "time",
            Self::Idle => "idle",
            Self::Phase => "phase",
            Self::Operator => "operator",
            Self::Memory => "memory",
        }
    }
}

/// The inputs of a close that come from the machine and not from turns (CP-19a). A replay reads
/// them from the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct CloseInputs {
    pub(crate) active_target: u32,
    /// Bit per route.
    pub(crate) routes_up: u8,
    /// Bit per island.
    pub(crate) islands_held: u16,
    /// Arena slots free for Skeptics.
    pub(crate) slots_free: u32,
    /// Skeptics that may be active at once.
    pub(crate) skeptic_places: u32,
    /// Section 8.4: 85% of a budget is used, so Scouts end with their rung.
    pub(crate) ending: bool,
}

/// What the coordinator has to do after an event.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Effect {
    /// Goes into the transaction of the event.
    Record(Record),
    /// The rest is released only after that transaction is durable (CP-11).
    Act(Action),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Record {
    /// The agent row changed. A batch keeps the last one of each agent.
    Agent(Box<AgentRow>),
    /// A message built by the reducer. `position` is its place in the transcript.
    Note {
        agent: AgentId,
        position: u32,
        hash: ContentHash,
        note: Box<super::note::Note>,
    },
    /// A message whose blob arrived with the event.
    Message {
        agent: AgentId,
        position: u32,
        hash: ContentHash,
    },
    OpenStep(Box<StepRow>),
    /// The process died during the step, so its reservation counts as spent, and so does `lost`:
    /// what its tries can have cost beyond that. If the step ends here, `lost` and `tokens` have
    /// what its earlier turns used too.
    ChargeStep {
        step: StepId,
        lost: u64,
        tokens: u64,
    },
    /// A turn that can be billed has failed, and the step waits for its next one. The cost is in
    /// the event, so the tries of the turn need not be known any more.
    TurnFailed {
        step: StepId,
    },
    /// Same step, next attempt after a death (CP-121).
    RetryStep {
        step: StepId,
        spend: u64,
        tokens: u64,
        attempt: u8,
    },
    EndStep(Box<StepEnd>),
    QuarantineStep {
        step: StepId,
    },
    ApplyTurn {
        step: StepId,
        epoch: u32,
    },
    Register {
        hypothesis: HypothesisId,
        claim_hash: ContentHash,
    },
    Implicit {
        sealed: ContentHash,
        count: u32,
    },
    Status {
        hypothesis: HypothesisId,
        status: HypothesisStatus,
        island: u8,
        author: Option<AgentId>,
        parent: Option<HypothesisId>,
    },
    Elite {
        key: u64,
        elite: HypothesisId,
        score: u32,
    },
    Vacate {
        key: u64,
        elite: HypothesisId,
    },
    Refuted {
        hypothesis: HypothesisId,
        check: CheckId,
    },
    Card {
        card: Box<crate::search::blackboard::Card>,
    },
    CardEvicted {
        card: [u8; 16],
        epoch: u32,
    },
    Migrated {
        from: u8,
        to: u8,
        elites: Vec<HypothesisId>,
    },
    Stopped {
        agent: AgentId,
        reason: StopReason,
    },
    Epoch(Box<EpochSummary>),
    Phase {
        from: RunPhase,
        to: RunPhase,
    },
    Run {
        status: RunStatus,
    },
    Breaker {
        route: u8,
        breaker: BreakerState,
        lanes: u32,
    },
    Command {
        id: u64,
        actor: CommandActor,
        command: Box<ControlCommand>,
        ack: CommandAck,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepRow {
    pub(crate) step: StepId,
    pub(crate) agent: AgentId,
    pub(crate) index: u16,
    pub(crate) kind: StepKind,
    pub(crate) input: ContentHash,
    pub(crate) spend: u64,
    pub(crate) tokens: u64,
    pub(crate) visible_epoch: Option<u32>,
    pub(crate) route: u8,
    pub(crate) adapter: Option<ContentHash>,
    pub(crate) adapter_version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepEnd {
    pub(crate) step: StepId,
    pub(crate) kind: StepKind,
    pub(crate) output: Option<ContentHash>,
    /// Set when `output` is `None`.
    pub(crate) error: Option<(ErrorClass, &'static str)>,
    pub(crate) usage: Usage,
    /// What the budget is charged, failed tries of the step included.
    pub(crate) spend: u64,
    pub(crate) tokens: u64,
    pub(crate) deadline: bool,
}

/// Columns of `agents`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AgentRow {
    pub(crate) agent: AgentId,
    pub(crate) archetype: Archetype,
    pub(crate) island: u8,
    pub(crate) rung: u8,
    pub(crate) phase: AgentPhase,
    pub(crate) stop: Option<StopReason>,
    pub(crate) next_step: u16,
    pub(crate) tool_calls: u16,
    pub(crate) tokens: u64,
    pub(crate) target: Option<HypothesisId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EpochSummary {
    pub(crate) epoch: u32,
    pub(crate) lsn: u64,
    pub(crate) trigger: CloseTrigger,
    pub(crate) turns: u32,
    pub(crate) inputs: CloseInputs,
    pub(crate) state_hash: ContentHash,
    pub(crate) search_hash: ContentHash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    /// Build the prompt and call the model.
    Send {
        key: TurnKey,
        lane: u16,
        route: u8,
        step: StepId,
    },
    /// `output` is the blob of the model message that holds the action.
    Query {
        key: TurnKey,
        output: ContentHash,
        claim: Option<HypothesisId>,
    },
    Transform {
        key: TurnKey,
        output: ContentHash,
        claim: Option<HypothesisId>,
    },
    /// Test and standard battery in one effect (CP-70).
    Test {
        key: TurnKey,
        output: ContentHash,
        claim: HypothesisId,
    },
    Check {
        key: TurnKey,
        output: ContentHash,
        target: HypothesisId,
    },
    Cancel {
        key: TurnKey,
    },
    Arm {
        timer: TimerKey,
        at: UnixMillis,
    },
    Probe {
        route: u8,
    },
    Restart {
        route: u8,
    },
    Memory {
        level: localrsi_types::control::MemoryLevel,
    },
    /// After an epoch close (CP-14).
    Checkpoint,
    Diagnostics,
}

/// Why an event was refused. The state is unchanged, except that an illegal event ends its agent
/// (CP-08).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReducerError {
    /// The key matches and no row of the table applies.
    Illegal { state: SlotState, trigger: Trigger },
    /// Not from the coordinator that owns this log.
    OutOfOrder { expected: u64, found: u64 },
    /// The event names something that does not exist, or a phase that is over.
    Invalid { reason: &'static str },
}

impl fmt::Display for ReducerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Illegal { state, trigger } => {
                write!(f, "trigger {trigger:?} is illegal in state {state:?}")
            }
            Self::OutOfOrder { expected, found } => {
                write!(f, "log position {found} arrived, {expected} was expected")
            }
            Self::Invalid { reason } => f.write_str(reason),
        }
    }
}

impl std::error::Error for ReducerError {}

/// `LocalRsiError` has no variant for this, and `StoreError::IllegalTransition` says what it is.
impl From<ReducerError> for SwarmError {
    fn from(error: ReducerError) -> Self {
        let (from, to) = match error {
            ReducerError::Illegal { state, trigger } => {
                (format!("{state:?}"), format!("{trigger:?}"))
            }
            other => ("control log".to_owned(), other.to_string()),
        };
        StoreError::IllegalTransition { from, to }.into()
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::{
        num::{FiniteF64, PValue},
        swarm::method_tag,
    };

    use super::*;

    #[test]
    fn methods_are_sorted_and_agree_with_the_frozen_tags() {
        assert!(Method::ALL.is_sorted_by_key(|method| method.tag()));
        for test in [
            StatTest::WelchT,
            StatTest::TwoProportionZ,
            StatTest::ChiSquare,
            StatTest::FisherExact,
            StatTest::MannWhitneyU,
            StatTest::Spearman,
            StatTest::Pearson,
            StatTest::OlsSlope,
            StatTest::Permutation {
                resamples: 9,
                seed: 1,
            },
            StatTest::PairedSkill {
                resamples: 9,
                seed: 1,
            },
        ] {
            let method = Method::of(&test);
            assert_eq!(method.tag(), method_tag(&test));
            assert_eq!(Method::from_index(method as u8), Some(method));
            assert!(method.family() < FAMILIES);
        }
        assert_eq!(Method::from_index(10), None);
    }

    fn result(log10_p: f64, kind: EffectKind, value: f64, standardized: Option<f64>) -> TestResult {
        let number = |value| FiniteF64::new(value).unwrap();
        TestResult {
            test: StatTest::WelchT,
            direction: Direction::Greater,
            n: 100,
            nulls_dropped: 0,
            statistic: number(3.0),
            df: None,
            p: PValue::from_log10(log10_p).unwrap(),
            effect: Some(TestEffect {
                kind,
                value: number(value),
                ci95_low: number(value),
                ci95_high: number(value),
                relative: None,
                standardized: standardized.map(number),
            }),
            warnings: vec![],
            input_hash: ContentHash([0; 32]),
        }
    }

    #[test]
    fn extreme_results_convert_without_loss_of_order() {
        let (log10p, effect, band) =
            digest(&result(-400.0, EffectKind::MeanDifference, 1.5, Some(-0.5)));
        assert_eq!((log10p, effect, band), (400_000, 98_304, 2_500));
        assert_eq!(
            digest(&result(0.0, EffectKind::RiskDifference, 0.25, None)).2,
            5_000
        );
        assert_eq!(digest(&result(-1.0, EffectKind::OddsRatio, 1.0, None)).2, 0);
        assert_eq!(
            digest(&result(-1.0, EffectKind::OddsRatio, 0.0, None)).2,
            9_000
        );
        let huge = digest(&result(-1e12, EffectKind::Slope, -1e300, None));
        assert_eq!(huge, (u32::MAX, i32::MIN, 9_999));
    }

    /// 256 bytes stay far below the 1,312 places of the ingress times its 128-byte budget,
    /// because outcomes are boxed.
    #[test]
    fn an_event_is_small() {
        assert!(
            size_of::<ControlEvent>() <= 128,
            "{}",
            size_of::<ControlEvent>()
        );
        assert!(size_of::<Action>() <= 128, "{}", size_of::<Action>());
    }
}
