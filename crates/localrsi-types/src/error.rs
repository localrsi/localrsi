//! Error taxonomy. One enum per capability, one retry classification for all of them.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    id::{ContentHash, HypothesisId, RunId, StepId},
    inference::EgressClass,
    redact::Redacted,
};

/// Type-erased lower-level cause. Implementations must redact it before wrapping.
pub type Cause = Box<dyn std::error::Error + Send + Sync + 'static>;

/// What the scheduler does with a failure. The only thing callers may branch retries on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorClass {
    /// Retry with backoff, up to the step attempt limit.
    Transient,
    /// Same input will fail again. Record the failure and move on.
    Permanent,
    /// Policy violation. Record it, never retry, never relax the policy.
    Security,
    /// A budget is exhausted. Pause the run.
    Budget,
    /// Cooperative cancellation or deadline expiry.
    Cancelled,
}

/// Serializable form used in receipts, events and wire messages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorReport {
    pub schema_version: u32,
    pub class: ErrorClass,
    /// Stable snake_case identifier of the error variant, e.g. `sql_guard.not_read_only`.
    pub code: String,
    pub message: Redacted<String>,
}

/// A body that a later wave writes. Every capability error carries it, always `Permanent`, so a
/// stub can never pass for a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum LocalRsiError {
    #[error("`{feature}` is not implemented in this build")]
    NotImplemented { feature: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum NumError {
    #[error("number is NaN or infinite")]
    NonFinite,
    #[error("number is outside [0, 1]")]
    OutOfUnitRange,
    #[error("p-value is exactly zero; supply log10(p) instead")]
    ZeroPValue,
    #[error("p and log10_p disagree")]
    InconsistentPValue,
    #[error("not an exact decimal within 38 digits")]
    BadDecimal,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IdError {
    #[error("expected {expected} hex characters, found {found}")]
    Length { expected: usize, found: usize },
    #[error("identifier must be lowercase hexadecimal")]
    NotLowerHex,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{document}: schema_version {found} is not supported (this build reads 1..={current})")]
pub struct SchemaError {
    pub document: &'static str,
    pub found: u32,
    pub current: u32,
}

/// Spec `04` §2.9 rejection codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlRejection {
    ParseError,
    MultiStatement,
    NotAQuery,
    DataModifying,
    TableCommand,
    SelectInto,
    SelectClause,
    QueryClause,
    Lock,
    ByName,
    LimitNotLiteral,
    RecursiveCteNeedsColumns,
    TableSample,
    TableFunction,
    TableClause,
    JoinKind,
    NaturalJoin,
    NestedAlias,
    DerivedNeedsAlias,
    DuplicateAlias,
    TooManyAliasColumns,
    ForbiddenSchema,
    UnknownRelation,
    UnknownColumn,
    WholeRow,
    ForbiddenFunction,
    FunctionSyntax,
    Operator,
    CastType,
    LiteralKind,
    ExprKind,
    IdentQuote,
    IdentLength,
    TooLong,
    Depth,
    RoundTripMismatch,
}

/// The SQL guard refused a query. The database was not contacted.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[error("query rejected: {code:?}{}", .name.as_ref().map(|n| format!(" `{n}`")).unwrap_or_default())]
pub struct SqlGuardError {
    pub code: SqlRejection,
    /// The offending name exactly as the author wrote it. Never a suggestion, so a withheld
    /// column and a missing column give the same error (SQL-35).
    pub name: Option<String>,
}

#[derive(Debug, Error)]
pub enum DataError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Guard(#[from] SqlGuardError),
    #[error("cannot reach data source: {reason}")]
    Connect { reason: Redacted<String> },
    #[error("connection role is not acceptable: {reason}")]
    Role { reason: Redacted<String> },
    /// Database error text can quote a vault value, so only its class is kept (FR-022, SQL-60).
    #[error("query failed: {kind:?}")]
    Execute { kind: QueryFailure },
    #[error("query exceeded its {timeout_ms} ms deadline")]
    Timeout { timeout_ms: u64 },
    #[error("query exceeded its {limit_bytes} byte result limit")]
    ResultTooLarge { limit_bytes: u64 },
    #[error("vault split is unusable: {reason}")]
    Split { reason: String },
    #[error("vault isolation level is below what the run requires")]
    IsolationTooWeak,
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
}

/// Spec `04` §2.8 classes, mapped from SQLSTATE or a DataFusion error variant. Message, detail,
/// hint and context are dropped at the driver boundary and never stored (SQL-60).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryFailure {
    DivisionByZero,
    NumericOverflow,
    InvalidCast,
    TypeMismatch,
    ResourceLimit,
    SourceUnavailable,
    /// The server refused a write, so the AST layer failed. Stop the run.
    WriteAttempt,
    EngineRejected,
}

#[derive(Debug, Error)]
pub enum RedactError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("input is not valid JSON at byte {offset}")]
    InvalidJson { offset: u64 },
    #[error("stream was already finished")]
    Finished,
}

/// Spec `04` §7.4 outcomes.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("transform does not parse: {message}")]
    Syntax { message: Redacted<String> },
    #[error("transform raised {exception}: {message}")]
    Runtime {
        exception: String,
        message: Redacted<String>,
    },
    #[error("transform exceeded its {limit:?} limit")]
    Limit { limit: SandboxLimitKind },
    #[error("transform tried to call the host: {name}")]
    HostCallDenied { name: String },
    #[error("transform output does not match its declared schema: {reason}")]
    OutputMismatch { reason: String },
    #[error("transform gave different output on its second run")]
    NonDeterministic,
    #[error("sandbox worker crashed")]
    WorkerCrashed,
    #[error("transform crashed its worker twice and is blocked for this run")]
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxLimitKind {
    Cpu,
    /// The parent killed the worker at `SandboxLimits::wall_ms`.
    Wall,
    Memory,
    Recursion,
    Source,
    Input,
    Output,
}

#[derive(Debug, Error)]
pub enum VerifyError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Num(#[from] NumError),
    #[error("insufficient data for {test}: need {needed}, have {found}")]
    InsufficientData {
        test: String,
        needed: u64,
        found: u64,
    },
    /// Both groups are constant but differ (spec `05` ST-11).
    #[error("test is undefined: both groups have zero variance")]
    DegenerateVariance,
    /// Rows repeat entities; aggregate per entity first (ST-21).
    #[error("rows are not independent: {rows_per_entity:.2} rows per entity")]
    PseudoReplication { rows_per_entity: f64 },
    /// The claim's declared lineage disagrees with what its SQL measures, or the SQL gives a
    /// column a role that would make the test circular or adaptive (P2-C1, P2-H2, P2-H5).
    #[error("the claim does not match its SQL: {reason}")]
    ClaimRoles { reason: String },
    #[error("evidence `{key}` required by the plan is missing")]
    MissingEvidence { key: String },
    #[error("evidence for {hypothesis} does not match its plan hash")]
    EvidenceMismatch { hypothesis: HypothesisId },
    #[error("attribution is undefined: division by zero for `{driver}`")]
    UndefinedAttribution { driver: String },
    #[error("problem exceeds the size limit: {reason}")]
    TooLarge { reason: String },
    #[error("solver failed: {0}")]
    Solver(#[source] Cause),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
}

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("backend is unreachable: {0}")]
    Connect(#[source] Cause),
    #[error("backend returned HTTP {status}: {message}")]
    Http {
        status: u16,
        message: Redacted<String>,
    },
    #[error("endpoint needs egress class {needed:?}, run allows {allowed:?}")]
    EgressDenied {
        needed: EgressClass,
        allowed: EgressClass,
    },
    #[error("backend is saturated; retry after {retry_after_ms} ms")]
    Saturated { retry_after_ms: u64 },
    #[error("request needs {needed} context tokens, model has {available}")]
    ContextOverflow { needed: u32, available: u32 },
    #[error("backend does not support {capability}")]
    Unsupported { capability: String },
    #[error("malformed backend stream: {reason}")]
    Protocol { reason: String },
    #[error("adapter {adapter} is not loadable: {reason}")]
    Adapter {
        adapter: ContentHash,
        reason: String,
    },
    #[error("deadline expired")]
    Deadline,
}

#[derive(Debug, Error)]
pub enum ProbeError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("required hardware fact `{fact}` is unavailable: {reason}")]
    Unavailable { fact: String, reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetResource {
    Spend,
    Tokens,
    Trajectories,
    WallClock,
    DiskSpace,
}

#[derive(Debug, Error)]
pub enum StoreError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("database error: {0}")]
    Backend(#[source] Cause),
    #[error("database is busy")]
    Busy,
    #[error("run {run} is leased by another process")]
    LeaseHeld { run: RunId },
    #[error("lease on run {run} was lost; this process must stop writing")]
    LeaseLost { run: RunId },
    #[error("illegal run state transition {from} -> {to}")]
    IllegalTransition { from: String, to: String },
    #[error("step {step} was replayed with a different result")]
    ReplayMismatch { step: StepId },
    #[error("budget exhausted: {resource:?}")]
    BudgetExhausted { resource: BudgetResource },
    #[error("{entity} not found")]
    NotFound { entity: String },
    #[error(transparent)]
    Schema(#[from] SchemaError),
    #[error("stored document is corrupt: {0}")]
    Corrupt(#[from] serde_json::Error),
}

#[derive(Debug, Error)]
pub enum SidecarError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("sidecar failed to start: {reason}")]
    Spawn { reason: String },
    #[error("sidecar handshake rejected: {reason}")]
    Handshake { reason: String },
    #[error("sidecar protocol violation: {reason}")]
    Protocol { reason: String },
    #[error("sidecar missed its heartbeat deadline")]
    HeartbeatLost,
    #[error("sidecar exceeded its memory ceiling of {limit_bytes} bytes")]
    MemoryCeiling { limit_bytes: u64 },
    #[error("sidecar exited with status {status:?}")]
    Exited { status: Option<i32> },
    #[error("sidecar restart limit reached")]
    CrashLoop,
    #[error("request deadline expired")]
    Deadline,
    #[error("sidecar reported {}: {}", .0.code, .0.message)]
    Remote(ErrorReport),
}

#[derive(Debug, Error)]
pub enum TrainerError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Sidecar(#[from] SidecarError),
    #[error("training does not fit: needs {needed_bytes} bytes, ceiling is {limit_bytes}")]
    DoesNotFit { needed_bytes: u64, limit_bytes: u64 },
    #[error("training diverged at step {step}")]
    Diverged { step: u64 },
    #[error("checkpoint is unusable: {reason}")]
    Checkpoint { reason: String },
    #[error("trainer does not support {capability}")]
    Unsupported { capability: String },
}

#[derive(Debug, Error)]
pub enum ClusterError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("node is unreachable: {0}")]
    Transport(#[source] Cause),
    #[error("node was refused: {reason}")]
    Refused { reason: String },
    #[error("adapter version {version} is stale; current is {current}")]
    StaleAdapter { version: u64, current: u64 },
    #[error("adapter bytes do not match their hash")]
    AdapterCorrupt,
    #[error("join code is invalid, used or expired")]
    JoinCode,
    #[error("Thunderbolt RDMA is not usable: {reason}")]
    RdmaUnavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProgramError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("program graph has a cycle through `{node}`")]
    Cycle { node: String },
    #[error("node `{node}` references unknown input `{input}`")]
    UnknownInput { node: String, input: String },
    #[error("program is not certified for this data source")]
    NotCertified,
    #[error("program hash does not match its body")]
    HashMismatch,
    #[error(transparent)]
    Schema(#[from] SchemaError),
}

/// Umbrella error for orchestration crates (`swarm`, `specialize`, `cli`).
#[derive(Debug, Error)]
pub enum SwarmError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Data(#[from] DataError),
    #[error(transparent)]
    Sandbox(#[from] SandboxError),
    #[error(transparent)]
    Verify(#[from] VerifyError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Trainer(#[from] TrainerError),
    #[error(transparent)]
    Cluster(#[from] ClusterError),
    #[error(transparent)]
    Program(#[from] ProgramError),
    #[error("invalid configuration: {reason}")]
    Config { reason: String },
    #[error("run was cancelled")]
    Cancelled,
}

/// Implemented by every error above that can reach the scheduler.
pub trait Classify {
    fn class(&self) -> ErrorClass;
}

impl Classify for SqlGuardError {
    fn class(&self) -> ErrorClass {
        use SqlRejection as R;
        match self.code {
            R::NotAQuery
            | R::DataModifying
            | R::TableCommand
            | R::SelectInto
            | R::Lock
            | R::MultiStatement
            | R::ForbiddenSchema
            | R::ForbiddenFunction
            | R::RoundTripMismatch => ErrorClass::Security,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for DataError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Guard(inner) => inner.class(),
            Self::Connect { .. }
            | Self::Execute {
                kind: QueryFailure::SourceUnavailable,
            } => ErrorClass::Transient,
            Self::Timeout { .. } => ErrorClass::Cancelled,
            Self::IsolationTooWeak
            | Self::Role { .. }
            | Self::Execute {
                kind: QueryFailure::WriteAttempt,
            } => ErrorClass::Security,
            Self::Execute { .. }
            | Self::ResultTooLarge { .. }
            | Self::Split { .. }
            | Self::Arrow(_)
            | Self::NotImplemented(_) => ErrorClass::Permanent,
        }
    }
}

impl Classify for SandboxError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::HostCallDenied { .. } => ErrorClass::Security,
            // The second crash of the same code returns `Blocked`.
            Self::WorkerCrashed => ErrorClass::Transient,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for VerifyError {
    fn class(&self) -> ErrorClass {
        ErrorClass::Permanent
    }
}

impl Classify for InferenceError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Connect(_) | Self::Saturated { .. } | Self::Protocol { .. } => {
                ErrorClass::Transient
            }
            Self::Http { status, .. } if *status == 429 || *status >= 500 => ErrorClass::Transient,
            Self::Deadline => ErrorClass::Cancelled,
            Self::EgressDenied { .. } => ErrorClass::Security,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for StoreError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Busy => ErrorClass::Transient,
            Self::BudgetExhausted { .. } => ErrorClass::Budget,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for SidecarError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::HeartbeatLost | Self::Exited { .. } => ErrorClass::Transient,
            Self::Handshake { .. } => ErrorClass::Security,
            Self::Deadline => ErrorClass::Cancelled,
            Self::Remote(report) => report.class,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for TrainerError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Sidecar(inner) => inner.class(),
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for ClusterError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Transport(_) | Self::StaleAdapter { .. } | Self::AdapterCorrupt => {
                ErrorClass::Transient
            }
            Self::Refused { .. } | Self::JoinCode => ErrorClass::Security,
            Self::RdmaUnavailable { .. } | Self::NotImplemented(_) => ErrorClass::Permanent,
        }
    }
}

impl Classify for SwarmError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Data(inner) => inner.class(),
            Self::Sandbox(inner) => inner.class(),
            Self::Verify(inner) => inner.class(),
            Self::Inference(inner) => inner.class(),
            Self::Store(inner) => inner.class(),
            Self::Trainer(inner) => inner.class(),
            Self::Cluster(inner) => inner.class(),
            Self::Program(_) | Self::Config { .. } | Self::NotImplemented(_) => {
                ErrorClass::Permanent
            }
            Self::Cancelled => ErrorClass::Cancelled,
        }
    }
}
