//! Zero-token Decision Program (`*.localrsi.yaml`) and its prediction ledger.
//!
//! No node type can call a model, so a program that parses is zero-token by construction.

use serde::{Deserialize, Serialize};

use crate::{
    data::{LogicalType, TableRef},
    id::{ContentHash, HypothesisId, PredictionId, ProgramId},
    num::{FiniteF64, UnitF64},
    redact::Redacted,
    sandbox::TransformSpec,
    time::UnixMillis,
    verify::{Direction, SampleShape, StatTest},
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompiledProgram {
    pub schema_version: u32,
    pub program_id: ProgramId,
    pub finding: String,
    pub hypothesis_id: HypothesisId,
    /// Receipt of the run that certified the finding.
    pub source_receipt: ContentHash,
    pub certificate: ContentHash,
    pub body: ProgramBody,
}

/// The hashed part. `program_id = ProgramId::derive([hypothesis_id, of_json(body)])`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramBody {
    pub inputs: Vec<ProgramInput>,
    /// Topologically sorted; ties broken by `id`.
    pub nodes: Vec<ProgramNode>,
    #[serde(default)]
    pub drift: Vec<DriftGuard>,
    pub prediction: Option<PredictionSpec>,
}

/// Population drift check on one numeric column of a node's table (FR-087).
///
/// `psi = sum((new - reference) * ln(new / reference))` over the bins, each share floored at
/// `1e-4`. Above `max_psi` the run is marked `Degraded`; it still executes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriftGuard {
    pub node: String,
    pub column: String,
    /// Upper edges of all bins but the last, ascending. Discovery deciles by default.
    pub edges: Vec<FiniteF64>,
    /// `edges.len() + 1` shares.
    pub reference: Vec<UnitF64>,
    /// 0.2 by default.
    pub max_psi: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramInput {
    pub table: TableRef,
    pub columns: Vec<InputColumn>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputColumn {
    pub name: String,
    pub logical_type: LogicalType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramNode {
    pub id: String,
    #[serde(flatten)]
    pub op: NodeOp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeOp {
    /// Table output. Goes through the SQL guard again on every execution (FR-086).
    Sql { query: Redacted<String> },
    /// Table to table.
    Transform { input: String, spec: TransformSpec },
    /// Table to record `{statistic, p_value, effect, ci_low, ci_high, n}`.
    Stat {
        input: String,
        shape: SampleShape,
        test: StatTest,
        direction: Direction,
    },
    /// Single-row table to record: `intercept + sum(weight * column)`, field `value`.
    Linear {
        input: String,
        intercept: FiniteF64,
        weights: Vec<LinearTerm>,
    },
    /// Record to `{fired: bool}`: true when every comparison holds.
    Rule {
        input: String,
        all: Vec<Comparison>,
        action: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearTerm {
    pub column: String,
    pub weight: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub field: String,
    pub op: CompareOp,
    pub value: FiniteF64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Lt,
    Le,
    Gt,
    Ge,
}

/// What the program predicts and how the outcome is later observed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictionSpec {
    pub target: String,
    /// `Stat` or `Linear` node that supplies the point value.
    pub node: String,
    pub field: String,
    pub horizon_ms: u64,
    /// Returns one row `actual DOUBLE` for `$as_of` and `$resolves_at` (epoch ms), which the
    /// executor substitutes as AST literals.
    pub outcome_query: Redacted<String>,
    /// Split-conformal half-width.
    pub half_width: FiniteF64,
    pub coverage: UnitF64,
    /// `degraded` when coverage over `window` scored predictions is below this.
    pub min_coverage: UnitF64,
    pub window: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramHealth {
    /// Fewer than `window` scored predictions.
    Warming,
    Healthy,
    Degraded,
    /// An input column is missing or changed type (FR-087).
    SchemaDrift,
}

/// One append-only ledger entry, written before its outcome exists.
///
/// `record_hash = of_parts("localrsi.prediction_record.v1", [prev_hash, of_json(draft)])`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionRecord {
    /// Gapless from 1 within a program.
    pub seq: u64,
    pub draft: PredictionDraft,
    /// `record_hash` of `seq - 1`; the program ID padded with zeros for `seq = 1`.
    pub prev_hash: ContentHash,
    pub record_hash: ContentHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionDraft {
    pub schema_version: u32,
    pub prediction_id: PredictionId,
    pub program_id: ProgramId,
    pub as_of: UnixMillis,
    pub resolves_at: UnixMillis,
    pub point: FiniteF64,
    pub lower: FiniteF64,
    pub upper: FiniteF64,
    /// Hash over the query receipts the prediction was computed from.
    pub inputs_hash: ContentHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionOutcome {
    pub prediction_id: PredictionId,
    pub actual: FiniteF64,
    pub covered: bool,
    pub absolute_error: FiniteF64,
    pub scored_at: UnixMillis,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSummary {
    pub program_id: ProgramId,
    pub scored: u64,
    pub pending: u64,
    /// Over the most recent `window` scored predictions.
    pub coverage: Option<UnitF64>,
    pub mean_absolute_error: Option<FiniteF64>,
    pub health: ProgramHealth,
}
