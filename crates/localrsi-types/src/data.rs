//! Data plane: catalog, ontology, vault split, guarded queries.

use std::{fmt, sync::Arc};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::DataError,
    id::{ContentHash, HypothesisId},
    num::UnitF64,
    redact::Redacted,
    time::UnixMillis,
    verify::{EvidenceSet, TestSample},
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TableRef {
    /// `None` means the source's default schema. System schemas are never representable
    /// in a catalog, so a guard lookup for them fails.
    pub schema: Option<String>,
    pub name: String,
}

impl fmt::Display for TableRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.schema {
            Some(schema) => write!(f, "{schema}.{}", self.name),
            None => f.write_str(&self.name),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlDialect {
    DataFusion,
    Postgres,
}

/// Which rows a [`DataSource`] can reach. There is deliberately no `SealedVault` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum AccessScope {
    /// All of Discovery. Given to agents in `discover`.
    Discovery,
    /// Discovery minus inner holdout `fold`. Given to agents while training.
    Fit { fold: u8 },
    /// Inner holdout `fold`. Given to the reward process only.
    InnerHoldout { fold: u8 },
    /// Unfiltered live rows for running an already certified program. Never given to an agent.
    Production,
}

/// How vault rows are kept out of reach, strongest first. Printed in every report and
/// recorded in every certificate (spec `04` VLT-34).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultIsolation {
    /// Separate partition directories (file sources, `--snapshot`).
    Physical,
    /// Live Postgres, fenced rewrite, plus a role whose RLS policy hides vault rows. Reserved:
    /// v0.1 has no way to supply that role, so no source reports it.
    DatabaseRole,
    /// Live Postgres, fenced rewrite only.
    Rewriter,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LogicalType {
    Bool,
    Int,
    Float,
    Decimal { precision: u8, scale: i8 },
    Text,
    Bytes,
    Uuid,
    Date,
    Timestamp { utc: bool },
    Json,
    Other { name: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnAccess {
    Clear,
    /// PII or operator-withheld. Never leaves the data plane.
    Withheld,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnSchema {
    pub name: String,
    pub logical_type: LogicalType,
    pub nullable: bool,
    pub access: ColumnAccess,
    /// Discovery-partition statistics. `None` until profiled.
    pub null_fraction: Option<UnitF64>,
    pub distinct_estimate: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableSchema {
    pub table: TableRef,
    pub columns: Vec<ColumnSchema>,
    pub primary_key: Vec<String>,
    /// Discovery-partition row count.
    pub row_estimate: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchemaCatalog {
    pub schema_version: u32,
    /// Operator-chosen name. Never a DSN.
    pub source_name: String,
    pub dialect: SqlDialect,
    /// Sorted by `TableRef`.
    pub tables: Vec<TableSchema>,
    /// Hash of structure plus file hashes (files) or snapshot id (Postgres).
    pub dataset_fingerprint: ContentHash,
}

/// The part of a catalog a model may see. A withheld column is absent, not marked, so it is
/// indistinguishable from a column that does not exist (spec `04` SQL-35). It carries no
/// dataset fingerprint, cutoff, salt or quarantine count (VLT-41, VLT-44).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibleSchema {
    pub dialect: SqlDialect,
    pub tables: Vec<VisibleTable>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibleTable {
    pub table: TableRef,
    pub columns: Vec<VisibleColumn>,
    pub primary_key: Vec<String>,
    pub discovery_rows: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibleColumn {
    pub name: String,
    pub logical_type: LogicalType,
    pub nullable: bool,
    pub null_fraction: Option<UnitF64>,
    pub distinct_estimate: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cardinality {
    OneToOne,
    ManyToOne,
    ManyToMany,
}

/// Why an inferred fact is believed. Declared constraints have confidence `1.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inference {
    pub confidence: UnitF64,
    pub declared: bool,
    /// E.g. `["name_match", "containment=0.998"]`. Statistics only, never data values. For a
    /// relation, `unique_target` says that the target columns were counted in the whole table and
    /// do not repeat. Without it, or a primary key, no falsifier joins on the relation (P5-A).
    pub evidence: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyEntity {
    pub name: String,
    pub table: TableRef,
    pub key: Vec<String>,
    /// Event-time column, if rows of this entity are events.
    pub event_time: Option<String>,
    pub inference: Inference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasureKind {
    /// Summable across every dimension (amounts, counts).
    Additive,
    /// Must be averaged or recomputed, never summed (rates, prices).
    Intensive,
    /// 0/1 outcome.
    Binary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyMeasure {
    pub table: TableRef,
    pub column: String,
    pub kind: MeasureKind,
    pub inference: Inference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyRelation {
    pub from: TableRef,
    pub from_columns: Vec<String>,
    pub to: TableRef,
    pub to_columns: Vec<String>,
    pub cardinality: Cardinality,
    pub inference: Inference,
}

/// Entities, measures and join paths, inferred or supplied by a reviewed ontology file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyGraph {
    pub schema_version: u32,
    pub catalog_fingerprint: ContentHash,
    pub entities: Vec<OntologyEntity>,
    pub relations: Vec<OntologyRelation>,
    pub measures: Vec<OntologyMeasure>,
}

/// Spec `04` §3.2 table classes. A table without one is invisible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "class", rename_all = "snake_case")]
pub enum TableClass {
    Temporal {
        column: String,
    },
    Entity {
        column: String,
    },
    /// Rows follow the partition of the parent row they reference, at most 4 hops.
    Inherits {
        columns: Vec<String>,
        parent: TableRef,
        parent_columns: Vec<String>,
    },
    /// Reference data visible on both sides, confirmed by the ontology.
    Static {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSplit {
    pub table: TableRef,
    #[serde(flatten)]
    pub class: TableClass,
}

/// One policy per run, for all tables (VLT-02).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum SplitRule {
    /// Discovery: `ts < cutoff - embargo_ms`. Vault: `cutoff <= ts <= upper`.
    Temporal {
        cutoff: UnixMillis,
        upper: UnixMillis,
        embargo_ms: u64,
    },
    /// Discovery: `bucket(key) < 60`. Vault: `bucket(key) >= 60`.
    Entity {
        /// First 32 hex digits of
        /// `blake3::derive_key("localrsi vault split v1", seed_le64 || dataset_fingerprint)`.
        salt: String,
    },
}

/// Percentage of rows or buckets in Discovery. Fixed, not configurable (PRD §7).
pub const DISCOVERY_PERCENT: u8 = 60;

/// The sealed split, fixed before the first model call.
///
/// `bucket(e)` is the first 15 hex digits of `SHA-256(utf8(salt ":" canon(e)))`, read as an
/// integer, mod 100. In Rust: `(u64::from_be_bytes(h[0..8]) >> 4) % 100`. `canon` is spec `04`
/// VLT-04. Rows with an unusable key, in the embargo gap or after `upper` are quarantined.
///
/// `split_hash = of_json("localrsi.split.v1", spec)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultSplitSpec {
    pub schema_version: u32,
    pub seed: u64,
    pub rule: SplitRule,
    /// Sorted by `TableRef`, one entry per visible table.
    pub tables: Vec<TableSplit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultSplitReport {
    pub split_hash: ContentHash,
    /// Schema, split policy, salt, and content hash or boundaries (VLT-51).
    pub vault_fingerprint: ContentHash,
    /// Dataset identity that does not change with the seed, the cutoff or any name that the
    /// operator chose: the column names of every table (VLT-51).
    pub lineage: ContentHash,
    pub isolation: VaultIsolation,
    pub discovery_rows: u64,
    pub vault_rows: u64,
    pub quarantined_rows: u64,
}

/// Discovery split again for training, so that the reward has a holdout that is not the vault
/// (spec `05` §9.6). Compiled into a `SealPolicy` next to the [`VaultSplitSpec`].
///
/// `inner_hash = of_json("localrsi.inner_split.v1", split)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InnerSplit {
    pub schema_version: u32,
    pub split_hash: ContentHash,
    /// Four folds. Epoch `k` (from 0) uses fold `k % 4`.
    pub folds: Vec<InnerFold>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum InnerFold {
    /// Holdout: `low <= bucket < high`. Fit: every other Discovery bucket.
    Entity { low: u8, high: u8 },
    /// Forward chaining. Fit: `ts < fit_before`. Holdout: `from <= ts < until`.
    Temporal {
        fit_before: UnixMillis,
        from: UnixMillis,
        until: UnixMillis,
    },
}

/// Which rows the rewriter must confine a query to.
///
/// A dataset has two sides that never change: `Discovery` (60%) and `SealedVault` (40%).
/// Training divides Discovery again, per fold, into `Fit` and `InnerHoldout`, so the model is
/// `Discovery / InnerHoldout / SealedVault`. `discover` uses only the two outer sides.
/// `r_vault` is computed on `InnerHoldout` and never on `SealedVault` (FR-074).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "side", rename_all = "snake_case")]
pub enum Partition {
    Discovery,
    /// Discovery minus inner holdout `fold`. 45% of all rows under an entity split.
    Fit {
        fold: u8,
    },
    /// A quarter of Discovery. 15% of all rows under an entity split.
    InnerHoldout {
        fold: u8,
    },
    /// Read only through `SealedVault` in `localrsi-sql-vault`, once per freeze.
    SealedVault,
    /// No split predicate. Used only for [`AccessScope::Production`].
    Unfiltered,
}

/// Public description of one sealed query. The executable form is `SealedSql` in
/// `localrsi-sql-vault`, which has private fields and a single constructor. Holding this
/// struct grants nothing: no API executes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultRewriteResult {
    pub schema_version: u32,
    pub partition: Partition,
    /// Contains the split predicate. Operator receipts only; never shown to a model (SQL-62).
    pub rewritten_sql: String,
    /// `of_parts("localrsi.sealed_sql.v1", [rewritten_sql])`.
    pub sealed_hash: ContentHash,
    /// `of_parts("localrsi.memo.v1", [rewritten_sql, dataset_fingerprint, partition_tag,
    /// policy_id, allowlist_version_le, max_rows_le])` (VLT-42).
    pub memo_key: ContentHash,
    /// Identifies the compiled split, masks and allowlist.
    pub policy_id: ContentHash,
    pub split_hash: ContentHash,
    /// Base tables read, sorted.
    pub tables: Vec<TableRef>,
    /// Injected or lowered `LIMIT`, excluding the extra truncation-probe row.
    pub row_limit: u32,
}

/// Identity and shape of a query, computed while it is sealed and before it runs.
/// Contains no split predicate, cutoff or salt, so it may be compared and stored freely.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryFingerprint {
    pub schema_version: u32,
    pub sealed_hash: ContentHash,
    pub memo_key: ContentHash,
    /// Sorted.
    pub tables: Vec<TableRef>,
    /// Rendered from the AST before the split predicate is added. Aliases are `t1`, `c1` and so
    /// on, comments are gone. This is the SQL a Skeptic sees.
    pub canonical_sql: Redacted<String>,
    /// Hash of the sorted `(column, operator, type)` triples, without literals.
    pub predicate_shape: u64,
    /// Hash of the sorted grouping columns.
    pub grouping: u64,
    /// SimHash over AST tokens. Literals are rounded to 2 significant digits or their month.
    pub sketch: u64,
    /// `(tables - 1) + predicate atoms + grouping columns + 2 * subqueries`.
    pub complexity: u16,
    /// What each base column does in the query, read from the sealed AST (`05` section 6,
    /// P2-C1). Older documents have none.
    #[serde(default)]
    pub roles: QueryRoles,
    /// The query taken apart, for a claim. Only `DataSource::fingerprint` fills it, and `None`
    /// means that nothing about the measured rows is proven.
    #[serde(default)]
    pub parts: Option<QueryParts>,
}

/// A sealed query in pieces that can be put together again without parsing SQL.
///
/// In each text a base table is called `b0`, `b1`, ...: its position in `tables`. The reader
/// defines those names in a `WITH` clause, over the tables or over repaired copies of them. The
/// text is author SQL without guards, so it is sealed again before it runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryParts {
    /// Sorted, like `QueryFingerprint::tables`.
    pub tables: Vec<TableRef>,
    /// The whole query, with its own output names.
    pub body: Redacted<String>,
    /// The rows that the outputs summarize, once for each table whose rows can be followed there.
    pub measured: Vec<MeasuredRows>,
}

/// One row for each row that a query measures, after its joins, filters and inner aggregation,
/// and before the outermost aggregation (`05` section 2.9, P2-H3).
///
/// The columns of `sql` are the outputs of the query, each with the argument of its aggregate in
/// place of the aggregate (`1` for `count(*)`), then `unit_key_<i>` for each of `columns`. If
/// the measured value is itself a number of rows, these are the rows that were counted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredRows {
    pub table: TableRef,
    /// Columns of `table` that still have one value in each measured row. Without those that an
    /// inner `GROUP BY` lost.
    pub columns: Vec<String>,
    pub sql: Redacted<String>,
}

/// A column of a base table, as the guard resolved it. A name, never a value.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BaseColumn {
    pub table: TableRef,
    pub column: String,
}

/// One output column of the outermost query and every base column its value depends on, through
/// any CTE, derived table or branch of a set operation.
///
/// Everything after `reads` is filled together with `QueryFingerprint::parts`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OutputRole {
    pub name: String,
    /// Sorted, distinct.
    pub reads: Vec<BaseColumn>,
    /// What tells one value of this column from another: `reads`, without the columns that only
    /// link a row to the key of another table. If the branches of a set operation define the
    /// column differently, also what their filters read, except filters that all branches share.
    #[serde(default)]
    pub contrast: Vec<BaseColumn>,
    /// Pairs of columns that a condition behind this column compares and that the catalog has not
    /// as a key, like `touch.order_id = orders.order_id` while order numbers repeat. They link two
    /// tables if the ontology says so. Otherwise both columns belong to `contrast`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<[BaseColumn; 2]>,
    #[serde(default)]
    pub form: OutputForm,
    /// Identity of the aggregated expression in terms of base columns, or of the column itself if
    /// it aggregates nothing. Equal numbers mean the same expression.
    #[serde(default)]
    pub argument: u64,
    /// Identity of the rows that were aggregated. Zero if there is no aggregate.
    #[serde(default)]
    pub population: u64,
    /// The value depends on a number of rows, which no column holds.
    #[serde(default)]
    pub counts_rows: bool,
}

/// How an output column is computed, as far as the AST proves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputForm {
    /// Reads no column and counts no row.
    Constant,
    /// An expression over one row.
    Value,
    /// `count(*)`.
    Rows,
    /// `count(x)`.
    Count,
    /// `sum(x)`, or `coalesce(sum(x), 0)`.
    Sum,
    /// `avg(x)`.
    Mean,
    /// `var_samp(x)`, or the square of `stddev_samp(x)`. A population variance is [`Self::Other`].
    Variance,
    /// Anything else, such as an expression over aggregates.
    #[default]
    Other,
}

/// A construct that can choose groups or rows from the data it runs on, so that the same text
/// would pick a different winner on another partition (`05` section 5.2, P2-H2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    /// `LIMIT` or `OFFSET` written by the author, at any depth.
    Limit,
    /// `ORDER BY` inside a CTE or subquery, or over anything but output names at the top.
    OrderBy,
    /// `row_number`, `rank`, `dense_rank`, `ntile`, `percent_rank` or `cume_dist`.
    RankingWindow,
    /// Any function with an `OVER` clause, at any depth. Its value for one row depends on the
    /// other rows of the partition the query runs on, so it can mark a winner without a rank.
    Window,
    /// `SELECT DISTINCT ON`, which keeps one row of each group.
    DistinctOn,
    /// A filter on the groups that the query compares, by `HAVING` or around the aggregation.
    /// Filled together with `QueryFingerprint::parts`.
    Having,
}

/// Column roles of one query, collected while the guard seals it. Every list holds base columns,
/// sorted and distinct, and counts reads at any depth.
///
/// A predicate read excludes `IS NOT NULL` on an unchanged base column, which removes rows
/// without looking at their values. A derived column carries the reads of the expression that
/// defines it, so a group label built in a CTE still reads what it was built from, and a null
/// test of it is a predicate like any other.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QueryRoles {
    /// In output order.
    pub outputs: Vec<OutputRole>,
    /// Read inside the arguments of an aggregate function.
    pub aggregated: Vec<BaseColumn>,
    /// Read by `GROUP BY`, `DISTINCT`, `DISTINCT ON`, a set operation that drops equal rows, or a
    /// window's `PARTITION BY`.
    pub grouping: Vec<BaseColumn>,
    /// Read by `WHERE`, `HAVING`, `ON`, `USING`, `FILTER`, `EXCEPT` or `INTERSECT`.
    pub predicates: Vec<BaseColumn>,
    /// Read by a scalar, `IN`, `EXISTS` or quantified subquery, including whatever decides the
    /// rows of the relations it reads.
    pub subqueries: Vec<BaseColumn>,
    /// Read by `ORDER BY` anywhere, or by a window's `ORDER BY`.
    pub ordering: Vec<BaseColumn>,
    pub selection: Vec<Selection>,
    /// A filter depends on a number of rows, like `HAVING count(*) > 5`. Filled together with
    /// `QueryFingerprint::parts`.
    #[serde(default)]
    pub filters_by_count: bool,
}

/// Untrusted SQL plus its limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlRequest {
    /// Redacted *before* execution, so the text that ran is the text that is recorded.
    pub sql: Redacted<String>,
    pub limits: QueryLimits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryLimits {
    pub max_rows: u32,
    pub max_result_bytes: u64,
    pub timeout_ms: u64,
}

impl Default for QueryLimits {
    /// FR-024 defaults.
    fn default() -> Self {
        Self {
            max_rows: 10_000,
            max_result_bytes: 16 * 1024 * 1024,
            timeout_ms: 30_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheOutcome {
    Miss,
    Memory,
    Durable,
    /// Joined an identical query that was already running.
    Coalesced,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryReceipt {
    pub schema_version: u32,
    pub sealed_hash: ContentHash,
    pub split_hash: ContentHash,
    pub partition: Partition,
    /// Hash of the Arrow IPC stream encoding of the result.
    pub result_hash: ContentHash,
    pub rows: u64,
    pub bytes: u64,
    /// `true` when `row_limit` cut the result.
    pub truncated: bool,
    /// Excluded from receipt hashes. Agents see it rounded up to 0.1, 1, 10 or 30 s (VLT-43).
    pub elapsed_us: u64,
    /// Excluded from receipt hashes.
    pub cache: CacheOutcome,
}

/// In-memory result. Not serializable by design: batches cross processes as Arrow IPC.
/// `Debug` prints the receipt, never the rows (LOG rules in spec `04`).
#[derive(Clone)]
pub struct QueryResult {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    pub receipt: QueryReceipt,
}

impl fmt::Debug for QueryResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueryResult")
            .field("receipt", &self.receipt)
            .finish_non_exhaustive()
    }
}

/// A read-only source with a fixed scope.
///
/// `query` takes agent text and seals it internally. No method accepts pre-approved SQL, so
/// a caller cannot skip the guard.
#[async_trait]
pub trait DataSource: Send + Sync {
    fn scope(&self) -> AccessScope;
    fn isolation(&self) -> VaultIsolation;
    /// Full catalog, including withheld columns. Not reachable from [`DiscoveryHandle`].
    fn catalog(&self) -> &SchemaCatalog;
    fn schema(&self) -> &VisibleSchema;
    fn ontology(&self) -> &OntologyGraph;
    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError>;
    /// Seals without executing. The same text gives the same fingerprint as `query` would use.
    async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError>;
}

/// The only data capability an agent can hold (FR-023).
///
/// It exposes no connection, pool, `SessionContext`, partition path, full catalog or inner
/// `DataSource`.
#[derive(Clone)]
pub struct DiscoveryHandle(Arc<dyn DataSource>);

impl DiscoveryHandle {
    /// Returns `None` unless the scope is `Discovery` or `Fit`.
    #[must_use]
    pub fn new(source: Arc<dyn DataSource>) -> Option<Self> {
        matches!(
            source.scope(),
            AccessScope::Discovery | AccessScope::Fit { .. }
        )
        .then_some(Self(source))
    }

    #[must_use]
    pub fn schema(&self) -> &VisibleSchema {
        self.0.schema()
    }

    #[must_use]
    pub fn ontology(&self) -> &OntologyGraph {
        self.0.ontology()
    }

    pub async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        self.0.query(request).await
    }

    pub async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        self.0.fingerprint(request).await
    }
}

/// Held by the reward process, never by an agent. Results are scored and dropped: they reach
/// no transcript, prompt or event.
pub struct InnerHoldoutHandle(Arc<dyn DataSource>);

impl InnerHoldoutHandle {
    /// Returns `None` unless the scope is `InnerHoldout`.
    #[must_use]
    pub fn new(source: Arc<dyn DataSource>) -> Option<Self> {
        matches!(source.scope(), AccessScope::InnerHoldout { .. }).then_some(Self(source))
    }

    pub async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        self.0.query(request).await
    }
}

/// Labeled vault rows for one frozen comparison (FR-066). In-memory only, like
/// [`VaultEvidence`]. The gate passes `features` to a `Predictor` and keeps the rest.
pub struct LabeledHoldout {
    pub features: Vec<RecordBatch>,
    /// One column, same row order as `features`.
    pub labels: Vec<RecordBatch>,
    /// `FrozenComparison::group_columns` then `subgroup_columns`, same row order.
    pub groups: Vec<RecordBatch>,
}

/// One finalist's vault measurement, handed from the `SealedVault` (defined in
/// `localrsi-sql-vault`) to `Verifier::certify`.
///
/// In-memory only. It has no `Serialize` and an opaque `Debug`, so vault values cannot reach
/// the store, an event, a prompt or a log. Only the resulting certificate is recorded.
#[derive(Clone)]
pub struct VaultEvidence {
    pub hypothesis_id: HypothesisId,
    /// Hash of the claim this evidence was computed for. Fixed before the vault opened.
    pub claim_hash: ContentHash,
    /// `None` when the measurement returned too few rows to form a sample.
    pub sample: Option<TestSample>,
    /// Results of `Finalist::vault_checks`.
    pub checks: EvidenceSet,
    pub receipt: QueryReceipt,
}

impl fmt::Debug for VaultEvidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VaultEvidence")
            .field("hypothesis_id", &self.hypothesis_id)
            .finish_non_exhaustive()
    }
}
