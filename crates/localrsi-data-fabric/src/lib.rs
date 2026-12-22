//! Sources, partitioning, ontology, and the host for Python workers.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{fmt, path::PathBuf, sync::Arc};

use async_trait::async_trait;
use localrsi_sql_vault::VaultTicket;
use localrsi_types::{
    data::*, error::*, redact::Redactor, sandbox::SandboxExecutor, sidecar::*, store::MemoStore,
    swarm::SplitPreference, time::Clock,
};

#[doc(hidden)]
pub mod link_check;

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

/// A Postgres connection string. `Debug` prints only the host. No `Display`, no `Serialize`.
pub struct Dsn {
    host: String,
}

impl Dsn {
    /// Accepts only the NET-07 parameters, and reads neither `PGPASSFILE` nor `PG*` variables.
    pub fn parse(_text: String) -> Result<Self, DataError> {
        Err(todo("Dsn::parse").into())
    }
}

impl fmt::Debug for Dsn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dsn")
            .field("host", &self.host)
            .finish_non_exhaustive()
    }
}

pub enum SourceLocation {
    /// Files or globs: Parquet, CSV, JSONL. `.duckdb` is exported to Parquet through the
    /// user's own `duckdb` CLI (FR-010).
    Files(Vec<PathBuf>),
    /// `s3://bucket/prefix`.
    S3(String),
    Postgres(Dsn),
}

pub struct SourceConfig {
    /// Operator-chosen name. The only thing receipts say about the location.
    pub name: String,
    pub location: SourceLocation,
    /// Copy Postgres tables to partition files first, for `VaultIsolation::Physical`.
    pub snapshot: bool,
    pub withheld: Vec<(TableRef, String)>,
    /// Contents of a reviewed ontology file.
    pub ontology_yaml: Option<String>,
    /// Partition files go to `<run_dir>/partitions/{discovery,vault}`.
    pub run_dir: PathBuf,
}

#[derive(Clone)]
pub struct FabricDeps {
    pub redactor: Arc<dyn Redactor>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub clock: Arc<dyn Clock>,
    pub memo: Option<Arc<dyn MemoStore>>,
    pub memo_memory_bytes: u64,
}

/// Phase `Connect`.
pub async fn open(_config: SourceConfig, _deps: FabricDeps) -> Result<OpenSource, DataError> {
    Err(todo("data_fabric::open").into())
}

/// Structure only: column names, types, keys and declared constraints. It has no `query`.
pub struct OpenSource {
    catalog: SchemaCatalog,
}

impl OpenSource {
    #[must_use]
    pub fn catalog(&self) -> &SchemaCatalog {
        &self.catalog
    }

    pub fn propose_split(
        &self,
        _seed: u64,
        _preference: SplitPreference,
    ) -> Result<VaultSplitSpec, DataError> {
        Err(todo("OpenSource::propose_split").into())
    }

    /// Phase `Seal`. Consumes the unsealed source, so nothing can query it afterwards.
    /// Idempotent: a resumed run finds its partition files by `split_hash`. Statistics and the
    /// ontology are computed here, from Discovery only.
    pub async fn seal(
        self,
        _split: VaultSplitSpec,
        _with_inner_folds: bool,
    ) -> Result<SealedSource, DataError> {
        Err(todo("OpenSource::seal").into())
    }
}

pub struct SealedSource {
    pub report: VaultSplitReport,
    pub discovery: DiscoveryHandle,
    /// Four entries when `with_inner_folds` was set, else empty.
    pub folds: Vec<FoldSources>,
    /// Unopened. Moved into the gate by `localrsi-cli`.
    pub vault: Box<dyn VaultTicket>,
    pub data_plane: DataPlane,
}

/// Memory account of queries and the memo cache.
#[derive(Clone)]
pub struct DataPlane {
    _private: (),
}

impl DataPlane {
    /// Scaffold: zero, because no query and no cache exists yet.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        0
    }

    pub fn limit_memo(&self, _percent: u8) {}
}

pub struct FoldSources {
    pub fit: DiscoveryHandle,
    pub holdout: InnerHoldoutHandle,
}

/// Scope `Production`, for certified programs only.
pub async fn open_production(
    _config: SourceConfig,
    _deps: FabricDeps,
) -> Result<Arc<dyn DataSource>, DataError> {
    Err(todo("data_fabric::open_production").into())
}

/// Implements [`SidecarHost`].
pub struct ProcessSidecarHost {
    _workers_dir: PathBuf,
    _redactor: Arc<dyn Redactor>,
}

impl ProcessSidecarHost {
    /// `workers_dir` holds the three `uv` projects. Nothing starts until `open`.
    #[must_use]
    pub fn new(workers_dir: PathBuf, redactor: Arc<dyn Redactor>) -> Self {
        Self {
            _workers_dir: workers_dir,
            _redactor: redactor,
        }
    }
}

#[async_trait]
impl SidecarHost for ProcessSidecarHost {
    async fn open(&self, _spec: SidecarSpec) -> Result<Box<dyn SidecarSession>, SidecarError> {
        Err(todo("SidecarHost::open").into())
    }
}
