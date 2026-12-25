//! `open -> propose_split -> seal`, and `open_production`.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::Arc,
};

use localrsi_sql_vault::{GateTicket, SealPolicy, VaultTicket};
use localrsi_types::{
    data::{
        AccessScope, ColumnAccess, DataSource, DiscoveryHandle, InnerHoldoutHandle, InnerSplit,
        OntologyGraph, Partition, QueryLimits, SchemaCatalog, SqlDialect, TableRef, TableSchema,
        VaultIsolation, VaultSplitReport, VaultSplitSpec,
    },
    error::{DataError, LocalRsiError},
    id::ContentHash,
    redact::Redactor,
    sandbox::SandboxExecutor,
    schema,
    store::MemoStore,
    swarm::SplitPreference,
    time::Clock,
};

use crate::{
    backend::Backend,
    dsn::Dsn,
    files::{DuckDb, RawFiles, TableIntake},
    isolate::{self, EntityOverlap, Isolation, Sides},
    meter::Meter,
    names,
    net::{Resolve, SystemResolver},
    ontology::{self, Contained, Overrides},
    partition::{Expected, Partitions, root_of},
    plan, population,
    postgres::{Declared, DeclaredLink, Frozen, Live, Server},
    private::{PrivateDir, create_dir, replace_file},
    profile::{Profiler, TableProfile, binary_columns},
    reason::{connect, file as file_error, lost_task, split as split_error},
    source::{DataPlane, Guarded, Plane},
    sql,
    survey::{Survey, Surveyed},
    ticket::OpenVault,
};

pub enum SourceLocation {
    /// Files, directories or `*`/`?` patterns: Parquet, CSV, TSV, JSONL. `.duckdb` is exported
    /// to Parquet through the user's own `duckdb` CLI (FR-010).
    Files(Vec<PathBuf>),
    /// `s3://bucket/prefix`. FR-008, not in this build.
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

/// Columns the operator named for the split, as `specialize --group/--time` (`11b`, P2-H1).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SplitPins {
    /// The entity: one value never has rows on both sides of the Vault, which
    /// [`SealedSource::groups_shared`] counts. Alone it makes an entity split by this column.
    pub group: Option<String>,
    /// The event time. It makes the split temporal on this column: every Vault row is at or
    /// after the cutoff, every Discovery row before it. Beside a group both rules hold
    /// (`11e`, P2-H1): an entity with rows on both sides of the cutoff keeps those of the side
    /// that its hash bucket names, and its other rows are quarantined. Every divided table then
    /// needs both columns, and a live server needs `snapshot`.
    pub time: Option<String>,
}

#[derive(Clone)]
pub struct FabricDeps {
    pub redactor: Arc<dyn Redactor>,
    /// For frozen transforms in the Vault Gate (SBX-13). The gate runs none today: a claim with a
    /// transform is refused (`11e`, 1.7).
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub clock: Arc<dyn Clock>,
    pub memo: Option<Arc<dyn MemoStore>>,
    pub memo_memory_bytes: u64,
}

/// What [`open`] uses to reach the outside. Tests replace it.
pub struct Outside {
    pub resolver: Arc<dyn Resolve>,
    pub duckdb: DuckDb,
}

impl Default for Outside {
    fn default() -> Self {
        Self {
            resolver: Arc::new(SystemResolver),
            duckdb: DuckDb::default(),
        }
    }
}

/// An unsealed source. Private to this crate: it can read every row.
struct Raw {
    backend: Backend,
    /// Set for Postgres. A later connection goes to the same checked address.
    server: Option<Arc<Server>>,
    staging: Option<Arc<PrivateDir>>,
    declared: Declared,
    /// Content hashes of files, or the snapshot of a server.
    identity: Vec<Vec<u8>>,
    intake: Vec<TableIntake>,
}

fn not_empty(tables: &[TableSchema]) -> Result<(), DataError> {
    if tables.is_empty() {
        Err(connect("the source has no table that can be read"))
    } else {
        Ok(())
    }
}

async fn open_raw(config: &SourceConfig, outside: &Outside) -> Result<Raw, DataError> {
    match &config.location {
        SourceLocation::S3(_) => Err(LocalRsiError::NotImplemented {
            feature: "S3 sources (FR-008)",
        }
        .into()),
        SourceLocation::Files(inputs) => {
            let root = root_of(&config.run_dir)?;
            let staging = tokio::task::spawn_blocking(move || {
                let created = create_dir(&root);
                created.and_then(|()| PrivateDir::create(root.join("staging")))
            })
            .await
            .map_err(lost_task)?
            .map_err(|error| file_error("create", Path::new("staging"), &error))?;
            let files = RawFiles::open(inputs.clone(), staging, &outside.duckdb).await?;
            let hashes = files.contents.iter().map(|hash| hash.0.to_vec());
            Ok(Raw {
                backend: Backend::Files(Arc::new(files.engine)),
                server: None,
                staging: Some(Arc::new(files.staging)),
                declared: Declared {
                    tables: files.tables,
                    links: Vec::new(),
                    unscaled: Vec::new(),
                },
                identity: hashes.collect(),
                intake: files.intake,
            })
        }
        SourceLocation::Postgres(dsn) => {
            let server = Arc::new(Server::resolve(dsn, &*outside.resolver).await?);
            let frozen = Frozen::begin(Arc::clone(&server)).await?;
            let mut declared = frozen.declared().await?;
            let identity = vec![frozen.snapshot.clone().into_bytes()];
            let backend = Backend::Frozen(Arc::new(frozen));
            measure_scales(&backend, &mut declared).await?;
            declared.tables.sort_by(|a, b| a.table.cmp(&b.table));
            Ok(Raw {
                backend,
                server: Some(server),
                staging: None,
                declared,
                identity,
                intake: Vec::new(),
            })
        }
    }
}

/// `numeric` without a precision: one type that holds every stored value.
async fn measure_scales(backend: &Backend, declared: &mut Declared) -> Result<(), DataError> {
    for (table, column) in std::mem::take(&mut declared.unscaled) {
        let schema = &mut declared.tables[table];
        let name = sql::identifier(&schema.columns[column].name);
        let statement = format!(
            "SELECT COALESCE(MAX(scale(c)), 0)::int8, \
             COALESCE(MAX(length(trunc(abs(c))::text)), 1)::int8 \
             FROM (SELECT {name} AS c FROM {}) AS t WHERE scale(c) IS NOT NULL",
            sql::relation(&schema.table)
        );
        let limits = QueryLimits {
            timeout_ms: 3_600_000,
            ..QueryLimits::default()
        };
        let answer = backend.fetch(&statement, 1, &limits).await?;
        let (scale, whole) = (
            sql::count(&answer.batch, 0, 0),
            sql::count(&answer.batch, 0, 1),
        );
        if let (Ok(scale), Ok(precision)) = (i8::try_from(scale), u8::try_from(scale + whole))
            && precision <= 38
        {
            schema.columns[column].logical_type =
                localrsi_types::data::LogicalType::Decimal { precision, scale };
        }
    }
    Ok(())
}

/// Names and types of all tables, without statistics and without inferred facts.
fn structure(tables: &[TableSchema]) -> Result<ContentHash, DataError> {
    let tables = tables.iter().map(|table| {
        let columns = table
            .columns
            .iter()
            .map(|column| (&column.name, &column.logical_type));
        (&table.table, columns.collect::<Vec<_>>())
    });
    ContentHash::of_json("localrsi.structure.v1", &tables.collect::<Vec<_>>())
        .map_err(|_| connect("the schema cannot be hashed"))
}

/// What a source is to the vault ledger (VLT-51): the column names of every table, whatever order
/// they come in. No name of a source, directory, file or table is part of it, because the operator
/// can change one without changing the data (`11`, H-2). No type is either: the type of a CSV column
/// can change with one more row. Another set of columns is another lineage, which the ledger joins to
/// this one if it has the same rows (`population`).
fn lineage(tables: &[TableSchema]) -> Result<ContentHash, DataError> {
    let mut tables: Vec<Vec<&str>> = tables
        .iter()
        .map(|table| {
            let mut names: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
            names.sort_unstable();
            names
        })
        .collect();
    tables.sort_unstable();
    ContentHash::of_json("localrsi.lineage.v2", &tables)
        .map_err(|_| connect("the schema cannot be hashed"))
}

/// Withholds by name, by configuration and by the ontology file. A name in the configuration
/// wins over a release in the file.
fn mask_by_name(
    tables: &mut [TableSchema],
    config: &SourceConfig,
    overrides: &Overrides,
) -> Result<(), DataError> {
    for (table, name) in &config.withheld {
        let mut known = tables.iter().filter(|entry| entry.table == *table);
        if !known.any(|entry| entry.columns.iter().any(|column| column.name == *name)) {
            return Err(connect(format!(
                "there is no column {table}.{name} to withhold"
            )));
        }
    }
    for table in tables {
        for column in &mut table.columns {
            let pair = (table.table.clone(), column.name.clone());
            let released = overrides.clear.contains(&pair);
            let named = names::is_personal(&column.name) && !released;
            if named || overrides.withheld.contains(&pair) || config.withheld.contains(&pair) {
                column.access = ColumnAccess::Withheld;
            }
        }
    }
    Ok(())
}

fn withhold(
    catalog: &mut SchemaCatalog,
    columns: impl IntoIterator<Item = (TableRef, String)>,
    overrides: &Overrides,
) {
    for pair in columns {
        if overrides.clear.contains(&pair) {
            continue;
        }
        let tables = catalog
            .tables
            .iter_mut()
            .filter(|table| table.table == pair.0);
        for column in tables.flat_map(|table| &mut table.columns) {
            if column.name == pair.1 {
                column.access = ColumnAccess::Withheld;
            }
        }
    }
}

fn overrides_of(config: &SourceConfig, tables: &[TableSchema]) -> Result<Overrides, DataError> {
    let text = config.ontology_yaml.as_deref();
    text.map_or_else(
        || Ok(Overrides::default()),
        |text| Overrides::parse(text, tables),
    )
}

/// Phase `Connect`.
pub async fn open(config: SourceConfig, deps: FabricDeps) -> Result<OpenSource, DataError> {
    open_with(config, deps, &Outside::default()).await
}

/// [`open`] with another resolver or another `duckdb` program.
pub async fn open_with(
    config: SourceConfig,
    deps: FabricDeps,
    outside: &Outside,
) -> Result<OpenSource, DataError> {
    open_pinned_with(config, SplitPins::default(), deps, outside).await
}

/// [`open`] with split columns the operator chose. They are placements of their own, applied
/// before the survey, so the event time and the entity are the operator's (`11b`, P2-H1).
pub async fn open_pinned(
    config: SourceConfig,
    pins: SplitPins,
    deps: FabricDeps,
) -> Result<OpenSource, DataError> {
    open_pinned_with(config, pins, deps, &Outside::default()).await
}

/// [`open_pinned`] with another resolver or another `duckdb` program.
pub async fn open_pinned_with(
    config: SourceConfig,
    pins: SplitPins,
    deps: FabricDeps,
    outside: &Outside,
) -> Result<OpenSource, DataError> {
    let mut raw = open_raw(&config, outside).await?;
    not_empty(&raw.declared.tables)?;
    let mut tables = std::mem::take(&mut raw.declared.tables);
    let mut overrides = overrides_of(&config, &tables)?;
    overrides.pin(&tables, &pins)?;
    mask_by_name(&mut tables, &config, &overrides)?;
    let mut links = std::mem::take(&mut raw.declared.links);
    let supplied = |link: &DeclaredLink| {
        let mut relations = overrides.relations.iter();
        relations.any(|other| other.from == link.from && other.from_columns == link.from_columns)
    };
    links.retain(|link| !supplied(link));
    links.extend(overrides.relations.iter().cloned());

    let structure = structure(&tables)?;
    let survey = Survey::take(&raw.backend, tables, &links, &overrides).await?;
    for (intake, table) in raw.intake.iter_mut().zip(&survey.tables) {
        intake.rows = table.rows;
    }
    let rows = survey
        .tables
        .iter()
        .map(|table| table.rows.to_le_bytes().to_vec());
    let parts = raw.identity.iter().cloned().chain(rows).collect::<Vec<_>>();
    let mut parts = parts.iter().map(Vec::as_slice).collect::<Vec<_>>();
    parts.insert(0, &structure.0);
    let catalog = SchemaCatalog {
        schema_version: schema::CATALOG,
        source_name: config.name.clone(),
        dialect: raw.backend.dialect(),
        tables: survey
            .tables
            .iter()
            .map(|table| table.schema.clone())
            .collect(),
        dataset_fingerprint: ContentHash::of_parts("localrsi.dataset.v1", &parts),
    };
    let lineage = lineage(&catalog.tables)?;
    let former_lineage = ContentHash::of_parts(
        "localrsi.lineage.v1",
        &[config.name.as_bytes(), &structure.0],
    );
    Ok(OpenSource {
        catalog,
        lineage,
        former_lineage,
        survey,
        overrides,
        raw,
        config,
        deps,
        pins,
    })
}

/// `split_hash` of a split, as [`OpenSource::seal`] reports it. Lets a caller compare a split with
/// the one a run recorded before anything is written (`11`, C-1).
pub fn split_hash(split: &VaultSplitSpec) -> Result<ContentHash, DataError> {
    plan::split_hash(split)
}

/// Structure only: column names, types, keys and declared constraints. It has no `query`.
pub struct OpenSource {
    catalog: SchemaCatalog,
    lineage: ContentHash,
    /// Up to version 0.1: the source name and the schema.
    former_lineage: ContentHash,
    survey: Survey,
    overrides: Overrides,
    raw: Raw,
    config: SourceConfig,
    deps: FabricDeps,
    pins: SplitPins,
}

impl OpenSource {
    #[must_use]
    pub fn catalog(&self) -> &SchemaCatalog {
        &self.catalog
    }

    /// Which data this is, for the ID of a run (`11`, H-1): the dataset fingerprint, the reviewed
    /// ontology, the columns that the configuration withholds, whether a server is copied first,
    /// and for a server its address and database. It has no path, user, password or connection
    /// string, only a hash of the rest.
    #[must_use]
    pub fn identity(&self) -> ContentHash {
        let place = match &self.config.location {
            SourceLocation::Postgres(dsn) => format!("{:?}/{}", dsn.hosts, dsn.database),
            SourceLocation::Files(_) | SourceLocation::S3(_) => String::new(),
        };
        let ontology = self.config.ontology_yaml.as_deref();
        let withheld = self.config.withheld.iter();
        let mut withheld: Vec<String> = withheld.map(|(t, c)| format!("{t}.{c}")).collect();
        withheld.sort_unstable();
        let flags = [u8::from(self.config.snapshot), u8::from(ontology.is_some())];
        let mut parts = vec![
            self.catalog.dataset_fingerprint.0.as_slice(),
            place.as_bytes(),
            &flags,
            ontology.unwrap_or_default().as_bytes(),
        ];
        // Only if there are any, so that every earlier run keeps its ID.
        parts.extend(withheld.iter().map(String::as_bytes));
        ContentHash::of_parts("localrsi.source.v1", &parts)
    }

    /// Gives the source to a run that was named after it was opened. Partition files then go to
    /// `<run_dir>/partitions`, and Discovery results to `memo`.
    #[must_use]
    pub fn into_run(self, run_dir: &Path, memo: Arc<dyn MemoStore>) -> Self {
        let mut source = self;
        source.config.run_dir = run_dir.to_owned();
        source.deps.memo = Some(memo);
        source
    }

    /// Row counts per input file, with the records that could not be read (FR-007). Empty for
    /// Postgres. For the operator, not for a prompt: the counts include vault rows.
    #[must_use]
    pub fn intake(&self) -> &[TableIntake] {
        &self.raw.intake
    }

    /// The same source, seed and ontology file always give the same split. Tables that are not
    /// in the result are invisible to agents.
    ///
    /// With a pinned time the split is temporal on that column, whatever `preference` says; with
    /// a pinned group alone it is an entity split by that column. Anything else is refused.
    pub fn propose_split(
        &self,
        seed: u64,
        preference: SplitPreference,
    ) -> Result<VaultSplitSpec, DataError> {
        let dataset = self.catalog.dataset_fingerprint;
        let preference = match (&self.pins.group, &self.pins.time) {
            (_, Some(_)) => SplitPreference::Temporal,
            (Some(_), None) => SplitPreference::Entity,
            (None, None) => preference,
        };
        let split = plan::propose(&self.survey, &self.overrides, seed, preference, dataset)?;
        plan::check_pins(&self.survey, &split, &self.pins)?;
        let hidden = self.catalog.tables.len() - split.tables.len();
        if hidden > 0 {
            tracing::warn!(
                hidden,
                "tables without a split class are not visible to agents"
            );
        }
        Ok(split)
    }

    /// Phase `Seal`. Consumes the unsealed source, so nothing can query it afterwards.
    /// Idempotent: a resumed run finds its partition files by `split_hash`. Statistics and the
    /// ontology are computed here, from Discovery only.
    pub async fn seal(
        self,
        split: VaultSplitSpec,
        with_inner_folds: bool,
    ) -> Result<SealedSource, DataError> {
        let live = matches!(self.raw.backend, Backend::Frozen(_)) && !self.config.snapshot;
        // Before anything is written: a split that cannot hold leaves no files behind.
        let isolation = self.isolation(&split)?;
        if isolation.is_some() && (live || with_inner_folds) {
            return Err(split_error(if live {
                "a split by entity and time drops rows, which a live server cannot do for every \
                 query; add --snapshot"
            } else {
                "a split by entity and time has no inner folds; use one of --group and --time"
            }));
        }
        let groups_shared = self.groups_shared(&split, isolation.as_ref()).await?;
        let plane = Arc::new(Plane::new(
            self.deps.memo_memory_bytes,
            self.deps.memo.clone(),
        ));
        let (mut catalog, inner, place, counts) = if live {
            self.seal_live(&split, with_inner_folds).await?
        } else {
            self.seal_files(&split, isolation, with_inner_folds).await?
        };
        let backend = &self.raw.backend;
        let populations = population::sample(backend, &self.survey, &catalog, &split).await?;
        // Nothing can read the raw source from here on, except the vault ticket of a live server.
        let Self {
            survey,
            overrides,
            raw,
            config,
            lineage,
            former_lineage,
            ..
        } = self;
        drop(raw);

        let split_hash = plan::split_hash(&split)?;
        let fingerprint = catalog.dataset_fingerprint;
        let report = VaultSplitReport {
            split_hash,
            vault_fingerprint: ContentHash::of_parts(
                "localrsi.vault.v1",
                &[&fingerprint.0, &split_hash.0],
            ),
            lineage,
            isolation: place.isolation(),
            discovery_rows: counts.discovery,
            vault_rows: counts.vault,
            quarantined_rows: counts.quarantined,
        };

        // Statistics: Discovery rows, through the guard.
        let policy = SealPolicy::compile(&catalog, &split, inner.as_ref())?;
        let discovery = place.backend(Partition::Discovery, &plane).await?;
        let profiler = Profiler {
            source: &discovery,
            policy: &policy,
            partition: Partition::Discovery,
        };
        let profile = profiler.profile(&catalog).await?;
        let contained = profiler.contained(&survey, &catalog).await?;
        add_statistics(&mut catalog, &profile);
        let binary = binary_columns(&profile);
        let graph = ontology::graph(
            &catalog,
            Some(&split),
            &survey,
            &contained,
            &binary,
            &overrides,
        );
        write_ontology(&config.run_dir, &catalog, &split, &graph).await?;

        let policy = Arc::new(SealPolicy::compile(&catalog, &split, inner.as_ref())?);
        let (catalog, graph) = (Arc::new(catalog), Arc::new(graph));
        let source = |scope, backend| -> Arc<dyn DataSource> {
            Arc::new(Guarded {
                scope,
                isolation: report.isolation,
                catalog: Arc::clone(&catalog),
                ontology: Arc::clone(&graph),
                policy: Arc::clone(&policy),
                backend,
                plane: Arc::clone(&plane),
                _staging: None,
            })
        };
        let wrong_scope = || connect("a source has the wrong scope");
        let handle = DiscoveryHandle::new(source(AccessScope::Discovery, discovery));
        let handle = handle.ok_or_else(wrong_scope)?;
        let mut folds = Vec::new();
        let count = inner.as_ref().map_or(0, |inner| inner.folds.len());
        for fold in (0..count).filter_map(|fold| u8::try_from(fold).ok()) {
            let fit = place.backend(Partition::Fit { fold }, &plane).await?;
            let holdout = place
                .backend(Partition::InnerHoldout { fold }, &plane)
                .await?;
            let fit = DiscoveryHandle::new(source(AccessScope::Fit { fold }, fit));
            let holdout =
                InnerHoldoutHandle::new(source(AccessScope::InnerHoldout { fold }, holdout));
            folds.push(FoldSources {
                fit: fit.ok_or_else(wrong_scope)?,
                holdout: holdout.ok_or_else(wrong_scope)?,
            });
        }
        let closed = report.clone();
        let memory = Arc::clone(&plane.memory);
        let vault = GateTicket::new(report.clone(), move |_permit| async move {
            // The first moment at which anything can read a vault row.
            let vault = OpenVault {
                backend: place.vault(Arc::clone(&memory)).await?,
                memory,
                report: closed,
                policy,
            };
            Ok(Box::new(vault) as Box<dyn localrsi_sql_vault::SealedVault>)
        });
        Ok(SealedSource {
            report,
            former_lineages: vec![former_lineage],
            populations,
            discovery: handle,
            folds,
            vault: Box::new(vault),
            data_plane: DataPlane(plane),
            profile,
            groups_shared,
        })
    }

    /// The entity rule beside a temporal split, when both columns are pinned.
    fn isolation(&self, split: &VaultSplitSpec) -> Result<Option<Isolation>, DataError> {
        let (Some(group), Some(_)) = (&self.pins.group, &self.pins.time) else {
            return Ok(None);
        };
        plan::check_pins(&self.survey, split, &self.pins)?;
        let dataset = self.catalog.dataset_fingerprint;
        Ok(Some(Isolation::new(group, split, dataset)))
    }

    /// Counts, for each column that could name an entity, the values with rows in Discovery and
    /// in the Vault under `split`, whether a column was pinned or not (`11e`, P2-H1). Counted
    /// here, where both sides are visible. For the operator and the audit, not for a prompt: the
    /// counts include Vault rows. A column with too many values to count is left out.
    pub async fn entity_overlap(
        &self,
        split: &VaultSplitSpec,
    ) -> Result<Vec<EntityOverlap>, DataError> {
        let isolation = self.isolation(split)?;
        self.overlap(split, isolation.as_ref(), false).await
    }

    async fn overlap(
        &self,
        split: &VaultSplitSpec,
        isolation: Option<&Isolation>,
        only_group: bool,
    ) -> Result<Vec<EntityOverlap>, DataError> {
        isolate::overlap(
            &self.raw.backend,
            &self.catalog,
            &self.survey,
            split,
            self.pins.group.as_deref(),
            isolation,
            only_group,
        )
        .await
    }

    /// Values of the pinned group that have rows in Discovery and in the Vault, over every table
    /// that has the column. Counted here, where both sides are visible, before anything is
    /// written or handed out (`11b`, P2-H1). Above 0 the seal is refused. `None` without a
    /// pinned group.
    async fn groups_shared(
        &self,
        split: &VaultSplitSpec,
        isolation: Option<&Isolation>,
    ) -> Result<Option<u64>, DataError> {
        let Some(group) = &self.pins.group else {
            return Ok(None);
        };
        let found = self.overlap(split, isolation, true).await?;
        if found.is_empty() {
            return Err(split_error(format!(
                "`{group}` is in no table that the split divides, so nothing can be said about it"
            )));
        }
        let shared = found.iter().map(|entry| entry.shared).sum::<u64>();
        if shared > 0 {
            return Err(split_error(format!(
                "{shared} values of `{group}` have rows in Discovery and in the Vault, counting \
                 text that differs only by case or spaces as one value; the split must keep every \
                 group on one side (FR-063)"
            )));
        }
        Ok(Some(shared))
    }

    /// Masks that depend on the split, then on a sample of Discovery values.
    async fn masked(&self, split: &VaultSplitSpec) -> Result<SchemaCatalog, DataError> {
        let mut catalog = self.catalog.clone();
        let mutable = plan::withheld_by_split(&self.survey, split);
        withhold(&mut catalog, mutable, &self.overrides);
        let policy = SealPolicy::compile(&catalog, split, None)?;
        let profiler = Profiler {
            source: &self.raw.backend,
            policy: &policy,
            partition: Partition::Discovery,
        };
        let personal = profiler.personal_columns(&catalog).await?;
        withhold(&mut catalog, personal, &self.overrides);
        Ok(catalog)
    }

    fn inner(&self, split: &VaultSplitSpec, folds: bool) -> Result<Option<InnerSplit>, DataError> {
        folds
            .then(|| plan::inner_split(&self.survey, split))
            .transpose()
    }

    /// Rows of all tables that the split divides.
    fn divided_rows(&self, split: &VaultSplitSpec) -> u64 {
        let divided = split
            .tables
            .iter()
            .filter(|entry| !plan::is_static(&entry.class));
        let rows = divided.filter_map(|entry| {
            let at = self.survey.position(&entry.table)?;
            Some(self.survey.tables[at].rows)
        });
        rows.sum()
    }

    async fn seal_files(
        &self,
        split: &VaultSplitSpec,
        isolation: Option<Isolation>,
        folds: bool,
    ) -> Result<(SchemaCatalog, Option<InnerSplit>, Place, Counts), DataError> {
        let root = root_of(&self.config.run_dir)?;
        let expected = Expected {
            split: split.clone(),
            isolation: isolation.clone(),
            dataset: self.catalog.dataset_fingerprint,
            folds,
        };
        let partitions = match Partitions::resume(root.clone(), expected).await? {
            Some(partitions) => partitions,
            None => {
                let catalog = self.masked(split).await?;
                let inner = self.inner(split, folds)?;
                let policy = SealPolicy::compile(&catalog, split, inner.as_ref())?;
                let reads = Sides::new(&policy, &catalog, split, isolation.as_ref())?;
                if let Some(rule) = &isolation {
                    self.both_sides(split, &catalog, &reads, &rule.column)
                        .await?;
                }
                let mut sides = vec![Partition::Discovery, Partition::SealedVault];
                for fold in 0..inner.as_ref().map_or(0, |inner| inner.folds.len()) {
                    let fold = u8::try_from(fold).unwrap_or(u8::MAX);
                    sides.extend([Partition::Fit { fold }, Partition::InnerHoldout { fold }]);
                }
                // The files are Parquet, whatever the source was.
                let stored = SchemaCatalog {
                    dialect: SqlDialect::DataFusion,
                    ..catalog
                };
                let job = crate::partition::Job {
                    source: &self.raw.backend,
                    reads: &reads,
                    catalog: &stored,
                    split,
                    inner: inner.as_ref(),
                    isolation: isolation.as_ref(),
                    sides: &sides,
                    divided_rows: self.divided_rows(split),
                };
                Partitions::write(root, job).await?
            }
        };
        let manifest = &partitions.manifest;
        let counts = Counts {
            discovery: manifest.placed(Partition::Discovery),
            vault: manifest.placed(Partition::SealedVault),
            quarantined: manifest.quarantined_rows,
        };
        let inner = manifest.inner.clone().filter(|_| folds);
        Ok((
            manifest.catalog.clone(),
            inner,
            Place::Files(Box::new(partitions)),
            counts,
        ))
    }

    /// A split by entity and time takes rows away, so each side must have some left. The group
    /// must also be visible, or neither the audit nor the reader could check it.
    async fn both_sides(
        &self,
        split: &VaultSplitSpec,
        catalog: &SchemaCatalog,
        reads: &Sides<'_>,
        group: &str,
    ) -> Result<(), DataError> {
        let mut columns = catalog.tables.iter().flat_map(|table| &table.columns);
        if columns.any(|c| c.name == *group && c.access == ColumnAccess::Withheld) {
            return Err(split_error(format!(
                "`{group}` holds personal data and is withheld, so it cannot be the group beside \
                 --time; use a key without personal data"
            )));
        }
        for side in [Partition::Discovery, Partition::SealedVault] {
            if isolate::placed(&self.raw.backend, reads, split, side).await? == 0 {
                return Err(split_error(format!(
                    "no split keeps each `{group}` on one side of the cutoff in time and leaves \
                     rows in {}; use --group alone",
                    if side == Partition::Discovery {
                        "Discovery"
                    } else {
                        "the Vault"
                    }
                )));
            }
        }
        Ok(())
    }

    async fn seal_live(
        &self,
        split: &VaultSplitSpec,
        folds: bool,
    ) -> Result<(SchemaCatalog, Option<InnerSplit>, Place, Counts), DataError> {
        let server = self.raw.server.clone();
        let server = server.ok_or_else(|| connect("the source is not a server"))?;
        let catalog = self.masked(split).await?;
        let inner = self.inner(split, folds)?;
        let policy = SealPolicy::compile(&catalog, split, None)?;
        let limits = QueryLimits {
            timeout_ms: 3_600_000,
            ..QueryLimits::default()
        };
        let mut placed = [0, 0];
        for entry in split
            .tables
            .iter()
            .filter(|entry| !plan::is_static(&entry.class))
        {
            let sides = [Partition::Discovery, Partition::SealedVault];
            for (total, side) in placed.iter_mut().zip(sides) {
                let rows = policy.seal_partition(&entry.table, side)?;
                let statement = format!("SELECT COUNT(*) FROM ({}) AS t", rows.as_sql());
                let answer = self.raw.backend.fetch(&statement, 1, &limits).await?;
                *total += sql::count(&answer.batch, 0, 0);
            }
        }
        let [discovery, vault] = placed;
        let counts = Counts {
            discovery,
            vault,
            quarantined: self.divided_rows(split).saturating_sub(discovery + vault),
        };
        let pool = Arc::new(Live::new(Arc::clone(&server)));
        Ok((catalog, inner, Place::Live { server, pool }, counts))
    }
}

struct Counts {
    discovery: u64,
    vault: u64,
    quarantined: u64,
}

/// Where sealed rows are.
enum Place {
    Files(Box<Partitions>),
    Live {
        server: Arc<Server>,
        pool: Arc<Live>,
    },
}

impl Place {
    const fn isolation(&self) -> VaultIsolation {
        match self {
            Self::Files(_) => VaultIsolation::Physical,
            Self::Live { .. } => VaultIsolation::Rewriter,
        }
    }

    /// For any side but the vault.
    async fn backend(&self, partition: Partition, plane: &Plane) -> Result<Backend, DataError> {
        match self {
            Self::Files(partitions) => {
                let engine = partitions
                    .engine(partition, Arc::clone(&plane.memory))
                    .await?;
                Ok(Backend::Files(Arc::new(engine)))
            }
            Self::Live { pool, .. } => Ok(Backend::Live(Arc::clone(pool))),
        }
    }

    async fn vault(self, memory: Arc<Meter>) -> Result<Backend, DataError> {
        match self {
            Self::Files(partitions) => {
                let engine = partitions.engine(Partition::SealedVault, memory).await?;
                Ok(Backend::Files(Arc::new(engine)))
            }
            // Connections of its own, to the address that was checked at the start.
            Self::Live { server, .. } => Ok(Backend::Live(Arc::new(Live::new(server)))),
        }
    }
}

fn add_statistics(catalog: &mut SchemaCatalog, profiles: &[TableProfile]) {
    for table in &mut catalog.tables {
        let profile = profiles.iter().find(|profile| profile.table == table.table);
        let Some(profile) = profile else {
            continue;
        };
        table.row_estimate = profile.rows;
        for column in &mut table.columns {
            let statistics = profile
                .columns
                .iter()
                .find(|entry| entry.name == column.name);
            if let Some(statistics) = statistics {
                column.null_fraction = statistics.null_fraction;
                column.distinct_estimate = statistics.distinct;
            }
        }
    }
}

/// `<run_dir>/ontology.yaml`, for review by the operator (FR-013).
async fn write_ontology(
    run_dir: &Path,
    catalog: &SchemaCatalog,
    split: &VaultSplitSpec,
    graph: &OntologyGraph,
) -> Result<(), DataError> {
    let text = ontology::to_yaml(catalog, split, graph)?;
    let path = run_dir.join("ontology.yaml");
    tokio::task::spawn_blocking(move || {
        // A live server has written nothing yet, so the directory may be missing.
        let written = path.parent().map_or(Ok(()), create_dir);
        let written = written.and_then(|()| replace_file(&path, text.as_bytes()));
        written.map_err(|error| file_error("write", &path, &error))
    })
    .await
    .map_err(lost_task)?
}

pub struct SealedSource {
    pub report: VaultSplitReport,
    /// Lineages that earlier versions gave to this data under its present name. Their charges
    /// count against [`VaultSplitReport::lineage`] once the caller has handed them to the ledger
    /// (`11`, H-2).
    pub former_lineages: Vec<ContentHash>,
    /// Samples of the rows behind the lineage, hashes only, from both sides of the split. The
    /// ledger finds earlier lineages of the same rows with them and [`crate::compare_populations`],
    /// when a column was added or left out (`11f`, H-2). One per table that the split divides.
    pub populations: Vec<Vec<u8>>,
    pub discovery: DiscoveryHandle,
    /// Four entries when `with_inner_folds` was set, else empty.
    pub folds: Vec<FoldSources>,
    /// Unopened. Moved into the gate by `localrsi-cli`.
    pub vault: Box<dyn VaultTicket>,
    pub data_plane: DataPlane,
    /// Statistics of the visible columns, from Discovery rows (FR-011).
    pub profile: Vec<TableProfile>,
    /// Values of the pinned group with rows on both sides of the Vault split, counted across
    /// both sides before anything was written. Always `Some(0)` with a pin, since more is
    /// refused; `None` without one (`11b`, P2-H1). [`OpenSource::entity_overlap`] counts the
    /// other columns that could name an entity.
    pub groups_shared: Option<u64>,
}

pub struct FoldSources {
    pub fit: DiscoveryHandle,
    pub holdout: InnerHoldoutHandle,
}

/// Scope `Production`, for certified programs only.
pub async fn open_production(
    config: SourceConfig,
    deps: FabricDeps,
) -> Result<Arc<dyn DataSource>, DataError> {
    open_production_with(config, deps, &Outside::default()).await
}

/// [`open_production`] with another resolver or another `duckdb` program.
pub async fn open_production_with(
    config: SourceConfig,
    deps: FabricDeps,
    outside: &Outside,
) -> Result<Arc<dyn DataSource>, DataError> {
    let mut raw = open_raw(&config, outside).await?;
    not_empty(&raw.declared.tables)?;
    let mut tables = std::mem::take(&mut raw.declared.tables);
    let overrides = overrides_of(&config, &tables)?;
    mask_by_name(&mut tables, &config, &overrides)?;
    let structure = structure(&tables)?;
    let mut parts = vec![&structure.0[..]];
    parts.extend(raw.identity.iter().map(Vec::as_slice));
    let mut catalog = SchemaCatalog {
        schema_version: schema::CATALOG,
        source_name: config.name.clone(),
        dialect: raw.backend.dialect(),
        tables,
        dataset_fingerprint: ContentHash::of_parts("localrsi.dataset.v1", &parts),
    };
    let policy = SealPolicy::production(&catalog)?;
    let profiler = Profiler {
        source: &raw.backend,
        policy: &policy,
        partition: Partition::Unfiltered,
    };
    let personal = profiler.personal_columns(&catalog).await?;
    withhold(&mut catalog, personal, &overrides);

    // Keys as declared. Nothing is inferred, because a program brings its own query.
    let surveyed = catalog.tables.iter().map(|table| Surveyed {
        schema: table.clone(),
        rows: 0,
        keys: std::collections::BTreeMap::new(),
        event_time: None,
    });
    let survey = Survey {
        tables: surveyed.collect(),
        links: Vec::new(),
        anchor: None,
    };
    let graph = ontology::graph(
        &catalog,
        None,
        &survey,
        &Contained::new(),
        &BTreeSet::new(),
        &overrides,
    );
    let backend = match (raw.server, raw.backend) {
        (Some(server), _) => Backend::Live(Arc::new(Live::new(server))),
        (None, backend) => backend,
    };
    Ok(Arc::new(Guarded {
        scope: AccessScope::Production,
        // There is no vault here. The weakest level promises nothing.
        isolation: VaultIsolation::Rewriter,
        policy: Arc::new(SealPolicy::production(&catalog)?),
        catalog: Arc::new(catalog),
        ontology: Arc::new(graph),
        backend,
        plane: Arc::new(Plane::new(deps.memo_memory_bytes, None)),
        _staging: raw.staging,
    }))
}
