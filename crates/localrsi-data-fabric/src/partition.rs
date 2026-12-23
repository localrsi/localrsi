//! Partition files: `<run_dir>/partitions/{discovery,vault,fit-k,inner-k}` (VLT-22, VLT-33).
//!
//! Each side is a directory of its own. The manifest is written last, so a directory without one
//! is the remains of a killed process and is written again.

use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicU64},
};

use arrow_schema::SchemaRef;
use datafusion::parquet::{
    arrow::{ArrowSchemaConverter, ArrowWriter},
    basic::{Compression, LogicalType, Type as PhysicalType},
    file::properties::{EnabledStatistics, WriterProperties},
};
use futures_util::{StreamExt, TryStreamExt};
use localrsi_types::{
    data::{InnerSplit, Partition, SchemaCatalog, TableRef, TableSplit, VaultSplitSpec},
    error::DataError,
    id::ContentHash,
};
use serde::{Deserialize, Serialize};

use crate::{
    backend::Backend,
    engine::{Engine, Statistics},
    files::hash_file,
    isolate::{Isolation, Sides},
    private::{clear_dir, create_dir, create_file, replace_file},
    reason::{connect, file as file_error, lost_task},
};

const MANIFEST: &str = "manifest.json";
const MANIFEST_VERSION: u32 = 1;
/// Batches between the reader and the writer of a file.
const QUEUE: usize = 4;

pub(crate) fn parquet_writer(
    file: File,
    schema: SchemaRef,
) -> Result<ArrowWriter<File>, DataError> {
    let unsupported = |_| connect("a table has a column type that Parquet cannot store");
    let leaves = ArrowSchemaConverter::new()
        .convert(&schema)
        .map_err(unsupported)?;
    let mut properties = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        // A constant, so the same rows give the same bytes in every build.
        .set_created_by("localrsi".to_owned());
    for leaf in leaves.columns() {
        let float = matches!(
            leaf.physical_type(),
            PhysicalType::FLOAT | PhysicalType::DOUBLE
        ) || leaf.logical_type_ref() == Some(&LogicalType::Float16);
        if float {
            // They would not mention `NaN`, and the engine would believe them.
            let none = EnabledStatistics::None;
            properties = properties.set_column_statistics_enabled(leaf.path().clone(), none);
        }
    }
    ArrowWriter::try_new(file, schema, Some(properties.build())).map_err(unsupported)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Part {
    table: TableRef,
    file: String,
    rows: u64,
    hash: ContentHash,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Side {
    directory: String,
    partition: Partition,
    parts: Vec<Part>,
}

/// What was written. Holds the catalog that was in force, so a resumed run gets the same one.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Manifest {
    schema_version: u32,
    split_hash: ContentHash,
    split: VaultSplitSpec,
    pub(crate) inner: Option<InnerSplit>,
    /// The entity rule beside a temporal split (`11e`, P2-H1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    isolation: Option<Isolation>,
    pub(crate) catalog: SchemaCatalog,
    sides: Vec<Side>,
    pub(crate) quarantined_rows: u64,
}

/// What to write, and from where.
#[derive(Clone, Copy)]
pub(crate) struct Job<'a> {
    pub(crate) source: &'a Backend,
    pub(crate) reads: &'a Sides<'a>,
    /// Describes the files. Its dialect can differ from that of `source`.
    pub(crate) catalog: &'a SchemaCatalog,
    pub(crate) split: &'a VaultSplitSpec,
    pub(crate) inner: Option<&'a InnerSplit>,
    pub(crate) isolation: Option<&'a Isolation>,
    pub(crate) sides: &'a [Partition],
    /// Rows of the tables that the split divides.
    pub(crate) divided_rows: u64,
}

/// What the partition files of a run have to be made from, to be used again.
#[derive(Debug, Clone)]
pub(crate) struct Expected {
    pub(crate) split: VaultSplitSpec,
    pub(crate) isolation: Option<Isolation>,
    /// Fingerprint of the catalog of the source that is open now.
    pub(crate) dataset: ContentHash,
    pub(crate) folds: bool,
}

/// The partition files of one run.
#[derive(Debug, Clone)]
pub(crate) struct Partitions {
    root: PathBuf,
    pub(crate) manifest: Manifest,
}

fn directory(partition: Partition) -> String {
    match partition {
        Partition::Discovery => "discovery".to_owned(),
        Partition::SealedVault => "vault".to_owned(),
        Partition::Fit { fold } => format!("fit-{fold}"),
        Partition::InnerHoldout { fold } => format!("inner-{fold}"),
        // Never written: it would hold vault rows next to the others.
        Partition::Unfiltered => "unfiltered".to_owned(),
    }
}

pub(crate) fn root_of(run_dir: &Path) -> Result<PathBuf, DataError> {
    let root = run_dir.join("partitions");
    std::path::absolute(&root).map_err(|error| file_error("find", &root, &error))
}

impl Partitions {
    /// Finds what an earlier process wrote for the same split. Every file is checked against
    /// its hash. A directory for another split is not used.
    ///
    /// The files must come from the data that is open now: the same split and table names can
    /// belong to another dataset, whose rows would then pass for this one's. The fingerprint of
    /// the stored catalog decides, and a mismatch is refused (`11e`, C-1).
    pub(crate) async fn resume(
        root: PathBuf,
        expected: Expected,
    ) -> Result<Option<Self>, DataError> {
        let split_hash = crate::plan::split_hash(&expected.split)?;
        let load = move || {
            let path = root.join(MANIFEST);
            let text = match fs::read(&path) {
                Ok(text) => text,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(file_error("read", &path, &error)),
            };
            let Ok(manifest) = serde_json::from_slice::<Manifest>(&text) else {
                return Ok(None);
            };
            let has_folds = manifest.inner.is_some();
            if manifest.schema_version != MANIFEST_VERSION
                || manifest.split_hash != split_hash
                || manifest.split != expected.split
                || manifest.isolation != expected.isolation
                || (expected.folds && !has_folds)
            {
                return Ok(None);
            }
            if manifest.catalog.dataset_fingerprint != expected.dataset {
                return Err(connect(
                    "the partition files of this run were made from another dataset than the \
                     source holds now; they are neither used nor overwritten",
                ));
            }
            for side in &manifest.sides {
                for part in &side.parts {
                    let path = root.join(&side.directory).join(&part.file);
                    let hash =
                        hash_file(&path).map_err(|error| file_error("read", &path, &error))?;
                    if hash != part.hash {
                        return Err(connect("a partition file changed after it was written"));
                    }
                }
            }
            Ok(Some(Self { root, manifest }))
        };
        tokio::task::spawn_blocking(load).await.map_err(lost_task)?
    }

    /// Writes one side after the other. The policy seals every read, so the predicate that fills a
    /// file is the predicate that guards queries. An entity rule can only take rows away.
    ///
    /// Refuses when `root` already holds a manifest: those are the sealed files of a run, for
    /// another split or without the folds asked for, and they are its evidence. They are never
    /// cleared (`11`, C-1). A directory without a manifest is the remains of a killed process.
    pub(crate) async fn write(root: PathBuf, job: Job<'_>) -> Result<Self, DataError> {
        let manifest = root.join(MANIFEST);
        let sealed = tokio::task::spawn_blocking(move || manifest.try_exists())
            .await
            .map_err(lost_task)?
            .map_err(|error| file_error("read", Path::new(MANIFEST), &error))?;
        if sealed {
            return Err(connect(
                "the partition files of this run were sealed with another split or without inner \
                 folds; they are never overwritten",
            ));
        }
        let mut written = Vec::new();
        for partition in job.sides {
            let name = directory(*partition);
            let target = root.join(&name);
            let fresh = target.clone();
            tokio::task::spawn_blocking(move || {
                clear_dir(&fresh)?;
                create_dir(&fresh)
            })
            .await
            .map_err(lost_task)?
            .map_err(|error| file_error("create", &target, &error))?;
            let parts = job.split.tables.iter().enumerate().map(|(number, table)| {
                let file = format!("t{number:05}.parquet");
                write_table(job, table, *partition, target.join(&file))
            });
            let parts = futures_util::stream::iter(parts)
                .buffered(job.source.parallelism())
                .try_collect()
                .await?;
            written.push(Side {
                directory: name,
                partition: *partition,
                parts,
            });
        }
        let mut manifest = Manifest {
            schema_version: MANIFEST_VERSION,
            split_hash: crate::plan::split_hash(job.split)?,
            split: job.split.clone(),
            inner: job.inner.cloned(),
            isolation: job.isolation.cloned(),
            catalog: job.catalog.clone(),
            sides: written,
            quarantined_rows: 0,
        };
        let placed =
            manifest.placed(Partition::Discovery) + manifest.placed(Partition::SealedVault);
        manifest.quarantined_rows = job.divided_rows.saturating_sub(placed);
        let text = serde_json::to_vec_pretty(&manifest)
            .map_err(|_| connect("the partition manifest cannot be written"))?;
        let path = root.join(MANIFEST);
        tokio::task::spawn_blocking(move || {
            replace_file(&path, &text).map_err(|error| file_error("write", &path, &error))
        })
        .await
        .map_err(lost_task)??;
        Ok(Self { root, manifest })
    }

    /// A context over one side and nothing else.
    pub(crate) async fn engine(
        &self,
        partition: Partition,
        memory: Arc<AtomicU64>,
    ) -> Result<Engine, DataError> {
        let side = self.manifest.side(partition);
        let side = side.ok_or_else(|| connect("a partition was not written"))?;
        let engine = Engine::new(memory, Statistics::Used);
        for part in &side.parts {
            let file = self.root.join(&side.directory).join(&part.file);
            engine.register(&part.table, &file).await?;
        }
        Ok(engine)
    }
}

impl Manifest {
    fn side(&self, partition: Partition) -> Option<&Side> {
        self.sides.iter().find(|side| side.partition == partition)
    }

    /// Rows of one side without static tables, which are on both.
    pub(crate) fn placed(&self, partition: Partition) -> u64 {
        let split = |table: &TableRef| {
            let mut tables = self.split.tables.iter();
            tables.any(|entry| entry.table == *table && !crate::plan::is_static(&entry.class))
        };
        self.side(partition).map_or(0, |side| {
            let parts = side.parts.iter().filter(|part| split(&part.table));
            parts.map(|part| part.rows).sum()
        })
    }
}

async fn write_table(
    job: Job<'_>,
    entry: &TableSplit,
    partition: Partition,
    target: PathBuf,
) -> Result<Part, DataError> {
    let table = &entry.table;
    let statement = job.reads.statement(entry, partition)?;
    // The columns of the statement are visible columns, then withheld keys. Their types are
    // looked up by name.
    let schema = job
        .catalog
        .tables
        .iter()
        .find(|entry| entry.table == *table);
    let columns = schema.map_or(&[][..], |schema| &schema.columns);
    let (schema, mut batches) = job.source.stream(&statement, columns).await?;

    let (sender, mut receiver) = tokio::sync::mpsc::channel(QUEUE);
    let file = target.file_name().unwrap_or_default().to_string_lossy();
    let file = file.into_owned();
    let writer = tokio::task::spawn_blocking(move || {
        let failed = |error: io::Error| file_error("write", &target, &error);
        let output = create_file(&target).map_err(failed)?;
        let mut writer = parquet_writer(output, schema)?;
        let mut rows = 0;
        while let Some(batch) = receiver.blocking_recv() {
            let batch: arrow_array::RecordBatch = batch;
            rows += batch.num_rows() as u64;
            let full = |_| connect("a partition file cannot be written; is the disk full?");
            writer.write(&batch).map_err(full)?;
        }
        let output = writer
            .into_inner()
            .map_err(|_| connect("a partition file cannot be finished"))?;
        output.sync_all().map_err(failed)?;
        Ok::<_, DataError>((rows, hash_file(&target).map_err(failed)?))
    });
    let mut broken = Ok(());
    while let Some(batch) = batches.next().await {
        match batch {
            Ok(batch) => {
                if sender.send(batch).await.is_err() {
                    break; // the writer failed and reports why
                }
            }
            Err(error) => {
                broken = Err(error);
                break;
            }
        }
    }
    drop(sender);
    let (rows, hash) = writer.await.map_err(lost_task)??;
    broken?;
    Ok(Part {
        table: table.clone(),
        file,
        rows,
        hash,
    })
}
