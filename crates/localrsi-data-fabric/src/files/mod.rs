//! Local files: discovery, table names, staging as Parquet, content hashes.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicU64},
};

use arrow_schema::{DataType, Field};
use futures_util::{StreamExt, TryStreamExt};
use localrsi_types::{
    data::{ColumnAccess, ColumnSchema, LogicalType, TableRef, TableSchema},
    error::DataError,
    id::ContentHash,
};

use crate::{
    engine::{Engine, Statistics},
    private::{PrivateDir, create_file},
    reason::{connect, file as file_error, lost_task},
};

mod duckdb;
mod text;

pub use duckdb::DuckDb;
use text::{TextFormat, TextTable};

/// Field metadata that marks text as JSON.
pub(crate) const JSON_MARKER: &str = "localrsi.json";
const MAX_TABLES: usize = 5_000;
/// Files read at the same time.
const PARALLEL_FILES: usize = 4;

/// What happened to one input file. Nothing is dropped without an entry here (FR-007).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableIntake {
    pub table: TableRef,
    pub rows: u64,
    /// Records that could not be read and are in no partition.
    pub malformed_rows: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Parquet,
    Text(TextFormat),
    DuckDb,
}

fn format_of(path: &Path) -> Option<Format> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match extension.as_str() {
        "parquet" | "pq" => Format::Parquet,
        "csv" => Format::Text(TextFormat::Delimited(b',')),
        "tsv" => Format::Text(TextFormat::Delimited(b'\t')),
        "jsonl" | "ndjson" => Format::Text(TextFormat::JsonLines),
        "duckdb" | "ddb" => Format::DuckDb,
        _ => return None,
    })
}

/// `*` and `?` in a file name. Iterative, so it takes at most `pattern * name` steps.
fn matches_pattern(pattern: &str, name: &str) -> bool {
    let (pattern, name) = (
        pattern.chars().collect::<Vec<_>>(),
        name.chars().collect::<Vec<_>>(),
    );
    let (mut p, mut n) = (0, 0);
    let mut star = None;
    while n < name.len() {
        match pattern.get(p) {
            Some('*') => {
                star = Some((p, n));
                p += 1;
            }
            Some(c) if *c == '?' || *c == name[n] => (p, n) = (p + 1, n + 1),
            _ => match star {
                Some((at, taken)) => {
                    star = Some((at, taken + 1));
                    (p, n) = (at + 1, taken + 1);
                }
                None => return false,
            },
        }
    }
    pattern[p..].iter().all(|c| *c == '*')
}

/// Expands directories and patterns. The result is sorted, so table order never depends on the
/// file system.
fn expand(inputs: &[PathBuf]) -> Result<Vec<(PathBuf, Format)>, DataError> {
    let mut found = BTreeMap::new();
    for input in inputs {
        let name = input.file_name().unwrap_or_default().to_string_lossy();
        let is_pattern = name.contains(['*', '?']) && !input.exists();
        if !is_pattern && !input.is_dir() {
            let format = format_of(input).ok_or_else(|| {
                connect(format!(
                    "`{name}` is not a .parquet, .csv, .tsv, .jsonl or .duckdb file"
                ))
            })?;
            File::open(input).map_err(|error| file_error("open", input, &error))?;
            found.insert(input.clone(), format);
            continue;
        }
        let directory = match input.parent().filter(|_| is_pattern) {
            Some(parent) if parent.as_os_str().is_empty() => Path::new("."),
            Some(parent) => parent,
            None => input,
        };
        let failed = |error: io::Error| file_error("list", directory, &error);
        for entry in fs::read_dir(directory).map_err(failed)? {
            let path = entry.map_err(failed)?.path();
            let file = path.file_name().unwrap_or_default().to_string_lossy();
            if (is_pattern && !matches_pattern(&name, &file)) || !path.is_file() {
                continue;
            }
            if let Some(format) = format_of(&path) {
                found.insert(path, format);
            } else if is_pattern {
                return Err(connect(format!("`{file}` has no supported file type")));
            }
        }
    }
    if found.is_empty() {
        return Err(connect("the source contains no data files"));
    }
    if found.len() > MAX_TABLES {
        return Err(connect("the source contains more than 5,000 files"));
    }
    Ok(found.into_iter().collect())
}

/// A table as Parquet, in place or staged.
pub(crate) struct Prepared {
    pub(crate) table: TableRef,
    pub(crate) file: PathBuf,
    malformed: u64,
    /// `blake3` of the file that the operator supplied.
    content: ContentHash,
}

pub(crate) fn hash_file(path: &Path) -> io::Result<ContentHash> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(File::open(path)?)?;
    Ok(ContentHash(*hasher.finalize().as_bytes()))
}

fn prepare(
    path: &Path,
    format: TextFormat,
    table: TableRef,
    target: PathBuf,
) -> Result<Prepared, DataError> {
    let unreadable = |error: io::Error| file_error("read", path, &error);
    let content = hash_file(path).map_err(unreadable)?;
    let scanned = TextTable::scan(path, format).map_err(unreadable)?;
    if scanned.malformed > 0 {
        tracing::warn!(
            table = %table,
            malformed = scanned.malformed,
            rows = scanned.rows,
            "records could not be read"
        );
    }
    let output = create_file(&target).map_err(|error| file_error("create", &target, &error))?;
    let mut writer = crate::partition::parquet_writer(output, Arc::clone(&scanned.schema))?;
    scanned
        .convert(path, |batch| writer.write(&batch).map_err(io::Error::other))
        .map_err(unreadable)?;
    writer
        .close()
        .map_err(|_| connect("cannot finish a staged file"))?;
    Ok(Prepared {
        table,
        file: target,
        malformed: scanned.malformed,
        content,
    })
}

/// Raw files, before the split. Only the planner and the partition writer read them.
pub(crate) struct RawFiles {
    pub(crate) engine: Engine,
    pub(crate) tables: Vec<TableSchema>,
    pub(crate) intake: Vec<TableIntake>,
    /// One per input file, in order.
    pub(crate) contents: Vec<ContentHash>,
    /// Converted copies. They hold vault rows, so they go away with this value.
    pub(crate) staging: PrivateDir,
}

impl RawFiles {
    pub(crate) async fn open(
        inputs: Vec<PathBuf>,
        staging: PrivateDir,
        duckdb: &DuckDb,
    ) -> Result<Self, DataError> {
        let files = tokio::task::spawn_blocking(move || expand(&inputs))
            .await
            .map_err(lost_task)??;
        let mut prepared = Vec::new();
        let mut texts = Vec::new();
        for (number, (path, format)) in files.into_iter().enumerate() {
            let table = TableRef {
                schema: None,
                name: path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            };
            match format {
                Format::Parquet => {
                    let file = std::path::absolute(&path)
                        .map_err(|error| file_error("find", &path, &error))?;
                    let hashed = file.clone();
                    let content = tokio::task::spawn_blocking(move || hash_file(&hashed))
                        .await
                        .map_err(lost_task)?
                        .map_err(|error| file_error("read", &path, &error))?;
                    prepared.push(Prepared {
                        table,
                        file,
                        malformed: 0,
                        content,
                    });
                }
                Format::Text(format) => {
                    let target = staging.path().join(format!("t{number:05}.parquet"));
                    texts.push(async move {
                        tokio::task::spawn_blocking(move || prepare(&path, format, table, target))
                            .await
                            .map_err(lost_task)?
                    });
                }
                Format::DuckDb => {
                    let hashed = path.clone();
                    let content = tokio::task::spawn_blocking(move || hash_file(&hashed))
                        .await
                        .map_err(lost_task)?
                        .map_err(|error| file_error("read", &path, &error))?;
                    let target = staging.path().join(format!("d{number:05}"));
                    let exported = duckdb.export(&path, &target).await?;
                    prepared.extend(exported.into_iter().map(|(table, file)| Prepared {
                        table,
                        file,
                        malformed: 0,
                        content,
                    }));
                }
            }
        }
        let texts = futures_util::stream::iter(texts).buffered(PARALLEL_FILES);
        prepared.extend(texts.try_collect::<Vec<_>>().await?);
        prepared.sort_by(|a, b| a.table.cmp(&b.table));
        if let Some(pair) = prepared.windows(2).find(|w| w[0].table == w[1].table) {
            return Err(connect(format!("two files give table {}", pair[0].table)));
        }

        // The planner is not an agent query, so it has its own meter.
        let engine = Engine::new(Arc::new(AtomicU64::new(0)), Statistics::Ignored);
        let (mut tables, mut intake) = (Vec::new(), Vec::new());
        for item in &prepared {
            engine
                .register(&item.table, &item.file)
                .await
                .map_err(|_| connect(format!("table {} is not readable Parquet", item.table)))?;
            let schema = engine.schema_of(&item.table).await?;
            tables.push(TableSchema {
                table: item.table.clone(),
                columns: schema.fields().iter().map(|field| column(field)).collect(),
                primary_key: Vec::new(),
                row_estimate: 0,
            });
            intake.push(TableIntake {
                table: item.table.clone(),
                rows: 0,
                malformed_rows: item.malformed,
            });
        }
        Ok(Self {
            engine,
            tables,
            intake,
            contents: prepared.iter().map(|item| item.content).collect(),
            staging,
        })
    }
}

fn column(field: &Field) -> ColumnSchema {
    ColumnSchema {
        name: field.name().clone(),
        logical_type: if field.metadata().contains_key(JSON_MARKER) {
            LogicalType::Json
        } else {
            logical_type(field.data_type())
        },
        nullable: field.is_nullable(),
        access: ColumnAccess::Clear,
        null_fraction: None,
        distinct_estimate: None,
    }
}

pub(crate) fn logical_type(data_type: &DataType) -> LogicalType {
    use DataType as D;
    match data_type {
        D::Boolean => LogicalType::Bool,
        D::Int8 | D::Int16 | D::Int32 | D::Int64 => LogicalType::Int,
        D::UInt8 | D::UInt16 | D::UInt32 | D::UInt64 => LogicalType::Int,
        D::Float16 | D::Float32 | D::Float64 => LogicalType::Float,
        D::Decimal32(precision, scale)
        | D::Decimal64(precision, scale)
        | D::Decimal128(precision, scale) => LogicalType::Decimal {
            precision: *precision,
            scale: *scale,
        },
        D::Utf8 | D::LargeUtf8 | D::Utf8View => LogicalType::Text,
        D::Binary | D::LargeBinary | D::BinaryView | D::FixedSizeBinary(_) => LogicalType::Bytes,
        D::Date32 | D::Date64 => LogicalType::Date,
        D::Timestamp(_, zone) => LogicalType::Timestamp {
            utc: zone.is_some(),
        },
        D::Dictionary(_, values) => logical_type(values),
        other => LogicalType::Other {
            // `List(Int64)` and similar. Type names come from the schema, not from values.
            name: other.to_string().chars().take(64).collect(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_match_whole_names() {
        for (pattern, name, expected) in [
            ("*.csv", "a.csv", true),
            ("*.csv", "a.csv.gz", false),
            ("o?ders*", "orders_2026.csv", true),
            ("*a*b*c", "xxaxxbxxc", true),
            ("*a*b*c", "xxaxxcxxb", false),
            ("", "", true),
            ("**", "é", true),
            ("?", "é", true),
        ] {
            assert_eq!(matches_pattern(pattern, name), expected, "{pattern} {name}");
        }
        // Exponential in a backtracking matcher.
        assert!(!matches_pattern(&"*a".repeat(40), &"a".repeat(39)));
    }

    #[test]
    fn errors_name_the_file_and_not_its_directory() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("orders.csv");
        let error = expand(&[missing]).unwrap_err().to_string();
        assert!(error.contains("orders.csv"), "{error}");
        assert!(!error.contains(&*dir.path().to_string_lossy()), "{error}");
        let empty = expand(&[dir.path().to_owned()]).unwrap_err();
        assert!(empty.to_string().contains("no data files"));
        assert!(expand(&[dir.path().join("x.xlsx")]).is_err());
    }
}
