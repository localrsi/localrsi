//! DuckDB files, through the user's own `duckdb` program (FR-010, D-9).
//!
//! The program opens the database read-only and copies each table to a Parquet file in the
//! private staging directory. `libduckdb` is not linked, because of the size limit (NFR-035).

use std::{
    io,
    path::{Path, PathBuf},
    process::{Output, Stdio},
    time::Duration,
};

use localrsi_types::{data::TableRef, error::DataError};
use serde::Deserialize;
use tokio::process::Command;

use crate::{
    private::create_dir,
    reason::{connect, file as file_error},
    sql::{identifier, literal},
};

const LIST_TIMEOUT: Duration = Duration::from_secs(60);
const EXPORT_TIMEOUT: Duration = Duration::from_secs(4 * 3_600);

const LIST_TABLES: &str = "SELECT schema_name, table_name FROM duckdb_tables() \
    WHERE NOT internal AND NOT temporary ORDER BY schema_name, table_name";

/// The `duckdb` command line program.
#[derive(Debug, Clone)]
pub struct DuckDb {
    program: PathBuf,
}

impl Default for DuckDb {
    /// Found through `PATH`.
    fn default() -> Self {
        Self::at(PathBuf::from("duckdb"))
    }
}

#[derive(Deserialize)]
struct Listed {
    schema_name: String,
    table_name: String,
}

impl DuckDb {
    #[must_use]
    pub fn at(program: PathBuf) -> Self {
        Self { program }
    }

    async fn run(&self, database: &Path, sql: &str, limit: Duration) -> Result<Output, DataError> {
        // No start-up file, because it could contain any command. No extensions from the
        // network (NFR-015).
        let sql = format!(
            "SET autoinstall_known_extensions = false; \
             SET autoload_known_extensions = false; {sql};"
        );
        let child = Command::new(&self.program)
            .args([
                "-readonly",
                "-init",
                "/dev/null",
                "-batch",
                "-bail",
                "-json",
            ])
            .arg("-c")
            .arg(sql)
            .arg(database)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn();
        let child = child.map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => connect(
                "reading a DuckDB file needs the `duckdb` program: install it with \
                 `brew install duckdb` or from https://duckdb.org/install",
            ),
            kind => connect(format!("cannot start `duckdb`: {kind}")),
        })?;
        let output = tokio::time::timeout(limit, child.wait_with_output())
            .await
            .map_err(|_| connect("`duckdb` took too long and was stopped"))?
            .map_err(|error| connect(format!("`duckdb` failed: {}", error.kind())))?;
        if output.status.success() {
            Ok(output)
        } else {
            // Its messages can quote values, so only the status is shown.
            let status = output.status.code();
            Err(connect(format!(
                "`duckdb` could not read the database (exit status {status:?})"
            )))
        }
    }

    /// Copies every table to `<target>/<n>.parquet`.
    pub(crate) async fn export(
        &self,
        database: &Path,
        target: &Path,
    ) -> Result<Vec<(TableRef, PathBuf)>, DataError> {
        create_dir(target).map_err(|error| file_error("create", target, &error))?;
        let database =
            std::path::absolute(database).map_err(|error| file_error("find", database, &error))?;
        let target =
            std::path::absolute(target).map_err(|error| file_error("find", target, &error))?;
        let listed = self.run(&database, LIST_TABLES, LIST_TIMEOUT).await?;
        let listed = match listed.stdout.trim_ascii() {
            // No rows give no output in some versions.
            [] => Vec::new(),
            text => serde_json::from_slice::<Vec<Listed>>(text)
                .map_err(|_| connect("`duckdb` returned an unexpected table list"))?,
        };
        if listed.is_empty() {
            return Err(connect("the DuckDB file contains no tables"));
        }
        let mut copies = Vec::new();
        let mut tables = Vec::new();
        for (number, table) in listed.into_iter().enumerate() {
            let file = target.join(format!("{number}.parquet"));
            let Some(path) = file.to_str() else {
                return Err(connect("the run directory has a name that is not UTF-8"));
            };
            copies.push(format!(
                "COPY (SELECT * FROM {}.{}) TO {} (FORMAT PARQUET)",
                identifier(&table.schema_name),
                identifier(&table.table_name),
                literal(path)
            ));
            let schema = Some(table.schema_name).filter(|schema| schema != "main");
            let table = TableRef {
                schema,
                name: table.table_name,
            };
            tables.push((table, file));
        }
        // One process, so that all tables come from one state of the database.
        self.run(&database, &copies.join("; "), EXPORT_TIMEOUT)
            .await?;
        for (table, file) in &tables {
            if !file.is_file() {
                return Err(connect(format!("`duckdb` did not export table {table}")));
            }
        }
        Ok(tables)
    }
}
