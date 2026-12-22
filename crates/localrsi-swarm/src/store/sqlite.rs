//! Opening the SQLite files with the settings of `02` section 6.2, and running recipes on them.

use std::{
    fs::{self, File, TryLockError},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use localrsi_types::{
    error::{Cause, StoreError},
    id::RunId,
    time::{Clock, UnixMillis},
};
use sqlx::{
    AssertSqlSafe, SqliteConnection, SqlitePool,
    migrate::Migrator,
    sqlite::{
        SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteRow, SqliteSynchronous,
    },
};

use super::recipes::Recipe;

pub static STATE: Migrator = sqlx::migrate!("./migrations/state");
pub static VAULT_LEDGER: Migrator = sqlx::migrate!("./migrations/vault_ledger");
pub static MEMO: Migrator = sqlx::migrate!("./migrations/memo");
pub static PROJECT: Migrator = sqlx::migrate!("./migrations/project");
/// All four files in one schema.
#[cfg(feature = "postgres-store")]
pub static POSTGRES: Migrator = sqlx::migrate!("./migrations/postgres");

/// The files of one run and its project.
pub struct Databases {
    /// One connection, because SQLite has one writer.
    pub state: SqlitePool,
    pub readers: SqlitePool,
    /// The writer never checkpoints, so no commit pays for one (`08`, CP-14).
    checkpoints: SqlitePool,
    pub vault_ledger: SqlitePool,
    pub memo: SqlitePool,
    pub project: SqlitePool,
    clock: Arc<dyn Clock>,
    /// `runs/<run_id>`.
    pub(crate) dir: PathBuf,
    /// The run that this process holds.
    pub(crate) run: RunId,
    /// Taken for each write to `state`. Whether its connection syncs every commit.
    pub(crate) writer: tokio::sync::Mutex<bool>,
    /// `false` in tests that end processes and never cut the power.
    pub(crate) syncs: bool,
    /// Released by the kernel when the process ends (ARC-36).
    _lock: File,
}

/// For tools that open the files without a composition root. `open_sqlite` injects its caller's.
struct HostClock;

impl Clock for HostClock {
    fn now(&self) -> UnixMillis {
        let elapsed = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        UnixMillis(i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
    }
}

pub(crate) fn backend(error: impl Into<Cause>) -> StoreError {
    StoreError::Backend(error.into())
}

impl Databases {
    pub async fn open(project_dir: &Path, run_id: RunId) -> Result<Self, StoreError> {
        let run_dir = project_dir.join("runs").join(run_id.to_string());
        create_private_dir(&run_dir).map_err(backend)?;
        let lock = File::create(run_dir.join("lock")).map_err(backend)?;
        lock.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => StoreError::LeaseHeld { run: run_id },
            TryLockError::Error(error) => backend(error),
        })?;
        let state_file = run_dir.join("state.db");
        let ledger = settings(&project_dir.join("vault-ledger.db"), 512)
            .synchronous(SqliteSynchronous::Full)
            .pragma("fullfsync", "1");
        // `fullfsync` matters only while `synchronous` is `FULL`, which `Databases::begin` sets.
        let writer = settings(&state_file, 2048)
            .pragma("wal_autocheckpoint", "0")
            .pragma("fullfsync", "1");
        // As above, for the transactions of `Databases::begin_project`.
        let project = settings(&project_dir.join("project.db"), 512).pragma("fullfsync", "1");
        Ok(Self {
            state: open(writer, 1, Some(&STATE)).await?,
            readers: open(settings(&state_file, 2048).read_only(true), 2, None).await?,
            checkpoints: open(settings(&state_file, 512), 1, None).await?,
            vault_ledger: open(ledger, 1, Some(&VAULT_LEDGER)).await?,
            memo: open(settings(&project_dir.join("memo.db"), 512), 1, Some(&MEMO)).await?,
            project: open(project, 1, Some(&PROJECT)).await?,
            clock: Arc::new(HostClock),
            dir: run_dir,
            run: run_id,
            writer: tokio::sync::Mutex::new(false),
            syncs: true,
            _lock: lock,
        })
    }

    /// Replaces the host clock. Audit columns, leases and due times read this one.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    #[cfg(test)]
    pub(crate) fn without_sync(mut self) -> Self {
        self.syncs = false;
        self
    }

    pub(crate) fn now(&self) -> UnixMillis {
        self.clock.now()
    }

    /// After each epoch close. Copies what no reader blocks from the WAL of `state.db` into the
    /// database. With `truncate` it also waits for readers and empties the file.
    pub async fn checkpoint(&self, truncate: bool) -> Result<(), StoreError> {
        let mode = if truncate {
            "PRAGMA wal_checkpoint(TRUNCATE)"
        } else {
            "PRAGMA wal_checkpoint(PASSIVE)"
        };
        let done = sqlx::query(mode).execute(&self.checkpoints).await;
        done.map(drop).map_err(backend)
    }

    pub async fn close(&self) {
        for pool in [
            &self.readers,
            &self.checkpoints,
            &self.state,
            &self.vault_ledger,
            &self.memo,
            &self.project,
        ] {
            pool.close().await;
        }
    }
}

/// `0700`, as `02` section 6.1 asks. SQLite creates its side files with the mode of the database,
/// and nobody else can enter the directory.
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

#[must_use]
pub fn settings(file: &Path, cache_kib: u32) -> SqliteConnectOptions {
    SqliteConnectOptions::new()
        .filename(file)
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        .synchronous(SqliteSynchronous::Normal)
        .foreign_keys(true)
        .busy_timeout(Duration::from_secs(5))
        .pragma("cache_size", format!("-{cache_kib}"))
        .pragma("mmap_size", "0")
}

async fn open(
    options: SqliteConnectOptions,
    connections: u32,
    migrations: Option<&Migrator>,
) -> Result<SqlitePool, StoreError> {
    let pool = SqlitePoolOptions::new()
        .min_connections(connections)
        .max_connections(connections)
        .connect_with(options)
        .await
        .map_err(backend)?;
    if let Some(migrations) = migrations {
        migrations.run(&pool).await.map_err(backend)?;
    }
    Ok(pool)
}

/// A bound value.
#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
    Null,
    Int(i64),
    Real(f64),
    Text(&'a str),
    Blob(&'a [u8]),
}

/// Runs a recipe with parameters given by name and returns the first row of its last statement.
/// Run it inside a transaction. A missing parameter is an error; an unused one is ignored.
pub async fn execute(
    connection: &mut SqliteConnection,
    recipe: Recipe,
    values: &[(&str, Value<'_>)],
) -> Result<Option<SqliteRow>, sqlx::Error> {
    let mut row = None;
    for statement in recipe.statements() {
        let mut query = sqlx::query(AssertSqlSafe(statement.sqlite.as_str()));
        for param in &statement.params {
            let found = values.iter().find(|(name, _)| name == param);
            let (_, value) = found.ok_or_else(|| {
                sqlx::Error::Protocol(format!("{}: `{param}` is not bound", recipe.name()))
            })?;
            query = match *value {
                Value::Null => query.bind(None::<i64>),
                Value::Int(value) => query.bind(value),
                Value::Real(value) => query.bind(value),
                Value::Text(value) => query.bind(value.to_owned()),
                Value::Blob(value) => query.bind(value.to_vec()),
            };
        }
        row = query.fetch_optional(&mut *connection).await?;
    }
    Ok(row)
}
