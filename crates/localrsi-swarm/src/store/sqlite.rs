//! Opening the SQLite files with the settings of `02` section 6.2, and running recipes on them.

use std::{
    fs::{File, TryLockError},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

use localrsi_types::{
    error::{Cause, StoreError},
    id::RunId,
    time::{Clock, UnixMillis},
};
use sqlx::{
    Arguments, AssertSqlSafe, Connection, Sqlite, SqliteConnection, SqlitePool,
    migrate::Migrator,
    sqlite::{
        SqliteArguments, SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteRow,
        SqliteSynchronous,
    },
};

use super::{
    access::Writer,
    memo::MemoSize,
    private,
    recipes::{Recipe, Statement},
};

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
    pub(crate) checkpoints: SqlitePool,
    pub vault_ledger: SqlitePool,
    pub memo: SqlitePool,
    pub(crate) memo_size: tokio::sync::Mutex<MemoSize>,
    pub project: SqlitePool,
    clock: Arc<dyn Clock>,
    /// `runs/<run_id>`.
    pub(crate) dir: PathBuf,
    /// The run that this process holds.
    pub(crate) run: RunId,
    /// Taken for each write to `state`.
    pub(crate) writer: tokio::sync::Mutex<Writer>,
    /// `false` in tests that end processes and never cut the power.
    pub(crate) syncs: bool,
    /// Checkpoints in a row that did not copy the whole WAL.
    blocked: AtomicU32,
    /// Two at once would each hold a part of a pool and wait for the rest.
    pub(crate) shrinking: tokio::sync::Mutex<()>,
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

/// The row of `PRAGMA wal_checkpoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    /// Something kept it from finishing.
    pub busy: bool,
    /// Frames in the WAL, and how many of them are in the database now. -1 without a WAL.
    pub log: i64,
    pub copied: i64,
}

impl Checkpoint {
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        !self.busy && self.copied >= self.log
    }
}

/// Checkpoints in a row that may stay unfinished. A reader of one is normal: it ends soon.
const BLOCKED_CLOSES: u32 = 3;

impl Databases {
    pub async fn open(project_dir: &Path, run_id: RunId) -> Result<Self, StoreError> {
        let run_dir = project_dir.join("runs").join(run_id.to_string());
        private::dir_in(project_dir, &run_dir).map_err(backend)?;
        let lock = private::create(&run_dir.join("lock")).map_err(backend)?;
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
            memo_size: tokio::sync::Mutex::default(),
            project: open(project, 1, Some(&PROJECT)).await?,
            clock: Arc::new(HostClock),
            dir: run_dir,
            run: run_id,
            writer: tokio::sync::Mutex::default(),
            syncs: true,
            blocked: AtomicU32::new(0),
            shrinking: tokio::sync::Mutex::new(()),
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
    ///
    /// A reader that never ends blocks this every time, and the WAL and its index then grow for
    /// the whole run (`11b`, P2-M3). After [`BLOCKED_CLOSES`] checkpoints in a row that did not
    /// finish, the operator is told, and the readers that nobody uses are replaced by new ones.
    pub async fn checkpoint(&self, truncate: bool) -> Result<Checkpoint, StoreError> {
        let done = self.copy_wal(truncate).await?;
        if done.is_complete() {
            self.blocked.store(0, Ordering::Relaxed);
            return Ok(done);
        }
        let blocked = self.blocked.fetch_add(1, Ordering::Relaxed) + 1;
        if !blocked.is_multiple_of(BLOCKED_CLOSES) {
            return Ok(done);
        }
        let wal = tokio::fs::metadata(self.dir.join("state.db-wal")).await;
        let released = self.release_idle_readers().await;
        tracing::warn!(
            wal_bytes = wal.map_or(0, |file| file.len()),
            frames = done.log,
            copied = done.copied,
            busy = done.busy,
            checkpoints = blocked,
            released,
            "the write-ahead log of the run cannot be checkpointed, because something still reads it"
        );
        self.copy_wal(false).await
    }

    async fn copy_wal(&self, truncate: bool) -> Result<Checkpoint, StoreError> {
        let mode = if truncate {
            "PRAGMA wal_checkpoint(TRUNCATE)"
        } else {
            "PRAGMA wal_checkpoint(PASSIVE)"
        };
        let (busy, log, copied): (i64, i64, i64) = sqlx::query_as(mode)
            .fetch_one(&self.checkpoints)
            .await
            .map_err(backend)?;
        Ok(Checkpoint {
            busy: busy != 0,
            log,
            copied,
        })
    }

    /// Closes the readers that are in the pool, which opens others when they are needed. One that
    /// kept a snapshot for some reason loses it. Returns how many there were.
    async fn release_idle_readers(&self) -> usize {
        // All are taken first, or the pool could hand out a new one in place of the next old one.
        let idle: Vec<_> = std::iter::from_fn(|| self.readers.try_acquire()).collect();
        let count = idle.len();
        for reader in idle {
            // It is gone even if it could not say goodbye.
            drop(reader.close().await);
        }
        count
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

/// Copies the Vault ledger of a project into a new file, as it is at one moment. Returns false if
/// the project has none.
///
/// Copying `vault-ledger.db` and its `-wal` as files is a race: another process may checkpoint in
/// between, and SQLite deletes the WAL when its last connection closes, so the copy failed or
/// could miss a charge. This is one read transaction.
pub async fn copy_vault_ledger(from: &Path, to: &Path) -> Result<bool, StoreError> {
    let file = from.join("vault-ledger.db");
    if !file.try_exists().map_err(backend)? {
        return Ok(false);
    }
    let copy = to.join("vault-ledger.db");
    // `VACUUM INTO` accepts an empty file and keeps its mode, `0600` (`11`, M-1).
    super::private::create(&copy).map_err(backend)?;
    let copy = copy
        .to_str()
        .ok_or_else(|| backend("the path of the copy is not UTF-8"))?;
    let options = settings(&file, 512).create_if_missing(false);
    let mut ledger = SqliteConnection::connect_with(&options)
        .await
        .map_err(backend)?;
    let copied = sqlx::query("VACUUM INTO ?1")
        .bind(copy)
        .execute(&mut ledger)
        .await;
    ledger.close().await.map_err(backend)?;
    copied.map(|_| true).map_err(backend)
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
    private::database(options.get_filename()).map_err(backend)?;
    let pool = SqlitePoolOptions::new()
        .min_connections(connections)
        .max_connections(connections)
        // The file is on this machine, so a connection that was fine a moment ago is still fine.
        .test_before_acquire(false)
        // `sqlx` replaces a connection after 30 minutes, or 10 without work. The new one of the
        // writer would not sync, while [`Writer`] says that it does, so a barrier would not hold.
        .max_lifetime(None)
        .idle_timeout(None)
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
        let query = prepared(statement, values)?;
        row = query.fetch_optional(&mut *connection).await?;
    }
    Ok(row)
}

pub(crate) type Bound = sqlx::query::Query<'static, Sqlite, SqliteArguments>;

/// A [`Value`] that waits.
pub(crate) enum Owned {
    Null,
    Int(i64),
    Real(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl From<Value<'_>> for Owned {
    fn from(value: Value<'_>) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Int(value) => Self::Int(value),
            Value::Real(value) => Self::Real(value),
            Value::Text(value) => Self::Text(value.to_owned()),
            Value::Blob(value) => Self::Blob(value.to_vec()),
        }
    }
}

pub(crate) fn of<'a>(values: &[(&str, Value<'a>)], param: &str) -> Result<Value<'a>, sqlx::Error> {
    let found = values.iter().find(|(name, _)| *name == param);
    let missing = || sqlx::Error::Protocol(format!("`{param}` is not bound"));
    found.map(|(_, value)| *value).ok_or_else(missing)
}

/// One value for each parameter of `sql`.
pub(crate) fn bound(sql: &str, values: impl Iterator<Item = Owned>) -> Result<Bound, sqlx::Error> {
    let mut arguments = SqliteArguments::default();
    for value in values {
        match value {
            Owned::Null => arguments.add(None::<i64>),
            Owned::Int(value) => arguments.add(value),
            Owned::Real(value) => arguments.add(value),
            Owned::Text(value) => arguments.add(value),
            Owned::Blob(value) => arguments.add(value),
        }
        .map_err(sqlx::Error::Encode)?;
    }
    Ok(sqlx::query_with(AssertSqlSafe(sql), arguments))
}

fn prepared(statement: &Statement, values: &[(&str, Value<'_>)]) -> Result<Bound, sqlx::Error> {
    let params = statement.params.iter();
    let found: Vec<Owned> = params
        .map(|param| of(values, param).map(Owned::from))
        .collect::<Result<_, _>>()?;
    bound(&statement.sqlite, found.into_iter())
}

/// As [`execute`], for a recipe that returns no row. How many rows it has changed. With `RETURNING`,
/// SQLite makes a temporary table for the answer, which takes longer than most of these statements.
/// So the ones that each step needs do without it.
pub async fn change(
    connection: &mut SqliteConnection,
    recipe: Recipe,
    values: &[(&str, Value<'_>)],
) -> Result<u64, sqlx::Error> {
    let mut changed = 0;
    for statement in recipe.statements() {
        let query = prepared(statement, values)?;
        changed = query.execute(&mut *connection).await?.rows_affected();
    }
    Ok(changed)
}
