//! PostgreSQL, read-only (FR-009, FR-026, spec `04` sections 2.7, 2.10 and 8).
//!
//! Connections go to an address that was resolved and checked once. Each session is set to
//! read-only and read back, each query runs in its own read-only transaction with a timeout, and
//! a query that is abandoned is cancelled on the server. Of a server error only the SQLSTATE is
//! read.

use std::{
    net::IpAddr,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use futures_util::StreamExt;
use localrsi_sql_vault::failure::from_sqlstate;
use localrsi_types::{
    data::{ColumnSchema, QueryLimits},
    error::{DataError, QueryFailure},
};
use sqlx::{
    AssertSqlSafe, ConnectOptions, Executor, Row, SqlSafeStr, Statement,
    postgres::{PgConnectOptions, PgConnection, PgSslMode},
};
use tokio::sync::{Semaphore, mpsc};

use crate::{
    dsn::{Dsn, SslMode},
    engine::{BatchStream, Fetched},
    net::{Pinned, Resolve, pin},
    reason::{connect, execute, redacted},
};

mod catalog;
mod decode;

pub(crate) use catalog::{Declared, DeclaredLink};
use decode::Decoder;

/// FR-009.
const POOL: usize = 4;
/// The client waits this much longer than the server before it cancels (SQL-51).
const DEADLINE_MARGIN: Duration = Duration::from_secs(2);
const BATCH_ROWS: usize = 8_192;
const OLDEST_VERSION: u32 = 140_000;

/// SQL-71. Parallel plans and synchronized scans would make row order depend on other sessions.
const SESSION: &str = "SET default_transaction_read_only = on; \
    SET search_path = ''; \
    SET TimeZone = 'UTC'; \
    SET standard_conforming_strings = on; \
    SET client_encoding = 'UTF8'; \
    SET extra_float_digits = 3; \
    SET bytea_output = 'hex'; \
    SET lock_timeout = 1000; \
    SET idle_in_transaction_session_timeout = 60000; \
    SET max_parallel_workers_per_gather = 0; \
    SET synchronize_seqscans = off";

const READ_BACK: &str = "SELECT current_setting('default_transaction_read_only') = 'on' \
    AND current_setting('search_path') IN ('', '\"\"') \
    AND current_setting('TimeZone') = 'UTC' \
    AND current_setting('standard_conforming_strings') = 'on' \
    AND current_setting('client_encoding') = 'UTF8' \
    AND current_setting('server_encoding') = 'UTF8' \
    AND current_setting('extra_float_digits') = '3' \
    AND current_setting('lock_timeout') = '1s' \
    AND current_setting('idle_in_transaction_session_timeout') = '1min', \
    pg_catalog.pg_backend_pid()";

const ROLE: &str = "SELECT r.rolsuper, \
    pg_catalog.pg_has_role(r.oid, 'pg_read_server_files', 'MEMBER') \
    OR pg_catalog.pg_has_role(r.oid, 'pg_write_server_files', 'MEMBER') \
    OR pg_catalog.pg_has_role(r.oid, 'pg_execute_server_program', 'MEMBER'), \
    r.rolcreaterole OR r.rolcreatedb OR r.rolreplication OR r.rolbypassrls \
    OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c \
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
        WHERE c.relkind IN ('r', 'p') AND n.nspname <> 'information_schema' \
        AND left(n.nspname, 3) <> 'pg_' \
        AND pg_catalog.has_schema_privilege(n.oid, 'USAGE') \
        AND pg_catalog.has_table_privilege(c.oid, 'INSERT, UPDATE, DELETE, TRUNCATE')) \
    FROM pg_catalog.pg_roles r WHERE r.rolname = current_user";

/// SQL-60: nothing but the variant and the SQLSTATE is read.
fn failure(error: &sqlx::Error, timeout_ms: u64) -> DataError {
    match error {
        sqlx::Error::Database(error) => {
            from_sqlstate(&error.code().unwrap_or_default(), timeout_ms)
        }
        sqlx::Error::Io(_) | sqlx::Error::Tls(_) | sqlx::Error::WorkerCrashed => {
            execute(QueryFailure::SourceUnavailable)
        }
        _ => execute(QueryFailure::EngineRejected),
    }
}

fn unreachable(error: &sqlx::Error) -> DataError {
    let code = match error {
        sqlx::Error::Database(error) => error.code().unwrap_or_default().into_owned(),
        _ => String::new(),
    };
    connect(match (error, code.as_str()) {
        (_, "28P01" | "28000") => "the server refused the user, the password or the TLS mode",
        (_, "3D000") => "the database does not exist",
        (_, "53300") => "the server has no free connection",
        (sqlx::Error::Tls(_), _) => {
            "TLS failed: the server has no TLS, or its certificate is not trusted for this host"
        }
        (sqlx::Error::Io(_), _) => "the server does not answer on that address",
        _ => "the server refused the connection",
    })
}

/// One backend process of the server.
struct Session {
    connection: PgConnection,
    pid: i32,
}

/// Where to connect. Every address was checked before this value existed (NET-02).
pub(crate) struct Server {
    targets: Vec<PgConnectOptions>,
    connect_timeout: Duration,
    accept_writable_role: bool,
}

/// `new_without_pgpass` still reads `PG*` variables, so each one is overridden or refused.
fn options(dsn: &Dsn) -> Result<PgConnectOptions, DataError> {
    for name in ["PGOPTIONS", "PGSSLCERT", "PGSSLKEY"] {
        if std::env::var_os(name).is_some() {
            return Err(connect(format!(
                "environment variable {name} is set and not supported; unset it"
            )));
        }
    }
    let options = PgConnectOptions::new_without_pgpass()
        .username(&dsn.user)
        .password(dsn.password.as_ref().map_or("", |secret| secret.expose()))
        .database(&dsn.database)
        .application_name(&dsn.application_name)
        .extra_float_digits(3)
        .statement_cache_capacity(16)
        // An empty certificate list replaces `PGSSLROOTCERT`. Public roots are always there.
        .ssl_root_cert_from_pem(dsn.ca_certificate.clone().unwrap_or_default());
    // Its log lines contain the statement, and a sealed statement contains the split.
    Ok(options.disable_statement_logging())
}

fn tls(mode: SslMode, pinned: &Pinned) -> PgSslMode {
    match (pinned.is_loopback(), mode) {
        (true, SslMode::Disable) => PgSslMode::Disable,
        (true, SslMode::Prefer) => PgSslMode::Prefer,
        (true, SslMode::Verify) | (false, _) => PgSslMode::VerifyFull, // NET-06
    }
}

impl Server {
    pub(crate) async fn resolve(dsn: &Dsn, resolver: &dyn Resolve) -> Result<Self, DataError> {
        let base = options(dsn)?;
        let mut targets = Vec::new();
        for (host, port) in &dsn.hosts {
            if host.starts_with('/') {
                let socket = base.clone().port(*port).socket(Path::new(host));
                targets.push(socket.ssl_mode(PgSslMode::Disable));
                continue;
            }
            let pinned = pin(resolver, host, *port, dsn.private_networks).await?;
            let address: IpAddr = pinned.address;
            let target = base.clone().host(&pinned.host).hostaddr(address);
            targets.push(
                target
                    .port(pinned.port)
                    .ssl_mode(tls(dsn.ssl_mode, &pinned)),
            );
        }
        Ok(Self {
            targets,
            connect_timeout: Duration::from_secs(dsn.connect_timeout_s),
            accept_writable_role: dsn.accept_writable_role,
        })
    }

    async fn dial(&self) -> Result<PgConnection, DataError> {
        let mut last = connect("the connection string has no host");
        for target in &self.targets {
            match tokio::time::timeout(self.connect_timeout, target.connect()).await {
                Ok(Ok(connection)) => return Ok(connection),
                Ok(Err(error)) => last = unreachable(&error),
                Err(_) => last = connect("connecting to the server took too long"),
            }
        }
        Err(last)
    }

    /// Connects, then checks version, role and settings (SQL-70, SQL-71).
    async fn session(&self) -> Result<Session, DataError> {
        let mut connection = self.dial().await?;
        let setup = async {
            if connection
                .server_version_num()
                .is_some_and(|version| version < OLDEST_VERSION)
            {
                return Err(connect("PostgreSQL 14 or newer is needed"));
            }
            let broken = |error: sqlx::Error| failure(&error, 0);
            let role = connection.fetch_one(ROLE).await.map_err(broken)?;
            let flag = |at: usize| role.try_get::<bool, _>(at).unwrap_or(true);
            if flag(0) || flag(1) {
                return Err(DataError::Role {
                    reason: redacted(
                        "it is a superuser or can reach files of the server; \
                         create a role that can only read",
                    ),
                });
            }
            if flag(2) && !self.accept_writable_role {
                return Err(DataError::Role {
                    reason: redacted(
                        "it can write; use a read-only role or --accept-writable-role",
                    ),
                });
            }
            connection
                .execute(sqlx::raw_sql(SESSION))
                .await
                .map_err(broken)?;
            let row = connection.fetch_one(READ_BACK).await.map_err(broken)?;
            if !row.try_get::<bool, _>(0).unwrap_or(false) {
                return Err(connect(
                    "the server did not accept the read-only session settings, or its encoding \
                     is not UTF8",
                ));
            }
            row.try_get::<i32, _>(1).map_err(broken)
        };
        let pid = tokio::time::timeout(self.connect_timeout, setup)
            .await
            .map_err(|_| connect("setting up the session took too long"))??;
        Ok(Session { connection, pid })
    }

    /// Through another connection to the same address (SQL-51).
    async fn cancel(&self, pid: i32) {
        let cancelled = async {
            let mut connection = self.dial().await?;
            let query = sqlx::query("SELECT pg_catalog.pg_cancel_backend($1)").bind(pid);
            let sent = connection.execute(query).await;
            sent.map_err(|error| failure(&error, 0))
        };
        if cancelled.await.is_err() {
            tracing::warn!("a query could not be cancelled; the server timeout will end it");
        }
    }
}

/// A session in use. If it is dropped in the middle of a query, the query is cancelled and the
/// connection is closed.
struct Lease {
    session: Option<Session>,
    server: Arc<Server>,
}

impl Lease {
    fn connection(&mut self) -> Result<&mut PgConnection, DataError> {
        let session = self.session.as_mut();
        let session = session.ok_or_else(|| execute(QueryFailure::SourceUnavailable))?;
        Ok(&mut session.connection)
    }

    /// The session is idle again.
    fn release(mut self) -> Option<Session> {
        self.session.take()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        let (server, pid) = (Arc::clone(&self.server), session.pid);
        drop(session);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move { server.cancel(pid).await });
        }
    }
}

/// Transaction control around one statement. The timeout is a number, so it needs no quoting.
async fn control(lease: &mut Lease, sql: String) -> Result<(), DataError> {
    let sent = lease.connection()?;
    let sent = sent.execute(sqlx::raw_sql(AssertSqlSafe(sql))).await;
    sent.map(drop).map_err(|error| failure(&error, 0))
}

/// Runs a statement and decodes its rows. The extended protocol takes one command only (SQL-72).
async fn read(
    lease: &mut Lease,
    sql: &str,
    row_limit: u32,
    limits: &QueryLimits,
) -> Result<(Fetched, bool), DataError> {
    let failed = |error: sqlx::Error| failure(&error, limits.timeout_ms);
    let connection = lease.connection()?;
    let statement = connection
        .prepare(AssertSqlSafe(sql).into_sql_str())
        .await
        .map_err(failed)?;
    let mut decoder = Decoder::of_result(statement.columns())?;
    let mut rows = connection.fetch(statement.query());
    let (mut count, mut bytes, mut truncated) = (0, 0u64, false);
    while let Some(row) = rows.next().await {
        let row = row.map_err(failed)?;
        if count == row_limit {
            truncated = true;
            break;
        }
        count += 1;
        bytes = bytes.saturating_add(decoder.push(&row)?);
        if bytes > limits.max_result_bytes {
            return Err(DataError::ResultTooLarge {
                limit_bytes: limits.max_result_bytes,
            });
        }
    }
    // `LIMIT` is `row_limit + 1`, so at most one message is left to read.
    let drained = rows.next().await.is_none();
    drop(rows);
    let batch = decoder.finish()?;
    let fetched = Fetched {
        batch,
        truncated,
        held: None,
    };
    Ok((fetched, drained))
}

/// Whether the server answered with an error. The session is then usable after a rollback.
const fn answered(error: &DataError) -> bool {
    matches!(
        error,
        DataError::Execute {
            kind: QueryFailure::DivisionByZero
                | QueryFailure::NumericOverflow
                | QueryFailure::InvalidCast
                | QueryFailure::TypeMismatch
                | QueryFailure::ResourceLimit
                | QueryFailure::WriteAttempt
                | QueryFailure::EngineRejected
        } | DataError::Timeout { .. }
    )
}

async fn query(
    lease: &mut Lease,
    (before, after): (&str, &str),
    sql: &str,
    row_limit: u32,
    limits: &QueryLimits,
) -> Result<(Result<Fetched, DataError>, bool), DataError> {
    let timeout = limits.timeout_ms.clamp(1, 86_400_000);
    let work = async {
        let begin = format!("{before}; SET LOCAL statement_timeout = {timeout}");
        control(lease, begin).await?;
        let result = read(lease, sql, row_limit, limits).await;
        let clean = match &result {
            Ok((_, drained)) => *drained,
            Err(error) => answered(error),
        };
        if clean {
            control(lease, after.to_owned()).await?;
        }
        Ok((result.map(|(fetched, _)| fetched), clean))
    };
    let deadline = Duration::from_millis(timeout) + DEADLINE_MARGIN;
    match tokio::time::timeout(deadline, work).await {
        Ok(result) => result,
        Err(_) => Err(DataError::Timeout {
            timeout_ms: limits.timeout_ms,
        }),
    }
}

/// At most [`POOL`] sessions.
pub(crate) struct Live {
    server: Arc<Server>,
    slots: Semaphore,
    idle: Mutex<Vec<Session>>,
}

impl Live {
    pub(crate) fn new(server: Arc<Server>) -> Self {
        Self {
            server,
            slots: Semaphore::new(POOL),
            idle: Mutex::new(Vec::new()),
        }
    }

    fn idle(&self) -> std::sync::MutexGuard<'_, Vec<Session>> {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) async fn fetch(
        &self,
        sql: &str,
        row_limit: u32,
        limits: &QueryLimits,
    ) -> Result<Fetched, DataError> {
        let _slot = self.slots.acquire().await;
        let idle = self.idle().pop();
        let session = match idle {
            Some(session) => session,
            None => self.server.session().await?,
        };
        let mut lease = Lease {
            session: Some(session),
            server: Arc::clone(&self.server),
        };
        let around = (
            "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY",
            "ROLLBACK",
        );
        let (result, clean) = query(&mut lease, around, sql, row_limit, limits).await?;
        if clean && let Some(session) = lease.release() {
            self.idle().push(session);
        }
        result
    }
}

/// One transaction, open from the first look at the catalog to the last partition file. All
/// tables come from the same state of the database.
pub(crate) struct Frozen {
    server: Arc<Server>,
    session: Arc<tokio::sync::Mutex<Option<Session>>>,
    /// `pg_current_snapshot()`, part of the dataset fingerprint.
    pub(crate) snapshot: String,
}

impl Frozen {
    pub(crate) async fn begin(server: Arc<Server>) -> Result<Self, DataError> {
        let mut session = server.session().await?;
        let failed = |error: sqlx::Error| failure(&error, 0);
        // The operator may take some time to review the split.
        let begin = "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY; \
             SET LOCAL idle_in_transaction_session_timeout = 3600000";
        session
            .connection
            .execute(sqlx::raw_sql(begin))
            .await
            .map_err(failed)?;
        let row = session
            .connection
            .fetch_one("SELECT pg_catalog.pg_current_snapshot()::text")
            .await
            .map_err(failed)?;
        let snapshot = row.try_get::<String, _>(0).map_err(failed)?;
        Ok(Self {
            server,
            session: Arc::new(tokio::sync::Mutex::new(Some(session))),
            snapshot,
        })
    }

    async fn lease(
        &self,
    ) -> Result<(Lease, tokio::sync::OwnedMutexGuard<Option<Session>>), DataError> {
        let mut slot = Arc::clone(&self.session).lock_owned().await;
        // Empty after a query that was abandoned: its transaction is gone.
        let session = slot
            .take()
            .ok_or_else(|| execute(QueryFailure::SourceUnavailable))?;
        let lease = Lease {
            session: Some(session),
            server: Arc::clone(&self.server),
        };
        Ok((lease, slot))
    }

    pub(crate) async fn fetch(
        &self,
        sql: &str,
        row_limit: u32,
        limits: &QueryLimits,
    ) -> Result<Fetched, DataError> {
        let (mut lease, mut slot) = self.lease().await?;
        let around = (
            "SAVEPOINT q",
            "ROLLBACK TO SAVEPOINT q; RELEASE SAVEPOINT q",
        );
        let (result, clean) = query(&mut lease, around, sql, row_limit, limits).await?;
        if clean {
            *slot = lease.release();
        }
        result
    }

    /// Structure and declared keys (trusted statements, no agent text).
    pub(crate) async fn declared(&self) -> Result<Declared, DataError> {
        let (mut lease, mut slot) = self.lease().await?;
        let declared = catalog::read(lease.connection()?).await?;
        *slot = lease.release();
        Ok(declared)
    }

    /// A whole table, without a time limit. `columns` give the types.
    pub(crate) async fn stream(
        &self,
        sql: &str,
        columns: &[ColumnSchema],
    ) -> Result<(SchemaRef, BatchStream), DataError> {
        let (mut lease, mut slot) = self.lease().await?;
        control(&mut lease, "SET LOCAL statement_timeout = 0".to_owned()).await?;
        let statement = lease
            .connection()?
            .prepare(AssertSqlSafe(sql).into_sql_str())
            .await
            .map_err(|error| failure(&error, 0))?;
        let mut decoder = Decoder::of_table(statement.columns(), columns)?;
        let schema = decoder.schema();
        let (sender, receiver) = mpsc::channel::<Result<RecordBatch, DataError>>(2);
        tokio::spawn(async move {
            let work = async {
                let mut rows = lease.connection()?.fetch(statement.query());
                let mut waiting = 0;
                while let Some(row) = rows.next().await {
                    decoder.push(&row.map_err(|error| failure(&error, 0))?)?;
                    waiting += 1;
                    if waiting == BATCH_ROWS {
                        waiting = 0;
                        if sender.send(Ok(decoder.finish()?)).await.is_err() {
                            return Err(execute(QueryFailure::SourceUnavailable));
                        }
                    }
                }
                if waiting > 0 {
                    // A closed channel means that nobody needs the rows.
                    let _ = sender.send(Ok(decoder.finish()?)).await;
                }
                Ok(())
            };
            let result = work.await;
            match result {
                Ok(()) => *slot = lease.release(),
                Err(error) => {
                    let _ = sender.send(Err(error)).await;
                }
            }
        });
        let batches = futures_util::stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|batch| (batch, receiver))
        });
        Ok((schema, Box::pin(batches)))
    }
}
