//! Every migration and every named statement of `03` section 7 on real SQLite files, with the
//! failure cases that the stores rely on.

use std::{
    collections::BTreeSet,
    os::unix::fs::MetadataExt as _,
    path::{Path, PathBuf},
    sync::Arc,
};

use localrsi_swarm::{
    AttemptLedger, copy_vault_ledger, open_sqlite,
    store::{
        recipes::Recipe,
        sqlite::{Databases, Value, change, execute, settings},
    },
};
use localrsi_types::{
    error::StoreError,
    id::{RunId, StepId},
    num::MicroUsd,
    time::{Clock, UnixMillis},
};
use sqlx::{AssertSqlSafe, Connection as _, Row, SqliteConnection, SqlitePool, sqlite::SqliteRow};
use tempfile::TempDir;

const RUN: [u8; 16] = [1; 16];
const AGENT: [u8; 16] = [2; 16];
const NOW: i64 = 1_000;
const ONE: [(&str, Value<'_>); 1] = [("new", Value::Int(1))];

type Values<'a> = &'a [(&'a str, Value<'a>)];

/// P2-M3: a reader that keeps its snapshot blocks every checkpoint. The row that says so was
/// dropped, and the WAL grew for the rest of the run without a word.
#[tokio::test]
async fn p2_m3_a_blocked_checkpoint_is_noticed_and_idle_readers_are_released() {
    let fixture = Fixture::new().await;
    let db = &fixture.db;
    let write = || async {
        let sql = "UPDATE runs SET updated_ms = updated_ms + 1";
        sqlx::query(sql).execute(&db.state).await.unwrap();
    };
    write().await;
    let clean = db.checkpoint(false).await.unwrap();
    assert!(clean.is_complete() && clean.log > 0, "{clean:?}");

    // It goes back to the pool with its transaction, like one whose query was abandoned.
    let mut reader = db.readers.acquire().await.unwrap();
    sqlx::raw_sql("BEGIN; SELECT COUNT(*) FROM runs;")
        .execute(&mut *reader)
        .await
        .unwrap();
    drop(reader);
    for close in 0..2 {
        write().await;
        let blocked = db.checkpoint(false).await.unwrap();
        assert!(!blocked.is_complete(), "{close}: {blocked:?}");
    }
    write().await;
    let released = db.checkpoint(false).await.unwrap();
    assert!(released.is_complete(), "{released:?}");

    // A reader that is in use keeps its connection, and the pool still has one to give.
    let mut busy = db.readers.begin().await.unwrap();
    let count = "SELECT COUNT(*) FROM runs";
    sqlx::query(count).fetch_one(&mut *busy).await.unwrap();
    for _ in 0..4 {
        write().await;
        assert!(!db.checkpoint(false).await.unwrap().is_complete());
    }
    sqlx::query(count).fetch_one(&mut *busy).await.unwrap();
    sqlx::query(count).fetch_one(&db.readers).await.unwrap();
    busy.commit().await.unwrap();
    assert!(db.checkpoint(false).await.unwrap().is_complete());
}

/// Names the project directory for [`visitor`].
const VISITED: &str = "LOCALRSI_VISITED_PROJECT";

/// The process of [`m1_a_visitor_finds_the_files_of_a_running_swarm_in_use`]. Does nothing in a usual
/// run of the tests.
#[tokio::test]
async fn visitor() {
    let Some(project) = std::env::var_os(VISITED) else {
        return;
    };
    for file in files_of(Path::new(&project)) {
        let options = settings(&file, 512).create_if_missing(false);
        let mut visit = SqliteConnection::connect_with(&options).await.unwrap();
        let count = "SELECT COUNT(*) FROM sqlite_schema";
        sqlx::query(count).fetch_one(&mut visit).await.unwrap();
        visit.close().await.unwrap();
    }
}

fn files_of(project: &Path) -> [PathBuf; 4] {
    let run = project.join("runs").join(RunId(RUN).to_string());
    [
        run.join("state.db"),
        project.join("vault-ledger.db"),
        project.join("memo.db"),
        project.join("project.db"),
    ]
}

/// The locks of SQLite belong to the process. They are all gone as soon as it closes any handle to
/// the same file. The check of the file modes (M-1) did that to `state.db`, which has three pools.
/// The next process that looked at the run took it for abandoned: it cut the index of the WAL, under
/// which the swarm died with `SIGBUS`, or deleted the WAL with everything in it.
#[tokio::test]
async fn m1_a_visitor_finds_the_files_of_a_running_swarm_in_use() {
    let fixture = Fixture::new().await;
    // Another run of the same process shares the files of the project.
    let other = Databases::open(fixture.dir.path(), RunId([9; 16])).await;
    let other = other.unwrap();
    let sides = || {
        files_of(fixture.dir.path()).map(|file| {
            ["-wal", "-shm"].map(|side| {
                let mut name = file.clone().into_os_string();
                name.push(side);
                std::fs::metadata(&name)
                    .map(|found| (found.ino(), found.len()))
                    .ok()
            })
        })
    };
    let before = sides();
    assert!(before.iter().flatten().all(Option::is_some), "{before:?}");
    let mut visit = std::process::Command::new(std::env::current_exe().unwrap());
    visit.args(["--exact", "visitor"]);
    let visit = visit.env(VISITED, fixture.dir.path()).output().unwrap();
    assert!(visit.status.success(), "{visit:?}");
    assert_eq!(sides(), before, "the visitor has changed files in use");
    // What was only in the WAL is still there, and it can be written.
    let write = "UPDATE runs SET updated_ms = updated_ms + 1";
    let done = sqlx::query(write).execute(&fixture.db.state).await.unwrap();
    assert_eq!(done.rows_affected(), 1);
    other.close().await;
}

/// `replay_run` copied the ledger file by file. When another process closed the ledger in between,
/// `-wal` was gone and the replay failed with `No such file`.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn the_ledger_is_copied_whole_while_others_open_and_close_it() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let project = tempfile::tempdir().unwrap();
    let empty = tempfile::tempdir().unwrap();
    assert!(
        !copy_vault_ledger(empty.path(), project.path())
            .await
            .unwrap()
    );

    drop(Databases::open(project.path(), RunId(RUN)).await.unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    // Each round leaves the WAL behind for a moment, and then its last connection deletes it.
    let others = tokio::spawn({
        let (stop, dir) = (stop.clone(), project.path().to_owned());
        async move {
            let mut rounds = 0u32;
            while !stop.load(Ordering::Relaxed) {
                let file = settings(&dir.join("vault-ledger.db"), 512);
                let pool = SqlitePool::connect_with(file).await.unwrap();
                let table = "CREATE TABLE IF NOT EXISTS pairs (a INTEGER, b INTEGER)";
                sqlx::query(table).execute(&pool).await.unwrap();
                let mut pair = pool.begin().await.unwrap();
                for _ in 0..2 {
                    let half = "INSERT INTO pairs VALUES (1, 1)";
                    sqlx::query(half).execute(&mut *pair).await.unwrap();
                }
                pair.commit().await.unwrap();
                pool.close().await;
                rounds += 1;
            }
            rounds
        }
    });
    let mut last = 0;
    for _ in 0..100 {
        let copy = tempfile::tempdir().unwrap();
        let copied = copy_vault_ledger(project.path(), copy.path()).await;
        assert!(copied.unwrap());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file = std::fs::metadata(copy.path().join("vault-ledger.db")).unwrap();
            assert_eq!(file.permissions().mode() & 0o777, 0o600);
        }
        let file = settings(&copy.path().join("vault-ledger.db"), 512).create_if_missing(false);
        let pool = SqlitePool::connect_with(file).await.unwrap();
        let whole: String = sqlx::query_scalar("PRAGMA integrity_check")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(whole, "ok");
        // The migrations came along, so a store can open it.
        let migrated: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM _sqlx_migrations")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(migrated, 5);
        let known = "SELECT COUNT(*) FROM sqlite_master WHERE name = 'pairs'";
        let known: i64 = sqlx::query_scalar(known).fetch_one(&pool).await.unwrap();
        if known == 1 {
            let count = "SELECT COUNT(*) FROM pairs";
            let pairs: i64 = sqlx::query_scalar(count).fetch_one(&pool).await.unwrap();
            assert!(pairs % 2 == 0 && pairs >= last, "{pairs} after {last}");
            last = pairs;
        }
        pool.close().await;
    }
    stop.store(true, Ordering::Relaxed);
    assert!(others.await.unwrap() > 5);
    assert!(last > 0);
}

/// Files of one run with one agent. Records which recipes ran.
struct Fixture {
    dir: TempDir,
    db: Databases,
    used: BTreeSet<&'static str>,
}

const fn id(byte: u8) -> [u8; 16] {
    [byte; 16]
}
const fn hash(byte: u8) -> [u8; 32] {
    [byte; 32]
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = Databases::open(dir.path(), RunId(RUN)).await.unwrap();
        let fixture = Self {
            dir,
            db,
            used: BTreeSet::new(),
        };
        fixture
            .sql(
                "INSERT INTO runs (run_id, command, config_json, config_hash, code_version, phase, status, \
                                   max_spend_microusd, max_tokens, created_ms, updated_ms) \
                 VALUES (x'01010101010101010101010101010101', 'discover', '{}', zeroblob(32), 'test', 'connect', \
                         'running', 1000, 5000, 0, 0)",
            )
            .await
            .unwrap();
        fixture
            .sql(
                "INSERT INTO agents (agent_id, run_id, role, island, phase) \
                 VALUES (x'02020202020202020202020202020202', x'01010101010101010101010101010101', 'scout', 0, 'ready')",
            )
            .await
            .unwrap();
        fixture
    }

    /// The database a recipe belongs to.
    fn pool(&self, recipe: Recipe) -> &SqlitePool {
        match recipe {
            Recipe::ListTest
            | Recipe::LinkLineage
            | Recipe::AddPopulation
            | Recipe::LinkPopulation
            | Recipe::ChargeVault
            | Recipe::ReadCharge => &self.db.vault_ledger,
            Recipe::EvictMemo => &self.db.memo,
            Recipe::Calibration | Recipe::PromoteAdapter => &self.db.project,
            _ => &self.db.state,
        }
    }

    /// One recipe in one transaction. `run`, `agent` and `now` are bound unless given.
    async fn run(
        &mut self,
        recipe: Recipe,
        values: Values<'_>,
    ) -> Result<Option<SqliteRow>, sqlx::Error> {
        let all = self.all(recipe, values);
        let mut transaction = self.pool(recipe).begin_with("BEGIN IMMEDIATE").await?;
        let row = execute(&mut transaction, recipe, &all).await?;
        transaction.commit().await?;
        Ok(row)
    }

    /// For the recipes that return no row: how many they changed.
    async fn change(&mut self, recipe: Recipe, values: Values<'_>) -> Result<u64, sqlx::Error> {
        let all = self.all(recipe, values);
        let mut transaction = self.pool(recipe).begin_with("BEGIN IMMEDIATE").await?;
        let changed = change(&mut transaction, recipe, &all).await?;
        transaction.commit().await?;
        Ok(changed)
    }

    fn all<'a>(&mut self, recipe: Recipe, values: Values<'a>) -> Vec<(&'a str, Value<'a>)> {
        self.used.insert(recipe.name());
        let mut all = values.to_vec();
        all.extend([
            ("run", Value::Blob(&RUN)),
            ("agent", Value::Blob(&AGENT)),
            ("now", Value::Int(NOW)),
        ]);
        all
    }

    async fn int(&mut self, recipe: Recipe, values: Values<'_>) -> Option<i64> {
        let row = self.run(recipe, values).await.unwrap();
        row.map(|row| row.get(0))
    }

    async fn counted(&mut self, recipe: Recipe, values: Values<'_>) -> u64 {
        self.change(recipe, values).await.unwrap()
    }

    async fn sql(&self, sql: &str) -> Result<(), sqlx::Error> {
        let query = sqlx::query(AssertSqlSafe(sql));
        query.execute(&self.db.state).await.map(drop)
    }

    async fn read(&self, sql: &str) -> i64 {
        let query = sqlx::query_scalar(AssertSqlSafe(sql));
        query.fetch_one(&self.db.state).await.unwrap()
    }

    async fn open_step(&mut self, step: &[u8; 16], kind: &str) -> Result<(), sqlx::Error> {
        let model = kind == "model";
        let weights = hash(9);
        let values = [
            ("step", Value::Blob(step)),
            ("step_index", Value::Int(i64::from(step[0]))),
            ("kind", Value::Text(kind)),
            ("input_hash", Value::Blob(&weights)),
            ("spend", Value::Int(100)),
            ("tokens", Value::Int(500)),
            (
                "visible_epoch",
                if model { Value::Int(0) } else { Value::Null },
            ),
            (
                "base_weights_hash",
                if model {
                    Value::Blob(&weights)
                } else {
                    Value::Null
                },
            ),
            ("adapter_hash", Value::Null),
            ("adapter_version", Value::Int(0)),
        ];
        assert_eq!(self.change(Recipe::Reserve, &values[4..6]).await?, 1);
        self.run(Recipe::OpenStep, &values).await.map(drop)
    }

    /// Settles and closes a step in the order the store uses.
    async fn close_step(&mut self, step: &[u8; 16], error: Option<&str>) -> bool {
        let output = hash(8);
        self.sql(
            "INSERT INTO blobs (blob_hash, codec, raw_bytes, body) \
             VALUES (x'0808080808080808080808080808080808080808080808080808080808080808', 'raw', 0, x'') \
             ON CONFLICT DO NOTHING",
        )
        .await
        .unwrap();
        let values = [
            ("step", Value::Blob(step)),
            ("actual_spend", Value::Int(60)),
            ("actual_tokens", Value::Int(300)),
            ("output_hash", Value::Blob(&output)),
            ("error", error.map_or(Value::Null, Value::Text)),
            ("prompt_tokens", Value::Int(250)),
            ("cached_tokens", Value::Int(200)),
            ("completion_tokens", Value::Int(50)),
            ("tool_deadline", Value::Int(i64::from(error.is_some()))),
        ];
        let settled = self.change(Recipe::SettleRun, &values).await.unwrap();
        let close = if error.is_some() {
            Recipe::FailStep
        } else {
            Recipe::FinishStep
        };
        let closed = self.change(close, &values).await.unwrap();
        assert_eq!(settled, closed);
        closed == 1
    }

    async fn register(&mut self, hypothesis: &[u8; 16]) -> Option<i64> {
        let claim = hash(hypothesis[0]);
        let values = [
            ("hypothesis", Value::Blob(hypothesis)),
            ("claim_hash", Value::Blob(&claim)),
            ("claim", Value::Text("{}")),
            ("claim_version", Value::Int(1)),
        ];
        let new = self.change(Recipe::RegisterHypothesis, &values).await;
        if new.unwrap() == 0 {
            return None;
        }
        assert_eq!(self.counted(Recipe::CountHypothesis, &ONE).await, 1);
        Some(self.read("SELECT m_run FROM runs").await)
    }

    async fn offer(&mut self, elite: &[u8; 16], score: f64) -> Result<Vec<u8>, sqlx::Error> {
        let mut values = CELL.to_vec();
        values.extend([("elite", Value::Blob(elite)), ("score", Value::Real(score))]);
        let row = self.run(Recipe::OfferElite, &values).await?.unwrap();
        Ok(row.get(0))
    }

    async fn freeze(&self, m: i64) -> Result<(), sqlx::Error> {
        self.sql(&format!(
            "INSERT INTO freezes (run_id, freeze_hash, m_run, finalists, body_json, created_ms) \
             VALUES (x'01010101010101010101010101010101', zeroblob(32), {m}, 0, '{{}}', 0)"
        ))
        .await
    }

    /// `list_test` per hypothesis, then `charge_vault`, in one transaction like the store.
    async fn charge(&mut self, charge: &Charge) -> Result<(), sqlx::Error> {
        self.used.insert(Recipe::ListTest.name());
        self.used.insert(Recipe::ChargeVault.name());
        let freeze = hash(charge.freeze);
        let fingerprint = hash(charge.freeze);
        let lineage = hash(charge.lineage);
        let mut transaction = self.db.vault_ledger.begin_with("BEGIN IMMEDIATE").await?;
        for test in 0..charge.listed {
            let hypothesis = id(test);
            let values = [
                ("freeze", Value::Blob(&freeze)),
                ("hypothesis", Value::Blob(&hypothesis)),
            ];
            execute(&mut transaction, Recipe::ListTest, &values).await?;
        }
        let time = |bound: fn((i64, i64)) -> i64| {
            charge.range.map_or(Value::Null, |r| Value::Int(bound(r)))
        };
        let values = [
            ("freeze", Value::Blob(&freeze)),
            ("run", Value::Blob(&RUN)),
            ("vault", Value::Blob(&fingerprint)),
            ("lineage", Value::Blob(&lineage)),
            ("range_start", time(|r| r.0)),
            ("range_end", time(|r| r.1)),
            ("m_run", Value::Int(charge.m_run)),
            ("finalists", Value::Int(charge.finalists)),
            ("now", Value::Int(NOW)),
        ];
        execute(&mut transaction, Recipe::ChargeVault, &values).await?;
        transaction.commit().await
    }

    /// `(m_run, m_prior, uses_prior, ledger_new)`.
    async fn charged(&mut self, freeze: u8) -> Option<(i64, i64, i64, i64)> {
        let freeze = hash(freeze);
        let values = [("freeze", Value::Blob(&freeze))];
        let row = self.run(Recipe::ReadCharge, &values).await.unwrap()?;
        Some((row.get(0), row.get(1), row.get(2), row.get(3)))
    }
}

const CELL: [(&str, Value<'static>); 6] = [
    ("island", Value::Int(0)),
    ("entity", Value::Text("orders")),
    ("family", Value::Text("revenue")),
    ("method", Value::Text("fisher")),
    ("band", Value::Int(3)),
    ("complexity", Value::Int(1)),
];

#[derive(Clone, Copy)]
struct Charge {
    freeze: u8,
    lineage: u8,
    range: Option<(i64, i64)>,
    listed: u8,
    m_run: i64,
    finalists: i64,
}

impl Charge {
    const fn of(freeze: u8, m_run: u8, finalists: i64) -> Self {
        Self {
            freeze,
            lineage: 1,
            range: None,
            listed: m_run,
            m_run: m_run as i64,
            finalists,
        }
    }
}

fn message(error: &sqlx::Error) -> &str {
    error
        .as_database_error()
        .map_or("", |error| error.message())
}

/// The statement must be stopped by the trigger or constraint whose message contains `reason`.
#[track_caller]
fn refused<T>(result: Result<T, sqlx::Error>, reason: &str) {
    match result {
        Ok(_) => panic!("accepted, expected `{reason}`"),
        Err(error) => assert!(message(&error).contains(reason), "{error}"),
    }
}

// ---------------------------------------------------------------- files and settings

#[tokio::test]
async fn files_are_migrated_and_have_the_specified_settings() {
    let fixture = Fixture::new().await;
    let db = &fixture.db;
    for (pool, migrations, synchronous, cache) in [
        (&db.state, 7, 1, -2048),
        (&db.vault_ledger, 5, 2, -512),
        (&db.memo, 1, 1, -512),
        (&db.project, 1, 1, -512),
    ] {
        let pragma = async |name: &str| -> i64 {
            let query = sqlx::query_scalar(AssertSqlSafe(format!("PRAGMA {name}")));
            query.fetch_one(pool).await.unwrap()
        };
        let journal: String = sqlx::query_scalar("PRAGMA journal_mode")
            .fetch_one(pool)
            .await
            .unwrap();
        let applied: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM _sqlx_migrations WHERE success")
                .fetch_one(pool)
                .await
                .unwrap();
        assert_eq!(journal, "wal");
        assert_eq!(applied, migrations);
        assert_eq!(pragma("foreign_keys").await, 1);
        assert_eq!(pragma("synchronous").await, synchronous);
        assert_eq!(pragma("cache_size").await, cache);
        assert_eq!(pragma("busy_timeout").await, 5000);
        assert_eq!(pragma("mmap_size").await, 0);
        // A new connection would have the settings of the start and not those of the writer.
        assert_eq!(pool.options().get_max_lifetime(), None);
        assert_eq!(pool.options().get_idle_timeout(), None);
    }
    let full: i64 = sqlx::query_scalar("PRAGMA fullfsync")
        .fetch_one(&db.vault_ledger)
        .await
        .unwrap();
    assert_eq!(full, 1);
    let write = sqlx::query("UPDATE runs SET last_seq = 9").execute(&db.readers);
    refused(write.await, "readonly");
}

#[tokio::test]
async fn a_run_opens_once_and_reopens_with_its_data() {
    let mut fixture = Fixture::new().await;
    fixture.register(&id(3)).await.unwrap();
    let second = Databases::open(fixture.dir.path(), RunId(RUN)).await;
    assert!(matches!(second.err(), Some(StoreError::LeaseHeld { .. })));

    let Fixture { dir, db, .. } = fixture;
    db.close().await;
    drop(db);
    let again = Databases::open(dir.path(), RunId(RUN)).await.unwrap();
    let m: i64 = sqlx::query_scalar("SELECT m_run FROM runs")
        .fetch_one(&again.state)
        .await
        .unwrap();
    assert_eq!(m, 1);
    #[cfg(unix)]
    assert_private(&dir.path().join("runs").join(RunId(RUN).to_string()));
}

#[cfg(unix)]
fn assert_private(run_dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(run_dir).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
}

/// `11f`, H-4: the number of a try was free again once its turn was forgotten. The cost of a request
/// can arrive later than that, and it was then written to the try of the next turn.
#[tokio::test]
async fn h4_a_late_cost_changes_only_its_own_try() {
    let mut f = Fixture::new().await;
    f.open_step(&id(12), "model").await.unwrap();
    let step = [("step", Value::Blob(&[12; 16]))];
    // The store holds the lock on the run, so the recipes go on beside it, on their own connection.
    f.db.close().await;
    f.db = Databases::open(f.dir.path(), RunId([0xee; 16]))
        .await
        .unwrap();
    let file = f.dir.path().join("runs").join(RunId(RUN).to_string());
    let file = settings(&file.join("state.db"), 512);
    f.db.state = SqlitePool::connect_with(file).await.unwrap();
    let clock = Arc::new(FixedClock);
    let stores = open_sqlite(f.dir.path(), RunId(RUN), clock).await.unwrap();
    let lease = stores.runs.acquire_lease(RunId(RUN), "test", 15_000);
    let ledger = AttemptLedger::new(&stores, lease.await.unwrap());
    // What a recovery reads.
    let recovery = "SELECT step_id, SUM(COALESCE(billed_micro_usd, reserved_micro_usd)) AS most \
                    FROM step_attempts WHERE run_id = ?1 GROUP BY step_id ORDER BY step_id";
    let state = f.db.state.clone();
    let open = async || {
        let rows = sqlx::query_as::<_, (Vec<u8>, i64)>(recovery).bind(RUN.as_slice());
        rows.fetch_all(&state).await.unwrap()
    };

    let late = ledger.reserve(StepId(id(12)), MicroUsd(200)).await;
    let late = late.unwrap();
    // The turn fails, and the batch that says so forgets its tries.
    f.run(Recipe::ForgetAttempts, &step).await.unwrap();
    assert_eq!(open().await, []);
    let next = ledger.reserve(StepId(id(12)), MicroUsd(300)).await;
    let next = next.unwrap();
    assert!(next > late, "{next} after {late}");
    ledger.settle(late, MicroUsd(7)).await.unwrap();
    assert_eq!(open().await, [(vec![12; 16], 300)]);
    let billed = "SELECT COUNT(*) FROM step_attempts WHERE billed_micro_usd IS NOT NULL";
    assert_eq!(f.read(billed).await, 0);
    ledger.settle(next, MicroUsd(40)).await.unwrap();
    assert_eq!(open().await, [(vec![12; 16], 40)]);

    // Nor is the number of a step that has ended free again.
    f.run(Recipe::ForgetAttempts, &step).await.unwrap();
    f.open_step(&id(13), "model").await.unwrap();
    let other = ledger.reserve(StepId(id(13)), MicroUsd(500)).await;
    assert!(other.unwrap() > next);
    ledger.settle(next, MicroUsd(1)).await.unwrap();
    assert_eq!(open().await, [(vec![13; 16], 500)]);
}

/// The tries of a run that an older version began keep what is known about them.
#[tokio::test]
async fn h4_open_tries_survive_the_new_numbers() {
    let dir = tempfile::tempdir().unwrap();
    // The rows of the test have no run and no step.
    let file = settings(&dir.path().join("state.db"), 512).foreign_keys(false);
    let pool = SqlitePool::connect_with(file).await.unwrap();
    for migration in [
        include_str!("../migrations/state/0001_init.sql"),
        include_str!("../migrations/state/0002_control_plane.sql"),
        include_str!("../migrations/state/0003_control_commands.sql"),
        include_str!("../migrations/state/0004_step_attempts.sql"),
        "INSERT INTO step_attempts VALUES (x'0B', 1, x'01', 300, 250, 5), (x'0A', 1, x'01', 100, NULL, 7), \
                                          (x'0B', 2, x'01', 400, NULL, 6);",
        include_str!("../migrations/state/0005_attempt_ids.sql"),
    ] {
        sqlx::raw_sql(migration).execute(&pool).await.unwrap();
    }
    let sql = "SELECT attempt_id, hex(step_id), reserved_micro_usd, billed_micro_usd, started_ms \
               FROM step_attempts ORDER BY attempt_id";
    let rows = sqlx::query_as::<_, (i64, String, i64, Option<i64>, i64)>(sql);
    let expected = [
        (1, "0B".to_owned(), 300, Some(250), 5),
        (2, "0B".to_owned(), 400, None, 6),
        (3, "0A".to_owned(), 100, None, 7),
    ];
    assert_eq!(rows.fetch_all(&pool).await.unwrap(), expected);
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> UnixMillis {
        UnixMillis(NOW)
    }
}

// ---------------------------------------------------------------- all recipes, in run order

#[tokio::test]
async fn every_recipe_runs_through_the_life_of_a_run() {
    let mut f = Fixture::new().await;
    let owner = [("owner", Value::Text("a")), ("expires", Value::Int(2_000))];
    assert_eq!(f.int(Recipe::AcquireLease, &owner).await, Some(1));
    let fence = [("epoch", Value::Int(1))];
    assert_eq!(f.counted(Recipe::Fence, &fence).await, 1);
    let phase = [
        ("from", Value::Text("connect")),
        ("to", Value::Text("scout")),
    ];
    assert!(f.run(Recipe::AdvancePhase, &phase).await.unwrap().is_some());

    // A finished step, a failed one, one retried after a crash and one given up.
    f.open_step(&id(10), "model").await.unwrap();
    assert!(f.close_step(&id(10), None).await);
    f.open_step(&id(11), "sql").await.unwrap();
    assert!(f.close_step(&id(11), Some("{}")).await);
    f.open_step(&id(12), "model").await.unwrap();
    let step = id(12);
    let first = [
        ("step", Value::Blob(&step)),
        ("spend", Value::Int(300)),
        ("actual_spend", Value::Int(250)),
        ("attempt", Value::Int(1)),
        ("lost", Value::Int(30)),
        ("lost_tokens", Value::Int(40)),
    ];
    assert_eq!(f.int(Recipe::ReserveAttempt, &first).await, Some(1));
    assert_eq!(f.int(Recipe::ReserveAttempt, &first).await, Some(2));
    assert_eq!(f.int(Recipe::SettleAttempt, &first).await, Some(1));
    let retry = [
        ("step", Value::Blob(&step)),
        ("spend", Value::Int(0)),
        ("tokens", Value::Int(0)),
        ("max_attempts", Value::Int(2)),
    ];
    assert_eq!(f.int(Recipe::ChargeAbandoned, &retry).await, Some(220));
    f.run(Recipe::LoseAttempts, &first).await.unwrap();
    f.run(Recipe::ForgetAttempts, &first).await.unwrap();
    assert_eq!(f.int(Recipe::SettleAttempt, &first).await, None);
    let program = [("code", Value::Blob(&hash(5)))];
    for crashes in 1..=3 {
        assert_eq!(f.int(Recipe::CountCrash, &program).await, Some(crashes));
    }
    assert_eq!(f.int(Recipe::RetryStep, &retry).await, Some(2));
    assert_eq!(f.int(Recipe::RetryStep, &retry).await, None);
    assert!(
        f.run(Recipe::QuarantineStep, &retry)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(f.int(Recipe::ReserveAttempt, &first).await, None);
    let step = id(10);
    let turn = [("step", Value::Blob(&step)), ("epoch", Value::Int(1))];
    assert_eq!(f.change(Recipe::ApplyTurn, &turn).await.unwrap(), 1);

    let chain = hash(5);
    let log = [
        ("event", Value::Text("phase_entered")),
        ("kind", Value::Text("phase")),
        ("body", Value::Text("{}")),
        ("lsn", Value::Int(1)),
        ("at", Value::Int(NOW)),
        ("epoch", Value::Int(1)),
        ("chain", Value::Blob(&chain)),
        ("closed_by", Value::Text("turns")),
        ("turns", Value::Int(1)),
        ("active_target", Value::Int(16)),
        ("routes_up", Value::Int(1)),
        ("islands_held", Value::Int(0)),
        ("state_hash", Value::Blob(&chain)),
        ("search_hash", Value::Blob(&chain)),
    ];
    for recipe in [
        Recipe::AppendEvent,
        Recipe::AppendControl,
        Recipe::CloseEpoch,
    ] {
        f.run(recipe, &log).await.unwrap();
    }

    assert_eq!(f.register(&id(3)).await, Some(1));
    let group = id(4);
    let implicit = [("hypothesis", Value::Blob(&group))];
    let added = f.change(Recipe::RegisterImplicit, &implicit).await;
    assert_eq!(added.unwrap(), 1);
    assert_eq!(f.counted(Recipe::CountHypothesis, &ONE).await, 1);
    let hash = hash(9);
    let receipt = [
        ("receipt", Value::Blob(&hash)),
        ("kind", Value::Text("query")),
        ("subject", Value::Null),
        ("version", Value::Int(1)),
        ("body", Value::Text("{}")),
    ];
    for _again in 0..2 {
        f.run(Recipe::PutReceipt, &receipt).await.unwrap();
    }
    let receipts = "SELECT COUNT(*) FROM verification_receipts";
    assert_eq!(f.read(receipts).await, 1);
    let text = [
        ("hash", Value::Blob(&hash)),
        ("codec", Value::Text("raw")),
        ("raw_bytes", Value::Int(4)),
        ("body", Value::Blob(b"text")),
        ("position", Value::Int(0)),
    ];
    for new in [1, 0] {
        assert_eq!(f.counted(Recipe::PutBlob, &text).await, new);
    }
    f.run(Recipe::PutMessage, &text).await.unwrap();
    // The second way to write an agent changes what the first one does to a known one.
    for (recipe, step) in [
        (Recipe::PutAgent, 1),
        (Recipe::PutAgent, 2),
        (Recipe::MoveAgent, 3),
    ] {
        let row = [
            ("role", Value::Text("scout")),
            ("island", Value::Int(0)),
            ("phase", Value::Text("ready")),
            ("next_step", Value::Int(step)),
            ("tool_calls", Value::Int(10 + step)),
            ("tokens", Value::Int(100 + step)),
            ("target", Value::Null),
            ("archetype", Value::Text("feature_engineer")),
            ("rung", Value::Int(1)),
            ("stop", Value::Null),
        ];
        assert_eq!(f.counted(recipe, &row).await, 1);
        let written = "SELECT next_step * 1000000 + tool_calls * 1000 + tokens_used FROM agents";
        assert_eq!(
            f.read(written).await,
            step * 1_000_000 + (10 + step) * 1_000 + 100 + step
        );
    }
    let ends = f.run(Recipe::ReadEnds, &[]).await.unwrap().unwrap();
    assert_eq!(ends.get::<i64, _>("lsn"), 1);
    assert_eq!(ends.get::<i64, _>("m_run"), 2);
    f.offer(&id(3), 0.5).await.unwrap();
    let elite = id(3);
    let mut cell = CELL.to_vec();
    cell.push(("elite", Value::Blob(&elite)));
    assert!(f.run(Recipe::VacateCell, &cell).await.unwrap().is_some());

    f.charge(&Charge::of(1, 2, 1)).await.unwrap();
    assert_eq!(f.charged(1).await, Some((2, 0, 0, 1)));

    f.run(Recipe::EvictMemo, &[("budget", Value::Int(0))])
        .await
        .unwrap();
    let program = id(6);
    let window = [
        ("program", Value::Blob(&program)),
        ("window", Value::Int(8)),
    ];
    assert_eq!(f.int(Recipe::Calibration, &window).await, Some(0));
    let batch = id(7);
    let train = [
        ("batch", Value::Blob(&batch)),
        ("optimizer_step", Value::Int(1)),
        ("oldest_accepted", Value::Int(1)),
        ("adapter", Value::Blob(&chain)),
        ("receipt", Value::Blob(&chain)),
    ];
    for recipe in [
        Recipe::StaleBatches,
        Recipe::ConsumeBatch,
        Recipe::PromoteAdapter,
    ] {
        assert!(f.run(recipe, &train).await.unwrap().is_none());
    }
    let lineage = [
        ("lineage", Value::Blob(&chain)),
        ("former", Value::Blob(&chain)),
    ];
    f.run(Recipe::LinkLineage, &lineage).await.unwrap();
    let sketch = [
        ("lineage", Value::Blob(&chain)),
        ("sketch_hash", Value::Blob(&chain)),
        ("sketch", Value::Blob(b"rows")),
    ];
    for _ in 0..2 {
        f.run(Recipe::AddPopulation, &sketch).await.unwrap();
    }
    let other = [9; 32];
    let link = [
        ("lineage", Value::Blob(&other)),
        ("other", Value::Blob(&chain)),
        ("verdict", Value::Text("same_rows")),
        ("version", Value::Int(2)),
        ("population", Value::Int(1)),
    ];
    for _ in 0..2 {
        f.run(Recipe::LinkPopulation, &link).await.unwrap();
    }
    let all: BTreeSet<&str> = Recipe::ALL.iter().map(|recipe| recipe.name()).collect();
    assert_eq!(f.used, all);
}

// ---------------------------------------------------------------- lease and phase

#[tokio::test]
async fn an_old_lease_epoch_can_no_longer_write() {
    let mut f = Fixture::new().await;
    let take = |owner, expires, now| {
        [
            ("owner", Value::Text(owner)),
            ("expires", Value::Int(expires)),
            ("now", Value::Int(now)),
        ]
    };
    assert_eq!(
        f.int(Recipe::AcquireLease, &take("a", 100, 0)).await,
        Some(1)
    );
    assert_eq!(f.int(Recipe::AcquireLease, &take("b", 150, 50)).await, None);
    assert_eq!(
        f.int(Recipe::AcquireLease, &take("b", 300, 100)).await,
        Some(2)
    );
    let fence = |epoch| [("epoch", Value::Int(epoch))];
    assert_eq!(f.counted(Recipe::Fence, &fence(1)).await, 0);
    assert_eq!(f.counted(Recipe::Fence, &fence(2)).await, 1);
}

#[tokio::test]
async fn a_phase_advances_from_the_expected_one_only() {
    let mut f = Fixture::new().await;
    let step = [
        ("from", Value::Text("seal")),
        ("to", Value::Text("profile")),
    ];
    assert!(f.run(Recipe::AdvancePhase, &step).await.unwrap().is_none());
    let step = [
        ("from", Value::Text("connect")),
        ("to", Value::Text("lunch")),
    ];
    refused(f.run(Recipe::AdvancePhase, &step).await, "CHECK");
}

// ---------------------------------------------------------------- budget and steps

#[tokio::test]
async fn reservations_never_pass_the_budget() {
    let mut f = Fixture::new().await;
    let ask = |spend, tokens| [("spend", Value::Int(spend)), ("tokens", Value::Int(tokens))];
    for (spend, tokens, granted, reserved) in [
        (600, 1_000, 1, 600),
        (401, 0, 0, 600),
        (0, 4_001, 0, 600),
        (400, 4_000, 1, 1_000),
        (1, 0, 0, 1_000),
    ] {
        let changed = f.change(Recipe::Reserve, &ask(spend, tokens)).await;
        assert_eq!(changed.unwrap(), granted);
        assert_eq!(f.read("SELECT spend_reserved FROM runs").await, reserved);
    }
}

#[tokio::test]
async fn cached_tokens_and_the_error_of_a_step_are_stored() {
    let mut f = Fixture::new().await;
    f.open_step(&id(10), "model").await.unwrap();
    f.open_step(&id(11), "sql").await.unwrap();
    assert!(f.close_step(&id(10), None).await);
    assert!(
        f.close_step(&id(11), Some(r#"{"class":"permanent"}"#))
            .await
    );
    let count = "SELECT COUNT(*) FROM steps WHERE cached_tokens = 200 AND prompt_tokens = 250 AND spend = 60 AND";
    assert_eq!(
        f.read(&format!(
            "{count} state = 'ok' AND error_json IS NULL AND tool_deadline = 0"
        ))
        .await,
        1
    );
    let failed = "state = 'error' AND json_extract(error_json, '$.class') = 'permanent' AND output_hash IS NULL AND tool_deadline = 1";
    assert_eq!(f.read(&format!("{count} {failed}")).await, 1);
    assert_eq!(f.read("SELECT spend_settled FROM runs").await, 120);
    assert_eq!(f.read("SELECT tokens_settled FROM runs").await, 600);
    assert_eq!(
        f.read("SELECT spend_reserved + tokens_reserved FROM runs")
            .await,
        0
    );
}

#[tokio::test]
async fn a_step_is_opened_and_closed_once() {
    let mut f = Fixture::new().await;
    f.open_step(&id(10), "model").await.unwrap();
    refused(f.open_step(&id(10), "model").await, "UNIQUE");
    // The refused step's reservation was taken in its own transaction by this test only.
    assert!(f.close_step(&id(10), None).await);
    assert!(!f.close_step(&id(10), None).await);
    assert!(!f.close_step(&id(10), Some("{}")).await);
    assert_eq!(f.read("SELECT spend_settled FROM runs").await, 60);
}

#[tokio::test]
async fn a_failed_step_needs_an_error_document() {
    let mut f = Fixture::new().await;
    f.open_step(&id(10), "sql").await.unwrap();
    let step = id(10);
    let mut values = vec![
        ("step", Value::Blob(&step)),
        ("actual_spend", Value::Int(0)),
        ("prompt_tokens", Value::Int(0)),
        ("cached_tokens", Value::Int(0)),
        ("completion_tokens", Value::Int(0)),
        ("tool_deadline", Value::Int(0)),
        ("error", Value::Null),
    ];
    refused(f.run(Recipe::FailStep, &values).await, "CHECK");
    values[6].1 = Value::Text("not json");
    refused(f.run(Recipe::FailStep, &values).await, "CHECK");
    let unbound = f.run(Recipe::FailStep, &values[..6]).await;
    assert!(matches!(unbound, Err(sqlx::Error::Protocol(_))));
}

#[tokio::test]
async fn a_turn_is_applied_once_and_only_after_its_model_step() {
    let mut f = Fixture::new().await;
    f.open_step(&id(10), "model").await.unwrap();
    f.open_step(&id(11), "sql").await.unwrap();
    let (model, tool) = (id(10), id(11));
    let apply = |step, epoch| [("step", Value::Blob(step)), ("epoch", Value::Int(epoch))];
    let early = f.change(Recipe::ApplyTurn, &apply(&model, 1)).await;
    assert_eq!(early.unwrap(), 0);
    f.close_step(&id(10), None).await;
    f.close_step(&id(11), None).await;
    refused(f.run(Recipe::ApplyTurn, &apply(&model, 0)).await, "CHECK");
    for (step, epoch, applied) in [(&model, 1, 1), (&model, 2, 0), (&tool, 1, 0)] {
        let changed = f.change(Recipe::ApplyTurn, &apply(step, epoch)).await;
        assert_eq!(changed.unwrap(), applied);
    }
}

// ---------------------------------------------------------------- hypotheses and archive

#[tokio::test]
async fn m_counts_each_hypothesis_once() {
    let mut f = Fixture::new().await;
    assert_eq!(f.register(&id(3)).await, Some(1));
    assert_eq!(f.register(&id(3)).await, None);
    // Four groups in a row, one of which is a claim and one comes twice. They are counted at the end.
    for (group, added) in [(id(4), 1), (id(3), 0), (id(6), 1), (id(4), 0)] {
        let implicit = [("hypothesis", Value::Blob(&group))];
        let changed = f.change(Recipe::RegisterImplicit, &implicit).await;
        assert_eq!(changed.unwrap(), added);
    }
    let order =
        "SELECT group_concat(ordinal, '') FROM (SELECT ordinal FROM hypotheses ORDER BY ordinal)";
    let ordinals = sqlx::query_scalar::<_, String>(AssertSqlSafe(order));
    assert_eq!(ordinals.fetch_one(&f.db.state).await.unwrap(), "123");
    let two = [("new", Value::Int(2))];
    assert_eq!(f.counted(Recipe::CountHypothesis, &two).await, 1);
    assert_eq!(f.register(&id(5)).await, Some(4));
    assert_eq!(f.read("SELECT m_run FROM runs").await, 4);
    refused(
        f.sql("DELETE FROM hypotheses").await,
        "always counts toward M",
    );
}

#[tokio::test]
async fn a_cell_keeps_the_best_elite_and_can_be_vacated() {
    let mut f = Fixture::new().await;
    for hypothesis in 3..=6 {
        f.register(&id(hypothesis)).await;
    }
    assert_eq!(f.offer(&id(4), 0.5).await.unwrap(), id(4));
    assert_eq!(f.offer(&id(5), 0.4).await.unwrap(), id(4));
    // A tie goes to the smaller ID, whatever the order of arrival.
    assert_eq!(f.offer(&id(3), 0.5).await.unwrap(), id(3));
    assert_eq!(f.offer(&id(6), 0.9).await.unwrap(), id(6));
    assert_eq!(f.read("SELECT visits FROM archive_cells").await, 4);
    refused(f.offer(&id(99), 1.0).await, "FOREIGN KEY");

    let (old, elite) = (id(4), id(6));
    let mut cell = CELL.to_vec();
    cell.push(("elite", Value::Blob(&old)));
    assert!(f.run(Recipe::VacateCell, &cell).await.unwrap().is_none());
    cell[6].1 = Value::Blob(&elite);
    assert!(f.run(Recipe::VacateCell, &cell).await.unwrap().is_some());
    assert_eq!(f.read("SELECT COUNT(*) FROM archive_cells").await, 0);
}

// ---------------------------------------------------------------- logs and freeze

#[tokio::test]
async fn logs_are_gapless_and_append_only() {
    let mut f = Fixture::new().await;
    let chain = hash(5);
    for lsn in 1..=3 {
        let values = [
            ("event", Value::Text("e")),
            ("kind", Value::Text("e")),
            ("body", Value::Text("{}")),
            ("lsn", Value::Int(lsn)),
            ("at", Value::Int(NOW)),
            ("epoch", Value::Int(1)),
            ("chain", Value::Blob(&chain)),
        ];
        f.run(Recipe::AppendEvent, &values).await.unwrap();
        f.run(Recipe::AppendControl, &values).await.unwrap();
        refused(f.run(Recipe::AppendControl, &values).await, "UNIQUE");
    }
    assert_eq!(f.read("SELECT last_seq FROM runs").await, 3);
    assert_eq!(f.read("SELECT SUM(seq) FROM run_events").await, 6);
    f.sql(
        "INSERT INTO epochs SELECT run_id, 1, 1, 'idle', 0, 0, 0, 0, zeroblob(32), zeroblob(32) FROM runs",
    )
    .await
    .unwrap();
    for table in ["run_events", "control_log", "epochs"] {
        let update = format!("UPDATE {table} SET run_id = run_id");
        refused(f.sql(&update).await, "append-only");
        refused(f.sql(&format!("DELETE FROM {table}")).await, "append-only");
    }
}

#[tokio::test]
async fn a_freeze_needs_a_quiet_run_and_the_exact_m() {
    let mut f = Fixture::new().await;
    f.register(&id(3)).await;
    f.open_step(&id(10), "model").await.unwrap();
    refused(f.freeze(1).await, "open steps or wrong M");
    f.close_step(&id(10), None).await;
    refused(f.freeze(0).await, "open steps or wrong M");
    refused(f.freeze(2).await, "open steps or wrong M");
    f.freeze(1).await.unwrap();
    refused(f.freeze(1).await, "UNIQUE");
    refused(f.sql("DELETE FROM freezes").await, "append-only");
    refused(f.sql("UPDATE freezes SET m_run = 0").await, "append-only");
}

#[tokio::test]
async fn nothing_enters_the_search_after_the_freeze() {
    let mut f = Fixture::new().await;
    f.register(&id(3)).await;
    f.sql(
        "INSERT INTO verification_receipts SELECT zeroblob(32), run_id, 'query', NULL, 1, '{}', 0 FROM runs",
    )
    .await
    .unwrap();
    f.freeze(1).await.unwrap();

    let claim = hash(4);
    let new = id(4);
    let values = [
        ("hypothesis", Value::Blob(&new)),
        ("claim_hash", Value::Blob(&claim)),
        ("claim", Value::Text("{}")),
        ("claim_version", Value::Int(1)),
    ];
    refused(
        f.run(Recipe::RegisterHypothesis, &values).await,
        "M is final",
    );
    refused(f.run(Recipe::RegisterImplicit, &values).await, "M is final");
    // The same hypothesis again is still a no-op, and its status may change.
    assert_eq!(f.register(&id(3)).await, None);
    f.sql("UPDATE hypotheses SET status = 'finalist'")
        .await
        .unwrap();
    refused(f.open_step(&id(10), "model").await, "no new step");
    refused(f.offer(&id(3), 1.0).await, "archive is final");
    refused(
        f.sql("INSERT INTO agents (agent_id, run_id, role, island, phase) SELECT zeroblob(16), run_id, 'scout', 0, 'ready' FROM runs")
            .await,
        "no new agent",
    );
    refused(
        f.sql("INSERT INTO blackboard_cards SELECT run_id, zeroblob(16), 'discovery', 'verified', '{}', zeroblob(32), 0, 1, 1, 1, NULL FROM runs")
            .await,
        "blackboard is closed",
    );
}

// ---------------------------------------------------------------- vault ledger

#[tokio::test]
async fn a_charge_without_finalists_adds_m_but_no_look() {
    let mut f = Fixture::new().await;
    f.charge(&Charge::of(1, 5, 0)).await.unwrap();
    assert_eq!(f.charged(1).await, Some((5, 0, 0, 1)));
    f.charge(&Charge::of(2, 3, 2)).await.unwrap();
    assert_eq!(f.charged(2).await, Some((3, 5, 0, 0)));
    // The second real look sees one earlier use and every earlier test.
    f.charge(&Charge::of(3, 4, 1)).await.unwrap();
    assert_eq!(f.charged(3).await, Some((4, 8, 1, 0)));
    // A run that tested nothing is charged too.
    f.charge(&Charge::of(4, 0, 0)).await.unwrap();
    assert_eq!(f.charged(4).await, Some((0, 12, 2, 0)));
    assert_eq!(f.charged(5).await, None);
}

#[tokio::test]
async fn only_overlapping_vaults_of_one_lineage_share_looks() {
    let mut f = Fixture::new().await;
    let charge = |freeze, range| Charge {
        range,
        ..Charge::of(freeze, 1, 1)
    };
    f.charge(&charge(1, Some((100, 200)))).await.unwrap();
    f.charge(&charge(2, Some((201, 300)))).await.unwrap();
    assert_eq!(f.charged(2).await, Some((1, 0, 0, 0)));
    f.charge(&charge(3, Some((200, 201)))).await.unwrap();
    assert_eq!(f.charged(3).await, Some((1, 2, 2, 0)));
    // Without a range the overlap is unknown, so everything counts.
    f.charge(&charge(4, None)).await.unwrap();
    assert_eq!(f.charged(4).await, Some((1, 3, 3, 0)));
    let other = Charge {
        lineage: 2,
        ..charge(5, Some((100, 200)))
    };
    f.charge(&other).await.unwrap();
    assert_eq!(f.charged(5).await, Some((1, 0, 0, 1)));
}

#[tokio::test]
async fn a_charge_matches_its_manifest_and_is_final() {
    let mut f = Fixture::new().await;
    let short = Charge {
        listed: 2,
        ..Charge::of(1, 3, 1)
    };
    refused(f.charge(&short).await, "differs from the manifest");
    // The whole transaction rolled back.
    let orphans: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM vault_tests")
        .fetch_one(&f.db.vault_ledger)
        .await
        .unwrap();
    assert_eq!(orphans, 0);
    f.charge(&Charge::of(1, 3, 1)).await.unwrap();
    refused(f.charge(&Charge::of(1, 3, 1)).await, "already charged");

    let ledger = f.db.vault_ledger.clone();
    let run = async |sql: &'static str| sqlx::query(sql).execute(&ledger).await;
    for (sql, reason) in [
        ("UPDATE vault_charges SET m_run = 0", "append-only"),
        ("DELETE FROM vault_charges", "append-only"),
        (
            "UPDATE vault_tests SET hypothesis_id = zeroblob(16)",
            "append-only",
        ),
        ("DELETE FROM vault_tests", "append-only"),
        (
            "INSERT INTO vault_tests VALUES (zeroblob(32), zeroblob(16))",
            "FOREIGN KEY",
        ),
    ] {
        refused(run(sql).await, reason);
    }
    assert_eq!(f.charged(1).await, Some((3, 0, 0, 1)));
}

/// CP: the store retries a charge after a crash by reading it first; the insert itself is safe.
#[tokio::test]
async fn repeating_an_empty_charge_changes_nothing() {
    let mut f = Fixture::new().await;
    f.charge(&Charge::of(1, 0, 0)).await.unwrap();
    f.charge(&Charge::of(1, 0, 0)).await.unwrap();
    assert_eq!(f.charged(1).await, Some((0, 0, 0, 1)));
}

// ---------------------------------------------------------------- memo, programs, training

#[tokio::test]
async fn the_memo_evicts_the_least_recently_used_bytes() {
    let mut f = Fixture::new().await;
    for (key, used) in [(1_u8, 3_i64), (2, 1), (3, 2)] {
        sqlx::query("INSERT INTO sql_memo VALUES (?1, 100, ?2, zeroblob(100))")
            .bind(hash(key).to_vec())
            .bind(used)
            .execute(&f.db.memo)
            .await
            .unwrap();
    }
    f.run(Recipe::EvictMemo, &[("budget", Value::Int(250))])
        .await
        .unwrap();
    let left: Vec<Vec<u8>> = sqlx::query_scalar("SELECT memo_key FROM sql_memo ORDER BY memo_key")
        .fetch_all(&f.db.memo)
        .await
        .unwrap();
    assert_eq!(left, [hash(1).to_vec(), hash(3).to_vec()]);
}

#[tokio::test]
async fn calibration_covers_the_newest_outcomes() {
    let mut f = Fixture::new().await;
    let project = f.db.project.clone();
    sqlx::query(
        "INSERT INTO programs VALUES (?1, 'f', ?1, zeroblob(32), zeroblob(32), 1, '', 'warming', NULL, 0)",
    )
    .bind(id(6).to_vec())
    .execute(&project)
    .await
    .unwrap();
    for seq in 1..=4_u8 {
        sqlx::query(
            "INSERT INTO predictions VALUES (?1, ?2, ?3, 1, 0, 10, 1.0, 0.0, 2.0, zeroblob(32), ?4, ?5, 5)",
        )
        .bind(id(seq).to_vec())
        .bind(id(6).to_vec())
        .bind(i64::from(seq))
        .bind(hash(seq - 1).to_vec())
        .bind(hash(seq).to_vec())
        .execute(&project)
        .await
        .unwrap();
        // The first two miss by 9, the last two hit with an error of 1.
        let (covered, error) = if seq > 2 { (1, 1.0) } else { (0, 9.0) };
        sqlx::query("INSERT INTO prediction_outcomes VALUES (?1, 0.0, ?2, ?3, 11)")
            .bind(id(seq).to_vec())
            .bind(covered)
            .bind(error)
            .execute(&project)
            .await
            .unwrap();
    }
    let program = id(6);
    let mut window = [
        ("program", Value::Blob(&program)),
        ("window", Value::Int(2)),
    ];
    let row = f.run(Recipe::Calibration, &window).await.unwrap().unwrap();
    assert_eq!(
        (
            row.get::<i64, _>(0),
            row.get::<f64, _>(1),
            row.get::<f64, _>(2)
        ),
        (2, 1.0, 1.0)
    );
    window[1].1 = Value::Int(4);
    let row = f.run(Recipe::Calibration, &window).await.unwrap().unwrap();
    assert_eq!(
        (
            row.get::<i64, _>(0),
            row.get::<f64, _>(1),
            row.get::<f64, _>(2)
        ),
        (4, 0.5, 5.0)
    );
    for table in ["predictions", "prediction_outcomes"] {
        let delete = sqlx::query(AssertSqlSafe(format!("DELETE FROM {table}")));
        refused(delete.execute(&project).await, "append-only");
    }
}

#[tokio::test]
async fn one_adapter_is_active_per_base_model() {
    let mut f = Fixture::new().await;
    let project = f.db.project.clone();
    for version in 1..=2_u8 {
        sqlx::query("INSERT INTO adapters VALUES (?1, 'base', ?2, ?3, 'candidate', NULL, '{}', 0)")
            .bind(hash(version).to_vec())
            .bind(id(1).to_vec())
            .bind(i64::from(version))
            .execute(&project)
            .await
            .unwrap();
    }
    let receipt = hash(9);
    for version in 1..=2 {
        let adapter = hash(version);
        let values = [
            ("adapter", Value::Blob(&adapter)),
            ("receipt", Value::Blob(&receipt)),
        ];
        let promoted = f.int(Recipe::PromoteAdapter, &values).await;
        assert_eq!(promoted, Some(i64::from(version)));
    }
    let states: Vec<String> = sqlx::query_scalar("SELECT state FROM adapters ORDER BY version")
        .fetch_all(&project)
        .await
        .unwrap();
    assert_eq!(states, ["retired", "active"]);
    let second =
        sqlx::query("UPDATE adapters SET state = 'active', promotion_receipt = zeroblob(32)");
    refused(second.execute(&project).await, "UNIQUE");
    let adapter = hash(1);
    let values = [("adapter", Value::Blob(&adapter)), ("receipt", Value::Null)];
    refused(f.run(Recipe::PromoteAdapter, &values).await, "CHECK");
}

#[tokio::test]
async fn a_rollout_batch_is_used_once_and_never_when_stale() {
    let mut f = Fixture::new().await;
    f.sql("INSERT INTO blobs VALUES (zeroblob(32), 'raw', 0, x'')")
        .await
        .unwrap();
    for (batch, version) in [(1_u8, 1_i64), (2, 2)] {
        sqlx::query(
            "INSERT INTO rollout_batches VALUES (?1, ?2, ?1, ?3, 7, 'accepted', NULL, zeroblob(32), 0)",
        )
        .bind(id(batch).to_vec())
        .bind(RUN.to_vec())
        .bind(version)
        .execute(&f.db.state)
        .await
        .unwrap();
    }
    f.run(Recipe::StaleBatches, &[("oldest_accepted", Value::Int(2))])
        .await
        .unwrap();
    let (stale, fresh) = (id(1), id(2));
    let consume = |batch| {
        [
            ("batch", Value::Blob(batch)),
            ("optimizer_step", Value::Int(1)),
        ]
    };
    assert_eq!(f.int(Recipe::ConsumeBatch, &consume(&stale)).await, None);
    assert_eq!(f.int(Recipe::ConsumeBatch, &consume(&fresh)).await, Some(7));
    assert_eq!(f.int(Recipe::ConsumeBatch, &consume(&fresh)).await, None);
}
