//! PostgreSQL sources against a real server that exists only for the test.
//!
//! The server listens on a socket in a temporary directory and on loopback. Without the server
//! programs the tests print that they did nothing. `LOCALRSI_TEST_PG_BIN` names their directory.

use std::{
    fs,
    io::Write as _,
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use common::*;
use localrsi_data_fabric::{
    Dsn, OpenSource, Population, SourceLocation, compare_populations, open, open_production,
};
use localrsi_sql_vault::entity_bucket;
use localrsi_types::{data::*, error::*, swarm::SplitPreference};

mod common;

const PASSWORD: &str = "hunter2-hunter2";
/// Settings that make a throwaway server start and load quickly. It listens on every address of
/// `localhost`: a client connects to the first one only (NET-02), and the system orders them.
const FAST: &str = "-c fsync=off -c full_page_writes=off -c synchronous_commit=off \
    -c shared_buffers=32MB -c max_connections=60 -c listen_addresses=localhost";
const ROLES: &str = "CREATE ROLE reader LOGIN PASSWORD 'hunter2-hunter2';
    CREATE ROLE writer LOGIN PASSWORD 'hunter2-hunter2';
    CREATE ROLE files LOGIN PASSWORD 'hunter2-hunter2' IN ROLE pg_read_server_files;";
const GRANTS: &str = "GRANT SELECT ON ALL TABLES IN SCHEMA public TO reader, writer, files;
    GRANT UPDATE ON orders TO writer;";

fn programs() -> Option<PathBuf> {
    let named = std::env::var_os("LOCALRSI_TEST_PG_BIN").map(PathBuf::from);
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::split_paths(&path).collect::<Vec<_>>();
    let mut directories = named.into_iter().chain(path);
    let found = directories.find(|dir| {
        ["initdb", "pg_ctl", "psql"]
            .iter()
            .all(|p| dir.join(p).is_file())
    });
    if found.is_none() {
        eprintln!("the PostgreSQL server programs were not found: PostgreSQL was not tested");
    }
    found
}

struct Server {
    programs: PathBuf,
    /// Short, because it holds the socket.
    dir: tempfile::TempDir,
    port: u16,
}

impl Server {
    fn start() -> Option<Self> {
        let programs = programs()?;
        let dir = tempfile::Builder::new()
            .prefix("lrsi-pg-")
            .tempdir_in("/tmp")
            .unwrap();
        let password = dir.path().join("password");
        fs::write(&password, PASSWORD).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let server = Self {
            programs,
            dir,
            port,
        };
        let data = server.data();
        server.run(
            "initdb",
            &[
                "-D",
                &data,
                "-U",
                "admin",
                "-A",
                "scram-sha-256",
                "-E",
                "UTF8",
                "--no-sync",
                "--locale=C",
                &format!("--pwfile={}", password.display()),
            ],
        );
        let options = format!("{FAST} -p {port} -k {}", server.dir.path().display());
        let log = server.dir.path().join("log");
        server.run(
            "pg_ctl",
            &[
                "-D",
                &data,
                "-l",
                log.to_str().unwrap(),
                "-w",
                "-o",
                &options,
                "start",
            ],
        );
        server.psql("postgres", ROLES);
        Some(server)
    }

    fn data(&self) -> String {
        self.dir.path().join("data").to_str().unwrap().to_owned()
    }

    fn command(&self, program: &str) -> Command {
        let mut command = Command::new(self.programs.join(program));
        command.env("PGPASSWORD", PASSWORD).env("LC_ALL", "C");
        command.stdout(Stdio::null()).stderr(Stdio::null());
        command
    }

    fn run(&self, program: &str, arguments: &[&str]) {
        let status = self.command(program).args(arguments).status().unwrap();
        assert!(status.success(), "{program}: {status}");
    }

    /// Runs a script as administrator and returns its output.
    fn psql(&self, database: &str, script: &str) -> String {
        let port = self.port.to_string();
        let mut child = self
            .command("psql")
            .args([
                "-X",
                "-q",
                "-A",
                "-t",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                "admin",
                "-p",
                &port,
                "-h",
            ])
            .arg(self.dir.path())
            .args(["-d", database])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(script.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    fn database(&self, name: &str, script: &str) {
        self.psql("postgres", &format!("CREATE DATABASE {name}"));
        self.psql(name, &format!("{script}\n{GRANTS}"));
    }

    /// Over the socket.
    fn dsn(&self, role: &str, database: &str) -> Dsn {
        let (dir, port) = (self.dir.path().display(), self.port);
        Dsn::parse(format!(
            "host={dir} port={port} user={role} password={PASSWORD} dbname={database}"
        ))
        .unwrap()
    }

    /// Statements that agents have running now.
    fn running(&self) -> String {
        self.psql(
            "postgres",
            "SELECT count(*) FROM pg_stat_activity WHERE usename = 'reader' AND state = 'active'",
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self
            .command("pg_ctl")
            .args(["-D", &self.data(), "-m", "immediate", "stop"])
            .status();
    }
}

async fn opened(dsn: Dsn, run: &Path, snapshot: bool, ontology: Option<&str>) -> OpenSource {
    try_open(dsn, run, snapshot, ontology).await.unwrap()
}

async fn try_open(
    dsn: Dsn,
    run: &Path,
    snapshot: bool,
    ontology: Option<&str>,
) -> Result<OpenSource, DataError> {
    let mut config = config(SourceLocation::Postgres(dsn), run.to_owned(), ontology);
    config.snapshot = snapshot;
    open(config, deps(None)).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_roles_that_can_do_nothing_but_read_are_accepted() {
    let Some(server) = Server::start() else {
        return;
    };
    server.database("shop", &Shop::new().sql());
    let run = tempfile::tempdir().unwrap();
    let open = async |dsn| try_open(dsn, run.path(), false, None).await;

    for role in ["admin", "files", "writer"] {
        let error = open(server.dsn(role, "shop")).await.err().unwrap();
        assert!(matches!(error, DataError::Role { .. }), "{role}: {error}");
    }
    // The files role stays refused with the flag, a writer does not.
    let error = open(server.dsn("files", "shop").accept_writable_role())
        .await
        .err()
        .unwrap();
    assert!(matches!(error, DataError::Role { .. }), "{error}");
    open(server.dsn("writer", "shop").accept_writable_role())
        .await
        .unwrap();

    let port = server.port;
    let url = |host: &str, password: &str| {
        Dsn::parse(format!("postgres://reader:{password}@{host}:{port}/shop")).unwrap()
    };
    open(url("127.0.0.1", PASSWORD)).await.unwrap();
    open(url("localhost", PASSWORD)).await.unwrap();
    for dsn in [
        url("127.0.0.1", "wrong-password"),
        server.dsn("reader", "nothing-here"),
    ] {
        let error = open(dsn).await.err().unwrap();
        assert!(matches!(error, DataError::Connect { .. }), "{error}");
        let text = format!("{error} {error:?}");
        assert!(
            !text.contains("wrong-password") && !text.contains(PASSWORD),
            "{text}"
        );
    }
    // The server has no certificate, so a client that insists on one does not connect.
    let strict = format!("postgres://reader:{PASSWORD}@127.0.0.1:{port}/shop?sslmode=verify-full");
    let error = open(Dsn::parse(strict).unwrap()).await.err().unwrap();
    assert!(matches!(error, DataError::Connect { .. }), "{error}");
}

/// NFR-012 over the rewriter alone: here nothing else stands between an agent and the vault.
async fn non_interference(preference: SplitPreference, ontology: Option<&str>) {
    let Some(server) = Server::start() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let mut shop = Shop::new();
    server.database("clean", &shop.sql());
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    let source = opened(server.dsn("reader", "clean"), &a, false, ontology).await;
    let split = source.propose_split(7, preference).unwrap();
    let clean = source.seal(split.clone(), false).await.unwrap();
    assert_eq!(clean.report.isolation, VaultIsolation::Rewriter);

    shop.poison(&split.rule);
    server.database("poisoned", &shop.sql());
    let source = opened(server.dsn("reader", "poisoned"), &b, false, ontology).await;
    let poisoned = source.seal(split.clone(), false).await.unwrap();
    compare(&clean, &poisoned, 150).await;

    if let SplitRule::Entity { salt } = &split.rule {
        // The SQL form of the bucket and the Rust form agree on every customer.
        let ids = "SELECT customer_id FROM customers ORDER BY 1";
        let seen = clean.discovery.query(&request(ids)).await.unwrap();
        let expected = (1..=CUSTOMERS).filter(|id| entity_bucket(salt, &id.to_string()) < 60);
        assert_eq!(seen.receipt.rows, expected.count() as u64);
    }
    assert!(
        !a.join("partitions").exists(),
        "a live source copies no rows"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vault_rows_do_not_change_any_answer_under_an_entity_split() {
    non_interference(SplitPreference::Entity, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vault_rows_do_not_change_any_answer_under_a_temporal_split() {
    non_interference(SplitPreference::Temporal, Some(STATIC_CUSTOMERS)).await;
}

/// `11f`, H-2: one more column is another lineage of the same rows, on a live server, in a snapshot
/// and in an export. Other rows under the same columns and keys are not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h2_the_same_rows_are_found_on_a_server_and_in_an_export() {
    let Some(server) = Server::start() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let mut shop = Shop::new();
    server.database("shop", &shop.sql());
    let sealed = async |source: OpenSource| {
        let split = source.propose_split(7, SplitPreference::Entity).unwrap();
        let sealed = source.seal(split, false).await.unwrap();
        assert!(!sealed.populations.is_empty());
        (sealed.report.lineage, sealed.populations)
    };
    let served = async |database: &str, run: &str, snapshot: bool| {
        let dsn = server.dsn("reader", database);
        sealed(opened(dsn, &dir.path().join(run), snapshot, None).await).await
    };
    let compared = |one: &[Vec<u8>], other: &[Vec<u8>]| {
        let pairs = one
            .iter()
            .flat_map(|one| other.iter().map(move |other| (one, other)));
        let found: Vec<_> = pairs.map(|(a, b)| compare_populations(a, b)).collect();
        assert!(!found.contains(&Population::NotExcluded), "{found:?}");
        found.contains(&Population::Same)
    };
    let (lineage, first) = served("shop", "first", false).await;

    let export = dir.path().join("export");
    fs::create_dir(&export).unwrap();
    let orders = "COPY (SELECT id, customer_id, event_ts, amount, status, id % 7 AS weekday \
                  FROM orders) TO STDOUT WITH (FORMAT csv, HEADER)";
    fs::write(export.join("orders.csv"), server.psql("shop", orders)).unwrap();
    let files = SourceLocation::Files(vec![export]);
    let files = config(files, dir.path().join("files"), None);
    let (exported, found) = sealed(open(files, deps(None)).await.unwrap()).await;
    assert!(exported != lineage && compared(&first, &found));

    server.psql(
        "shop",
        "ALTER TABLE orders ADD COLUMN weather int DEFAULT 1",
    );
    for (run, snapshot) in [("live", false), ("copy", true)] {
        let (other, found) = served("shop", run, snapshot).await;
        assert!(other != lineage && compared(&first, &found), "{run}");
    }

    for order in &mut shop.orders {
        order.amount = (order.amount * 7_919 + 13) % 49_999 + 1;
        order.status = ["paid", "open", "void"][(order.amount % 3) as usize].to_owned();
        order.customer = CUSTOMERS + 1 - order.customer;
        order.micros += i64::try_from(order.amount).unwrap() * 1_000_000;
    }
    for (id, region, score, _) in &mut shop.customers {
        *score = (*score * 31 + *id) % 9_973;
        *region = format!("area {}", *score % 7);
    }
    for (_, order, quantity) in &mut shop.items {
        *order = *order % 977 + 1;
        *quantity = *order % 11;
    }
    server.database("other", &shop.sql());
    let (_, found) = served("other", "other", false).await;
    assert!(!compared(&first, &found), "another shop");
}

const KINDS: &str = "CREATE TYPE mood AS ENUM ('calm', 'loud');
    CREATE DOMAIN cents AS numeric(10, 3);
    CREATE TABLE kinds (customer_id int NOT NULL REFERENCES customers, small int2, big int8,
        real4 real, real8 float8, exact cents, free numeric, flag bool, word varchar(9),
        padded char(5), mood mood, doc jsonb, raw bytea, day date, at timestamp, moment timestamptz,
        code uuid, address inet);
    INSERT INTO kinds SELECT n, -7, 9007199254740993, 0.5, 0.1, 12.5, 3.25, true, 'žluť', 'ab',
        'loud', '{\"a\": [1]}', '\\x00ff', '2026-02-03', '2026-02-03 04:05:06.789',
        '2026-02-03 04:05:06+02', '01234567-89AB-CDEF-0011-223344556677', '10.0.0.1'
        FROM generate_series(1, 100) AS n;
    INSERT INTO kinds (customer_id, exact, free, day, at, real8) SELECT n, 'NaN', 'NaN', 'infinity',
        '-infinity', 'NaN' FROM generate_series(101, 200) AS n;
    CREATE VIEW everything AS SELECT * FROM orders;";

/// All columns of one row as text.
fn row(result: &QueryResult) -> Vec<String> {
    let batch = &result.batches[0];
    let value = datafusion::arrow::util::display::array_value_to_string;
    batch
        .columns()
        .iter()
        .map(|column| value(column, 0).unwrap())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_is_split_on_disk_and_shows_what_the_server_shows() {
    let Some(server) = Server::start() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    server.database("shop", &format!("{}{KINDS}", Shop::new().sql()));
    let live = opened(
        server.dsn("reader", "shop"),
        &dir.path().join("live"),
        false,
        None,
    )
    .await;
    let split = live.propose_split(7, SplitPreference::Entity).unwrap();
    let live = live.seal(split.clone(), false).await.unwrap();

    let source = opened(
        server.dsn("reader", "shop"),
        &dir.path().join("copy"),
        true,
        None,
    )
    .await;
    // Rows that arrive after the snapshot was taken do not exist for this run.
    server.psql(
        "shop",
        "INSERT INTO orders SELECT id + 100000, customer_id, event_ts, 1, 'late' FROM orders",
    );
    let catalog = source.catalog();
    let names = catalog
        .tables
        .iter()
        .map(|table| table.table.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["customers", "kinds", "order_items", "orders", "regions"],
        "no view"
    );
    let orders = catalog
        .tables
        .iter()
        .find(|entry| entry.table == table("orders"))
        .unwrap();
    assert_eq!(orders.primary_key, ["id"]);
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let copy = source.seal(split, true).await.unwrap();
    assert_eq!(copy.report.isolation, VaultIsolation::Physical);
    for side in ["discovery", "vault", "fit-0", "inner-0"] {
        assert!(
            dir.path().join("copy/partitions").join(side).is_dir(),
            "{side}"
        );
    }

    let edges = |graph: &OntologyGraph| {
        let declared = |edge: &&OntologyRelation| edge.inference.declared;
        graph
            .relations
            .iter()
            .filter(declared)
            .map(|edge| format!("{}>{}", edge.from, edge.to))
            .collect::<Vec<_>>()
    };
    let declared = edges(copy.discovery.ontology());
    assert_eq!(declared, edges(live.discovery.ontology()));
    assert_eq!(declared.len(), 3, "{declared:?}");

    let late = "SELECT COUNT(*) FROM orders WHERE status = 'late'";
    assert_eq!(
        cell(&copy.discovery.query(&request(late)).await.unwrap()),
        "0"
    );
    assert_ne!(
        cell(&live.discovery.query(&request(late)).await.unwrap()),
        "0"
    );
    // Another split, so the same customers cannot be compared. All rows of a kind are equal.
    let common =
        "small, big, real4, real8, exact, free, flag, word, padded, mood, day, at, moment, code";
    for filter in ["small = -7", "small IS NULL"] {
        let sql = request(&format!(
            "SELECT {common} FROM kinds WHERE {filter} LIMIT 1"
        ));
        let (a, b) = (
            live.discovery.query(&sql).await.unwrap(),
            copy.discovery.query(&sql).await.unwrap(),
        );
        assert_eq!(row(&a), row(&b));
        let expected = if filter == "small = -7" {
            "-7|9007199254740993|0.5|0.1|12.500|3.25|true|žluť|ab|loud|2026-02-03|\
             2026-02-03T04:05:06.789|2026-02-03T02:05:06Z|01234567-89ab-cdef-0011-223344556677"
        } else {
            "|||NaN||||||||||"
        };
        assert_eq!(row(&a).join("|"), expected);
    }
    let error = live
        .discovery
        .query(&request("SELECT address FROM kinds"))
        .await
        .unwrap_err();
    assert!(
        matches!(error, DataError::Guard(_)),
        "unsupported types are not visible: {error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queries_end_on_the_server_when_they_end_here() {
    let Some(server) = Server::start() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    server.database("shop", &Shop::new().sql());
    let source = opened(server.dsn("reader", "shop"), dir.path(), false, None).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let sealed = source.seal(split, false).await.unwrap();
    let mut slow = request(
        "SELECT COUNT(*) FROM order_items AS a CROSS JOIN order_items AS b CROSS JOIN orders AS c \
         WHERE a.qty + b.qty + c.id = 3",
    );
    slow.limits.timeout_ms = 300;
    let started = Instant::now();
    let error = sealed.discovery.query(&slow).await.unwrap_err();
    assert!(
        matches!(error, DataError::Timeout { timeout_ms: 300 }),
        "{error}"
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(server.running(), "0");

    // More queries than connections, errors among them, and the pool still works.
    let mixed = (0..24).map(|n| {
        let sql = match n % 3 {
            0 => format!("SELECT 1 / (COUNT(*) - COUNT(*)) + {n} FROM orders"),
            1 => format!("SELECT CAST(status AS INT) + {n} FROM orders"),
            _ => format!("SELECT COUNT(*) + {n} FROM orders"),
        };
        let discovery = sealed.discovery.clone();
        async move { (n, discovery.query(&request(&sql)).await) }
    });
    for (n, result) in futures_util::future::join_all(mixed).await {
        let kind = match result {
            Ok(_) => None,
            Err(DataError::Execute { kind }) => Some(kind),
            Err(error) => panic!("{error}"),
        };
        let expected = [
            Some(QueryFailure::DivisionByZero),
            Some(QueryFailure::InvalidCast),
            None,
        ];
        assert_eq!(kind, expected[n % 3]);
    }

    let mut small = request("SELECT * FROM orders");
    small.limits.max_rows = 10;
    let cut = sealed.discovery.query(&small).await.unwrap();
    assert_eq!((cut.receipt.rows, cut.receipt.truncated), (10, true));

    // A certified program reads live rows, never from the memo. If its caller leaves, the
    // server stops working on the query.
    let location = SourceLocation::Postgres(server.dsn("reader", "shop"));
    let program = open_production(config(location, dir.path().join("p"), None), deps(None));
    let program = program.await.unwrap();
    let count = request("SELECT COUNT(*) FROM orders");
    assert_eq!(
        cell(&program.query(&count).await.unwrap()),
        ORDERS.to_string()
    );
    server.psql(
        "shop",
        "DELETE FROM order_items; DELETE FROM orders WHERE id = 1",
    );
    assert_eq!(
        cell(&program.query(&count).await.unwrap()),
        (ORDERS - 1).to_string()
    );
    server.psql(
        "shop",
        "INSERT INTO order_items SELECT n, 2, 1 FROM generate_series(1, 6000) AS n",
    );
    slow.limits.timeout_ms = 60_000;
    let left = tokio::time::timeout(Duration::from_millis(500), program.query(&slow)).await;
    assert!(left.is_err());
    let started = Instant::now();
    while server.running() != "0" {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the query still runs"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}
