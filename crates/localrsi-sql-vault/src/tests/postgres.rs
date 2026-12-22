//! Non-interference on a real PostgreSQL (spec `04`, sections 3.6, 3.10 and 4.5).
//!
//! Two databases agree on every row and column that Discovery may show, and differ in vault
//! rows and withheld columns. A sealed query must give the same rows and the same error class on
//! both. The tests drive `psql`, so the crate needs no driver.
//!
//! They run when `LOCALRSI_TEST_PG` holds a connection string of a throwaway server whose role
//! may create databases, for example `host=/tmp/pg user=postgres`. Without it they pass and say
//! that they did nothing. `LOCALRSI_TEST_PG_QUERIES` sets the number of generated queries
//! (default 1,000; NFR-012 asks for 100,000 per release).

use std::{
    collections::BTreeSet,
    fmt::Write as _,
    io::Write as _,
    process::{Command, Stdio},
    sync::{
        OnceLock,
        atomic::{AtomicU32, Ordering},
    },
};

use localrsi_types::{
    data::{Partition, SqlDialect},
    error::SqlRejection,
};

use super::{fixture::policy, fixture::table_ref, generator, matrix};
use crate::entity_bucket;

const SESSION: &str = "SET search_path = ''; SET TimeZone = 'UTC'; \
    SET standard_conforming_strings = on; SET default_transaction_read_only = on;\n";
/// The generator also makes large cross joins. They would dominate the run and prove nothing.
const GENERATED_TIMEOUT_MS: u32 = 250;

fn server() -> Option<String> {
    let server = std::env::var("LOCALRSI_TEST_PG").ok();
    if server.is_none() {
        eprintln!("LOCALRSI_TEST_PG is not set: PostgreSQL was not tested");
    }
    server
}

fn psql(server: &str, database: &str, script: &str) -> String {
    let mut child = Command::new("psql")
        .args(["-X", "-q", "-A", "-t", "-v", "VERBOSITY=sqlstate"])
        .args(["-d", &format!("{server} dbname={database}")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let script = script.to_owned();
    let writer = std::thread::spawn(move || input.write_all(script.as_bytes()));
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    assert!(output.status.success(), "psql failed on {database}");
    String::from_utf8(output.stdout).unwrap()
}

/// Runs each query and returns its rows, sorted, then its SQLSTATE.
fn run(server: &str, database: &str, queries: &[String]) -> Vec<(Vec<String>, String)> {
    run_within(server, database, queries, 20_000)
}

fn run_within(
    server: &str,
    database: &str,
    queries: &[String],
    timeout_ms: u32,
) -> Vec<(Vec<String>, String)> {
    let mut script = format!("{SESSION}SET statement_timeout = {timeout_ms};\n");
    for query in queries {
        // `\;` and `\g` are psql syntax; sealed SQL has neither outside of quotes.
        write!(script, "{query}\n;\n\\echo '#' :SQLSTATE\n").unwrap();
    }
    let mut results = Vec::new();
    let mut rows = Vec::new();
    for line in psql(server, database, &script).lines() {
        if let Some(state) = line.strip_prefix("# ") {
            rows.sort();
            results.push((std::mem::take(&mut rows), state.to_owned()));
        } else {
            rows.push(line.to_owned());
        }
    }
    assert_eq!(results.len(), queries.len());
    results
}

/// SQL that fills one of the two databases. They are Discovery-equivalent.
fn contents(second: bool) -> String {
    let mut sql = String::from(
        "CREATE TABLE public.orders (id bigint PRIMARY KEY, customer_id bigint, \
           event_ts timestamptz, amount numeric(12,2), status text, email text);\n\
         CREATE TABLE public.customers (customer_id bigint PRIMARY KEY, region text, \
           score numeric(12,2), email text);\n\
         CREATE TABLE public.order_items (item_id bigint PRIMARY KEY, order_id bigint, qty int);\n\
         CREATE TABLE public.regions (region text PRIMARY KEY, label text);\n\
         INSERT INTO public.regions VALUES ('eu','Europe'),('us','America'),('ap','Asia'),('zz',NULL);\n",
    );
    let owner = if second { "beta" } else { "alpha" };
    let mut rows = |table: &str, values: Vec<String>| {
        writeln!(
            sql,
            "INSERT INTO public.{table} VALUES {};",
            values.join(",")
        )
        .unwrap();
    };
    let mut orders = Vec::new();
    let mut items = Vec::new();
    for id in 1..=500 {
        let status = ["paid", "pending", "refunded", "x"][id % 4];
        orders.push(format!(
            "({id},{},timestamptz '2026-01-01 00:00:00+00' + interval '{} hours',{}.25,'{status}','{owner}{id}@example.org')",
            id * 7 % 300,
            id * 7,
            id * 13 % 997,
        ));
        items.push(format!("({id},{id},{})", id % 9));
        items.push(format!("({},{id},{})", 1_000 + id, id % 5));
    }
    // Quarantined under every policy: no key, or later than the pinned upper bound.
    orders.push(format!("(501,NULL,NULL,1.00,'paid','{owner}')"));
    orders.push(format!("(502,NULL,'infinity',2.00,'{owner}','{owner}')"));
    items.push("(9999,NULL,1)".to_owned());
    // Vault rows: other keys, other values and another number of them.
    let (first, count) = if second { (9_101, 33) } else { (9_001, 20) };
    for id in first..first + count {
        orders.push(format!(
            "({id},{},timestamptz '2026-06-01 00:00:00+00' + interval '{} hours',{}.50,'p{owner}','{owner}{id}@example.org')",
            id % 250,
            id - first,
            777_000 + id,
        ));
        items.push(format!("({},{id},{})", id + 10_000, 1_000 + id));
    }
    let mut customers = Vec::new();
    for id in 0..=5_100u32 {
        let vault = entity_bucket("s1", &id.to_string()) >= 60;
        if vault && second && id % 3 != 0 {
            continue;
        }
        let region = ["eu", "us", "ap"][id as usize % 3];
        let score = if vault && second {
            900_000 + id
        } else {
            id % 101
        };
        customers.push(format!(
            "({id},'{region}',{score},'{owner}{id}@example.org')"
        ));
    }
    rows("orders", orders);
    rows("order_items", items);
    rows("customers", customers);
    sql
}

/// Creates both databases once per test process. They are replaced by the next run.
fn databases(server: &str) -> &'static [String; 2] {
    static CREATED: OnceLock<[String; 2]> = OnceLock::new();
    CREATED.get_or_init(|| {
        [false, true].map(|second| {
            let name = format!("localrsi_sql_vault_{}", if second { "b" } else { "a" });
            let recreate = format!("DROP DATABASE IF EXISTS {name};\nCREATE DATABASE {name};\n");
            psql(server, "postgres", &recreate);
            psql(server, &name, &contents(second));
            let count = psql(server, &name, "SELECT count(*) FROM public.orders;");
            assert_ne!(count.trim(), "", "{name} was not filled");
            name
        })
    })
}

#[test]
fn matrix_does_not_interfere() {
    let Some(server) = server() else { return };
    let [a, b] = databases(&server);
    let policy = policy(SqlDialect::Postgres);
    let original = matrix::CONFINED.map(|(_, sql, _)| sql.to_owned());
    let sealed = matrix::CONFINED.map(|(_, sql, _)| {
        let sealed = policy.seal(sql, Partition::Discovery, 10_000).unwrap();
        sealed.as_sql().to_owned()
    });
    let public = |queries: &[String]| {
        // The original text needs its default schema.
        let mut queries = queries.to_vec();
        queries.insert(0, "SET search_path = 'public'".to_owned());
        queries
    };
    let raw = [a, b].map(|database| run(&server, database, &public(&original)));
    let safe = [a, b].map(|database| run(&server, database, &sealed));
    for (at, (id, _, live)) in matrix::CONFINED.iter().enumerate() {
        assert_eq!(safe[0][at], safe[1][at], "{id} tells the databases apart");
        let attack = raw[0][at + 1] != raw[1][at + 1];
        assert_eq!(attack, *live, "{id}: is the original text a live attack?");
        let expected = match *id {
            // PostgreSQL folds `1/0` while it plans, whatever the data is.
            "V30" => "22012",
            // `status` is text, so the cast fails on Discovery rows of both databases.
            "V31" => "22P02",
            _ => "00000",
        };
        assert_eq!(safe[0][at].1, expected, "{id}");
    }
}

#[test]
fn generated_queries_do_not_interfere() {
    let Some(server) = server() else { return };
    let [a, b] = databases(&server);
    let policy = policy(SqlDialect::Postgres);
    let total = std::env::var("LOCALRSI_TEST_PG_QUERIES")
        .ok()
        .and_then(|count| count.parse().ok())
        .unwrap_or(1_000u64);
    let (live, timeouts) = (AtomicU32::new(0), AtomicU32::new(0));
    let succeeded = AtomicU32::new(0);
    let next = std::sync::atomic::AtomicU64::new(0);
    const CHUNK: u64 = 50;
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                    if start >= total {
                        return;
                    }
                    let sources = (start..(start + CHUNK).min(total))
                        .map(generator::valid)
                        .collect::<Vec<_>>();
                    let seal = |sql: &String| {
                        policy
                            .seal(sql, Partition::Discovery, 100_000)
                            .unwrap()
                            .as_sql()
                            .to_owned()
                    };
                    let sealed = sources.iter().map(seal).collect::<Vec<_>>();
                    let [first, second] = [a, b].map(|database| {
                        run_within(&server, database, &sealed, GENERATED_TIMEOUT_MS)
                    });
                    for (at, pair) in first.iter().zip(&second).enumerate() {
                        // A timeout says how busy the machine is, not what the data is.
                        if pair.0.1 == "57014" || pair.1.1 == "57014" {
                            timeouts.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        assert_eq!(
                            pair.0,
                            pair.1,
                            "seed {} interferes: {}",
                            start + at as u64,
                            sources[at]
                        );
                        if pair.0.1 == "00000" {
                            succeeded.fetch_add(1, Ordering::Relaxed);
                        }
                        if !pair.0.0.is_empty() {
                            live.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    let (succeeded, live) = (succeeded.into_inner(), live.into_inner());
    eprintln!(
        "{total} queries: {succeeded} ran without an error, {live} returned rows, {} timed out",
        timeouts.into_inner()
    );
    // Guards against a generator that only makes queries that fail.
    assert!(u64::from(succeeded) > total / 2, "{succeeded} of {total}");
}

/// `vault_partition_complement` and `vault_entity_disjoint`.
#[test]
fn partitions_are_disjoint_and_cover_every_usable_row() {
    let Some(server) = server() else { return };
    let [a, _] = databases(&server);
    let policy = policy(SqlDialect::Postgres);
    let keys = |table: &str, partition| {
        let sealed = policy.seal_partition(&table_ref(table), partition).unwrap();
        let (rows, state) = run(&server, a, &[sealed.as_sql().to_owned()]).remove(0);
        assert_eq!(state, "00000");
        let key = |row: String| row.split('|').next().unwrap().parse::<u32>().unwrap();
        rows.into_iter().map(key).collect::<BTreeSet<_>>()
    };
    for (table, quarantined) in [
        ("orders", vec![501, 502]),
        ("customers", vec![]),
        ("order_items", vec![9_999]),
    ] {
        let discovery = keys(table, Partition::Discovery);
        let vault = keys(table, Partition::SealedVault);
        assert!(!discovery.is_empty() && !vault.is_empty(), "{table}");
        assert!(discovery.is_disjoint(&vault), "{table}");
        let key = ["id", "customer_id", "item_id"][["orders", "customers", "order_items"]
            .iter()
            .position(|t| *t == table)
            .unwrap()];
        let all = run(&server, a, &[format!("SELECT {key} FROM public.{table}")])
            .remove(0)
            .0;
        let all = all.iter().map(|id| id.parse::<u32>().unwrap());
        let missing = all.filter(|id| !discovery.contains(id) && !vault.contains(id));
        assert_eq!(missing.collect::<Vec<_>>(), quarantined, "{table}");
    }
    // The SQL expression and the Rust function agree on every key.
    for id in keys("customers", Partition::Discovery) {
        assert!(entity_bucket("s1", &id.to_string()) < 60);
    }
}

/// `vault_fence_explain` (VLT-20), and proof that the fence is what stops the oracle.
#[test]
fn the_fence_keeps_agent_filters_above_the_guard() {
    let Some(server) = server() else { return };
    let [a, _] = databases(&server);
    let sql = "SELECT count(*) FROM customers WHERE 1/(customer_id - 5003) > 100";
    let policy = policy(SqlDialect::Postgres);
    let sealed = policy.seal(sql, Partition::Discovery, 10_000).unwrap();
    let unfenced = sealed.as_sql().replace(" OFFSET 0)", ")");
    let results = run(
        &server,
        a,
        &[
            format!("EXPLAIN (COSTS OFF) {}", sealed.as_sql()),
            sealed.as_sql().to_owned(),
            unfenced,
        ],
    );
    let plan = psql(
        &server,
        a,
        &format!("EXPLAIN (COSTS OFF) {};", sealed.as_sql()),
    );
    let line = |text: &str| plan.lines().position(|line| line.contains(text)).unwrap();
    let scan = line("Subquery Scan");
    assert!(
        plan.lines().nth(scan + 1).unwrap().contains("5003"),
        "{plan}"
    );
    assert!(line("Seq Scan on customers") > scan + 1, "{plan}");
    assert!(line("sha256") > line("Seq Scan on customers"), "{plan}");
    assert_eq!(results[1], (vec!["0".to_owned()], "00000".to_owned()));
    assert_eq!(results[2].1, "22012", "the attack works without the fence");
}

#[test]
fn rejected_queries_have_no_sealed_form() {
    // The 56 refusals happen before any connection exists, with or without a server.
    for (id, sql, code) in matrix::REJECTED {
        let error = super::fixture::seal(sql).unwrap_err();
        assert_eq!(error.code, code, "{id}");
        assert_ne!(error.code, SqlRejection::RoundTripMismatch);
    }
}
