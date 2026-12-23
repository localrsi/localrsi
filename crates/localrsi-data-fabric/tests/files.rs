//! File sources from raw files to the opened vault.

use std::{
    collections::BTreeSet,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::Arc,
};

use common::*;
use datafusion::prelude::{ParquetReadOptions, SessionContext};
use localrsi_data_fabric::{
    DuckDb, OpenSource, Outside, SourceLocation, SplitPins, open, open_pinned, open_production,
    open_with,
};
use localrsi_sql_vault::entity_bucket;
use localrsi_types::{data::*, error::DataError, swarm::SplitPreference, verify::*};

mod common;

async fn opened(data: &Path, run: &Path, ontology: Option<&str>) -> OpenSource {
    let location = SourceLocation::Files(vec![data.to_owned()]);
    open(config(location, run.to_owned(), ontology), deps(None))
        .await
        .unwrap()
}

/// Runs `sql` over a directory of partition files, past every guard.
async fn read(dir: PathBuf, tables: &[&str], sql: &str) -> Vec<String> {
    let context = SessionContext::new();
    for (number, name) in tables.iter().enumerate() {
        let file = dir.join(format!("t{number:05}.parquet"));
        let options = ParquetReadOptions::default();
        context
            .register_parquet(*name, file.to_str().unwrap(), options)
            .await
            .unwrap();
    }
    let batches = context.sql(sql).await.unwrap().collect().await.unwrap();
    let mut values = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            values.push(
                datafusion::arrow::util::display::array_value_to_string(batch.column(0), row)
                    .unwrap(),
            );
        }
    }
    values
}

const TABLES: [&str; 4] = ["customers", "order_items", "orders", "regions"];

fn class<'s>(split: &'s VaultSplitSpec, name: &str) -> Option<&'s TableClass> {
    let mut tables = split.tables.iter();
    tables
        .find(|entry| entry.table == table(name))
        .map(|entry| &entry.class)
}

#[tokio::test]
async fn the_planner_finds_keys_links_and_classes() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    Shop::new().write(&data);
    let source = opened(&data, &dir.path().join("run"), None).await;
    let catalog = source.catalog();
    assert_eq!(catalog.dialect, SqlDialect::DataFusion);
    let keys = catalog
        .tables
        .iter()
        .map(|table| table.primary_key.join("+"));
    assert_eq!(
        keys.collect::<Vec<_>>(),
        ["customer_id", "item_id", "id", "region"]
    );
    let email = catalog.tables[0]
        .columns
        .iter()
        .find(|c| c.name == "email")
        .unwrap();
    assert_eq!(email.access, ColumnAccess::Withheld);

    let entity = source.propose_split(7, SplitPreference::Entity).unwrap();
    let by = |column: &str| TableClass::Entity {
        column: column.to_owned(),
    };
    assert_eq!(class(&entity, "customers"), Some(&by("customer_id")));
    assert_eq!(class(&entity, "orders"), Some(&by("customer_id")));
    assert!(
        matches!(class(&entity, "order_items"), Some(TableClass::Inherits { parent, .. }) if *parent == table("orders"))
    );
    assert!(matches!(
        class(&entity, "regions"),
        Some(TableClass::Static { .. })
    ));
    assert_eq!(
        source.propose_split(7, SplitPreference::Entity).unwrap(),
        entity
    );
    assert_ne!(
        source.propose_split(8, SplitPreference::Entity).unwrap(),
        entity
    );

    // `customers.score` could change later, so the table is hidden without a decision.
    let temporal = source.propose_split(7, SplitPreference::Auto).unwrap();
    assert!(class(&temporal, "customers").is_none());
    assert!(
        matches!(class(&temporal, "orders"), Some(TableClass::Temporal { column }) if column == "event_ts")
    );
    let SplitRule::Temporal { cutoff, .. } = temporal.rule else {
        panic!("a temporal split was expected");
    };
    assert_eq!(cutoff.0, (FIRST_DAY + 60) * 86_400_000);
}

/// All tests of an entity split with inner folds, over one sealed source.
#[tokio::test]
async fn an_entity_split_never_divides_an_entity() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    let shop = Shop::new();
    shop.write(&data);
    let source = opened(&data, &run, None).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let sealed = source.seal(split.clone(), true).await.unwrap();
    assert_eq!(sealed.report.isolation, VaultIsolation::Physical);
    assert_eq!(sealed.folds.len(), 4);
    let total = (CUSTOMERS + ORDERS + ITEMS) as u64;
    let report = &sealed.report;
    assert_eq!(report.quarantined_rows, 0);
    assert_eq!(report.discovery_rows + report.vault_rows, total);
    let share = report.discovery_rows as f64 / total as f64;
    assert!((0.5..0.7).contains(&share), "{share}");

    let SplitRule::Entity { salt } = &split.rule else {
        panic!("an entity split was expected");
    };
    let root = run.join("partitions");
    let sql = "SELECT CAST(customer_id AS VARCHAR) FROM customers UNION \
        SELECT CAST(customer_id AS VARCHAR) FROM orders UNION \
        SELECT CAST(o.customer_id AS VARCHAR) FROM order_items i JOIN orders o ON o.id = i.order_id";
    let mut sides = std::collections::BTreeMap::new();
    let mut names = vec!["discovery".to_owned(), "vault".to_owned()];
    names.extend((0..4).flat_map(|fold| [format!("fit-{fold}"), format!("inner-{fold}")]));
    for name in names {
        let entities = read(root.join(&name), &TABLES, sql).await;
        sides.insert(name, entities.into_iter().collect::<BTreeSet<_>>());
    }
    // The files agree with the function that the specification defines, row by row.
    for customer in 1..=CUSTOMERS {
        let bucket = entity_bucket(salt, &customer.to_string());
        let customer = customer.to_string();
        assert_eq!(sides["discovery"].contains(&customer), bucket < 60);
        assert_eq!(sides["vault"].contains(&customer), bucket >= 60);
        for fold in 0..4u8 {
            let inner = (fold * 15..fold * 15 + 15).contains(&bucket);
            assert_eq!(sides[&format!("inner-{fold}")].contains(&customer), inner);
            assert_eq!(
                sides[&format!("fit-{fold}")].contains(&customer),
                bucket < 60 && !inner
            );
        }
    }
    // Every child row is with its parent.
    for side in sides.keys() {
        let orphans = "SELECT COUNT(*) FROM order_items i LEFT JOIN orders o ON o.id = i.order_id \
            WHERE o.id IS NULL";
        assert_eq!(
            read(root.join(side), &TABLES, orphans).await,
            ["0"],
            "{side}"
        );
    }
    // Personal data never reaches a partition file.
    for side in ["discovery", "vault"] {
        let columns = read(root.join(side), &TABLES, "SELECT * FROM customers LIMIT 1").await;
        assert_eq!(columns.len(), 1);
        let context = SessionContext::new();
        let file = root.join(side).join("t00000.parquet");
        let table = context
            .read_parquet(file.to_str().unwrap(), ParquetReadOptions::default())
            .await
            .unwrap();
        assert!(
            table
                .schema()
                .fields()
                .iter()
                .all(|field| field.name() != "email")
        );
    }
    // NFR-018.
    for entry in fs::read_dir(&root).unwrap() {
        let path = entry.unwrap().path();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, if path.is_dir() { 0o700 } else { 0o600 }, "{path:?}");
        assert_ne!(
            path.file_name().unwrap(),
            "staging",
            "raw copies are deleted"
        );
        for file in fs::read_dir(&path).into_iter().flatten() {
            let mode = file.unwrap().metadata().unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    // Handles see their own side.
    let count = "SELECT COUNT(DISTINCT customer_id) FROM orders";
    let seen = |side: &str| {
        let orders = shop.orders.iter().map(|order| order.customer.to_string());
        let orders = orders.filter(|customer| sides[side].contains(customer));
        orders.collect::<BTreeSet<_>>().len().to_string()
    };
    let result = sealed.discovery.query(&request(count)).await.unwrap();
    assert_eq!(cell(&result), seen("discovery"));
    for (at, fold) in sealed.folds.iter().enumerate() {
        let fit = fold.fit.query(&request(count)).await.unwrap();
        assert_eq!(cell(&fit), seen(&format!("fit-{at}")));
        let holdout = fold.holdout.query(&request(count)).await.unwrap();
        assert_eq!(cell(&holdout), seen(&format!("inner-{at}")));
        assert_eq!(
            holdout.receipt.partition,
            Partition::InnerHoldout { fold: at as u8 }
        );
    }
    assert!(sealed.data_plane.resident_bytes() > 0);
    sealed.data_plane.limit_memo(0);
    assert_eq!(sealed.data_plane.resident_bytes(), 0);
}

/// NFR-012: two datasets that differ only in vault rows look the same to an agent.
async fn non_interference(preference: SplitPreference, ontology: Option<&str>, generated: u64) {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let mut shop = Shop::new();
    shop.write(&at("clean"));
    let source = opened(&at("clean"), &at("run-clean"), ontology).await;
    let split = source.propose_split(7, preference).unwrap();
    let clean = source.seal(split.clone(), false).await.unwrap();

    shop.poison(&split.rule);
    shop.write(&at("poisoned"));
    let source = opened(&at("poisoned"), &at("run-poisoned"), ontology).await;
    let poisoned = source.seal(split, false).await.unwrap();
    compare(&clean, &poisoned, generated).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn vault_rows_do_not_change_any_answer_under_an_entity_split() {
    non_interference(SplitPreference::Entity, None, 150).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn vault_rows_do_not_change_any_answer_under_a_temporal_split() {
    non_interference(SplitPreference::Temporal, Some(STATIC_CUSTOMERS), 150).await;
}

#[tokio::test]
async fn a_resumed_run_uses_the_files_it_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let source = opened(&data, &run, None).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let first = source.seal(split.clone(), false).await.unwrap();
    let file = run.join("partitions/vault/t00002.parquet");
    let written = fs::metadata(&file).unwrap().modified().unwrap();

    let source = opened(&data, &run, None).await;
    assert_eq!(
        source.propose_split(7, SplitPreference::Entity).unwrap(),
        split
    );
    let second = source.seal(split.clone(), false).await.unwrap();
    assert_eq!(first.report, second.report);
    assert_eq!(fs::metadata(&file).unwrap().modified().unwrap(), written);
    let sql = request("SELECT SUM(amount) FROM orders");
    let answers = (
        first.discovery.query(&sql).await,
        second.discovery.query(&sql).await,
    );
    let (a, b) = (answers.0.unwrap().receipt, answers.1.unwrap().receipt);
    assert_eq!(
        (a.result_hash, a.sealed_hash),
        (b.result_hash, b.sealed_hash)
    );

    // A file that changed since is not trusted.
    fs::write(&file, b"PAR1").unwrap();
    let source = opened(&data, &run, None).await;
    let error = source.seal(split, false).await.err().unwrap();
    assert!(error.to_string().contains("changed"), "{error}");
}

/// A second seal of a finished run, with another split, is refused and clears nothing (`11`, C-1).
#[tokio::test]
async fn c1_sealed_partitions_are_never_overwritten() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let source = opened(&data, &run, None).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    source.seal(split.clone(), false).await.unwrap();
    let file = run.join("partitions/vault/t00002.parquet");
    let before = fs::read(&file).unwrap();

    let source = opened(&data, &run, None).await;
    let other = source.propose_split(8, SplitPreference::Entity).unwrap();
    assert_ne!(
        localrsi_data_fabric::split_hash(&other).unwrap(),
        localrsi_data_fabric::split_hash(&split).unwrap()
    );
    let error = source.seal(other, false).await.err().unwrap();
    assert!(error.to_string().contains("never overwritten"), "{error}");
    let source = opened(&data, &run, None).await;
    let error = source.seal(split.clone(), true).await.err().unwrap();
    assert!(error.to_string().contains("never overwritten"), "{error}");
    assert_eq!(fs::read(&file).unwrap(), before);

    // The run itself still resumes from its own files.
    let source = opened(&data, &run, None).await;
    source.seal(split, false).await.unwrap();
}

async fn pinned(data: &Path, run: &Path, group: Option<&str>, time: Option<&str>) -> OpenSource {
    let location = SourceLocation::Files(vec![data.to_owned()]);
    let pins = SplitPins {
        group: group.map(str::to_owned),
        time: time.map(str::to_owned),
    };
    // `customers.score` could change later: a temporal split needs it declared static.
    let ontology = group.is_none().then_some(STATIC_CUSTOMERS);
    let config = config(location, run.to_owned(), ontology);
    open_pinned(config, pins, deps(None)).await.unwrap()
}

/// `--group` alone: an entity split by that column, whatever the preference (`11b`, P2-H1).
#[tokio::test]
async fn p2_h1_a_pinned_group_makes_an_entity_split_that_shares_no_group() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let source = pinned(&data, &run, Some("customer_id"), None).await;
    let split = source.propose_split(7, SplitPreference::Temporal).unwrap();
    assert!(matches!(split.rule, SplitRule::Entity { .. }));
    let by = TableClass::Entity {
        column: "customer_id".to_owned(),
    };
    assert_eq!(class(&split, "orders"), Some(&by));
    assert_eq!(class(&split, "customers"), Some(&by));
    let sealed = source.seal(split, false).await.unwrap();
    assert_eq!(sealed.groups_shared, Some(0));
}

/// `--time` alone: a temporal split on that column.
#[tokio::test]
async fn p2_h1_a_pinned_time_alone_makes_a_temporal_split() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let source = pinned(&data, &run, None, Some("event_ts")).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    assert!(matches!(split.rule, SplitRule::Temporal { .. }));
    assert!(
        matches!(class(&split, "orders"), Some(TableClass::Temporal { column }) if column == "event_ts")
    );
    let sealed = source.seal(split, false).await.unwrap();
    assert_eq!(sealed.groups_shared, None);
}

/// `--group` and `--time`: the Vault stays split by entity, the time only orders rows.
#[tokio::test]
async fn p2_h1_a_group_and_a_time_keep_the_vault_split_by_entity() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let source = pinned(&data, &run, Some("customer_id"), Some("event_ts")).await;
    let split = source.propose_split(7, SplitPreference::Temporal).unwrap();
    assert!(matches!(split.rule, SplitRule::Entity { .. }));
    let by = TableClass::Entity {
        column: "customer_id".to_owned(),
    };
    assert_eq!(class(&split, "orders"), Some(&by));
    let sealed = source.seal(split, true).await.unwrap();
    assert_eq!(sealed.groups_shared, Some(0));
    assert_eq!(sealed.folds.len(), 4);
}

/// A column that no table has, or an ontology file that places the table otherwise, is refused.
#[tokio::test]
async fn p2_h1_pins_that_cannot_hold_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let open = |group: Option<&str>, time: Option<&str>, ontology: Option<&str>| {
        let location = SourceLocation::Files(vec![data.clone()]);
        let pins = SplitPins {
            group: group.map(str::to_owned),
            time: time.map(str::to_owned),
        };
        open_pinned(config(location, run.clone(), ontology), pins, deps(None))
    };
    let error = open(Some("nobody"), None, None).await.err().unwrap();
    assert!(error.to_string().contains("--group"), "{error}");
    let error = open(None, Some("never"), None).await.err().unwrap();
    assert!(error.to_string().contains("--time"), "{error}");
    let temporal = "version: 1\ntables:\n  - {name: orders, class: temporal, column: event_ts}\n";
    let error = open(Some("customer_id"), None, Some(temporal))
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("another split class"), "{error}");
}

#[tokio::test]
async fn the_vault_opens_once_for_frozen_finalists() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    let shop = Shop::new();
    shop.write(&data);
    let source = opened(&data, &run, Some(STATIC_CUSTOMERS)).await;
    let split = source.propose_split(7, SplitPreference::Temporal).unwrap();
    let sealed = source.seal(split.clone(), false).await.unwrap();
    let values = "SELECT CASE WHEN status = 'paid' THEN 'a' ELSE 'b' END AS grp, \
        CAST(amount AS DOUBLE PRECISION) AS value FROM orders ORDER BY id";
    let failing =
        "SELECT 'a' AS grp, CAST(CAST(status AS INT) AS DOUBLE PRECISION) AS value FROM orders";
    let checks = [("rows", "SELECT COUNT(*) FROM orders"), ("bad", failing)];
    let finalists = vec![
        gate::finalist(1, values, SampleShape::GroupedValues, &checks),
        gate::finalist(2, failing, SampleShape::GroupedValues, &[]),
    ];
    let frozen = gate::frozen(&sealed.report, finalists);
    let disk = gate::Disk::ready(frozen.clone());
    let vault = sealed.vault.open(gate::RUN, &disk, &disk).await.unwrap();
    let evidence = vault.evaluate(&frozen).await.unwrap();

    let SplitRule::Temporal { cutoff, .. } = split.rule else {
        panic!("a temporal split was expected");
    };
    let orders = shop
        .orders
        .iter()
        .filter(|order| order.micros >= cutoff.0 * 1_000);
    let (paid, other): (Vec<_>, Vec<_>) = orders.partition(|order| order.status == "paid");
    let Some(TestSample::Values { a, b }) = &evidence[0].sample else {
        panic!("a sample of values was expected");
    };
    assert_eq!((a.len(), b.len()), (paid.len(), other.len()));
    assert_eq!(a[0].get(), paid[0].amount as f64 / 100.0);
    assert_eq!(evidence[0].receipt.partition, Partition::SealedVault);
    assert_eq!(
        cell(&evidence[0].checks["rows"]),
        (paid.len() + other.len()).to_string()
    );
    assert!(!evidence[0].checks.contains_key("bad"));
    assert!(
        evidence[1].sample.is_none(),
        "a failed measurement has no sample"
    );
}

#[tokio::test]
async fn a_ticket_without_a_freeze_opens_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let source = opened(&data, &run, None).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let sealed = source.seal(split, false).await.unwrap();
    let mut other = sealed.report.clone();
    other.vault_fingerprint = sealed.report.split_hash;
    let sql = "SELECT 'a' AS grp, 1.0 AS value FROM orders";
    let finalist = gate::finalist(1, sql, SampleShape::GroupedValues, &[]);
    let disk = gate::Disk::ready(gate::frozen(&other, vec![finalist]));
    let error = sealed
        .vault
        .open(gate::RUN, &disk, &disk)
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("stays closed"), "{error}");
}

#[tokio::test]
async fn answers_are_shared_remembered_and_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let memo = Arc::new(Memo::default());
    let sealed = async || {
        let location = SourceLocation::Files(vec![data.clone()]);
        let source = open(
            config(location, run.clone(), None),
            deps(Some(memo.clone())),
        );
        let source = source.await.unwrap();
        let split = source.propose_split(7, SplitPreference::Entity).unwrap();
        source.seal(split, false).await.unwrap()
    };
    let first = sealed().await;
    let sql = request("SELECT id, amount FROM orders ORDER BY id LIMIT 7");
    let miss = first.discovery.query(&sql).await.unwrap();
    assert_eq!(miss.receipt.cache, CacheOutcome::Miss);
    let other_spelling = request("select  ID, Amount from Orders\n order by id limit 7 -- x");
    let hit = first.discovery.query(&other_spelling).await.unwrap();
    assert_eq!(hit.receipt.cache, CacheOutcome::Memory);
    assert_eq!(hit.receipt.result_hash, miss.receipt.result_hash);
    let print = |sql| first.discovery.fingerprint(sql);
    let prints = (
        print(&sql).await.unwrap(),
        print(&other_spelling).await.unwrap(),
    );
    assert_eq!(prints.0.memo_key, prints.1.memo_key);

    let second = sealed().await;
    let durable = second.discovery.query(&sql).await.unwrap();
    assert_eq!(durable.receipt.cache, CacheOutcome::Durable);
    assert_eq!(durable.receipt.result_hash, miss.receipt.result_hash);
    assert_eq!(durable.receipt.truncated, miss.receipt.truncated);

    // The same query many times at once runs once.
    let sql = request(
        "SELECT COUNT(*) FROM orders AS a JOIN order_items AS b ON a.id <> b.order_id AND a.id < 40",
    );
    let calls = (0..20).map(|_| second.discovery.query(&sql));
    let results = futures_util::future::join_all(calls).await;
    let outcomes = results
        .iter()
        .map(|result| result.as_ref().unwrap().receipt.cache);
    assert_eq!(
        outcomes
            .filter(|outcome| *outcome == CacheOutcome::Miss)
            .count(),
        1
    );

    let mut small = request("SELECT * FROM orders");
    small.limits.max_rows = 10;
    let cut = second.discovery.query(&small).await.unwrap();
    assert_eq!((cut.receipt.rows, cut.receipt.truncated), (10, true));
    small.limits = QueryLimits {
        max_result_bytes: 1_000,
        ..QueryLimits::default()
    };
    let error = second.discovery.query(&small).await.unwrap_err();
    assert!(
        matches!(error, DataError::ResultTooLarge { limit_bytes: 1_000 }),
        "{error}"
    );
    let mut slow = request(
        "SELECT COUNT(*) FROM order_items AS a CROSS JOIN order_items AS b CROSS JOIN orders AS c \
         WHERE a.qty + b.qty + c.id = 3",
    );
    slow.limits.timeout_ms = 200;
    let started = std::time::Instant::now();
    let error = second.discovery.query(&slow).await.unwrap_err();
    assert!(
        matches!(error, DataError::Timeout { timeout_ms: 200 }),
        "{error}"
    );
    assert!(started.elapsed().as_secs() < 10);
}

#[tokio::test]
async fn a_certified_program_reads_every_row_and_no_personal_data() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let location = SourceLocation::Files(vec![data.join("*.parquet"), data.join("customers.csv")]);
    let source = open_production(config(location, run.clone(), None), deps(None))
        .await
        .unwrap();
    let count = source
        .query(&request("SELECT COUNT(*) FROM orders"))
        .await
        .unwrap();
    assert_eq!(cell(&count), ORDERS.to_string());
    assert_eq!(count.receipt.partition, Partition::Unfiltered);
    assert!(
        source
            .query(&request("SELECT email FROM customers"))
            .await
            .is_err()
    );
    assert!(source.query(&request("DELETE FROM orders")).await.is_err());
    drop(source);
    assert!(!run.join("partitions/staging").exists());
}

#[tokio::test]
async fn unreadable_records_and_odd_sources_are_reported() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    fs::create_dir(&data).unwrap();
    let rows = (0..200).map(|n| format!("{n},2026-01-{:02},{n}\n", n % 28 + 1));
    let text = format!("id,ts,v\n{}broken\n\"open,1,2\n", rows.collect::<String>());
    fs::write(data.join("events.csv"), text).unwrap();
    let source = opened(&data, &dir.path().join("run"), None).await;
    assert_eq!(
        (source.intake()[0].rows, source.intake()[0].malformed_rows),
        (200, 2)
    );

    fs::write(data.join("events.tsv"), "id\n1\n").unwrap();
    let location = SourceLocation::Files(vec![data.clone()]);
    let error = open(config(location, dir.path().join("run2"), None), deps(None)).await;
    let error = error.err().unwrap().to_string();
    assert!(
        error.contains("events") && !error.contains("data/"),
        "{error}"
    );

    let s3 = SourceLocation::S3("s3://bucket/key".to_owned());
    let error = open(config(s3, dir.path().join("run3"), None), deps(None)).await;
    assert!(matches!(error.err().unwrap(), DataError::NotImplemented(_)));

    let location = SourceLocation::Files(vec![data.join("events.csv")]);
    let mut wrong = config(location, dir.path().join("run4"), None);
    wrong.withheld = vec![(table("events"), "ssn".to_owned())];
    let error = open(wrong, deps(None)).await.err().unwrap().to_string();
    assert!(error.contains("events.ssn"), "{error}");
}

#[tokio::test]
async fn personal_values_are_found_whatever_the_column_is_called() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    fs::create_dir(&data).unwrap();
    let rows = (0..400).map(|n| format!("{n},c{}@mail.example.org,4111111111111111,note {n}\n", n));
    let text = format!(
        "user_id,contact,number_used,note\n{}",
        rows.collect::<String>()
    );
    fs::write(data.join("visits.csv"), text).unwrap();
    let source = opened(&data, &dir.path().join("run"), None).await;
    let split = source.propose_split(1, SplitPreference::Auto).unwrap();
    let sealed = source.seal(split, false).await.unwrap();
    let columns = &sealed.discovery.schema().tables[0].columns;
    let names = columns
        .iter()
        .map(|column| column.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, ["user_id", "note"]);
    // The reviewed file can be written, read back and used to release a column.
    let yaml = fs::read_to_string(dir.path().join("run/ontology.yaml")).unwrap();
    assert!(yaml.contains("contact"), "{yaml}");
    let release = "version: 1\ntables:\n  - {name: visits, clear: [contact]}\n";
    for (ontology, visible) in [(yaml.as_str(), 2), (release, 3)] {
        let run = dir.path().join(format!("run-{visible}"));
        let source = opened(&data, &run, Some(ontology)).await;
        let split = source.propose_split(1, SplitPreference::Auto).unwrap();
        let sealed = source.seal(split, false).await.unwrap();
        assert_eq!(sealed.discovery.schema().tables[0].columns.len(), visible);
    }
}

/// Answers like `duckdb`: a list of tables as JSON, then a copy of a file for each `COPY`.
const FAKE_DUCKDB: &str = r#"#!/bin/sh
here=$(dirname "$0")
echo "$@" >> "$here/calls"
for last; do :; done
[ -f "$last" ] || { echo "cannot open $last: secret value" >&2; exit 1; }
case "$*" in
*duckdb_tables*) echo '[{"schema_name":"main","table_name":"orders"},{"schema_name":"raw","table_name":"or\"ders"}]' ;;
*) echo "$*" | tr ';' '\n' | sed -n "s/.*TO '\([^']*\)'.*/\1/p" | while read -r file; do
    cp "$here/orders.parquet" "$file"
  done ;;
esac
"#;

#[tokio::test]
async fn a_duckdb_file_is_exported_by_the_program_of_the_user() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    Shop::new().write(dir.path());
    fs::write(at("shop.duckdb"), "DUCK").unwrap();
    fs::write(at("duckdb"), FAKE_DUCKDB).unwrap();
    fs::set_permissions(at("duckdb"), fs::Permissions::from_mode(0o755)).unwrap();
    let open = async |file: &str, program: PathBuf| {
        let location = SourceLocation::Files(vec![at(file)]);
        let outside = Outside {
            duckdb: DuckDb::at(program),
            ..Outside::default()
        };
        open_with(config(location, at("run"), None), deps(None), &outside).await
    };
    let source = open("shop.duckdb", at("duckdb")).await.unwrap();
    let tables = source
        .catalog()
        .tables
        .iter()
        .map(|entry| entry.table.to_string());
    assert_eq!(tables.collect::<Vec<_>>(), ["orders", "raw.or\"ders"]);
    let calls = fs::read_to_string(at("calls")).unwrap();
    assert_eq!(calls.lines().count(), 2);
    assert!(
        calls
            .lines()
            .all(|call| call.starts_with("-readonly -init /dev/null")),
        "{calls}"
    );
    assert!(calls.contains(r#"FROM "raw"."or""ders")"#), "{calls}");
    let split = source.propose_split(7, SplitPreference::Temporal).unwrap();
    source.seal(split, false).await.unwrap();

    let error = open("shop.duckdb", at("no-such-program"))
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("install"), "{error}");
    fs::write(at("duckdb"), "#!/bin/sh\necho 'secret value' >&2\nexit 1\n").unwrap();
    let error = open("shop.duckdb", at("duckdb"))
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("exit status") && !error.contains("secret"),
        "{error}"
    );
}
