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
    DuckDb, OpenSource, Outside, Population, SourceLocation, SplitPins, compare_populations, open,
    open_pinned, open_production, open_with,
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

/// `11d`, P5-A: a declared link is a promise. Whether its target columns repeat is counted, so that
/// no join on them counts an order once per price.
#[tokio::test]
async fn d1_a_link_to_columns_that_repeat_leads_to_many_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    fs::create_dir_all(&data).unwrap();
    let rows = |n: i64, row: &dyn Fn(i64) -> String| (0..n).map(row).collect::<String>();
    let orders = rows(400, &|n| {
        let (month, day) = (1 + n / 2 / 28, 1 + n / 2 % 28);
        format!(
            "{n},s{},2026-{month:02}-{day:02}T08:00:00Z,{}\n",
            n % 40,
            n * 7 % 90
        )
    });
    // Two prices per article, and one article per code although the code is not its key.
    let prices = rows(80, &|n| format!("{n},s{},{}\n", n % 40, 5 + n % 9));
    let articles = rows(40, &|n| format!("{n},s{n},{}\n", n % 4));
    for (name, head, rows) in [
        ("orders", "order_id,sku,event_ts,amount", orders),
        ("prices", "price_id,sku,list_price", prices),
        ("articles", "article_id,sku,shelf", articles),
    ] {
        fs::write(data.join(format!("{name}.csv")), format!("{head}\n{rows}")).unwrap();
    }
    let ontology = "version: 1\ntables:\n  - {name: prices, class: static}\n  \
                    - {name: articles, class: static}\nrelations:\n  \
                    - {from: orders, columns: [sku], to: prices, to_columns: [sku]}\n  \
                    - {from: prices, columns: [sku], to: articles, to_columns: [sku]}\n";
    let source = opened(&data, &run, Some(ontology)).await;
    let split = source.propose_split(7, SplitPreference::Temporal).unwrap();
    let sealed = source.seal(split, false).await.unwrap();
    let relations = &sealed.discovery.ontology().relations;
    let to = |name: &str| relations.iter().find(|r| r.to == table(name)).unwrap();
    let proven = |name: &str| {
        to(name)
            .inference
            .evidence
            .contains(&"unique_target".to_owned())
    };
    assert_eq!(to("prices").cardinality, Cardinality::ManyToMany);
    assert!(!proven("prices"));
    assert_eq!(to("articles").cardinality, Cardinality::ManyToOne);
    assert!(proven("articles"));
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

/// `rows` in a file of a new directory, opened under `name`. The directory is gone afterwards.
async fn named(rows: &str, file: &str, name: &str, ontology: Option<&str>) -> OpenSource {
    let dir = tempfile::tempdir().unwrap();
    named_in(&dir, rows, file, name, ontology).await
}

async fn named_in(
    dir: &tempfile::TempDir,
    rows: &str,
    file: &str,
    name: &str,
    ontology: Option<&str>,
) -> OpenSource {
    fs::write(dir.path().join(file), rows).unwrap();
    let location = SourceLocation::Files(vec![dir.path().to_owned()]);
    let mut config = config(location, dir.path().join("run"), ontology);
    name.clone_into(&mut config.name);
    open(config, deps(None)).await.unwrap()
}

fn people(rows: i64, columns: &str) -> String {
    let rows = (0..rows).map(|id| format!("{id},{}\n", 20 + id % 50));
    format!("{columns}\n{}", rows.collect::<String>())
}

/// Audit H-2: no name that the operator gives is in the lineage. The lineage of version 0.1 is
/// handed on beside it, so its charges still count.
#[tokio::test]
async fn h2_the_lineage_follows_the_data_and_names_the_former_one() {
    let seal = async |source: OpenSource| {
        let split = source.propose_split(1, SplitPreference::Entity).unwrap();
        let sealed = source.seal(split, false).await.unwrap();
        (sealed.report.lineage, sealed.former_lineages)
    };
    let rows = people(300, "person_id,age");
    let (lineage, former) = seal(named(&rows, "people.csv", "a", None).await).await;
    // Another directory, another file name, more rows, another column order.
    let (other, renamed) = seal(named(&rows, "staff.csv", "b", None).await).await;
    assert_eq!((other, renamed == former), (lineage, false));
    let more = people(301, "person_id,age");
    assert_eq!(
        seal(named(&more, "people.csv", "a", None).await).await,
        (lineage, former.clone())
    );
    // Other columns are other data.
    let wages = people(300, "person_id,wage");
    assert_ne!(
        seal(named(&wages, "people.csv", "a", None).await).await.0,
        lineage
    );
    // Read from the `vault-ledger.db` that a build of version 0.1 wrote for a directory `data`.
    let dir = tempfile::tempdir().unwrap();
    let customers = (0..300).map(|c| format!("{c},north\n"));
    let customers = format!("customer_id,region\n{}", customers.collect::<String>());
    fs::write(dir.path().join("customers.csv"), customers).unwrap();
    let orders = (0..300).map(|o| format!("{o},{o},2026-01-02T12:00:00Z,app,{o}.00,0\n"));
    let header = "order_id,customer_id,event_ts,channel,amount,refunded";
    let orders = format!("{header}\n{}", orders.collect::<String>());
    fs::write(dir.path().join("orders.csv"), orders).unwrap();
    let location = SourceLocation::Files(vec![dir.path().to_owned()]);
    let mut config = config(location, dir.path().join("run"), None);
    "data".clone_into(&mut config.name);
    let (_, former) = seal(open(config, deps(None)).await.unwrap()).await;
    assert_eq!(
        former.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["6ad3aec2c44ffa27639c4fddb170761240084eafa75ebf4542366ab4ce0667b6"]
    );
}

/// `11f`, H-2: the sketches of a source find the same rows under other columns, other names and with
/// more rows, and nothing else, whatever keys the other source has.
#[tokio::test]
async fn h2_the_same_rows_are_found_under_other_columns() {
    let rows = |header: &str, ids: std::ops::Range<i64>, row: &dyn Fn(i64) -> String| {
        let rows = ids.map(|id| format!("{id},{}\n", row(id)));
        format!("{header}\n{}", rows.collect::<String>())
    };
    // Looks random, and is not the same for two tables.
    let draw =
        |table: i64, id: i64, below: i64| (id * 7_919 + table * 104_729).pow(2) % 1_009 % below;
    let sealed = async |text: String, file: &str| {
        let dir = tempfile::tempdir().unwrap();
        let source = named_in(&dir, &text, file, "a", None).await;
        let split = source.propose_split(1, SplitPreference::Entity).unwrap();
        let sealed = source.seal(split, false).await.unwrap();
        (sealed.report.lineage, sealed.populations)
    };
    // One table each.
    let compared = |one: &[Vec<u8>], other: &[Vec<u8>]| match (one, other) {
        ([one], [other]) => compare_populations(one, other),
        _ => panic!("{} and {} sketches", one.len(), other.len()),
    };
    let person = |id| format!("{},{}", draw(1, id, 80), draw(2, id, 2));
    let (lineage, first) =
        sealed(rows("person_id,age,churned", 0..900, &person), "people.csv").await;
    assert!(!first.is_empty());
    let wider = |id| format!("{},{}", person(id), draw(3, id, 5));
    let fewer = |id: i64| draw(2, id, 2).to_string();
    for (what, text) in [
        (
            "a new column",
            rows("person_id,age,churned,weather", 0..900, &wider),
        ),
        (
            "and new rows",
            rows("person_id,age,churned,weather", 0..1_300, &wider),
        ),
        ("and new names", rows("id,years,gone,w", 0..900, &wider)),
        ("a column less", rows("person_id,churned", 0..900, &fewer)),
    ] {
        let (other, found) = sealed(text, "export.csv").await;
        assert_ne!(other, lineage, "{what}");
        assert_eq!(compared(&first, &found), Population::Same, "{what}");
        assert_eq!(compared(&found, &first), Population::Same, "{what}");
    }
    // Machines have the numbers of people, and also a column with two values.
    let machine = |id| format!("{},{}", draw(4, id, 80), draw(5, id, 2));
    let (_, others) = sealed(rows("machine_id,hours,failed", 0..900, &machine), "m.csv").await;
    assert_eq!(compared(&first, &others), Population::Other);

    // Constant columns, however many and wherever they are, hide nothing. This is a table with 31 of
    // them that gets one more, and one that is wider than what is read at once.
    let padded = |constants: usize| {
        let names: String = (0..constants).map(|at| format!("a{at:03},")).collect();
        let values = "1,".repeat(constants);
        let row = move |id| format!("{values}{}", draw(1, id, 80));
        rows(&format!("person_id,{names}age"), 0..900, &row)
    };
    let (_, narrow) = sealed(padded(31), "people.csv").await;
    for constants in [32, 300] {
        let (_, wide) = sealed(padded(constants), "people.csv").await;
        assert_eq!(compared(&narrow, &wide), Population::Same, "{constants}");
        assert_eq!(compared(&first, &wide), Population::Same, "{constants}");
    }

    // One attribute that is almost always the same, for as many rows as a sample has.
    let rare = |id: i64| u8::from([17, 60, 101].contains(&id)).to_string();
    let with_one = |id: i64| format!("{},v1", rare(id));
    let (_, plain) = sealed(rows("person_id,died", 1..129, &rare), "people.csv").await;
    let (_, wider) = sealed(
        rows("person_id,died,source", 1..129, &with_one),
        "people.csv",
    )
    .await;
    assert_eq!(compared(&plain, &wider), Population::Same);

    // Long numbers are not one of a kind, whatever is measured.
    let shop = |shop: i64, header: &str| {
        let ids = (1..1_200).map(|id| {
            let (a, b) = (draw(shop, id, 900), draw(shop + 1, id, 7));
            format!("{id:016},{a},{b}\n")
        });
        format!("{header}\n{}", ids.collect::<String>())
    };
    let (_, one) = sealed(shop(20, "order_id,amount,region"), "orders.csv").await;
    for (other, header) in [
        (30, "order_id,amount,region"),
        (40, "order_id,temperature,wind"),
    ] {
        let (_, other) = sealed(shop(other, header), "orders.csv").await;
        assert_eq!(compared(&one, &other), Population::Other, "{header}");
    }

    // Attributes that are nearly always the same, a constant more, and another file name (round 3).
    // Nothing shows that these are the same rows, and nothing excludes it.
    let sparse = |app: i64, web: i64, from: i64, version: &'static str| {
        move |id: i64| {
            let id = id - from;
            let is_app = id % app == 0;
            let refunded = id % if is_app { 4 * app } else { web } == 0;
            let east = id % 101 == 0 || (is_app && id / app % 9 == 0);
            let (region, channel) = (
                if east { "east" } else { "west" },
                if is_app { "app" } else { "web" },
            );
            format!("{region},{channel},{}{version}", u8::from(refunded))
        }
    };
    let header = "order_id,region,channel,refunded";
    for (app, web) in [(75, 59), (80, 83), (91, 79)] {
        let ids = 1..4_001;
        let plain = rows(header, ids.clone(), &sparse(app, web, 0, ""));
        let wider = rows(
            &format!("{header},version"),
            ids,
            &sparse(app, web, 0, ",1"),
        );
        let (lineage, plain) = sealed(plain, "orders.csv").await;
        for file in ["orders.csv", "exports.csv"] {
            let (other, found) = sealed(wider.clone(), file).await;
            assert_ne!(other, lineage);
            for found in [compared(&plain, &found), compared(&found, &plain)] {
                assert_ne!(found, Population::Other, "{app} {web} {file}");
            }
        }
        // Other orders in the same form.
        let others = rows(header, 900_000..904_000, &sparse(app, web, 899_999, ""));
        let (_, others) = sealed(others, "exports.csv").await;
        assert_eq!(compared(&plain, &others), Population::Other, "{app} {web}");
    }

    // A new column with more values than the old key, and before it.
    let scanned = |id| format!("{},{}", id * 7_919 % 10_007, person(id));
    let text = rows("person_id,a_scan_id,age,churned", 0..900, &scanned);
    let (_, found) = sealed(text, "people.csv").await;
    assert_eq!(compared(&first, &found), Population::Same);
}

/// Audit H-1: the identity in a run ID changes with the content and the reviewed ontology, and
/// with nothing else.
#[tokio::test]
async fn h1_the_identity_of_a_source_is_its_content() {
    let rows = people(300, "person_id,age");
    let identity = async |rows: &str, name: &str, ontology: Option<&str>| {
        named(rows, "people.csv", name, ontology).await.identity()
    };
    let first = identity(&rows, "a", None).await;
    assert_eq!(identity(&rows, "b", None).await, first);
    let changed = rows.replace("299,69", "299,70");
    assert_ne!(changed, rows);
    assert_ne!(identity(&changed, "a", None).await, first);
    let reviewed = "version: 1\ntables:\n  - {name: people, class: static, reason: reviewed}\n";
    assert_ne!(identity(&rows, "a", Some(reviewed)).await, first);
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

/// Visits of 120 patients: patients 1 to 80 come every 25 days over 200 days, the others once.
fn visits() -> String {
    let mut text = String::from("visit_id,patient_id,admit_ts,cost\n");
    let mut id = 0;
    let mut add = |patient: i64, day: i64| {
        id += 1;
        let (m, d) = (1 + day / 28, 1 + day % 28);
        text.push_str(&format!(
            "{id},{patient},2026-{m:02}-{d:02}T08:00:00Z,{}\n",
            id * 3
        ));
    };
    for patient in 1..=80 {
        for visit in 0..8 {
            add(patient, (patient * 7) % 25 + visit * 25);
        }
    }
    for patient in 81..=120 {
        add(patient, (patient * 5) % 200);
    }
    text
}

fn write_visits(dir: &Path) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let file = dir.join("visits.csv");
    fs::write(&file, visits()).unwrap();
    file
}

async fn pinned_visits(file: &Path, run: &Path, group: Option<&str>) -> OpenSource {
    let location = SourceLocation::Files(vec![file.to_owned()]);
    let pins = SplitPins {
        group: group.map(str::to_owned),
        time: Some("admit_ts".to_owned()),
    };
    open_pinned(config(location, run.to_owned(), None), pins, deps(None))
        .await
        .unwrap()
}

/// `11e`, P2-H1: with `--group` and `--time` both rules hold in the partition files. No patient
/// is on both sides, and every Vault row is later than every Discovery row. Before, the pair made
/// an entity split without any time rule for the Vault.
#[tokio::test]
async fn p2_h1_a_group_and_a_time_enforce_both_on_the_vault() {
    let dir = tempfile::tempdir().unwrap();
    let file = write_visits(&dir.path().join("data"));
    let run = dir.path().join("run");
    let source = pinned_visits(&file, &run, Some("patient_id")).await;
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let SplitRule::Temporal { cutoff, .. } = split.rule else {
        panic!("a temporal split was expected");
    };
    let overlap = source.entity_overlap(&split).await.unwrap();
    let patients = overlap.iter().find(|o| o.column == "patient_id").unwrap();
    assert_eq!(patients.shared, 0);
    let sealed = source.seal(split.clone(), false).await.unwrap();
    assert_eq!(sealed.groups_shared, Some(0));

    let root = run.join("partitions");
    let side = async |name: &str, sql: &str| read(root.join(name), &["visits"], sql).await;
    let ids = "SELECT DISTINCT CAST(patient_id AS VARCHAR) FROM visits";
    let (seen, held) = (side("discovery", ids).await, side("vault", ids).await);
    let seen = seen.into_iter().collect::<BTreeSet<_>>();
    let held = held.into_iter().collect::<BTreeSet<_>>();
    assert!(seen.is_disjoint(&held), "{:?}", seen.intersection(&held));
    // Patients who cross the cutoff are on both sides of the choice, not all on one.
    let regular = |ids: &BTreeSet<String>| {
        let ids = ids.iter().filter(|id| id.parse::<i64>().unwrap() <= 80);
        ids.count()
    };
    assert_eq!(regular(&seen) + regular(&held), 80);
    assert!(regular(&seen) > 30 && regular(&held) > 15);
    let millis = |edge: &str| {
        format!("SELECT CAST(EXTRACT(EPOCH FROM {edge}(admit_ts)) * 1000 AS BIGINT) FROM visits")
    };
    let last = side("discovery", &millis("MAX")).await[0]
        .parse::<i64>()
        .unwrap();
    let first = side("vault", &millis("MIN")).await[0]
        .parse::<i64>()
        .unwrap();
    assert!(
        last < cutoff.0 && cutoff.0 <= first,
        "{last} {cutoff:?} {first}"
    );
    // Rows on the wrong side of their patient are counted, not hidden.
    let report = &sealed.report;
    assert!(report.quarantined_rows > 100);
    assert_eq!(
        report.discovery_rows + report.vault_rows + report.quarantined_rows,
        680
    );

    // The same command finds its files again; without the group they are another split's.
    let source = pinned_visits(&file, &run, Some("patient_id")).await;
    let again = source.seal(split.clone(), false).await.unwrap();
    assert_eq!(again.report, sealed.report);
    let source = pinned_visits(&file, &run, None).await;
    let error = source.seal(split, false).await.err().unwrap();
    assert!(error.to_string().contains("never overwritten"), "{error}");
}

/// An entity is one in all tables: patients whose early rows are in one table and whose late rows
/// are in another are on both sides too, though no table alone shows it.
#[tokio::test]
async fn p2_h1_an_entity_is_kept_on_one_side_across_tables() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    fs::create_dir_all(&data).unwrap();
    // 200 visits and 200 bills, one of each for 200 patients. The bills of the first 60 patients
    // come 190 days after their visits, on the other side of any cutoff.
    let day = |day: i64| format!("2026-{:02}-{:02}T08:00:00Z", 1 + day / 28, 1 + day % 28);
    let late = |n: i64| if n < 60 { n + 190 } else { n };
    let table = |id: &str, at: &dyn Fn(i64) -> i64| {
        let rows = (0..200).map(|n| format!("{n},{n},{}\n", day(at(n))));
        format!("{id},patient_id,admit_ts\n{}", rows.collect::<String>())
    };
    fs::write(data.join("visits.csv"), table("visit_id", &|n| n)).unwrap();
    fs::write(data.join("bills.csv"), table("bill_id", &late)).unwrap();
    let source = pinned_visits(&data, &run, Some("patient_id")).await;
    let split = source.propose_split(7, SplitPreference::Auto).unwrap();
    let overlap = source.entity_overlap(&split).await.unwrap();
    let patients = overlap.iter().find(|o| o.column == "patient_id").unwrap();
    assert_eq!((patients.tables.len(), patients.shared), (2, 0));
    let sealed = source.seal(split, false).await.unwrap();
    assert_eq!(sealed.groups_shared, Some(0));
    assert_eq!(sealed.report.quarantined_rows, 60);

    let root = run.join("partitions");
    let ids = "SELECT CAST(patient_id AS VARCHAR) FROM visits \
               UNION SELECT CAST(patient_id AS VARCHAR) FROM bills";
    let of = async |side: &str| {
        let ids = read(root.join(side), &["visits", "bills"], ids).await;
        ids.into_iter().collect::<BTreeSet<_>>()
    };
    let (seen, held) = (of("discovery").await, of("vault").await);
    assert!(seen.is_disjoint(&held), "{:?}", seen.intersection(&held));
    assert_eq!(seen.len() + held.len(), 200);
}

/// `11e`, P2-H1: `--time` alone lets patients recur across the cutoff. They are counted, so that
/// the caller can refuse, and no zero is reported.
#[tokio::test]
async fn p2_h1_a_time_alone_counts_the_entities_on_both_sides() {
    let dir = tempfile::tempdir().unwrap();
    let file = write_visits(&dir.path().join("data"));
    let source = pinned_visits(&file, &dir.path().join("run"), None).await;
    let split = source.propose_split(7, SplitPreference::Auto).unwrap();
    let overlap = source.entity_overlap(&split).await.unwrap();
    let of = |column: &str| {
        let found = overlap.iter().find(|entry| entry.column == column).unwrap();
        (found.rows, found.distinct, found.shared)
    };
    assert_eq!(of("patient_id"), (680, 120, 80));
    // A row number never repeats, so its zero says nothing about patients.
    assert_eq!(of("visit_id"), (680, 680, 0));
    let sealed = source.seal(split, false).await.unwrap();
    assert_eq!(sealed.groups_shared, None);
}

/// Values that differ only by case or spaces are one entity for the count, whatever the column is
/// called, so the seal is refused before any file is written.
#[tokio::test]
async fn p2_h1_a_group_that_is_spelled_in_two_ways_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (file, run) = (dir.path().join("wards.csv"), dir.path().join("run"));
    let rows = (0..400).map(|n| {
        let ward = format!("ward {}", n % 40);
        let ward = if n < 200 { ward } else { ward.to_uppercase() };
        let (m, d) = (1 + n / 2 / 28, 1 + n / 2 % 28);
        format!("{n},{ward},2026-{m:02}-{d:02}T08:00:00Z\n")
    });
    let text = format!("row,ward,admit_ts\n{}", rows.collect::<String>());
    fs::write(&file, text).unwrap();
    let source = pinned_visits(&file, &run, Some("ward")).await;
    let split = source.propose_split(7, SplitPreference::Auto).unwrap();
    let error = source.seal(split, false).await.err().unwrap();
    assert!(error.to_string().contains("case or spaces"), "{error}");
    assert!(!run.join("partitions/vault").exists());
}

/// Both rules need both columns in every table that the split divides, and rows on both sides.
#[tokio::test]
async fn p2_h1_a_group_and_a_time_that_cannot_both_hold_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (data, run) = (dir.path().join("data"), dir.path().join("run"));
    Shop::new().write(&data);
    let open = |ontology: Option<&str>| {
        let location = SourceLocation::Files(vec![data.clone()]);
        let pins = SplitPins {
            group: Some("customer_id".to_owned()),
            time: Some("event_ts".to_owned()),
        };
        open_pinned(config(location, run.clone(), ontology), pins, deps(None))
    };
    // `customers` has the group and no time.
    let error = open(None).await.err().unwrap().to_string();
    assert!(error.contains("`customers` lacks one"), "{error}");
    // `order_items` has neither, and would follow its order.
    let ontology = "version: 1\ntables:\n  - {name: customers, class: hidden}\n";
    let source = open(Some(ontology)).await.unwrap();
    let error = source.propose_split(7, SplitPreference::Auto).unwrap_err();
    assert!(
        error.to_string().contains("`order_items` lacks one"),
        "{error}"
    );
    let ontology = "version: 1\ntables:\n  - {name: customers, class: hidden}\n  \
                    - {name: order_items, class: hidden}\n";
    let source = open(Some(ontology)).await.unwrap();
    let split = source.propose_split(7, SplitPreference::Auto).unwrap();
    // Inner folds have no such rule yet, so they are refused instead of leaking.
    let error = source.seal(split, true).await.err().unwrap();
    assert!(error.to_string().contains("no inner folds"), "{error}");
    let source = open(Some(ontology)).await.unwrap();
    let split = source.propose_split(7, SplitPreference::Auto).unwrap();
    let sealed = source.seal(split, false).await.unwrap();
    assert_eq!(sealed.groups_shared, Some(0));
}

/// `11e`, C-1: files with the split hash and the table names of this run, made from other data,
/// are not taken for this run's.
#[tokio::test]
async fn c1_a_foreign_partition_manifest_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    // The same schema, row counts and event times, so the same temporal split.
    let mut shop = Shop::new();
    shop.write(&at("data"));
    for order in &mut shop.orders {
        order.amount += 1;
    }
    shop.write(&at("foreign"));
    let foreign = opened(&at("foreign"), &at("foreign-run"), Some(STATIC_CUSTOMERS)).await;
    let split = foreign.propose_split(7, SplitPreference::Temporal).unwrap();
    foreign.seal(split.clone(), false).await.unwrap();
    fs::create_dir_all(at("run")).unwrap();
    fs::rename(at("foreign-run/partitions"), at("run/partitions")).unwrap();
    let manifest = fs::read(at("run/partitions/manifest.json")).unwrap();

    let source = opened(&at("data"), &at("run"), Some(STATIC_CUSTOMERS)).await;
    assert_eq!(
        source.propose_split(7, SplitPreference::Temporal).unwrap(),
        split
    );
    let error = source.seal(split, false).await.err().unwrap();
    assert!(error.to_string().contains("another dataset"), "{error}");
    assert_eq!(
        fs::read(at("run/partitions/manifest.json")).unwrap(),
        manifest
    );
}

const TOTAL: &str = "SELECT SUM(v) FROM events";

fn events(value: i64, rows: i64) -> String {
    let rows = (0..rows).map(|n| format!("{n},2026-{:02}-{:02},{value}\n", n % 6 + 1, n % 28 + 1));
    format!("event_id,event_ts,v\n{}", rows.collect::<String>())
}

/// `11e`, C-1: an input that is replaced after it was hashed, by one with the same schema and row
/// count, does not reach the partitions under the recorded fingerprint.
#[tokio::test]
async fn c1_a_file_replaced_after_opening_is_not_sealed() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    Shop::new().write(&data);
    let mut other = Shop::new();
    for order in &mut other.orders {
        order.amount = 777_777;
    }
    let swapped = dir.path().join("swapped");
    other.write(&swapped);
    // Every input, as Parquet, CSV and JSON lines.
    let source = opened(&data, &dir.path().join("run"), None).await;
    let fingerprint = source.catalog().dataset_fingerprint;
    for entry in fs::read_dir(&swapped).unwrap() {
        let entry = entry.unwrap();
        fs::rename(entry.path(), data.join(entry.file_name())).unwrap();
    }
    let split = source.propose_split(7, SplitPreference::Entity).unwrap();
    let sealed = source.seal(split.clone(), false).await.unwrap();
    let sql = request("SELECT MAX(amount) FROM orders");
    let largest = cell(&sealed.discovery.query(&sql).await.unwrap());
    assert_ne!(largest, "7777.77", "the replaced file was sealed");
    // And the replaced data has another fingerprint, so it cannot continue the run.
    let source = opened(&data, &dir.path().join("run"), None).await;
    assert_ne!(source.catalog().dataset_fingerprint, fingerprint);
    let error = source.seal(split, false).await.err().unwrap();
    assert!(error.to_string().contains("another dataset"), "{error}");
}

/// `11e`, C-1: while another process keeps replacing a CSV file, one fingerprint always stands
/// for one content. The hash and the two scans used to read the file three times.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn c1_one_fingerprint_is_one_content_while_a_file_is_replaced() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const ROWS: i64 = 20_000;
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("events.csv");
    fs::write(&data, events(1, ROWS)).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let writer = std::thread::spawn({
        let (stop, data, next) = (Arc::clone(&stop), data.clone(), dir.path().join("next"));
        let contents = [events(2, ROWS), events(1, ROWS)];
        move || {
            for text in contents.iter().cycle() {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                fs::write(&next, text).unwrap();
                fs::rename(&next, &data).unwrap();
            }
        }
    });
    let mut seen = std::collections::BTreeMap::<_, BTreeSet<String>>::new();
    for run in 0..12 {
        let run = dir.path().join(format!("run-{run}"));
        let source = opened(&data, &run, None).await;
        let fingerprint = source.catalog().dataset_fingerprint;
        let split = source.propose_split(7, SplitPreference::Entity).unwrap();
        let sealed = source.seal(split, false).await.unwrap();
        let discovery = cell(&sealed.discovery.query(&request(TOTAL)).await.unwrap());
        let rows = sealed.report.discovery_rows.to_string();
        // One value in all rows: either content gives the row count or its double.
        let value = if discovery == rows { "1" } else { "2" };
        let double = (sealed.report.discovery_rows * 2).to_string();
        assert!(
            discovery == rows || discovery == double,
            "{discovery} {rows}"
        );
        seen.entry(fingerprint)
            .or_default()
            .insert(value.to_owned());
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
    for (fingerprint, contents) in seen {
        assert_eq!(contents.len(), 1, "{fingerprint} stands for {contents:?}");
    }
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
    // `11e`, 1.7: code that would write the groups from the outcomes, on both partitions.
    let mut rewritten = gate::finalist(3, values, SampleShape::GroupedValues, &checks);
    rewritten.claim.measurement.transform = Some(gate::transform(
        "df['grp'] = ['a' if v > 5 else 'b' for v in df['value']]",
    ));
    let finalists = vec![
        gate::finalist(1, values, SampleShape::GroupedValues, &checks),
        gate::finalist(2, failing, SampleShape::GroupedValues, &[]),
        rewritten,
        // P2-M4: no test could be chosen for it before the Vault opened.
        gate::finalist(4, values, SampleShape::GroupedValues, &checks),
    ];
    let frozen = gate::frozen(&sealed.report, finalists);
    let disk = gate::Disk::ready(frozen.clone());
    let vault = sealed.vault.open(gate::RUN, &disk, &disk).await.unwrap();
    let test = Some(StatTest::WelchT);
    let evidence = vault
        .evaluate(&frozen, &[test, test, test, None])
        .await
        .unwrap();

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
    // Neither the code nor the query of the last two ran. They stay in the answer, for `M`.
    for refused in &evidence[2..] {
        assert!(refused.sample.is_none() && refused.checks.is_empty());
        assert_eq!(refused.receipt.rows, 0);
    }
    assert_eq!(evidence.len(), 4);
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

/// `11e`, C-1: a database that is replaced while `duckdb` works is exported from the copy that
/// was hashed, together with the log that belongs to it.
#[tokio::test]
async fn c1_a_replaced_database_is_exported_from_the_hashed_copy() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    Shop::new().write(dir.path());
    let read_by = r#"for last; do :; done
cat "$last" "$last.wal" >> "$(dirname "$0")/read"
echo SWAPPED > "$(dirname "$0")/shop.duckdb"
"#;
    let program = FAKE_DUCKDB.replace("#!/bin/sh\n", &format!("#!/bin/sh\n{read_by}"));
    fs::write(at("duckdb"), program).unwrap();
    fs::set_permissions(at("duckdb"), fs::Permissions::from_mode(0o755)).unwrap();
    let open = async |log: &str| {
        fs::write(at("shop.duckdb"), "DUCK").unwrap();
        fs::write(at("shop.duckdb.wal"), log).unwrap();
        let location = SourceLocation::Files(vec![at("shop.duckdb")]);
        let outside = Outside {
            duckdb: DuckDb::at(at("duckdb")),
            ..Outside::default()
        };
        let source = open_with(config(location, at("run"), None), deps(None), &outside).await;
        source.unwrap().catalog().dataset_fingerprint
    };
    let first = open("LOG1").await;
    assert_eq!(fs::read_to_string(at("read")).unwrap(), "DUCKLOG1DUCKLOG1");
    assert_eq!(first, open("LOG1").await);
    assert_ne!(first, open("LOG2").await, "the log is part of the content");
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
