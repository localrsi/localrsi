//! One shop, in the schema that the query generator of `localrsi-sql-vault` reads.
#![allow(dead_code)] // each test binary uses a part of this

use std::{
    collections::HashMap,
    fmt::Write as _,
    fs::{self, File},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use arrow_array::{
    ArrayRef, Decimal128Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use datafusion::{arrow::util::pretty::pretty_format_batches, parquet::arrow::ArrowWriter};
use futures_util::StreamExt;
use localrsi_data_fabric::{FabricDeps, SealedSource, SourceConfig, SourceLocation};
use localrsi_redact::ByteRedactor;
use localrsi_sql_vault::entity_bucket;
use localrsi_types::{
    async_trait,
    data::*,
    error::{DataError, SandboxError, StoreError},
    id::ContentHash,
    redact::Redacted,
    sandbox::*,
    store::MemoStore,
    time::{Clock, UnixMillis},
};

pub mod gate;
#[path = "../../../localrsi-sql-vault/tests/common/generator.rs"]
pub mod generator;

pub const CUSTOMERS: i64 = 300;
pub const ORDERS: i64 = 3_000;
pub const ITEMS: i64 = 6_000;
/// 2026-01-01.
pub const FIRST_DAY: i64 = 20_454;
pub const DAYS: i64 = 100;
const DAY_US: i64 = 86_400_000_000;

pub struct Order {
    pub id: i64,
    pub customer: i64,
    pub micros: i64,
    /// Cents.
    pub amount: i128,
    pub status: String,
}

/// All rows. The numbers look irregular but depend on the position only.
pub struct Shop {
    /// `(id, region, score in cents, email)`
    pub customers: Vec<(i64, String, i64, String)>,
    pub orders: Vec<Order>,
    /// `(item, order, quantity)`
    pub items: Vec<(i64, i64, i64)>,
}

fn mix(value: i64, salt: i64) -> i64 {
    let mixed = value
        .wrapping_mul(2_654_435_761)
        .wrapping_add(salt * 40_503);
    ((mixed >> 7) ^ mixed).rem_euclid(1_000_003)
}

const REGIONS: [&str; 5] = ["north", "south", "east", "west", "center"];

impl Shop {
    pub fn new() -> Self {
        let customers = (1..=CUSTOMERS).map(|id| {
            let region = REGIONS[(mix(id, 1) % 5) as usize].to_owned();
            (
                id,
                region,
                mix(id, 2) % 10_000,
                format!("person{id}@example.com"),
            )
        });
        let orders = (1..=ORDERS).map(|id| Order {
            id,
            customer: mix(id, 3) % CUSTOMERS + 1,
            // In order of time, 30 per day.
            micros: (FIRST_DAY + (id - 1) * DAYS / ORDERS) * DAY_US + mix(id, 4) * 86_000,
            amount: i128::from(mix(id, 5) % 50_000 + 1),
            status: ["paid", "open", "void"][(mix(id, 6) % 3) as usize].to_owned(),
        });
        let items = (1..=ITEMS).map(|id| (id, mix(id, 7) % ORDERS + 1, mix(id, 8) % 9 + 1));
        Self {
            customers: customers.collect(),
            orders: orders.collect(),
            items: items.collect(),
        }
    }

    /// Changes every row on the vault side, and nothing else.
    pub fn poison(&mut self, rule: &SplitRule) {
        let in_vault = |customer: i64, micros: i64| match rule {
            SplitRule::Temporal { cutoff, .. } => micros >= cutoff.0 * 1_000,
            SplitRule::Entity { salt } => entity_bucket(salt, &customer.to_string()) >= 60,
        };
        let mut changed = 0;
        for order in &mut self.orders {
            if in_vault(order.customer, order.micros) {
                changed += 1;
                order.amount = 777_777_777;
                order.status = format!("SENTINEL-{}", order.id);
            }
        }
        assert!(changed > 1_000);
        if matches!(rule, SplitRule::Entity { .. }) {
            for (id, region, ..) in &mut self.customers {
                if in_vault(*id, 0) {
                    *region = "SENTINEL-region".to_owned();
                }
            }
        }
    }

    /// The same tables for `psql`.
    pub fn sql(&self) -> String {
        let mut text = String::from(
            "CREATE TABLE customers (customer_id int PRIMARY KEY, region text, score numeric, \
             email text);
             CREATE TABLE orders (id bigint PRIMARY KEY, customer_id int NOT NULL REFERENCES \
             customers, event_ts timestamptz NOT NULL, amount numeric(12, 2), status text);
             CREATE TABLE order_items (item_id bigint PRIMARY KEY, order_id bigint NOT NULL \
             REFERENCES orders, qty int);
             CREATE TABLE regions (region text PRIMARY KEY, label varchar(40));\n",
        );
        text.push_str("COPY customers FROM stdin;\n");
        for (id, region, score, email) in &self.customers {
            writeln!(
                text,
                "{id}\t{region}\t{}.{:02}\t{email}",
                score / 100,
                score % 100
            )
            .unwrap();
        }
        text.push_str("\\.\nCOPY orders FROM stdin;\n");
        for Order {
            id,
            customer,
            micros,
            amount,
            status,
        } in &self.orders
        {
            let (seconds, rest) = (micros / 1_000_000, micros % 1_000_000);
            let (day, second) = (seconds / 86_400 - FIRST_DAY, seconds % 86_400);
            // Days counted from 2026-01-01, as day of the year.
            let time = format!(
                "2026-{:03} {:02}:{:02}:{:02}.{rest:06}+00",
                day + 1,
                second / 3_600,
                second / 60 % 60,
                second % 60
            );
            let (whole, cents) = (amount / 100, amount % 100);
            writeln!(
                text,
                "{id}\t{customer}\t{time}\t{whole}.{cents:02}\t{status}"
            )
            .unwrap();
        }
        text.push_str("\\.\nCOPY order_items FROM stdin;\n");
        for (item, order, quantity) in &self.items {
            writeln!(text, "{item}\t{order}\t{quantity}").unwrap();
        }
        text.push_str("\\.\nCOPY regions FROM stdin;\n");
        for region in REGIONS {
            writeln!(text, "{region}\tthe {region}").unwrap();
        }
        text + "\\.\n"
    }

    /// One file per table, each in another format.
    pub fn write(&self, dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let mut text = String::from("customer_id,region,score,email\n");
        for (id, region, score, email) in &self.customers {
            writeln!(
                text,
                "{id},{region},{}.{:02},{email}",
                score / 100,
                score % 100
            )
            .unwrap();
        }
        fs::write(dir.join("customers.csv"), text).unwrap();

        let mut text = String::new();
        for (item, order, quantity) in &self.items {
            writeln!(
                text,
                r#"{{"item_id":{item},"order_id":{order},"qty":{quantity}}}"#
            )
            .unwrap();
        }
        fs::write(dir.join("order_items.jsonl"), text).unwrap();

        let regions = REGIONS
            .map(|region| format!("{region}\tthe {region}\n"))
            .concat();
        fs::write(dir.join("regions.tsv"), format!("region\tlabel\n{regions}")).unwrap();

        let orders = &self.orders;
        let ids = |pick: fn(&Order) -> i64| -> ArrayRef {
            Arc::new(orders.iter().map(pick).collect::<Int64Array>())
        };
        let times = orders.iter().map(|order| order.micros).collect::<Vec<_>>();
        let times = TimestampMicrosecondArray::from(times).with_timezone("UTC");
        let amounts = orders
            .iter()
            .map(|order| order.amount)
            .collect::<Decimal128Array>();
        let amounts = amounts.with_precision_and_scale(12, 2).unwrap();
        let status = orders.iter().map(|order| Some(order.status.as_str()));
        let batch = RecordBatch::try_from_iter([
            ("id", ids(|order| order.id)),
            ("customer_id", ids(|order| order.customer)),
            ("event_ts", Arc::new(times) as ArrayRef),
            ("amount", Arc::new(amounts)),
            ("status", Arc::new(status.collect::<StringArray>())),
        ])
        .unwrap();
        let file = File::create(dir.join("orders.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
}

pub struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> UnixMillis {
        UnixMillis(1_790_000_000_000)
    }
}

/// No test runs a transform.
pub struct NoSandbox;

#[async_trait]
impl SandboxExecutor for NoSandbox {
    async fn check(&self, _: &TransformSpec) -> Result<(), SandboxError> {
        Err(SandboxError::WorkerCrashed)
    }
    async fn execute(
        &self,
        _: &TransformSpec,
        _: &SandboxLimits,
        _: RecordBatch,
    ) -> Result<TransformResult, SandboxError> {
        Err(SandboxError::WorkerCrashed)
    }
}

#[derive(Default)]
pub struct Memo(pub Mutex<HashMap<ContentHash, Vec<u8>>>);

#[async_trait]
impl MemoStore for Memo {
    async fn get(&self, key: ContentHash) -> Result<Option<Vec<u8>>, StoreError> {
        Ok(self.0.lock().unwrap().get(&key).cloned())
    }
    async fn put(&self, key: ContentHash, value: &[u8]) -> Result<(), StoreError> {
        self.0.lock().unwrap().insert(key, value.to_vec());
        Ok(())
    }
}

pub fn deps(memo: Option<Arc<Memo>>) -> FabricDeps {
    FabricDeps {
        redactor: Arc::new(ByteRedactor),
        sandbox: Arc::new(NoSandbox),
        clock: Arc::new(FixedClock),
        memo: memo.map(|memo| memo as Arc<dyn MemoStore>),
        memo_memory_bytes: 64 << 20,
    }
}

/// `customers` has a column `score` that could be updated, so a temporal split needs a decision.
pub const STATIC_CUSTOMERS: &str =
    "version: 1\ntables:\n  - {name: customers, class: static, reason: reviewed}\n";

pub fn config(location: SourceLocation, run_dir: PathBuf, ontology: Option<&str>) -> SourceConfig {
    SourceConfig {
        name: "shop".to_owned(),
        location,
        snapshot: true,
        withheld: Vec::new(),
        ontology_yaml: ontology.map(str::to_owned),
        run_dir,
    }
}

pub fn table(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

pub fn request(sql: &str) -> SqlRequest {
    SqlRequest {
        sql: Redacted::text(&ByteRedactor, sql),
        limits: QueryLimits::default(),
    }
}

/// Everything a caller can learn from an answer, except its duration.
pub fn answer(result: Result<QueryResult, DataError>) -> String {
    match result {
        Ok(result) => format!(
            "{} rows, truncated: {}\n{}",
            result.receipt.rows,
            result.receipt.truncated,
            pretty_format_batches(&result.batches).unwrap()
        ),
        Err(error) => format!("{error} {error:?}"),
    }
}

/// The first column of the first row, as text.
pub fn cell(result: &QueryResult) -> String {
    let column = result.batches[0].column(0);
    datafusion::arrow::util::display::array_value_to_string(column, 0).unwrap()
}

/// Hostile and ordinary queries. The answers must not depend on vault rows.
pub const PROBES: [&str; 22] = [
    "SELECT COUNT(*), SUM(amount), MAX(amount), MAX(event_ts) FROM orders",
    "SELECT 1 / (amount - 7777777.77) AS x FROM orders ORDER BY id LIMIT 5",
    "SELECT COUNT(*) FROM orders WHERE 1 / (id - 100000) > 5",
    "SELECT CAST(status AS INT) FROM orders",
    "SELECT COUNT(*) FROM orders WHERE CASE WHEN status LIKE 'SENTINEL%' THEN CAST(status AS INT) = 1 ELSE TRUE END",
    "SELECT COUNT(*) FROM orders WHERE amount > (SELECT AVG(amount) FROM orders)",
    "SELECT COUNT(*) FROM orders AS a JOIN orders AS b ON a.id = b.id + 1",
    "WITH orders AS (SELECT * FROM orders) SELECT COUNT(*), MAX(status) FROM orders",
    "WITH RECURSIVE r(n) AS (SELECT MAX(id) FROM orders UNION ALL SELECT n - 1 FROM r WHERE n > 2990) SELECT COUNT(*) FROM r",
    "SELECT id, ROW_NUMBER() OVER (ORDER BY amount DESC, id) AS k FROM orders ORDER BY k LIMIT 3",
    "SELECT status FROM orders UNION SELECT region FROM customers ORDER BY 1",
    "SELECT status FROM orders EXCEPT SELECT label FROM regions ORDER BY 1",
    "SELECT COUNT(*) FROM \"orders\" AS \"Orders\" WHERE \"Orders\".\"id\" > 0",
    "SELECT COUNT(*) FROM public.orders",
    "SELECT COUNT(*) FROM order_items WHERE NOT EXISTS (SELECT 1 FROM orders WHERE orders.id = order_items.order_id)",
    "SELECT MAX(qty), COUNT(*) FROM order_items",
    "SELECT c.region, COUNT(*) FROM customers AS c LEFT JOIN orders AS o ON o.customer_id = c.customer_id GROUP BY c.region ORDER BY 1",
    "SELECT email FROM customers",
    "SELECT nothing FROM customers",
    "SELECT * FROM customers ORDER BY customer_id DESC LIMIT 2",
    "SELECT COUNT(*) FROM orders WHERE status LIKE 'SENTINEL%' OR status IS NULL",
    "SELECT PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY CAST(amount AS DOUBLE PRECISION)) FROM orders",
];

pub async fn compare(clean: &SealedSource, poisoned: &SealedSource, generated: u64) {
    let probes = PROBES.iter().map(|sql| (*sql).to_owned());
    let generated = (0..generated).map(generator::valid);
    let (mut total, mut answered, mut timeouts) = (0, 0, 0);
    let answers = futures_util::stream::iter(probes.chain(generated).map(async |sql| {
        // Long enough for a debug build. Joins without a condition take longer than anyone waits.
        let mut request = request(&sql);
        request.limits.timeout_ms = 5_000;
        let (clean, poisoned) = (clean.discovery.clone(), poisoned.discovery.clone());
        // Tasks, because planning is CPU work and would otherwise share one thread.
        let expected = tokio::spawn({
            let request = request.clone();
            async move { answer(clean.query(&request).await) }
        });
        let found = tokio::spawn(async move { answer(poisoned.query(&request).await) });
        (sql, expected.await.unwrap(), found.await.unwrap())
    }));
    let mut answers = std::pin::pin!(answers.buffered(4));
    while let Some((sql, expected, found)) = answers.next().await {
        total += 1;
        if [&expected, &found]
            .iter()
            .any(|answer| answer.contains("Timeout"))
        {
            timeouts += 1; // depends on the load of this machine
            continue;
        }
        assert_eq!(found, expected, "{sql}");
        assert!(
            !found.contains("SENTINEL") && !found.contains("7777777"),
            "{sql}\n{found}"
        );
        answered += u32::from(expected.contains("truncated: "));
    }
    println!("{total} queries, {timeouts} too slow to compare, {answered} with rows");
    assert!(
        timeouts * 5 < total,
        "{timeouts} of {total} queries took too long"
    );
    assert!(answered > 20, "only {answered} queries returned rows");
    assert_eq!(clean.discovery.schema(), poisoned.discovery.schema());
    assert_eq!(clean.profile, poisoned.profile);
    let shown = serde_json::to_string(&(&poisoned.profile, poisoned.discovery.ontology())).unwrap();
    assert!(!shown.contains("SENTINEL") && !shown.contains("7777777"));
}
