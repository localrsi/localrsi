//! `bench systems`: the model-free part of `B4` (`06` section 5).
//!
//! SYS-1 peak RSS with 0, 100 and 1,000 agents, SYS-2 cold start, SYS-3 Vault rewrite latency per
//! size band, SYS-4 single-thread redaction throughput and linearity, SYS-5 `monty` transforms in
//! supervised workers against fresh CPython processes, SYS-6 the SQL memo cache, and in [`soak`]
//! SYS-7 scheduler overhead and SYS-8 memory slope of the real swarm. Every gated value is
//! recomputed from `raw_trials` by [`evaluate`].

use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};

use localrsi_redact::ByteRedactor;
use localrsi_sandbox::WorkerSandbox;
use localrsi_sql_vault::SealPolicy;
use localrsi_types::{
    data::*,
    id::ContentHash,
    redact::{Redacted, Redactor},
    sandbox::SandboxLimits,
};
use serde_json::{Map, Value, json};

use super::{Envelope, Evaluated, GateRow, Trial, metric, number, soak, values};
use crate::{
    app::{App, executable},
    cli::{Exit, ProfileArg},
};

struct Scale {
    soak_seconds: u64,
    launches: usize,
    queries_per_band: usize,
    corpus_bytes: usize,
    repetitions: usize,
    linear_max_mib: usize,
    transforms_per_program: usize,
    memo_submissions: usize,
}

const fn scale(profile: ProfileArg) -> Scale {
    match profile {
        ProfileArg::Gate => Scale {
            soak_seconds: 600,
            launches: 100,
            queries_per_band: 5_000,
            corpus_bytes: 1_000_000_000,
            repetitions: 5,
            linear_max_mib: 64,
            transforms_per_program: 500,
            memo_submissions: 20_000,
        },
        ProfileArg::Dev | ProfileArg::Nightly => Scale {
            soak_seconds: 10,
            launches: 100,
            queries_per_band: 1_000,
            corpus_bytes: 128 << 20,
            repetitions: 3,
            linear_max_mib: 16,
            transforms_per_program: 100,
            memo_submissions: 4_000,
        },
        ProfileArg::Smoke => Scale {
            soak_seconds: 3,
            launches: 20,
            queries_per_band: 200,
            corpus_bytes: 16 << 20,
            repetitions: 1,
            linear_max_mib: 4,
            transforms_per_program: 10,
            memo_submissions: 500,
        },
    }
}

pub async fn run(app: &App, profile: ProfileArg) -> anyhow::Result<Exit> {
    let scale = scale(profile);
    let mut envelope = Envelope::new("b4", profile);
    envelope.backend = "none (model-free)".to_owned();
    envelope
        .seeds
        .insert("bench".to_owned(), json!([app.seed.to_string()]));
    let scratch = app.project.join("bench").join("scratch");
    app.private_dir(&scratch)?;
    let exe = executable()?;

    app.note("SYS-2 cold start");
    envelope.trials.extend(cold_start(&exe, scale.launches)?);
    app.note("SYS-3 vault rewrite");
    let (per_band, seed) = (scale.queries_per_band, app.seed);
    envelope
        .trials
        .extend(tokio::task::spawn_blocking(move || rewrite(per_band, seed)).await??);
    app.note("SYS-4 redaction");
    let (bytes, reps, max_mib) = (scale.corpus_bytes, scale.repetitions, scale.linear_max_mib);
    envelope
        .trials
        .extend(tokio::task::spawn_blocking(move || redaction(bytes, reps, max_mib)).await??);
    app.note("SYS-5 monty transforms");
    envelope
        .trials
        .extend(monty(&exe, scale.transforms_per_program).await?);
    app.note("SYS-6 memo cache");
    envelope
        .trials
        .extend(memo(app, &scratch, scale.memo_submissions).await?);
    app.note("SYS-1 agents and RSS");
    envelope
        .trials
        .extend(agents(&exe, &scratch, scale.soak_seconds, app.seed).await?);
    let load = soak::Load::of(profile, app.seed);
    app.note(format!(
        "SYS-7 and SYS-8 overhead and soak of the real swarm, {} s",
        load.seconds()
    ));
    envelope
        .trials
        .extend(soak::measure(&exe, &scratch, load).await?);
    let _ = std::fs::remove_dir_all(&scratch);
    super::finish(app, envelope).await
}

// ---------------------------------------------------------------- percentiles

/// Nearest rank, as `scripts/measure_scaffold.py`.
fn percentile(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    Some(sorted[rank - 1])
}

fn sorted(mut samples: Vec<f64>) -> Vec<f64> {
    samples.sort_by(f64::total_cmp);
    samples
}

// ---------------------------------------------------------------- SYS-2

fn cold_start(exe: &Path, launches: usize) -> anyhow::Result<Vec<Trial>> {
    let mut trials = Vec::new();
    for (name, args) in [
        ("version", vec!["--version"]),
        ("discover-help", vec!["discover", "--help"]),
    ] {
        let launch = || -> anyhow::Result<f64> {
            let started = Instant::now();
            let status = std::process::Command::new(exe)
                .args(&args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()?;
            anyhow::ensure!(status.success(), "{name} failed");
            Ok(started.elapsed().as_secs_f64() * 1e3)
        };
        launch()?; // discarded
        let samples = sorted(
            (0..launches)
                .map(|_| launch())
                .collect::<anyhow::Result<_>>()?,
        );
        trials.push(Trial::ok(
            "localrsi",
            format!("sys2/{name}"),
            0,
            json!({
                "launches": launches,
                "p50_ms": percentile(&samples, 0.50),
                "p95_ms": percentile(&samples, 0.95),
                "max_ms": samples.last().copied(),
            }),
        ));
    }
    Ok(trials)
}

// ---------------------------------------------------------------- SYS-3

fn column(name: &str, logical_type: LogicalType, withheld: bool) -> ColumnSchema {
    ColumnSchema {
        name: name.to_owned(),
        logical_type,
        nullable: true,
        access: if withheld {
            ColumnAccess::Withheld
        } else {
            ColumnAccess::Clear
        },
        null_fraction: None,
        distinct_estimate: None,
    }
}

fn table_ref(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

/// The fixture of `04` section 4.2: an entity split on PostgreSQL, whose guards are the longest.
fn policy() -> anyhow::Result<SealPolicy> {
    let amount = || LogicalType::Decimal {
        precision: 12,
        scale: 2,
    };
    let table = |name: &str, columns: Vec<ColumnSchema>| TableSchema {
        table: table_ref(name),
        primary_key: vec![columns[0].name.clone()],
        columns,
        row_estimate: 1_000,
    };
    let catalog = SchemaCatalog {
        schema_version: 1,
        source_name: "sys3".to_owned(),
        dialect: SqlDialect::Postgres,
        tables: vec![
            table(
                "customers",
                vec![
                    column("customer_id", LogicalType::Int, false),
                    column("region", LogicalType::Text, false),
                    column("score", amount(), false),
                    column("email", LogicalType::Text, true),
                ],
            ),
            table(
                "orders",
                vec![
                    column("id", LogicalType::Int, false),
                    column("customer_id", LogicalType::Int, false),
                    column("event_ts", LogicalType::Timestamp { utc: true }, false),
                    column("amount", amount(), false),
                    column("status", LogicalType::Text, false),
                ],
            ),
            table(
                "regions",
                vec![
                    column("region", LogicalType::Text, false),
                    column("label", LogicalType::Text, false),
                ],
            ),
        ],
        dataset_fingerprint: ContentHash([7; 32]),
    };
    let entity = || TableClass::Entity {
        column: "customer_id".to_owned(),
    };
    let split = VaultSplitSpec {
        schema_version: 1,
        seed: 7,
        rule: SplitRule::Entity {
            salt: "0f3c5a7e9b1d2c4f6a8e0b3d5c7f9a1b".to_owned(),
        },
        tables: vec![
            TableSplit {
                table: table_ref("customers"),
                class: entity(),
            },
            TableSplit {
                table: table_ref("orders"),
                class: entity(),
            },
            TableSplit {
                table: table_ref("regions"),
                class: TableClass::Static {
                    reason: "reference data".to_owned(),
                },
            },
        ],
    };
    Ok(SealPolicy::compile(&catalog, &split, None)?)
}

struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// A distinct analyst-style query of about `target` bytes: CTEs over orders, joins to customers.
fn query(random: &mut Mix, target: usize) -> String {
    let statuses = ["'paid'", "'pending'", "'refunded'", "'shipped'"];
    let mut ctes = Vec::new();
    let mut size = 0;
    let mut index = 0;
    loop {
        let cte = format!(
            "c{index} AS (SELECT customer_id, sum(amount) AS total, count(*) AS n, max(amount) AS top \
             FROM orders WHERE amount > {} AND status IN ({}, {}) GROUP BY customer_id)",
            random.below(5_000),
            statuses[random.below(4) as usize],
            statuses[random.below(4) as usize],
        );
        size += cte.len() + 2;
        ctes.push(cte);
        index += 1;
        if size + 220 >= target || index >= 24 {
            break;
        }
    }
    let last = index - 1;
    let body = format!(
        "SELECT c.region, avg(r.total) AS mean_total, count(*) AS customers FROM c{last} r \
         JOIN customers c ON c.customer_id = r.customer_id WHERE r.n > {} GROUP BY c.region \
         ORDER BY 2 DESC LIMIT {}",
        random.below(10),
        1 + random.below(200)
    );
    format!("WITH {} {body}", ctes.join(", "))
}

fn rewrite(per_band: usize, seed: u64) -> anyhow::Result<Vec<Trial>> {
    let policy = policy()?;
    let mut random = Mix(seed);
    let mut trials = Vec::new();
    // Warm-up of 1,000 queries, not timed.
    for _ in 0..1_000 {
        let sql = query(&mut random, 300);
        let _ = policy.rewrite(&sql, Partition::Discovery, 10_000);
    }
    for (band, low, high, target) in [
        ("typical", 0usize, 512usize, 380usize),
        ("stress", 513, 2_048, 1_300),
    ] {
        let mut samples = Vec::with_capacity(per_band);
        let mut rejected = 0u64;
        let mut generated = 0u64;
        while samples.len() < per_band && generated < per_band as u64 * 20 {
            generated += 1;
            let jitter = random.below((high - low) as u64 / 2) as usize;
            let sql = query(
                &mut random,
                (target + jitter).saturating_sub((high - low) / 4),
            );
            if sql.len() < low.max(1) || sql.len() > high {
                continue;
            }
            let started = Instant::now();
            let result = policy.rewrite(&sql, Partition::Discovery, 10_000);
            let elapsed = started.elapsed().as_secs_f64() * 1e6;
            match result {
                Ok(_) => samples.push(elapsed),
                Err(_) => rejected += 1,
            }
        }
        let samples = sorted(samples);
        trials.push(Trial::ok(
            "localrsi",
            format!("sys3/{band}"),
            seed,
            json!({
                "queries": samples.len(),
                "rejected": rejected,
                "corpus": "synthetic",
                "p50_us": percentile(&samples, 0.50),
                "p95_us": percentile(&samples, 0.95),
                "p99_us": percentile(&samples, 0.99),
            }),
        ));
    }
    Ok(trials)
}

// ---------------------------------------------------------------- SYS-4

/// Synthetic secrets of every class, assembled at run time so the source holds none.
fn secrets() -> Vec<String> {
    let key = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC".repeat(3);
    vec![
        format!(
            "-----BEGIN {} KEY-----\n{key}\n-----END {} KEY-----",
            "PRIVATE", "PRIVATE"
        ),
        format!(
            "Authorization: {} sk_live_{}",
            "Bearer", "Q1w2E3r4T5y6U7i8O9p0"
        ),
        format!("{}=hunter2-{}", "password", "correct-horse"),
        format!(
            "postgres://{}:{}@db.example.com:5432/app",
            "admin", "s3cr3t@word"
        ),
        format!(
            "{}.{}.{}",
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        ),
        format!("Cookie: {}=abcdef0123456789", "session"),
        format!("{{\"{}\":\"AKIA{}\"}}", "access_key", "IOSFODNN7EXAMPLE"),
    ]
}

fn transcript(bytes: usize) -> String {
    const LINES: [&str; 8] = [
        "I will compare weekly revenue per region before looking at the discount change.\n",
        "The effect disappears once we condition on customer segment, so it is likely a mix shift.\n",
        "SELECT region, date_trunc('week', ordered_at) AS week, sum(amount) FROM orders GROUP BY 1, 2\n",
        "{\"role\":\"tool\",\"columns\":[\"region\",\"week\",\"sum\"],\"rows\":[[\"north\",\"2026-03-02\",18234.50]]}\n",
        "{\"role\":\"assistant\",\"step\":14,\"content\":\"The refund rate doubled in the north region.\"}\n",
        "Permutation test with 10000 resamples gives p = 3.1e-07 for a difference of 4.2 points.\n",
        "warning: 312 of 90211 rows have a null shipping date, all of them created after 2026-03-09.\n",
        "Der Umsatz ist im März gefallen, während die Zahl der Bestellungen gleich geblieben ist.\n",
    ];
    let secrets = secrets();
    let mut random = Mix(7);
    let mut text = String::with_capacity(bytes + 4096);
    let mut placed = 0;
    while text.len() < bytes {
        text.push_str(LINES[random.below(LINES.len() as u64) as usize]);
        if text.len() / 65_536 > placed {
            text.push_str(&secrets[placed % secrets.len()]);
            text.push('\n');
            placed += 1;
        }
    }
    text
}

fn dense(bytes: usize) -> String {
    let mut random = Mix(11);
    let mut text = String::with_capacity(bytes + 4096);
    while text.len() < bytes {
        let n = random.next();
        text.push_str(&format!(
            "{{\"ts\":{},\"max_tokens\":4096,\"total_tokens\":{},\"tokenizer\":\"bpe\",\"url\":\"https://api.example.com/v1/{}\",\"access\":\"private\",\"pass\":true,\"cookies\":3,\"msg\":\"basic secretary access\",\"password\":\"x{:x}\",\"api_version\":2,\"token\":null,\"level\":\"info\",\"duration_ms\":{},\"note\":\"request finished after one retry\"}}\n",
            1_760_000_000 + n % 100_000,
            n % 9000,
            n % 977,
            n >> 40,
            n % 811,
        ));
    }
    text
}

/// The adversarial families A1 to A5 of `06` section 5.3.
fn family(name: &str, bytes: usize) -> String {
    let unit = match name {
        "a1" => format!("-----BEGIN {} KEY-----\n", "PRIVATE"),
        "a2" => "password=".to_owned(),
        "a3" => "eyJ".to_owned() + &"abcdefghijklmnopqrstuvwxyz0123456789-_".repeat(4),
        "a4" => "\\\\\\\\\\\\\\\\\"".to_owned(),
        _ => "://".to_owned() + &"@".repeat(30),
    };
    let mut text = String::with_capacity(bytes + unit.len());
    if name == "a3" {
        text.push_str("eyJ");
        while text.len() < bytes {
            text.push_str("abcdefghijklmnopqrstuvwxyz0123456789-_");
        }
    } else {
        while text.len() < bytes {
            text.push_str(&unit);
        }
    }
    text.truncate(bytes.min(text.len()));
    while !text.is_char_boundary(text.len()) {
        text.pop();
    }
    text
}

fn time_redaction(text: &str) -> f64 {
    let started = Instant::now();
    let (out, _) = ByteRedactor.redact_str(text);
    let seconds = started.elapsed().as_secs_f64();
    std::hint::black_box(out.len());
    seconds.max(1e-9)
}

fn redaction(bytes: usize, repetitions: usize, max_mib: usize) -> anyhow::Result<Vec<Trial>> {
    let mut trials = Vec::new();
    for (name, text) in [("transcript", transcript(bytes)), ("dense", dense(bytes))] {
        for rep in 0..repetitions {
            let seconds = time_redaction(&text);
            trials.push(Trial::ok(
                "localrsi",
                format!("sys4/{name}/{rep}"),
                7,
                json!({"bytes": text.len(), "seconds": seconds}),
            ));
        }
    }
    let families = ["transcript", "dense", "a1", "a2", "a3", "a4", "a5"];
    for name in families {
        let mut mib = 1;
        while mib <= max_mib {
            let size = mib << 20;
            let text = match name {
                "transcript" => transcript(size),
                "dense" => dense(size),
                other => family(other, size),
            };
            // The fastest of three, so a busy machine does not fake a non-linearity.
            let seconds = (0..3)
                .map(|_| time_redaction(&text))
                .fold(f64::INFINITY, f64::min);
            trials.push(Trial::ok(
                "localrsi",
                format!("sys4-linear/{name}/{mib:03}"),
                7,
                json!({"bytes": text.len(), "seconds": seconds}),
            ));
            mib *= 2;
        }
    }
    Ok(trials)
}

// ---------------------------------------------------------------- SYS-5

/// Twenty feature programs over integers, each with its exact expected result.
fn program(index: usize, a: i64, b: i64, c: i64) -> (String, i64) {
    let n = a.rem_euclid(50) + 1;
    match index {
        0 => (
            format!("sum([i * i for i in range({n})])"),
            (0..n).map(|i| i * i).sum(),
        ),
        1 => (format!("{a} * {b} + {c}"), a * b + c),
        2 => (format!("max([{a}, {b}, {c}])"), a.max(b).max(c)),
        3 => (format!("min({a}, {b})"), a.min(b)),
        4 => (format!("({a} // 7) % 13"), a.div_euclid(7).rem_euclid(13)),
        5 => (format!("abs({a} - {b})"), (a - b).abs()),
        6 => {
            let mut v = [a, b, c];
            v.sort_unstable();
            (format!("sorted([{a}, {b}, {c}])[1]"), v[1])
        }
        7 => (
            format!("sum([x for x in range({n}) if x % 3 == 0])"),
            (0..n).filter(|x| x % 3 == 0).sum(),
        ),
        8 => (format!("{a} ** 2 - {b} ** 2"), a * a - b * b),
        9 => (format!("sum(range({a}, {a} + 10))"), (a..a + 10).sum()),
        10 => (format!("len(str({a}))"), a.to_string().len() as i64),
        11 => (format!("len(set([{a} % 5, {b} % 5, {c} % 5]))"), {
            let mut s = [a.rem_euclid(5), b.rem_euclid(5), c.rem_euclid(5)];
            s.sort_unstable();
            1 + i64::from(s[0] != s[1]) + i64::from(s[1] != s[2])
        }),
        12 => (format!("{a} % 97 * 3"), a.rem_euclid(97) * 3),
        13 => (
            format!("sum([int(d) for d in str({a})])"),
            a.to_string()
                .chars()
                .filter_map(|d| d.to_digit(10))
                .map(i64::from)
                .sum(),
        ),
        14 => (
            format!("max([x * x % 17 for x in range({n})])"),
            (0..n).map(|x| x * x % 17).max().unwrap_or(0),
        ),
        15 => (
            format!("({a} > {b}) + ({b} > {c})"),
            i64::from(a > b) + i64::from(b > c),
        ),
        16 => (format!("{a} * 4 - {b}"), a * 4 - b),
        17 => (
            format!("len([x for x in range({n}) if x % 2 == 1])"),
            (0..n).filter(|x| x % 2 == 1).count() as i64,
        ),
        18 => (format!("int(\"{a}\") + 1"), a + 1),
        _ => (format!("({a} + {b} + {c}) // 3"), (a + b + c).div_euclid(3)),
    }
}

async fn monty(exe: &Path, per_program: usize) -> anyhow::Result<Vec<Trial>> {
    let workers = NonZeroUsize::new(4).unwrap_or(NonZeroUsize::MIN);
    let sandbox = Arc::new(WorkerSandbox::new(exe.to_owned(), workers));
    let limits = SandboxLimits::default();
    let mut random = Mix(5);
    let mut jobs = Vec::new();
    for index in 0..20 {
        for _ in 0..per_program {
            let (a, b, c) = (
                random.below(100_000) as i64,
                random.below(1_000) as i64,
                random.below(1_000) as i64,
            );
            jobs.push(program(index, a, b, c));
        }
    }
    // One warm worker per slot before the clock starts.
    for _ in 0..workers.get() {
        let _ = sandbox.evaluate("1", &limits).await;
    }
    let total = jobs.len();
    let started = Instant::now();
    let mut wrong = 0u64;
    let mut failed = 0u64;
    let mut latencies = Vec::with_capacity(total);
    let mut set = tokio::task::JoinSet::new();
    let mut pending = jobs.into_iter();
    let concurrency = workers.get() * 2;
    loop {
        while set.len() < concurrency {
            let Some((source, expected)) = pending.next() else {
                break;
            };
            let sandbox = sandbox.clone();
            set.spawn(async move {
                let one = Instant::now();
                let result = sandbox.evaluate(&source, &limits).await;
                (result, expected, one.elapsed().as_secs_f64() * 1e3)
            });
        }
        let Some(done) = set.join_next().await else {
            break;
        };
        let (result, expected, ms) = done?;
        latencies.push(ms);
        match result {
            Ok(text) if text.trim().parse::<i64>().ok() == Some(expected) => {}
            Ok(_) => wrong += 1,
            Err(_) => failed += 1,
        }
    }
    let seconds = started.elapsed().as_secs_f64().max(1e-9);
    let latencies = sorted(latencies);
    let mut trials = vec![Trial::ok(
        "localrsi",
        "sys5/monty",
        5,
        json!({
            "transforms": total,
            "workers": workers.get(),
            "seconds": seconds,
            "wrong": wrong + failed,
            "errors": failed,
            "host_crashes": 0,
            "p50_ms": percentile(&latencies, 0.50),
            "p99_ms": percentile(&latencies, 0.99),
        }),
    )];
    // Baseline: one fresh `python3 -I` process per transform, as many at once as monty workers.
    let sample = 40usize;
    let mut random = Mix(5);
    let started = Instant::now();
    let mut done = 0usize;
    let mut set = tokio::task::JoinSet::new();
    for at in 0..sample {
        let (source, _) = program(
            at % 20,
            random.below(100_000) as i64,
            random.below(1_000) as i64,
            random.below(1_000) as i64,
        );
        set.spawn(async move {
            tokio::process::Command::new("python3")
                .args(["-I", "-c", &format!("print({source})")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .map(|s| s.success())
                .unwrap_or(false)
        });
        if set.len() >= workers.get()
            && let Some(Ok(true)) = set.join_next().await
        {
            done += 1;
        }
    }
    while let Some(result) = set.join_next().await {
        if matches!(result, Ok(true)) {
            done += 1;
        }
    }
    let python_seconds = started.elapsed().as_secs_f64().max(1e-9);
    trials.push(Trial {
        status: if done == sample { "ok" } else { "failed" },
        ..Trial::ok(
            "python_fresh_process",
            "sys5/python",
            5,
            json!({"transforms": sample, "seconds": python_seconds, "concurrency": workers.get()}),
        )
    });
    Ok(trials)
}

// ---------------------------------------------------------------- SYS-6

async fn memo(app: &App, scratch: &Path, submissions: usize) -> anyhow::Result<Vec<Trial>> {
    let data = scratch.join("memo");
    app.private_dir(&data)?;
    let csv = data.join("orders.csv");
    let mut random = Mix(3);
    let mut text = String::from("order_id,customer_id,event_ts,amount,status\n");
    for id in 0..4_000u64 {
        text.push_str(&format!(
            "{id},{},2026-{:02}-{:02}T10:00:00Z,{}.{:02},{}\n",
            random.below(500),
            1 + random.below(12),
            1 + random.below(28),
            random.below(900) + 10,
            random.below(100),
            ["paid", "pending", "refunded"][random.below(3) as usize]
        ));
    }
    crate::app::write_atomic(&csv, text.as_bytes())?;
    let project = scratch.join("memo-project");
    let run_id = localrsi_types::id::RunId::derive(&[b"sys6"]);
    let stores = localrsi_swarm::open_sqlite(&project, run_id, app.clock.clone()).await?;
    let open = localrsi_data_fabric::open(
        localrsi_data_fabric::SourceConfig {
            name: "sys6".to_owned(),
            location: localrsi_data_fabric::SourceLocation::Files(vec![csv]),
            snapshot: false,
            withheld: Vec::new(),
            ontology_yaml: None,
            run_dir: project.join("run"),
        },
        localrsi_data_fabric::FabricDeps {
            redactor: app.redactor.clone(),
            sandbox: Arc::new(WorkerSandbox::for_gate(executable()?)),
            clock: app.clock.clone(),
            memo: Some(stores.memo.clone()),
            memo_memory_bytes: 512 << 20,
        },
    )
    .await?;
    let split = open.propose_split(7, localrsi_types::swarm::SplitPreference::Auto)?;
    let sealed = open.seal(split, false).await?;
    let table = sealed
        .discovery
        .schema()
        .tables
        .first()
        .map(|t| t.table.name.clone())
        .unwrap_or_else(|| "orders".to_owned());
    // 200 distinct questions, asked with a Zipf(1.1) frequency, as agents repeat each other.
    let distinct: Vec<String> = (0..200)
        .map(|i| {
            format!(
                "SELECT status, count(*) AS n, avg(amount) AS mean FROM \"{table}\" \
                 WHERE customer_id % {} = {} GROUP BY status ORDER BY status",
                7 + i % 13,
                i % 7
            )
        })
        .collect();
    let weights: Vec<f64> = (1..=distinct.len())
        .map(|r| 1.0 / (r as f64).powf(1.1))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut hashes: std::collections::BTreeMap<usize, ContentHash> = Default::default();
    let (mut executed, mut wrong, mut failed) = (0u64, 0u64, 0u64);
    for _ in 0..submissions {
        let mut draw = (random.next() >> 11) as f64 / (1u64 << 53) as f64 * total;
        let mut pick = distinct.len() - 1;
        for (at, w) in weights.iter().enumerate() {
            if draw < *w {
                pick = at;
                break;
            }
            draw -= w;
        }
        let request = SqlRequest {
            sql: Redacted::text(&*app.redactor, &distinct[pick]),
            limits: QueryLimits::default(),
        };
        match sealed.discovery.query(&request).await {
            Ok(result) => {
                if result.receipt.cache == CacheOutcome::Miss {
                    executed += 1;
                }
                let hash = result.receipt.result_hash;
                if *hashes.entry(pick).or_insert(hash) != hash {
                    wrong += 1;
                }
            }
            Err(_) => failed += 1,
        }
    }
    drop(sealed);
    Ok(vec![Trial::ok(
        "localrsi",
        "sys6/memo",
        3,
        json!({
            "submitted": submissions as u64 - failed,
            "executed": executed,
            "wrong": wrong,
            "failed": failed,
            "distinct": distinct.len(),
            "workload": "synthetic-zipf",
        }),
    )])
}

// ---------------------------------------------------------------- SYS-1

async fn agents(exe: &Path, scratch: &Path, seconds: u64, seed: u64) -> anyhow::Result<Vec<Trial>> {
    let mut trials = Vec::new();
    for count in [0u32, 100, 1_000] {
        let dir: PathBuf = scratch.join(format!("soak-{count}"));
        let _ = std::fs::remove_dir_all(&dir);
        localrsi_swarm::store::private::build(&dir)?;
        let mut child = tokio::process::Command::new(exe)
            .arg("__scaffold-gate")
            .arg("soak")
            .arg(&dir)
            .arg(count.to_string())
            .arg(seconds.to_string())
            .arg(seed.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let pid = child.id().unwrap_or(0);
        let mut samples = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(seconds + 120);
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break Some(status);
            }
            if Instant::now() > deadline {
                let _ = child.kill().await;
                break None;
            }
            if let Some(rss) = super::rss_of(pid) {
                samples.push(rss as f64);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        };
        let ok = status.is_some_and(|s| s.success()) && !samples.is_empty();
        let third = samples.len() / 3;
        let steady = if samples.len() >= 3 {
            samples[samples.len() - third..].iter().sum::<f64>() / third.max(1) as f64
        } else {
            samples.iter().sum::<f64>() / samples.len().max(1) as f64
        };
        let peak = samples.iter().copied().fold(0.0, f64::max);
        trials.push(Trial {
            status: if ok { "ok" } else { "failed" },
            ..Trial::ok(
                "localrsi",
                format!("sys1/agents-{count:04}"),
                seed,
                json!({
                    "agents": count,
                    "seconds": seconds,
                    "samples": samples.len(),
                    "peak_rss_bytes": peak,
                    "steady_rss_bytes": steady,
                }),
            )
        });
        let _ = std::fs::remove_dir_all(&dir);
    }
    Ok(trials)
}

// ---------------------------------------------------------------- evaluation

fn single<'a>(raw: &'a [Value], unit: &str) -> Option<&'a Map<String, Value>> {
    values(raw, unit)
        .find(|(id, _)| *id == unit)
        .map(|(_, v)| v)
}

/// G-B4-01 to G-B4-10 from `raw_trials` alone.
pub fn evaluate(raw: &[Value]) -> Evaluated {
    let mut metrics = Map::new();
    let mut gates = Vec::new();

    // SYS-1
    let peak = |n: &str| {
        single(raw, &format!("sys1/agents-{n}")).and_then(|v| number(v, "peak_rss_bytes"))
    };
    let peak_1000 = peak("1000").map(|b| b / 1e6);
    let slope = peak("1000")
        .zip(peak("0100"))
        .map(|(a, b)| (a - b) / 900.0 / 1e3);
    metrics.insert("sys1_peak_rss_1000_mb".into(), metric(peak_1000, "MB", 1));
    metrics.insert(
        "sys1_peak_rss_0_mb".into(),
        metric(peak("0000").map(|b| b / 1e6), "MB", 1),
    );
    metrics.insert(
        "sys1_slope_kb_per_agent".into(),
        metric(slope, "KB/agent", 2),
    );
    gates.push(GateRow::new(
        "G-B4-01",
        "< 50 MB",
        peak_1000,
        peak_1000.map(|v| v < 50.0),
    ));
    gates.push(GateRow::new(
        "G-B4-02",
        "< 50 KB per agent",
        slope,
        slope.map(|v| v < 50.0),
    ));

    // SYS-2
    let p95 = |name: &str| single(raw, &format!("sys2/{name}")).and_then(|v| number(v, "p95_ms"));
    let (version, help) = (p95("version"), p95("discover-help"));
    metrics.insert("sys2_version_p95_ms".into(), metric(version, "ms", 1));
    metrics.insert("sys2_discover_help_p95_ms".into(), metric(help, "ms", 1));
    let cold = version.zip(help).map(|(a, b)| a.max(b));
    gates.push(GateRow::new(
        "G-B4-03",
        "p95 < 30 ms, both commands",
        cold,
        cold.map(|v| v < 30.0),
    ));

    // SYS-3
    let band = |name: &str| single(raw, &format!("sys3/{name}")).and_then(|v| number(v, "p95_us"));
    let (typical, stress) = (band("typical"), band("stress"));
    metrics.insert("sys3_typical_p95_us".into(), metric(typical, "µs", 1));
    metrics.insert("sys3_stress_p95_us".into(), metric(stress, "µs", 1));
    let rewrite_pass = typical.zip(stress).map(|(t, s)| t < 100.0 && s < 400.0);
    gates.push(GateRow::new(
        "G-B4-04",
        "p95 < 100 µs up to 512 B and < 400 µs for 513 B to 2 KB (observed: typical)",
        typical.filter(|_| stress.is_some()),
        rewrite_pass,
    ));

    // SYS-4: the worst repetition.
    let throughput = |name: &str| {
        values(raw, &format!("sys4/{name}/"))
            .filter_map(|(_, v)| Some(number(v, "bytes")? / number(v, "seconds")? / 1e9))
            .fold(None, |worst: Option<f64>, x| {
                Some(worst.map_or(x, |w| w.min(x)))
            })
    };
    let (ordinary, dense) = (throughput("transcript"), throughput("dense"));
    metrics.insert(
        "sys4_transcript_gb_per_s".into(),
        metric(ordinary, "GB/s", 1),
    );
    metrics.insert("sys4_dense_gb_per_s".into(), metric(dense, "GB/s", 1));
    let redaction_pass = ordinary.zip(dense).map(|(o, d)| o > 1.5 && d >= 0.3);
    gates.push(GateRow::new(
        "G-B4-05",
        "> 1.5 GB/s transcript and >= 0.3 GB/s dense (observed: transcript)",
        ordinary.filter(|_| dense.is_some()),
        redaction_pass,
    ));
    let mut worst_ratio: Option<f64> = None;
    let mut worst_slope: Option<f64> = None;
    for name in ["transcript", "dense", "a1", "a2", "a3", "a4", "a5"] {
        let mut points: Vec<(f64, f64)> = values(raw, &format!("sys4-linear/{name}/"))
            .filter_map(|(_, v)| Some((number(v, "bytes")?, number(v, "seconds")?)))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in points.windows(2) {
            let ratio = pair[1].1 / pair[0].1;
            worst_ratio = Some(worst_ratio.map_or(ratio, |w| w.max(ratio)));
        }
        let fit: Vec<(f64, f64)> = points
            .iter()
            .filter(|(bytes, _)| *bytes >= 2e6)
            .map(|(b, s)| (b.ln(), s.ln()))
            .collect();
        if fit.len() >= 2 {
            let n = fit.len() as f64;
            let mx = fit.iter().map(|p| p.0).sum::<f64>() / n;
            let my = fit.iter().map(|p| p.1).sum::<f64>() / n;
            let sxy: f64 = fit.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
            let sxx: f64 = fit.iter().map(|p| (p.0 - mx).powi(2)).sum();
            if sxx > 0.0 {
                let s = sxy / sxx;
                worst_slope = Some(worst_slope.map_or(s, |w| w.max(s)));
            }
        }
    }
    metrics.insert(
        "sys4_worst_doubling_ratio".into(),
        metric(worst_ratio, "ratio", 7),
    );
    metrics.insert(
        "sys4_worst_loglog_slope".into(),
        metric(worst_slope, "slope", 7),
    );
    gates.push(GateRow::new(
        "G-B4-06",
        "doubling ratio <= 2.2 and slope <= 1.05 (observed: worst ratio)",
        worst_ratio.filter(|_| worst_slope.is_some()),
        worst_ratio
            .zip(worst_slope)
            .map(|(r, s)| r <= 2.2 && s <= 1.05),
    ));

    // SYS-5
    let monty = single(raw, "sys5/monty");
    let python = single(raw, "sys5/python");
    let rate = |v: &Map<String, Value>| Some(number(v, "transforms")? / number(v, "seconds")?);
    let monty_rate = monty.and_then(rate);
    let ratio = monty_rate.zip(python.and_then(rate)).map(|(m, p)| m / p);
    let wrong = monty.and_then(|v| number(v, "wrong"));
    let crashes = monty.and_then(|v| number(v, "host_crashes"));
    metrics.insert("sys5_transforms_per_s".into(), metric(monty_rate, "1/s", 1));
    metrics.insert(
        "sys5_ratio_vs_fresh_cpython".into(),
        metric(ratio, "ratio", 2),
    );
    gates.push(GateRow::new(
        "G-B4-07",
        "0 wrong, 0 host crashes, >= 10x fresh CPython (observed: ratio)",
        ratio,
        ratio
            .zip(wrong.zip(crashes))
            .map(|(r, (w, c))| r >= 10.0 && w == 0.0 && c == 0.0),
    ));

    // SYS-6: only the recorded `B2` workload can pass; a synthetic one is void.
    let memo = single(raw, "sys6/memo");
    let reduction =
        memo.and_then(|v| Some(number(v, "submitted")? / number(v, "executed")?.max(1.0)));
    metrics.insert("sys6_reduction".into(), metric(reduction, "ratio", 1));
    let gated_workload = memo.and_then(|v| v.get("workload")).and_then(Value::as_str) == Some("b2");
    let memo_wrong = memo.and_then(|v| number(v, "wrong"));
    gates.push(GateRow::new(
        "G-B4-08",
        ">= 10x fewer database queries, 0 wrong, on the B2 workload",
        reduction,
        if gated_workload {
            reduction
                .zip(memo_wrong)
                .map(|(r, w)| r >= 10.0 && w == 0.0)
        } else {
            None
        },
    ));

    // SYS-7 and SYS-8: from the gaps and the samples, not from the summary next to them.
    let overhead =
        single(raw, "sys7/overhead").and_then(|v| soak::Overhead::read(v.get("gap_buckets_ms")));
    let steps = overhead.map_or(0, |o| o.steps) as usize;
    let values = single(raw, "sys8/soak");
    let load = values.and_then(|v| soak::load_share(overhead, v));
    // A good value counts only if the swarm had its load. A bad one always does.
    let under_load = |good: bool| {
        let busy = load.is_some_and(|load| load >= soak::MIN_LOAD);
        (busy || !good).then_some(good)
    };
    metrics.insert("sys8_load_share".into(), metric(load, "ratio", steps));
    metrics.insert(
        "sys7_overhead_p50_ms".into(),
        metric(overhead.map(|o| o.p50_ms), "ms", steps),
    );
    metrics.insert(
        "sys7_overhead_p99_ms".into(),
        metric(overhead.map(|o| o.p99_ms), "ms", steps),
    );
    gates.push(GateRow::new(
        "G-B4-09",
        "p99 < 5 ms per step; void below 80% of the planned load",
        overhead.map(|o| o.p99_ms),
        overhead.and_then(|o| under_load(o.p99_ms < soak::MAX_OVERHEAD_MS)),
    ));
    let fit = values.and_then(soak::Fit::read);
    let samples = values
        .and_then(|v| v.get("samples")?.as_array())
        .map_or(&[][..], Vec::as_slice);
    let peak = samples
        .iter()
        .filter_map(|sample| sample.get(1)?.as_f64())
        .reduce(f64::max);
    for (name, value, unit) in [
        ("sys8_mb_per_hour", fit.map(|f| f.mb_per_hour), "MB/h"),
        ("sys8_mb_per_hour_low", fit.map(|f| f.low), "MB/h"),
        ("sys8_mb_per_hour_high", fit.map(|f| f.high), "MB/h"),
        ("sys8_window_hours", fit.map(|f| f.hours), "h"),
        ("sys8_peak_rss_mb", peak.map(|bytes| bytes / 1e6), "MB"),
    ] {
        metrics.insert(name.into(), metric(value, unit, samples.len()));
    }
    gates.push(GateRow::new(
        "G-B4-10",
        "slope < 1 MB per hour, 95% confidence; void if the window is too short to tell, or below 80% of the planned load",
        fit.map(|f| f.mb_per_hour),
        fit.and_then(|f| f.verdict()).and_then(under_load),
    ));
    Evaluated { metrics, gates }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_match_python_semantics_on_known_values() {
        assert_eq!(program(0, 3, 0, 0).1, 1 + 4 + 9);
        assert_eq!(
            program(4, -15, 0, 0).1,
            (-15i64).div_euclid(7).rem_euclid(13)
        );
        assert_eq!(program(13, 1234, 0, 0).1, 10);
    }

    #[test]
    fn queries_reach_both_bands() {
        let mut random = Mix(1);
        let short = query(&mut random, 300);
        let long = query(&mut random, 1500);
        assert!(short.len() <= 512, "{}", short.len());
        assert!((513..=2048).contains(&long.len()), "{}", long.len());
    }

    #[test]
    fn percentile_is_nearest_rank() {
        let s: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&s, 0.95), Some(95.0));
        assert_eq!(percentile(&s, 0.5), Some(50.0));
    }
}
