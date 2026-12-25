//! Regressions of the independent audit (`11`) on run identity, the vault ledger, spending and
//! file modes: H-1, H-2, H-3, H-4 and M-1. Offline: the model is a loopback mock of a llama.cpp
//! server.

use std::{
    net::SocketAddr,
    os::unix::fs::PermissionsExt as _,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    extract::State,
    http::header,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use sqlx::Connection as _;

fn localrsi(project: &Path) -> Command {
    let binary = std::env::var_os("LOCALRSI_BIN");
    let mut command = Command::new(binary.unwrap_or_else(|| env!("CARGO_BIN_EXE_localrsi").into()));
    command
        .arg("--project")
        .arg(project)
        .env_remove("LOCALRSI_ENDPOINT")
        .env("RUST_LOG", "warn");
    command
}

fn run(command: &mut Command) -> Output {
    command.output().unwrap()
}

fn code(output: &Output) -> i32 {
    output.status.code().unwrap_or(-1)
}

fn said(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

const CLAIM: &str = r#"{"action": "claim", "claim": {"statement": "Orders placed in the app are refunded more often than web orders", "table": "orders", "measure": "refunded", "features": ["channel"], "sql": "SELECT CASE WHEN channel = 'app' THEN 'a' ELSE 'b' END AS grp, count(*) AS n, sum(refunded) AS successes FROM orders GROUP BY 1", "test": "two_proportion_z", "direction": "two_sided"}}"#;

/// Dollars per answer, as the server reports them.
const COST: f64 = 0.0123;

/// What the server does with the turns of the Scouts until it recovers: it breaks off as many as
/// this, then answers none of the others.
#[derive(Default)]
struct Outage {
    on: AtomicBool,
    breaks: AtomicU64,
    hanging: AtomicU64,
}

#[derive(Clone, Default)]
struct Counts {
    turns: Arc<AtomicU64>,
    outage: Arc<Outage>,
}

/// Answers every Scout with one claim and every Skeptic with no objection. Counts its answers.
struct Mock {
    addr: SocketAddr,
    counts: Counts,
    _runtime: tokio::runtime::Runtime,
}

impl Mock {
    fn start() -> Self {
        Self::serving("mock-model", "llamacpp")
    }

    /// `library` is what Ollama says of its models.
    fn serving(model: &'static str, owner: &'static str) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let counts = Counts::default();
        let app = Router::new()
            .route(
                "/v1/models",
                get(move || async move {
                    Json(json!({"object": "list", "data": [
                        {"id": model, "object": "model", "owned_by": owner}]}))
                }),
            )
            .route(
                "/api/version",
                get(|| async { Json(json!({"version": "0.30.1"})) }),
            )
            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route(
                "/props",
                get(|| async {
                    Json(json!({
                        "total_slots": 4,
                        "default_generation_settings": {"n_ctx": 8192},
                    }))
                }),
            )
            .route("/lora-adapters", get(|| async { Json(json!([])) }))
            .route("/v1/chat/completions", post(chat))
            .with_state(counts.clone());
        let listener = runtime
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        runtime.spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            addr,
            counts,
            _runtime: runtime,
        }
    }

    fn turns(&self) -> u64 {
        self.counts.turns.load(Ordering::Relaxed)
    }
}

async fn chat(State(counts): State<Counts>, Json(body): Json<Value>) -> Response {
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let system = messages[0]["content"].as_str().unwrap_or_default();
    let outage = &counts.outage;
    if outage.on.load(Ordering::SeqCst) && system.contains("You are one of many analysts") {
        let left = |left: u64| left.checked_sub(1);
        let breaks = &outage.breaks;
        if breaks
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, left)
            .is_ok()
        {
            // Closes the connection without an answer, and without a word on stderr.
            std::panic::resume_unwind(Box::new(()));
        }
        outage.hanging.fetch_add(1, Ordering::SeqCst);
        return std::future::pending().await;
    }
    counts.turns.fetch_add(1, Ordering::Relaxed);
    let first = !messages.iter().any(|m| m["role"] == "assistant");
    let text = if system.contains("You are one of many analysts") && first {
        // The only table has this name in one test.
        let table = if system.contains("exports") {
            "exports"
        } else {
            "orders"
        };
        CLAIM.replace("orders", table)
    } else if system.contains("You examine one claim") || system.contains("You are one of many") {
        json!({"action": "answer", "summary": "no flaw found"}).to_string()
    } else if body.get("response_format").is_some() {
        r#"{"probe_ok": true}"#.to_owned()
    } else {
        "one two three four five six seven eight nine ten".to_owned()
    };
    // Only a priced run reads the cost. It is not what the tokens cost at any price in here.
    let usage = json!({"prompt_tokens": 500, "completion_tokens": 50, "cost": COST});
    if body["stream"] != true {
        return Json(json!({
            "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": text}}],
            "usage": usage,
        }))
        .into_response();
    }
    let events = [
        json!({"choices": [{"index": 0, "delta": {"content": text}}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        json!({"choices": [], "usage": usage, "timings": {"cache_n": 0}}),
    ];
    let mut out = String::new();
    for event in events {
        out.push_str(&format!("data: {event}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    ([(header::CONTENT_TYPE, "text/event-stream")], out).into_response()
}

/// The same numbers on every machine: `draw(n)` is below `n`.
fn draws(mut state: u64) -> impl FnMut(u64) -> u64 {
    move |n| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    }
}

/// App orders are refunded more often than web orders. `salt` changes the rows, not the columns.
fn write_data(dir: &Path, salt: u64) {
    std::fs::create_dir_all(dir).unwrap();
    let mut customers = String::from("customer_id,region\n");
    for c in 1..=1000 {
        customers.push_str(&format!("{c},{}\n", ["north", "south", "east"][c % 3]));
    }
    std::fs::write(dir.join("customers.csv"), customers).unwrap();
    let mut draw = draws(salt);
    let mut orders = String::from("order_id,customer_id,event_ts,channel,amount,refunded\n");
    for o in 1..=3000u64 {
        let app = draw(10) < 3;
        let refunded = u8::from(draw(100) < if app { 30 } else { 8 });
        orders.push_str(&format!(
            "{o},{},2026-{:02}-{:02}T12:00:00Z,{},{}.00,{refunded}\n",
            1 + draw(1000),
            1 + o / 501,
            1 + draw(28),
            if app { "app" } else { "web" },
            10 + draw(490)
        ));
    }
    std::fs::write(dir.join("orders.csv"), orders).unwrap();
}

fn discover(project: &Path, data: &Path, mock: &Mock) -> Command {
    let mut command = localrsi(project);
    command
        .arg("discover")
        .arg(data)
        .args(["--model", "mock-model", "--endpoint"])
        .arg(format!("http://{}", mock.addr))
        .args("--trajectories 4 --split entity --accept-split --max-hours 0.05".split(' '));
    command
}

/// Runs a discovery to its end. Returns its directory and its receipt.
fn discovered(project: &Path, data: &Path, mock: &Mock) -> (PathBuf, Value) {
    let output = run(&mut discover(project, data, mock));
    assert_eq!(code(&output), 0, "{}", said(&output));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let id = stdout.lines().find_map(|line| line.strip_prefix("Run "));
    let dir = project.join("runs").join(id.expect("a run ID").trim());
    let receipt = std::fs::read(dir.join("receipt.json")).unwrap();
    (dir, serde_json::from_slice(&receipt).unwrap())
}

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

/// Every directory and file below `dir`, and `dir` itself, with its mode.
fn modes(dir: &Path, found: &mut Vec<(PathBuf, bool, u32)>) {
    found.push((dir.to_owned(), true, mode(dir)));
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        if entry.file_type().unwrap().is_dir() {
            modes(&entry.path(), found);
        } else {
            found.push((entry.path(), false, mode(&entry.path())));
        }
    }
}

/// M-1: nothing that a discovery writes is open to another user of the machine, and a project
/// that was open is closed. The directory above the project keeps its mode.
#[test]
fn m1_a_discovery_leaves_no_open_directory_or_file() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (outer, data) = (dir.path().join("outer"), dir.path().join("data"));
    let project = outer.join("p");
    write_data(&data, 1);
    // As version 0.1 before the audit left them.
    std::fs::create_dir_all(project.join("runs/older")).unwrap();
    for open in ["outer", "outer/p", "outer/p/runs", "outer/p/runs/older"] {
        let open = dir.path().join(open);
        std::fs::set_permissions(open, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let (run_dir, _) = discovered(&project, &data, &mock);
    let turns = mock.turns();
    let replay = run(localrsi(&project)
        .args(["discover", "--replay"])
        .arg(run_dir.file_name().unwrap()));
    assert_eq!(code(&replay), 0, "{}", said(&replay));
    assert_eq!(mock.turns(), turns, "a replay asks no model");

    let mut found = Vec::new();
    modes(&project, &mut found);
    for file in [
        "receipt.json",
        "report.md",
        "transcripts.jsonl",
        "state.db",
        "launch.json",
    ] {
        assert!(
            found.iter().any(|(path, ..)| path.ends_with(file)),
            "{file}"
        );
    }
    for (path, is_dir, mode) in found {
        let wanted = if is_dir { 0o700 } else { 0o600 };
        assert_eq!(mode, wanted, "{} is {mode:o}", path.display());
    }
    assert_eq!(mode(&outer), 0o755);
}

/// H-1: the data is part of the run ID. Another source, or new content under the same path, is
/// another run with its own receipt, and a stored receipt is never returned for other data.
#[test]
fn h1_the_run_id_binds_the_data() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, a, b) = (
        dir.path().join("p"),
        dir.path().join("a"),
        dir.path().join("b"),
    );
    write_data(&a, 1);
    write_data(&b, 2);
    let (first, of_a) = discovered(&project, &a, &mock);
    let (second, of_b) = discovered(&project, &b, &mock);
    assert_ne!(first, second, "two datasets under the same flags");
    assert_ne!(of_a["dataset_fingerprint"], of_b["dataset_fingerprint"]);

    // Nothing changed: the same run, and no model is asked.
    let turns = mock.turns();
    assert_eq!(discovered(&project, &b, &mock), (second.clone(), of_b));
    assert_eq!(mock.turns(), turns);

    // New rows under the old path.
    write_data(&a, 3);
    let (third, now) = discovered(&project, &a, &mock);
    assert_ne!(third, first);
    assert_ne!(now["dataset_fingerprint"], of_a["dataset_fingerprint"]);

    // `--resume` and `--replay` carry the ID. A receipt for data that is gone is refused.
    let named = |flag: &str, run_dir: &Path| {
        run(localrsi(&project)
            .args(["discover", flag])
            .arg(run_dir.file_name().unwrap()))
    };
    let kept = named("--resume", &second);
    assert_eq!(code(&kept), 0, "{}", said(&kept));
    let replayed = named("--replay", &second);
    assert_eq!(code(&replayed), 0, "{}", said(&replayed));
    let stale = named("--resume", &first);
    assert_eq!(code(&stale), 3, "{}", said(&stale));
    assert!(
        said(&stale).contains("no longer the data"),
        "{}",
        said(&stale)
    );
}

/// `11f`, H-1: the receipt of a completed run comes back only while everything that named the run
/// is what it was, and only its own.
#[test]
fn h1_a_completed_run_answers_only_for_itself() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, data) = (dir.path().join("p"), dir.path().join("data"));
    write_data(&data, 1);
    let ontology = dir.path().join("ontology.yaml");
    let reviewed = "version: 1\ntables:\n  - {name: orders, withheld: [amount]}\n";
    std::fs::write(&ontology, reviewed).unwrap();
    let completed = |seed: &str| {
        let output = run(discover(&project, &data, &mock)
            .arg("--ontology")
            .arg(&ontology)
            .args(["--seed", seed]));
        assert_eq!(code(&output), 0, "{}", said(&output));
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let id = stdout.lines().find_map(|line| line.strip_prefix("Run "));
        id.expect("a run ID").trim().to_owned()
    };
    // Two runs on the same data. Only the seed differs.
    let (first, second) = (completed("1"), completed("2"));
    assert_ne!(first, second);
    let file = |id: &str, name: &str| project.join("runs").join(id).join(name);
    let turns = mock.turns();
    let resume = || {
        let output = run(localrsi(&project).args(["discover", "--resume", &first]));
        (code(&output), said(&output))
    };
    let refused = |why: &str| {
        let (exit, text) = resume();
        assert_eq!(exit, 3, "{why}: {text}");
        assert!(text.contains(why), "{text}");
    };
    assert_eq!(resume().0, 0, "nothing has changed");

    // (a) Another ontology, on the same data and with the same flags.
    std::fs::write(&ontology, reviewed.replace("amount", "channel")).unwrap();
    refused("the reviewed ontology");
    std::fs::write(&ontology, reviewed).unwrap();
    assert_eq!(resume().0, 0);

    // (b) The receipt of the other run, which speaks about the same dataset.
    let own = std::fs::read(file(&first, "receipt.json")).unwrap();
    let other = std::fs::read(file(&second, "receipt.json")).unwrap();
    std::fs::write(file(&first, "receipt.json"), &other).unwrap();
    refused("that of another run");
    // Also when it claims the ID, or another split.
    for (name, taken) in [("run_id", &other), ("split_hash", &own)] {
        let mut forged: Value = serde_json::from_slice(taken).unwrap();
        forged[name] = match name {
            "run_id" => json!(first),
            _ => json!("0".repeat(64)),
        };
        std::fs::write(
            file(&first, "receipt.json"),
            serde_json::to_vec(&forged).unwrap(),
        )
        .unwrap();
        refused("that of another run");
    }
    std::fs::write(file(&first, "receipt.json"), &own).unwrap();
    assert_eq!(resume().0, 0);

    // (c) Another split than the one that was sealed.
    let split = std::fs::read(file(&first, "split.json")).unwrap();
    std::fs::copy(file(&second, "split.json"), file(&first, "split.json")).unwrap();
    refused("no longer gives the split");
    std::fs::write(file(&first, "split.json"), split).unwrap();
    assert_eq!(resume().0, 0);
    assert_eq!(mock.turns(), turns, "none of this asked a model");
}

/// `11f`, H-1: a completed run is held to the same without the copy of its receipt. It used to go
/// on, and gave the old result for another ontology.
#[test]
fn h1_a_completed_run_without_its_receipt_is_held_to_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, data) = (dir.path().join("p"), dir.path().join("data"));
    write_data(&data, 1);
    let ontology = dir.path().join("ontology.yaml");
    let reviewed = "version: 1\ntables:\n  - {name: orders, withheld: [amount]}\n";
    std::fs::write(&ontology, reviewed).unwrap();
    let output = run(discover(&project, &data, &mock)
        .arg("--ontology")
        .arg(&ontology));
    assert_eq!(code(&output), 0, "{}", said(&output));
    let run_dir = only_run(&project);
    let id = run_dir.file_name().unwrap();
    let (receipt, aside) = (run_dir.join("receipt.json"), dir.path().join("aside.json"));
    let own = std::fs::read(&receipt).unwrap();
    std::fs::rename(&receipt, &aside).unwrap();
    let turns = mock.turns();
    let resume = || run(localrsi(&project).args(["discover", "--resume"]).arg(id));
    let refused = |why: &str| {
        let output = resume();
        assert_eq!(code(&output), 3, "{why}: {}", said(&output));
        assert!(said(&output).contains(why), "{}", said(&output));
        assert!(!receipt.exists(), "{why}: no receipt for what is refused");
    };

    std::fs::write(&ontology, reviewed.replace("amount", "channel")).unwrap();
    refused("the reviewed ontology");
    std::fs::write(&ontology, reviewed).unwrap();

    let orders = std::fs::read(data.join("orders.csv")).unwrap();
    let mut more = orders.clone();
    more.extend(b"3001,1,2026-01-02T12:00:00Z,app,10.00,0\n");
    std::fs::write(data.join("orders.csv"), more).unwrap();
    refused("no longer the data");
    std::fs::write(data.join("orders.csv"), orders).unwrap();

    let split = std::fs::read_to_string(run_dir.join("split.json")).unwrap();
    let mut foreign: Value = serde_json::from_str(&split).unwrap();
    let seed = &mut foreign["split"]["seed"];
    *seed = json!(seed.as_u64().unwrap() + 1);
    std::fs::write(run_dir.join("split.json"), foreign.to_string()).unwrap();
    refused("no longer gives the split");
    std::fs::write(run_dir.join("split.json"), split).unwrap();

    // Nothing has changed. The store has the receipt, and the copy comes back as it was.
    let output = resume();
    assert_eq!(code(&output), 0, "{}", said(&output));
    assert_eq!(std::fs::read(&receipt).unwrap(), own);
    assert_eq!(mock.turns(), turns, "none of this asked a model");
}

/// H-1 for `specialize`: the same file name with other rows is another run.
#[test]
fn h1_specialize_binds_the_rows_too() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("p");
    let data = dir.path().join("train.csv");
    let audit = |salt: u64| {
        let mut draw = draws(salt);
        // `dose` is fine enough that no two rows are the same but for the patient.
        let mut csv = String::from("patient,dose,label\n");
        for i in 0..600 {
            let dose = (draw(1000), draw(100_000));
            csv.push_str(&format!(
                "{},{}.{:05},{}\n",
                i % 200,
                dose.0,
                dose.1,
                draw(2)
            ));
        }
        std::fs::write(&data, csv).unwrap();
        let output = run(localrsi(&project)
            .arg("specialize")
            .arg(&data)
            .args("--target label --group patient --audit-only".split(' ')));
        assert_eq!(code(&output), 0, "{}", said(&output));
        let runs = std::fs::read_dir(project.join("runs")).unwrap();
        runs.flatten().count()
    };
    assert_eq!(audit(13), 1);
    assert_eq!(audit(17), 2, "new rows under the same path are a new run");
    assert_eq!(audit(17), 2, "the same rows are the same run");
}

/// H-2: M and the looks follow the data. A renamed directory with a renamed file starts at the
/// second look, and the same data under the same flags is the same run.
#[test]
fn h2_a_renamed_directory_keeps_m_and_the_looks() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let project = dir.path().join("p");
    let (old, new) = (dir.path().join("orders"), dir.path().join("fresh-start"));
    write_data(&old, 1);
    let (first, receipt) = discovered(&project, &old, &mock);
    assert_eq!(receipt["certification"]["look"], 1);
    let m = receipt["m_run"].as_u64().unwrap();
    assert!(m >= 1);

    std::fs::rename(&old, &new).unwrap();
    assert_eq!(discovered(&project, &new, &mock).0, first);

    std::fs::rename(new.join("customers.csv"), new.join("people.csv")).unwrap();
    let mut again = discover(&project, &new, &mock);
    let output = run(again.args(["--seed", "2"]));
    assert_eq!(code(&output), 0, "{}", said(&output));
    assert!(
        said(&output).contains(&format!("(prior M on this Vault: {m}, look 2)")),
        "{}",
        said(&output)
    );
}

/// `11f`, H-2: a new column does not start M and the looks again, whatever else has another name.
/// Other rows start at zero, also with the same keys.
#[test]
fn h2_an_added_column_keeps_m_and_the_looks() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let project = dir.path().join("p");
    let extend = |file: &Path, name: &str, value: &dyn Fn(usize) -> String| {
        let text = std::fs::read_to_string(file).unwrap();
        let lines = text.lines().enumerate().map(|(row, line)| match row {
            0 => format!("{line},{name}\n"),
            _ => format!("{line},{}\n", value(row)),
        });
        std::fs::write(file, lines.collect::<String>()).unwrap();
    };
    let data = dir.path().join("orders");
    write_data(&data, 1);
    let (first, receipt) = discovered(&project, &data, &mock);
    assert_eq!(receipt["certification"]["look"], 1);
    let m = receipt["m_run"].as_u64().unwrap();
    assert!(m >= 1);

    let wider = dir.path().join("wider");
    write_data(&wider, 1);
    extend(&wider.join("orders.csv"), "weather", &|row| {
        (row * 7 % 5).to_string()
    });
    let output = run(&mut discover(&project, &wider, &mock));
    assert_eq!(code(&output), 0, "{}", said(&output));
    assert!(
        said(&output).contains(&format!("(prior M on this Vault: {m}, look 2)")),
        "{}",
        said(&output)
    );

    // Another shop with the same order numbers and customer numbers.
    let other = dir.path().join("other");
    write_data(&other, 99);
    let mut draw = draws(5);
    let mut customers = String::from("customer_id,region\n");
    for c in 1..=1000 {
        customers.push_str(&format!(
            "{c},{}\n",
            ["north", "south", "east"][draw(3) as usize]
        ));
    }
    std::fs::write(other.join("customers.csv"), customers).unwrap();
    extend(&other.join("orders.csv"), "weather_code", &|row| {
        (row * 11 % 6).to_string()
    });
    let (run_dir, receipt) = discovered(&project, &other, &mock);
    assert_ne!(run_dir, first);
    assert_eq!(receipt["certification"]["look"], 1);
}

/// `11f`, H-2: a table with 31 constant columns gets one more. The constants come before everything
/// that says something about the rows, and used to be all that the ledger looked at.
#[test]
fn h2_a_constant_column_more_in_a_wide_table_keeps_m_and_the_looks() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let project = dir.path().join("p");
    let wide = |constants: usize| {
        let data = dir.path().join(format!("with-{constants}"));
        write_data(&data, 1);
        let file = data.join("orders.csv");
        let text = std::fs::read_to_string(&file).unwrap();
        let lines = text.lines().enumerate().map(|(row, line)| {
            let (id, rest) = line.split_once(',').unwrap();
            let constants = (0..constants).map(|at| match row {
                0 => format!("a_constant_{at:02},"),
                _ => "1,".to_owned(),
            });
            format!("{id},{}{rest}\n", constants.collect::<String>())
        });
        std::fs::write(&file, lines.collect::<String>()).unwrap();
        // No other table can say that this is the same shop.
        std::fs::remove_file(data.join("customers.csv")).unwrap();
        data
    };
    let (first, receipt) = discovered(&project, &wide(31), &mock);
    assert_eq!(receipt["certification"]["look"], 1);
    assert_eq!(receipt["m_run"], 1);
    let output = run(&mut discover(&project, &wide(32), &mock));
    assert_eq!(code(&output), 0, "{}", said(&output));
    assert!(
        said(&output).contains("(prior M on this Vault: 1, look 2)"),
        "{}",
        said(&output)
    );
    assert!(first.exists());

    assert_eq!(links(&project), vec![("same_rows".to_owned(), 3); 2]);
}

/// Why the ledger has joined two lineages, and by which version of the comparison. One row per
/// direction.
fn links(project: &Path) -> Vec<(String, i64)> {
    let ledger = format!("sqlite://{}", project.join("vault-ledger.db").display());
    reader().block_on(async {
        let mut db = sqlx::SqliteConnection::connect(&ledger).await.unwrap();
        let sql = "SELECT verdict, version FROM population_links";
        let links: Vec<(String, i64)> = sqlx::query_as(sql).fetch_all(&mut db).await.unwrap();
        db.close().await.unwrap();
        links
    })
}

/// `11f` round 3, H-2: 100,000 orders whose attributes are nearly always the same get another file
/// name and a constant column. Nobody can show that the rows are the same, and the new name must not
/// decide that they are others. Other orders under that name start at zero.
#[test]
fn h2_a_renamed_sparse_table_with_a_constant_more_keeps_m_and_the_looks() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let project = dir.path().join("p");
    let sparse = |place: &str, table: &str, ids: std::ops::Range<usize>, version: bool| {
        let data = dir.path().join(place);
        std::fs::create_dir_all(&data).unwrap();
        let (name, value) = if version {
            (",version", ",1")
        } else {
            ("", "")
        };
        let mut csv = format!("order_id,region,channel,refunded{name}\n");
        for (row, id) in ids.enumerate() {
            let row = row + 1;
            let app = row % 75 == 0;
            let refunded = row % if app { 4 * 75 } else { 59 } == 0;
            let east = row % 101 == 0 || (app && row / 75 % 9 == 0);
            csv.push_str(&format!(
                "{id},{},{},{}{value}\n",
                if east { "east" } else { "west" },
                if app { "app" } else { "web" },
                u8::from(refunded)
            ));
        }
        std::fs::write(data.join(format!("{table}.csv")), csv).unwrap();
        data
    };
    let account = |receipt: &Value| {
        let certification = &receipt["certification"];
        ["m_prior", "look", "alpha_look"].map(|name| certification[name].as_f64().unwrap())
    };
    let (_, receipt) = discovered(&project, &sparse("old", "orders", 1..100_001, false), &mock);
    assert_eq!(
        (account(&receipt), &receipt["m_run"]),
        ([0.0, 1.0, 0.025], &json!(1))
    );
    let (_, receipt) = discovered(&project, &sparse("new", "exports", 1..100_001, true), &mock);
    assert_eq!(account(&receipt), [1.0, 2.0, 0.0125]);
    let joined = vec![("not_excluded".to_owned(), 3); 2];
    assert_eq!(links(&project), joined);

    let others = sparse("others", "exports", 700_001..706_001, false);
    let elsewhere = dir.path().join("q");
    let (_, receipt) = discovered(
        &elsewhere,
        &sparse("again", "orders", 1..6_001, true),
        &mock,
    );
    assert_eq!(account(&receipt), [0.0, 1.0, 0.025]);
    let (_, receipt) = discovered(&elsewhere, &others, &mock);
    assert_eq!(account(&receipt), [0.0, 1.0, 0.025]);
    assert_eq!(links(&elsewhere), []);
}

/// `11f` round 4, H-2: renaming both file and key column while adding a duplicate row and constant
/// column still preserves prior M and charged looks.
#[test]
fn h2_a_renamed_repeated_key_keeps_m_and_the_looks() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let project = dir.path().join("p");
    let sparse = |place: &str, table: &str, ids: std::ops::Range<usize>, version: bool| {
        let data = dir.path().join(place);
        std::fs::create_dir_all(&data).unwrap();
        let (name, value) = if version {
            (",version", ",1")
        } else {
            ("", "")
        };
        let mut csv = format!("order_id,region,channel,refunded{name}\n");
        for (row, id) in ids.enumerate() {
            let row = row + 1;
            let app = row % 75 == 0;
            let refunded = row % if app { 4 * 75 } else { 59 } == 0;
            let east = row % 101 == 0 || (app && row / 75 % 9 == 0);
            csv.push_str(&format!(
                "{id},{},{},{}{value}\n",
                if east { "east" } else { "west" },
                if app { "app" } else { "web" },
                u8::from(refunded)
            ));
        }
        std::fs::write(data.join(format!("{table}.csv")), csv).unwrap();
        data
    };
    let account = |receipt: &Value| {
        let certification = &receipt["certification"];
        ["m_prior", "look", "alpha_look"].map(|name| certification[name].as_f64().unwrap())
    };
    let (_, receipt) = discovered(&project, &sparse("old", "orders", 1..100_001, false), &mock);
    assert_eq!(
        (account(&receipt), &receipt["m_run"]),
        ([0.0, 1.0, 0.025], &json!(1))
    );
    // Retain every row, repeat the final row, rename the file and key column, and add a constant.
    let new = sparse("new", "exports", 1..100_001, true);
    let path = new.join("exports.csv");
    let mut csv = std::fs::read_to_string(&path)
        .unwrap()
        .replacen("order_id,", "purchase_id,", 1);
    let last = csv.lines().next_back().unwrap().to_owned();
    csv.push_str(&last);
    csv.push('\n');
    std::fs::write(&path, csv).unwrap();
    let (_, receipt) = discovered(&project, &new, &mock);
    assert_eq!(account(&receipt), [1.0, 2.0, 0.0125]);
    let joined = vec![("not_excluded".to_owned(), 3); 2];
    assert_eq!(links(&project), joined);

    // `11f` round 5, H-2: a new surrogate can reuse the original key name while all original IDs
    // survive under `purchase_id`.
    let rows = std::fs::read_to_string(&path).unwrap();
    for surrogate in ["batch_id", "order_id"] {
        let project = dir.path().join(surrogate);
        let (_, first) = discovered(&project, &dir.path().join("old"), &mock);
        assert_eq!(account(&first), [0.0, 1.0, 0.025]);
        let mut lines = rows.lines();
        let mut export = format!("{},{surrogate}\n", lines.next().unwrap());
        for (at, row) in lines.enumerate() {
            export.push_str(&format!("{row},{}\n", 700_001 + at));
        }
        std::fs::write(&path, export).unwrap();
        let (_, second) = discovered(&project, &new, &mock);
        assert_eq!(account(&second), [1.0, 2.0, 0.0125], "{surrogate}");
        assert_eq!(links(&project), joined);
    }
}

fn reader() -> tokio::runtime::Runtime {
    let mut runtime = tokio::runtime::Builder::new_current_thread();
    runtime.enable_all().build().unwrap()
}

/// H-3: a remote model without a known price is refused before a key is read or a file is opened,
/// with and without a cap.
#[test]
fn h3_an_unpriced_remote_model_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (project, data) = (dir.path().join("p"), dir.path().join("data"));
    write_data(&data, 1);
    let start = |flags: &str| {
        let output = run(localrsi(&project)
            .args(["--allow-egress", "transcripts", "discover"])
            .arg(&data)
            .args(["--model", "some/unlisted-model"])
            .args(flags.split(' ')));
        (code(&output), said(&output))
    };
    let custom = "--provider custom --endpoint http://127.0.0.1:9";
    for provider in ["--provider together", "--provider openai", custom] {
        for cap in ["", " --max-dollars 5"] {
            let (exit, text) = start(&format!("{provider}{cap}"));
            assert_eq!(exit, 2, "{provider}{cap}: {text}");
            assert!(text.contains("is not known"), "{provider}{cap}: {text}");
        }
        // With a price, the cap is the next thing that is missing.
        let priced = format!("{provider} --price-in 0.5 --price-out 1.5");
        let (exit, text) = start(&priced);
        assert_eq!(exit, 2, "{text}");
        assert!(text.contains("needs `--max-dollars`"), "{text}");
    }
    let (exit, text) = start("--provider together --max-dollars 5 --price-in 0.5");
    assert_eq!(exit, 2, "one price is half a price: {text}");
    assert!(!project.join("runs").exists(), "nothing was started");
}

/// A discovery with a remote provider that has a price.
fn priced(project: &Path, data: &Path, mock: &Mock) -> Command {
    let mut command = localrsi(project);
    command
        .args(["--allow-egress", "transcripts", "discover"])
        .arg(data)
        .args(["--model", "mock-model", "--provider", "custom"])
        .arg("--endpoint")
        .arg(format!("http://{}", mock.addr))
        .args("--price-in 0.5 --price-out 1.5 --max-dollars 5".split(' '))
        .args("--trajectories 4 --split entity --accept-split --max-hours 0.05".split(' '));
    command
}

fn only_run(project: &Path) -> PathBuf {
    let mut runs = std::fs::read_dir(project.join("runs")).unwrap();
    let run = runs.next().unwrap().unwrap().path();
    assert!(runs.next().is_none(), "one run");
    run
}

/// H-4: the run store and the receipt hold what the provider billed, and a replay, which calls
/// nobody, comes to the same amount.
#[test]
fn h4_the_receipt_has_what_the_provider_billed() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, data) = (dir.path().join("p"), dir.path().join("data"));
    write_data(&data, 1);
    let output = run(&mut priced(&project, &data, &mock));
    assert_eq!(code(&output), 0, "{}", said(&output));
    let run_dir = only_run(&project);
    let receipt = |dir: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(dir.join("receipt.json")).unwrap()).unwrap()
    };
    let billed = (mock.turns() as f64 * COST * 1e6).round() as u64;
    assert!(billed > 0);
    let spend = receipt(&run_dir)["spend"].as_u64().unwrap();
    assert_eq!(spend, billed, "{} answers", mock.turns());

    let id = run_dir.file_name().unwrap();
    let replay = run(localrsi(&project).args(["discover", "--replay"]).arg(id));
    assert_eq!(code(&replay), 0, "{}", said(&replay));
    let scratch = project.join("replays").join(id).join("runs").join(id);
    assert_eq!(receipt(&scratch)["spend"].as_u64(), Some(billed));
}

/// `11f`, H-4a: a model that Ollama only passes on to a service, with a price and a budget of one
/// micro-dollar. The server used to get ten completions that no budget and no receipt knew about.
#[test]
fn h4_a_hosted_model_is_asked_nothing_that_the_budget_cannot_pay() {
    let dir = tempfile::tempdir().unwrap();
    let (project, data) = (dir.path().join("p"), dir.path().join("data"));
    write_data(&data, 1);
    for (provider, model) in [
        // As it is found on this machine, and as somebody names it.
        ("local", "mock-model:cloud"),
        ("custom", "mock-model:cloud"),
        // A price says that it is billed, wherever it runs.
        ("local", "mock-model"),
    ] {
        let mock = Mock::serving(model, "library");
        let project = project.join(provider).join(model.replace(':', "-"));
        let output = run(localrsi(&project)
            .args(["--allow-egress", "transcripts", "discover"])
            .arg(&data)
            .args(["--model", model, "--provider", provider, "--endpoint"])
            .arg(format!("http://{}", mock.addr))
            .args("--price-in 0.5 --price-out 1.5 --max-dollars 0.000001".split(' '))
            .args("--trajectories 4 --split entity --accept-split --max-hours 0.05".split(' ')));
        let asked = mock.turns();
        assert_eq!(asked, 0, "{provider} {model}: {}", said(&output));
        let receipt = std::fs::read(only_run(&project).join("receipt.json")).unwrap();
        let receipt: Value = serde_json::from_slice(&receipt).unwrap();
        assert_eq!(receipt["spend"], 0, "{provider} {model}");
    }
}

/// `11f`, H-4: the first try of every turn is lost, and the process is killed during a second one.
/// No turn has ended, so only the entries of the tries know what the provider may bill, and the
/// same command counts all of them against the cap.
#[test]
fn h4_a_killed_process_leaves_no_try_unpaid() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, data) = (dir.path().join("p"), dir.path().join("data"));
    write_data(&data, 1);
    let outage = &mock.counts.outage;
    outage.breaks.store(4, Ordering::SeqCst);
    outage.on.store(true, Ordering::SeqCst);
    let mut process = priced(&project, &data, &mock)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(120);
    while outage.hanging.load(Ordering::SeqCst) == 0 {
        let ended = process.try_wait().unwrap();
        assert!(ended.is_none() && Instant::now() < deadline, "{ended:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
    process.kill().unwrap();
    process.wait().unwrap();
    outage.on.store(false, Ordering::SeqCst);

    let run_dir = only_run(&project);
    let state = format!("sqlite://{}", run_dir.join("state.db").display());
    let steps: Vec<(i64, i64, i64)> = reader().block_on(async {
        let mut db = sqlx::SqliteConnection::connect(&state).await.unwrap();
        let steps = "SELECT s.reserved_spend, COUNT(*), \
                            SUM(COALESCE(a.billed_micro_usd, a.reserved_micro_usd)) \
                     FROM steps AS s JOIN step_attempts AS a USING (step_id) \
                     WHERE s.state = 'started' GROUP BY s.step_id";
        let steps = sqlx::query_as(steps).fetch_all(&mut db).await.unwrap();
        db.close().await.unwrap();
        steps
    });
    let tries: i64 = steps.iter().map(|(_, tries, _)| tries).sum();
    assert!(steps.len() == 4 && tries >= 5, "{steps:?}");
    // What a restart would know without them.
    let known: i64 = steps.iter().map(|(reserved, ..)| reserved).sum();
    let lost: i64 = steps.iter().map(|(one, _, all)| one.max(all)).sum();
    assert!(lost > known, "{steps:?}");

    let answers = mock.turns();
    let output = run(&mut priced(&project, &data, &mock));
    assert_eq!(code(&output), 0, "{}", said(&output));
    assert_eq!(only_run(&project), run_dir, "the same run");
    let receipt = std::fs::read(run_dir.join("receipt.json")).unwrap();
    let receipt: Value = serde_json::from_slice(&receipt).unwrap();
    let billed = ((mock.turns() - answers) as f64 * COST * 1e6).round() as i64;
    assert!(billed > 0);
    assert_eq!(receipt["spend"].as_i64(), Some(lost + billed), "{steps:?}");
}
