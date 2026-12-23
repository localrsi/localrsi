//! A finished run keeps its split: `train --from-runs` and `compile` seal with the split the run
//! was sealed with, and refuse a source that changed since (`11`, C-1). `train --resume` continues
//! a stored job or is refused (`11`, M-4). Fully offline: the model is a loopback mock.

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use axum::{Json, Router, routing::get, routing::post};
use serde_json::{Value, json};

fn localrsi(project: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_localrsi"));
    let workers = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers");
    command
        .arg("--project")
        .arg(project)
        .env("LOCALRSI_WORKERS", workers)
        .env_remove("LOCALRSI_SERVE_TOKEN")
        .env_remove("LOCALRSI_ENDPOINT")
        .env("RUST_LOG", "warn");
    command
}

fn run(command: &mut Command) -> Output {
    command.output().expect("the binary runs")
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

// ---------------------------------------------------------------- mock llama.cpp

const CLAIM: &str = r#"{"action": "claim", "claim": {"statement": "Orders placed in the app are refunded more often than web orders", "table": "orders", "measure": "refunded", "features": ["channel"], "sql": "SELECT CASE WHEN channel = 'app' THEN 'a' ELSE 'b' END AS grp, count(*) AS n, sum(refunded) AS successes FROM orders GROUP BY 1", "test": "two_proportion_z", "direction": "two_sided"}}"#;

struct Mock {
    addr: SocketAddr,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Mock {
    fn start() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                let app = Router::new()
                    .route("/v1/models", get(models))
                    .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
                    .route("/props", get(props))
                    .route("/lora-adapters", get(|| async { Json(json!([])) }))
                    .route("/v1/chat/completions", post(chat))
                    .route("/apply-template", post(template))
                    .route("/tokenize", post(tokenize))
                    .route("/detokenize", post(detokenize));
                axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = stopped.await;
                    })
                    .await
                    .unwrap();
            });
        });
        Self {
            addr,
            stop: Some(stop),
            thread: Some(thread),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

async fn models() -> Json<Value> {
    Json(
        json!({"object": "list", "data": [{"id": "mock-model", "object": "model", "owned_by": "llamacpp"}]}),
    )
}

async fn props() -> Json<Value> {
    Json(json!({"total_slots": 4, "default_generation_settings": {"n_ctx": 8192}}))
}

/// One token per character, in every endpoint and in the log-probabilities.
fn tokens(text: &str) -> Vec<u32> {
    text.chars().map(u32::from).collect()
}

async fn template(Json(body): Json<Value>) -> Json<Value> {
    Json(json!({"prompt": body["messages"].to_string()}))
}

async fn tokenize(Json(body): Json<Value>) -> Json<Value> {
    Json(json!({"tokens": tokens(body["content"].as_str().unwrap_or_default())}))
}

async fn detokenize(Json(body): Json<Value>) -> Json<Value> {
    let ids = body["tokens"].as_array().into_iter().flatten();
    let text: String = ids
        .filter_map(|id| char::from_u32(u32::try_from(id.as_u64()?).ok()?))
        .collect();
    Json(json!({"content": text}))
}

async fn chat(Json(body): Json<Value>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let system = messages
        .first()
        .filter(|m| m["role"] == "system")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("")
        .to_owned();
    let assistants = messages.iter().filter(|m| m["role"] == "assistant").count();
    let text = if system.contains("You examine one claim") {
        json!({"action": "answer", "summary": "no flaw found"}).to_string()
    } else if system.contains("You are one of many analysts") {
        if assistants == 0 {
            CLAIM.to_owned()
        } else {
            json!({"action": "answer", "summary": "done"}).to_string()
        }
    } else if system.contains(r#"{"action":"abstain"}"#) {
        json!({"action": "abstain"}).to_string()
    } else if body.get("response_format").is_some() {
        r#"{"probe_ok": true}"#.to_owned()
    } else {
        "one two three four five six seven eight nine ten".to_owned()
    };
    let usage = json!({"prompt_tokens": 100, "completion_tokens": (text.len() / 4).max(1)});
    let logprobs = (body["logprobs"].as_bool() == Some(true)).then(|| {
        let entry = |id: u32| json!({"id": id, "token": "x", "logprob": -0.25, "top_logprobs": []});
        json!({"content": tokens(&text).into_iter().map(entry).collect::<Vec<_>>()})
    });
    if body["stream"].as_bool() == Some(true) {
        let mut out = format!(
            "data: {}\n\n",
            json!({"choices": [{"index": 0, "delta": {"content": text}, "logprobs": logprobs}]})
        );
        out.push_str(&format!(
            "data: {}\n\n",
            json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        ));
        out.push_str(&format!(
            "data: {}\n\n",
            json!({"choices": [], "usage": usage, "timings": {"cache_n": 0}})
        ));
        out.push_str("data: [DONE]\n\n");
        (
            [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
            out,
        )
            .into_response()
    } else {
        Json(json!({
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}, "logprobs": logprobs}],
            "usage": usage,
            "timings": {"cache_n": 0},
        }))
        .into_response()
    }
}

// ---------------------------------------------------------------- data

/// SplitMix64: the same data on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Customers and orders where app orders are refunded more often than web orders.
fn write_data(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let mut customers = String::from("customer_id,region,segment,email\n");
    let regions = ["north", "south", "east", "west"];
    for c in 1..=2000 {
        customers.push_str(&format!(
            "{c},{},{},user{c}@example.com\n",
            regions[c % 4],
            ["retail", "pro"][c % 2]
        ));
    }
    std::fs::write(dir.join("customers.csv"), customers).unwrap();
    let mut rng = Rng(7);
    let mut orders = String::from("order_id,customer_id,event_ts,channel,amount,refunded\n");
    for o in 1..=4000u64 {
        let c = 1 + rng.next() % 2000;
        let app = rng.unit() < 0.3;
        let day = 1 + (o * 180) / 4001;
        let (m, d) = (1 + (day - 1) / 30, 1 + (day - 1) % 28);
        let p = if app { 0.30 } else { 0.08 };
        let refunded = u8::from(rng.unit() < p);
        orders.push_str(&format!(
            "{o},{c},2026-{m:02}-{d:02}T12:00:00Z,{},{}.00,{refunded}\n",
            if app { "app" } else { "web" },
            10 + rng.next() % 490
        ));
    }
    std::fs::write(dir.join("orders.csv"), orders).unwrap();
}

/// A project with one finished discovery under an entity split. Returns the run ID.
fn discovered(dir: &Path, mock: &Mock) -> (PathBuf, PathBuf, String) {
    let (project, data) = (dir.join("project"), dir.join("data"));
    write_data(&data);
    let output = run(localrsi(&project)
        .arg("discover")
        .arg(&data)
        .args(["--model", "mock-model", "--endpoint"])
        .arg(mock.endpoint())
        .args(["--trajectories", "4", "--split", "entity"])
        .args(["--accept-split", "--max-hours", "0.05"]));
    assert_eq!(code(&output), 0, "{}", said(&output));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let run_id = stdout
        .lines()
        .find_map(|line| line.strip_prefix("Run "))
        .map(|rest| rest.trim().to_owned())
        .unwrap_or_else(|| panic!("no run ID in: {}", said(&output)));
    (project, data, run_id)
}

fn train_from(project: &Path, run_id: &str, mock: &Mock) -> Output {
    run(localrsi(project)
        .args(["train", "--from-runs", run_id, "--tier", "0"])
        .args(["--model", "mock-model", "--endpoint"])
        .arg(mock.endpoint()))
}

/// The bytes of every file under `dir`, by path.
fn files_of(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_owned()];
    while let Some(next) = stack.pop() {
        for entry in std::fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.push((path, bytes));
            }
        }
    }
    out.sort();
    out
}

// ---------------------------------------------------------------- tests

/// C-1: after the source changes, `train --from-runs` and `compile` are refused with the policy
/// exit before anything is sealed, and the run's partition files stay as they were.
#[test]
fn c1_a_changed_source_is_refused_by_train_and_compile() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, data, run_id) = discovered(dir.path(), &mock);
    let run_dir = project.join("runs").join(&run_id);
    let stored: Value =
        serde_json::from_slice(&std::fs::read(run_dir.join("split.json")).unwrap()).unwrap();
    assert_eq!(stored["schema_version"], 1);
    let partitions = files_of(&run_dir.join("partitions"));

    // The same data: the split check passes and prompt evolution, which needs no weights, ends.
    let same = train_from(&project, &run_id, &mock);
    assert_eq!(code(&same), 0, "{}", said(&same));
    assert_eq!(files_of(&run_dir.join("partitions")), partitions);

    // One more order: another dataset, so another entity salt and another 60/40 assignment.
    let orders = data.join("orders.csv");
    let mut text = std::fs::read_to_string(&orders).unwrap();
    text.push_str("4001,17,2026-06-20T12:00:00Z,web,99.00,0\n");
    std::fs::write(&orders, text).unwrap();

    let trained = train_from(&project, &run_id, &mock);
    assert_eq!(code(&trained), 3, "{}", said(&trained));
    assert!(
        said(&trained).contains("no longer gives the split"),
        "{}",
        said(&trained)
    );
    let program = dir.path().join("f1.yaml");
    let compiled = run(localrsi(&project)
        .args(["compile", &run_id, "--finding", "F-0001", "-o"])
        .arg(&program));
    assert_eq!(code(&compiled), 3, "{}", said(&compiled));
    assert!(
        said(&compiled).contains("no longer gives the split"),
        "{}",
        said(&compiled)
    );
    assert!(!program.exists());
    assert_eq!(files_of(&run_dir.join("partitions")), partitions);
}

/// C-1: `compile` of an unchanged run seals with the stored split and reuses its files.
#[test]
fn c1_an_unchanged_run_compiles_from_its_own_files() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, _, run_id) = discovered(dir.path(), &mock);
    let run_dir = project.join("runs").join(&run_id);
    let manifest = std::fs::read(run_dir.join("partitions/manifest.json")).unwrap();
    let program = dir.path().join("f1.yaml");
    let compiled = run(localrsi(&project)
        .args(["compile", &run_id, "--finding", "F-0001", "-o"])
        .arg(&program));
    assert_eq!(code(&compiled), 0, "{}", said(&compiled));
    assert_eq!(
        std::fs::read(run_dir.join("partitions/manifest.json")).unwrap(),
        manifest
    );
}

/// M-4: `--resume` continues a stored training job, so an ID that is none is refused.
#[test]
fn m4_resume_needs_a_stored_training_run() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, _, run_id) = discovered(dir.path(), &mock);
    let absent = "0".repeat(32);
    let output = run(localrsi(&project).args(["train", "--resume", &absent]));
    assert_eq!(code(&output), 2, "{}", said(&output));
    assert!(
        said(&output).contains("no training run"),
        "{}",
        said(&output)
    );
    let output = run(localrsi(&project).args(["train", "--resume", &run_id]));
    assert_eq!(code(&output), 2, "{}", said(&output));
    assert!(
        said(&output).contains("not a training run"),
        "{}",
        said(&output)
    );
}

/// M-4: prompt evolution changes no weights, so it needs none on this machine. The command
/// trains from a finished discovery to its receipt, `--resume` finds the job complete, and
/// continues it when the receipt was not written yet.
#[test]
fn m4_tier_0_trains_and_resumes_without_local_weights() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, _, run_id) = discovered(dir.path(), &mock);
    let trained = train_from(&project, &run_id, &mock);
    assert_eq!(code(&trained), 0, "{}", said(&trained));
    assert!(!project.join("models").exists());
    let text = said(&trained);
    let job = text
        .split("train --resume ")
        .nth(1)
        .and_then(|rest| rest.split('`').next())
        .unwrap_or_else(|| panic!("no training run in: {text}"));
    let receipt = project.join("runs").join(job).join("receipt.json");
    let first = std::fs::read(&receipt).unwrap();

    let again = run(localrsi(&project).args(["train", "--resume", job]));
    assert_eq!(code(&again), 0, "{}", said(&again));
    assert!(said(&again).contains("is complete"), "{}", said(&again));

    std::fs::remove_file(&receipt).unwrap();
    let resumed = run(localrsi(&project).args(["train", "--resume", job]));
    assert_eq!(code(&resumed), 0, "{}", said(&resumed));
    assert_eq!(std::fs::read(&receipt).unwrap(), first, "the same prompts");
}

/// Patients with several visits over 200 days, and no leak.
fn write_visits(file: &Path) {
    let mut rng = Rng(11);
    let mut csv = String::from("patient_id,visit_ts,age,bmi,readmitted\n");
    for patient in 0..200u64 {
        let age = 20 + rng.next() % 60;
        for visit in 0..4u64 {
            let day = (patient + visit * 50) % 200;
            let (m, d) = (1 + day / 28, 1 + day % 28);
            let label = u8::from(rng.unit() < 0.3);
            csv.push_str(&format!(
                "{patient},2026-{m:02}-{d:02}T08:00:00Z,{age},{:.1},{label}\n",
                18.0 + 22.0 * rng.unit()
            ));
        }
    }
    std::fs::write(file, csv).unwrap();
}

/// P2-H1: `--group` splits the Vault by that column. With `--time` beside it both rules hold, and
/// the rows that break one are quarantined. The zero is printed only for a group whose values
/// repeat, as counted on both sides; `--time` alone finds the patients on both sides and blocks.
#[test]
fn p2_h1_specialize_splits_the_vault_by_the_operator_columns() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("visits.csv");
    write_visits(&data);
    let audit = |name: &str, flags: &[&str]| {
        let output = run(localrsi(&dir.path().join(name))
            .arg("specialize")
            .arg(&data)
            .args(["--target", "readmitted", "--audit-only"])
            .args(flags));
        (code(&output), said(&output))
    };
    const ZERO: &str = "0 of 200 `patient_id` values, counted on both sides";

    let (exit, text) = audit("group", &["--group", "patient_id"]);
    assert_eq!(exit, 0, "{text}");
    assert!(text.contains(ZERO), "{text}");
    assert!(text.contains(" Vault rows, 0 quarantined"), "{text}");

    let (exit, text) = audit("both", &["--group", "patient_id", "--time", "visit_ts"]);
    assert_eq!(exit, 0, "{text}");
    assert!(text.contains("vault isolation: Physical"), "{text}");
    assert!(text.contains(ZERO), "{text}");
    assert!(!text.contains(" Vault rows, 0 quarantined"), "{text}");

    let (exit, text) = audit("time", &["--time", "visit_ts"]);
    assert_eq!(exit, 4, "{text}");
    assert!(text.contains("no guarantee without --group"), "{text}");
    assert!(
        text.contains("`patient_id` values are on both sides"),
        "{text}"
    );
    assert!(!text.contains("counted on both sides"), "{text}");
    let blocker = "RepeatedEntityWithoutGroup (patient_id)";
    assert_eq!(text.matches(blocker).count(), 1, "{text}");
}
