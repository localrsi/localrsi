//! End-to-end journeys of the binary, fully offline. The model is a loopback mock of a llama.cpp
//! server (OpenAI-compatible JSON and SSE, `/props`, `/lora-adapters`, `/health`). `LOCALRSI_BIN`
//! selects another build of it, such as the stripped release binary.

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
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

#[path = "../src/bench/canonical.rs"]
#[allow(dead_code)]
mod canonical;

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn localrsi(project: &Path) -> Command {
    let binary = std::env::var_os("LOCALRSI_BIN");
    let mut command = Command::new(binary.unwrap_or_else(|| env!("CARGO_BIN_EXE_localrsi").into()));
    command
        .arg("--project")
        .arg(project)
        .env("LOCALRSI_WORKERS", repo("workers"))
        .env("LOCALRSI_TEMPLATES", repo("templates"))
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

/// Milliseconds every Skeptic answer waits, so a test can interrupt a run in `Challenge`.
type Delay = Arc<AtomicU64>;

struct Mock {
    addr: SocketAddr,
    delay: Delay,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Mock {
    fn start() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let delay: Delay = Arc::new(AtomicU64::new(0));
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let state = delay.clone();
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
                    .with_state(state);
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
            delay,
            stop: Some(stop),
            thread: Some(thread),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn shut_down(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.shut_down();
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

async fn chat(State(delay): State<Delay>, Json(body): Json<Value>) -> Response {
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let system = messages
        .first()
        .filter(|m| m["role"] == "system")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("")
        .to_owned();
    let assistants = messages.iter().filter(|m| m["role"] == "assistant").count();
    let text = if system.contains("You examine one claim") {
        tokio::time::sleep(Duration::from_millis(delay.load(Ordering::Relaxed))).await;
        json!({"action": "answer", "summary": "no flaw found"}).to_string()
    } else if system.contains("You are one of many analysts") {
        if assistants == 0 {
            CLAIM.to_owned()
        } else {
            json!({"action": "answer", "summary": "done"}).to_string()
        }
    } else if body.get("response_format").is_some() {
        r#"{"probe_ok": true}"#.to_owned()
    } else {
        "one two three four five six seven eight nine ten".to_owned()
    };
    let usage = json!({
        "prompt_tokens": serde_json::to_string(&messages).unwrap_or_default().len() / 4,
        "completion_tokens": (text.len() / 4).max(1),
    });
    if body["stream"].as_bool() == Some(true) {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::new();
        for chunk in chars.chunks(16) {
            let delta: String = chunk.iter().collect();
            out.push_str(&format!(
                "data: {}\n\n",
                json!({"choices": [{"index": 0, "delta": {"content": delta}}]})
            ));
        }
        out.push_str(&format!(
            "data: {}\n\n",
            json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        ));
        out.push_str(&format!(
            "data: {}\n\n",
            json!({"choices": [], "usage": usage, "timings": {"cache_n": 0}})
        ));
        out.push_str("data: [DONE]\n\n");
        ([(header::CONTENT_TYPE, "text/event-stream")], out).into_response()
    } else {
        let logprobs = (body["logprobs"].as_bool() == Some(true)).then(|| {
            json!({"content": (0..10).map(|i| json!({"id": i, "token": "x", "logprob": -0.25, "top_logprobs": []})).collect::<Vec<_>>()})
        });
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

/// Two tables: customers with an e-mail column (PII) and orders where app orders are refunded
/// more often than web orders.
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

fn discover(project: &Path, data: &Path, mock: &Mock) -> Command {
    let mut command = localrsi(project);
    command
        .arg("discover")
        .arg(data)
        .args(["--model", "mock-model", "--endpoint"])
        .arg(mock.endpoint())
        .args([
            "--trajectories",
            "4",
            "--split",
            "entity",
            "--accept-split",
            "--max-hours",
            "0.05",
        ]);
    command
}

fn run_of(output: &Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .find_map(|line| line.strip_prefix("Run "))
        .map(|rest| rest.trim().to_owned())
        .unwrap_or_else(|| panic!("no run ID in: {}", said(output)))
}

/// A project with one finished discovery. Returns the run ID.
fn discovered(dir: &Path, mock: &Mock) -> (PathBuf, String) {
    let (project, data) = (dir.join("project"), dir.join("data"));
    write_data(&data);
    let output = run(&mut discover(&project, &data, mock));
    assert_eq!(code(&output), 0, "{}", said(&output));
    (project, run_of(&output))
}

fn vault_tests(project: &Path) -> i64 {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        use sqlx::Connection as _;
        let url = format!(
            "sqlite://{}?mode=ro",
            project.join("vault-ledger.db").display()
        );
        let mut db = sqlx::SqliteConnection::connect(&url).await.unwrap();
        let (count,): (i64,) = sqlx::query_as("SELECT count(*) FROM vault_tests")
            .fetch_one(&mut db)
            .await
            .unwrap();
        count
    })
}

// ---------------------------------------------------------------- journeys

#[test]
fn e2e_probe_json() {
    let dir = tempfile::tempdir().unwrap();
    let output = run(localrsi(&dir.path().join("p")).args(["--json", "probe"]));
    assert_eq!(code(&output), 0, "{}", said(&output));
    let probe: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(probe["schema_version"], 1);
    assert!(probe["hardware"]["ram_bytes"].as_u64().unwrap() > 0);
    assert!(probe["plan"].is_object());
    let table = run(localrsi(&dir.path().join("p")).arg("probe"));
    assert_eq!(code(&table), 0);
    assert!(String::from_utf8_lossy(&table.stdout).contains("Tier"));
}

#[test]
fn e2e_discover_replay_and_resume() {
    let dir = tempfile::tempdir().unwrap();
    let mut mock = Mock::start();
    let (project, run_id) = discovered(dir.path(), &mock);
    let run_dir = project.join("runs").join(&run_id);
    let report = std::fs::read_to_string(run_dir.join("report.md")).unwrap();
    let receipt = std::fs::read_to_string(run_dir.join("receipt.json")).unwrap();
    let transcripts = std::fs::read_to_string(run_dir.join("transcripts.jsonl")).unwrap();
    assert!(report.contains("physical"), "{report}");
    for text in [&report, &receipt, &transcripts] {
        assert!(!text.contains("@example.com"), "PII reached an output");
    }
    let receipt: Value = serde_json::from_str(&receipt).unwrap();
    assert!(receipt["m_run"].as_u64().unwrap() >= 1);
    assert_eq!(receipt["certified"].as_array().unwrap().len(), 1);
    assert!(
        vault_tests(&project) >= 1,
        "M must be charged to vault-ledger.db"
    );

    // FR-096: no model is reachable, and the replay is identical.
    mock.shut_down();
    let replay = run(localrsi(&project).args(["discover", "--replay", &run_id]));
    assert_eq!(code(&replay), 0, "{}", said(&replay));
    let replayed: Value =
        serde_json::from_slice(&std::fs::read(run_dir.join("replay.json")).unwrap()).unwrap();
    assert_eq!(replayed["identical"], true);
    assert_eq!(replayed["model_calls"], 0);

    // CP-164: interrupt a run during `Challenge`, then resume it to the end.
    let mock = Mock::start();
    mock.delay.store(1_500, Ordering::Relaxed);
    let second = dir.path().join("second");
    let mut child: Child = discover(&second, &dir.path().join("data"), &mock)
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = child.stderr.take().unwrap();
    let mut lines = BufReader::new(stderr).lines();
    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        match lines.next() {
            Some(Ok(line)) if line.contains("phase Challenge") => break,
            Some(_) => {}
            None => break,
        }
    }
    let pid = child.id().to_string();
    assert!(
        Command::new("kill")
            .args(["-INT", &pid])
            .status()
            .unwrap()
            .success()
    );
    std::thread::spawn(move || lines.for_each(drop));
    let _ = child.wait().unwrap();
    let interrupted = std::fs::read_dir(second.join("runs"))
        .unwrap()
        .flatten()
        .find(|entry| entry.path().join("launch.json").exists())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .unwrap();
    assert_eq!(
        interrupted, run_id,
        "the same configuration names the same run"
    );
    mock.delay.store(0, Ordering::Relaxed);
    let resumed = run(localrsi(&second).args(["discover", "--resume", &interrupted]));
    assert_eq!(code(&resumed), 0, "{}", said(&resumed));
    let resumed: Value = serde_json::from_slice(
        &std::fs::read(second.join("runs").join(&interrupted).join("receipt.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(resumed["certified"].as_array().unwrap().len(), 1);
}

#[test]
fn e2e_compile_and_zero_token_watch() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start();
    let (project, run_id) = discovered(dir.path(), &mock);
    let program = dir.path().join("f1.yaml");
    let compiled = run(localrsi(&project)
        .args(["compile", &run_id, "--finding", "F-0001", "-o"])
        .arg(&program));
    assert_eq!(code(&compiled), 0, "{}", said(&compiled));
    let check = run(localrsi(&project)
        .arg("compile")
        .arg("--check")
        .arg(&program));
    assert_eq!(code(&check), 0, "{}", said(&check));
    drop(mock);
    // No model is running: the program needs none.
    let once = run(localrsi(&project).arg("watch").arg(&program).arg("--once"));
    assert_eq!(
        code(&once),
        10,
        "the planted rate difference fires: {}",
        said(&once)
    );
    let json = run(localrsi(&project)
        .args(["--json", "watch"])
        .arg(&program)
        .arg("--once"));
    assert_eq!(code(&json), 10);
    let fired: Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(fired["llm_tokens"], 0);
    assert!(!fired["fired"].as_array().unwrap().is_empty());
    let ledger = run(localrsi(&project)
        .arg("watch")
        .arg(&program)
        .arg("--ledger"));
    assert_eq!(code(&ledger), 0, "{}", said(&ledger));
    assert!(said(&ledger).contains("chain intact"));
}

#[test]
fn e2e_specialize_leakage_audit() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(3);
    // Two planted hazards: every patient has four visits (a longitudinal group that a row split
    // would straddle, and no `--group` declares it), and `label_copy` is the target itself.
    let mut csv = String::from("patient_id,age,bmi,label,label_copy\n");
    for patient in 0..150 {
        let age = 20 + rng.next() % 60;
        for _visit in 0..4 {
            let label = u8::from(rng.unit() < 0.3);
            csv.push_str(&format!(
                "{patient},{age},{:.1},{label},{label}\n",
                18.0 + 22.0 * rng.unit()
            ));
        }
    }
    let data = dir.path().join("leaky.csv");
    std::fs::write(&data, csv).unwrap();
    let output = run(localrsi(&dir.path().join("p"))
        .arg("specialize")
        .arg(&data)
        .args(["--target", "label", "--audit-only"]));
    assert_eq!(code(&output), 4, "{}", said(&output));
    let said = said(&output);
    for hazard in [
        "SingleFeatureLeak (label_copy)",
        "RepeatedEntityWithoutGroup (patient_id)",
    ] {
        assert!(said.contains(hazard), "{hazard} is not reported: {said}");
    }
    assert!(!said.contains("(age)") && !said.contains("(bmi)"), "{said}");
}

#[test]
fn e2e_pretrain_research_template() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("p");
    let first = pretrain_receipt(&project, "1");
    let baseline = first["baseline_inner_bpb"].as_f64().unwrap();
    let best = first["best"]["inner_bpb"].as_f64().unwrap();
    assert!(
        best < baseline,
        "BPB {best} must beat the baseline {baseline}"
    );
    let rungs = first["rungs"].as_array().unwrap();
    let first_rung = rungs[0]["best_inner_bpb"].as_f64().unwrap();
    let last_rung = rungs[rungs.len() - 1]["best_inner_bpb"].as_f64().unwrap();
    assert!(
        last_rung < first_rung,
        "BPB decreases over the rungs: {first_rung} -> {last_rung}"
    );
    assert_eq!(first["gate"], "passed", "{first}");
    assert_eq!(first["isolation_level"], "physical");
    assert_eq!(first["llm_tokens"], 0);
    // 11c: the freeze names the resolved backend and the full v2 manifest.
    assert_eq!(first["backend"], "python");
    assert_eq!(first["manifest"]["backend"], "python");
    assert_eq!(first["manifest"]["schema"], "localrsi.pretrain.freeze.v2");
    assert_eq!(first["manifest"]["locks"], first["corpus_lock"]);
    assert_eq!(first["sealed"]["finalists"][0]["certified"], true);
    // 11d and 11e: the replay keeps the last rung's step ceiling, and the correction is the one
    // asked for (BH by default), frozen with its level and applied as frozen.
    assert_eq!(first["schema_version"], 2);
    assert_eq!(first["manifest"]["limits"]["step_milliseconds_max"], 10_000);
    assert_eq!(
        first["manifest"]["test"]["cluster"],
        "content_or_source_group"
    );
    assert_eq!(
        first["manifest"]["multiplicity"],
        serde_json::json!({"method": "bh", "alpha": "0.05"})
    );
    assert_eq!(first["vault"]["correction"], "bh");
    // The core counted the independent Sealed clusters itself, and the worker agreed.
    assert!(first["sealed"]["source_clusters"].as_u64().unwrap() >= 8);
    // Every receipt field the template declares is present.
    for field in [
        "run_id",
        "template",
        "template_version",
        "seed",
        "dataset_hash",
        "split_hash",
        "corpus_lock",
        "code_hash",
        "genome_hash",
        "isolation_level",
        "backend",
        "backend_version",
        "hardware",
        "rung",
        "steps",
        "tokens_seen",
        "wall_seconds",
        "max_step_seconds",
        "peak_memory_bytes",
        "inner_bpb",
        "verdict",
        "reward",
    ] {
        assert!(first.get(field).is_some(), "{field} missing");
    }
    // Rung budgets of the template: 30, 300 and 1200 seconds.
    let walls: Vec<f64> = rungs
        .iter()
        .map(|r| r["wall_seconds"].as_f64().unwrap())
        .collect();
    assert_eq!(walls, [30.0, 300.0, 1200.0]);

    // 11c, High: another training seed must not move a document across the Vault boundary.
    let second = pretrain_receipt(&project, "2");
    assert_eq!(second["corpus_lock"], first["corpus_lock"]);
    assert_eq!(second["split_hash"], first["split_hash"]);
    assert_eq!(second["dataset_hash"], first["dataset_hash"]);
    assert_ne!(second["run_id"], first["run_id"]);
    // The same corpus is the same Vault lineage: the second run is charged the first's tests.
    assert_eq!(second["vault"]["m_prior"], first["vault"]["m_run"]);
    assert_eq!(second["vault"]["look"], 2);

    // `--fwer` freezes Holm, and a freeze with another method is another freeze.
    let output = run(localrsi(&project)
        .env("LOCALRSI_PRETRAIN_BACKEND", "python")
        .args([
            "--seed",
            "3",
            "discover",
            "--template",
            "pretrain-research",
            "--trajectories",
            "9",
            "--fwer",
        ]));
    assert_eq!(code(&output), 0, "{}", said(&output));
    let holm = pretrain_receipt_of(&project, "3");
    assert_eq!(holm["manifest"]["multiplicity"]["method"], "holm");
    assert_eq!(holm["vault"]["correction"], "holm");
}

/// The receipt of a `pretrain-research` run with the Python backend.
fn pretrain_receipt(project: &Path, seed: &str) -> Value {
    let output = run(localrsi(project)
        .env("LOCALRSI_PRETRAIN_BACKEND", "python")
        // A provider key in the parent never reaches the worker (11 M-5); the run still works.
        .env("OPENROUTER_API_KEY", "sk-or-not-a-real-key")
        .args([
            "--seed",
            seed,
            "discover",
            "--template",
            "pretrain-research",
            "--trajectories",
            "9",
        ]));
    assert_eq!(code(&output), 0, "{}", said(&output));
    pretrain_receipt_of(project, seed)
}

/// The one receipt in `project` of the run with `seed`.
fn pretrain_receipt_of(project: &Path, seed: &str) -> Value {
    let run_dirs: Vec<PathBuf> = std::fs::read_dir(project.join("runs"))
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .collect();
    let receipts: Vec<Value> = run_dirs
        .iter()
        .filter_map(|dir| std::fs::read(dir.join("receipt.json")).ok())
        .map(|bytes| serde_json::from_slice(&bytes).unwrap())
        .filter(|receipt: &Value| receipt["seed"] == seed)
        .collect();
    assert_eq!(receipts.len(), 1);
    receipts.into_iter().next().unwrap()
}

/// 11c, section 2: a corpus with a symbolic link is refused (exit 3) before any worker starts.
#[test]
fn e2e_pretrain_research_refuses_a_linked_corpus() {
    let dir = tempfile::tempdir().unwrap();
    let corpus = dir.path().join("corpus");
    std::fs::create_dir_all(corpus.join("prose")).unwrap();
    std::fs::write(corpus.join("prose/a.txt"), b"alpha").unwrap();
    let secret = dir.path().join("outside.txt");
    std::fs::write(&secret, b"not part of the corpus").unwrap();
    std::os::unix::fs::symlink(&secret, corpus.join("prose/link.txt")).unwrap();
    let output = run(localrsi(&dir.path().join("p")).args([
        "discover",
        corpus.to_str().unwrap(),
        "--template",
        "pretrain-research",
    ]));
    assert_eq!(code(&output), 3, "{}", said(&output));
}

fn http(addr: SocketAddr, path: &str, token: Option<&str>) -> u16 {
    try_http(addr, path, token).unwrap()
}

/// The status, 0 for an answer without one, or why there is no connection.
fn try_http(addr: SocketAddr, path: &str, token: Option<&str>) -> std::io::Result<u16> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let auth = token.map_or_else(String::new, |t| format!("Authorization: Bearer {t}\r\n"));
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\n\r\n"
    )?;
    let mut answer = String::new();
    let _ = stream.read_to_string(&mut answer);
    let status = answer.split_whitespace().nth(1);
    Ok(status.and_then(|status| status.parse().ok()).unwrap_or(0))
}

#[test]
fn e2e_serve_bearer_auth() {
    let dir = tempfile::tempdir().unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let token = "e2e-token-0123456789abcdef0123456789abcdef";
    let mut server = localrsi(&dir.path().join("p"))
        .env("LOCALRSI_SERVE_TOKEN", token)
        .args(["serve", "--bind", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    // An open port is not an answer yet, and another process may have taken the port meanwhile.
    while !try_http(port, "/healthz", None).is_ok_and(|status| status == 200) {
        let ended = server.try_wait().unwrap();
        assert!(ended.is_none(), "serve ended: {ended:?}");
        if Instant::now() >= deadline {
            let _ = server.kill();
            panic!("serve did not answer in time");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(http(port, "/api/runs", None), 401);
    assert_eq!(http(port, "/v1/models", None), 401);
    assert_eq!(http(port, "/api/runs", Some("wrong-token")), 401);
    assert_eq!(http(port, "/api/runs", Some(token)), 200);
    let _ = Command::new("kill")
        .args(["-INT", &server.id().to_string()])
        .status();
    let _ = server.wait();
}

fn receipt_in(dir: &Path) -> PathBuf {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|e| e == "json"))
        .unwrap()
}

fn reseal(receipt: &mut Value) {
    receipt["receipt_id"] = json!("");
    let mut copy = receipt.clone();
    copy.as_object_mut().unwrap().remove("receipt_id");
    let text = canonical::canonical(&copy).unwrap();
    receipt["receipt_id"] = json!(format!("blake3:{}", blake3::hash(text.as_bytes()).to_hex()));
}

#[test]
fn e2e_bench_systems_b1_verify_gate() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("p");
    let systems = run(localrsi(&project).args(["bench", "systems", "--profile", "dev"]));
    // A debug build may miss a throughput gate; the receipt must still be complete.
    assert!(matches!(code(&systems), 0 | 7), "{}", said(&systems));
    let path = receipt_in(&project.join("bench/receipts/b4"));
    let verified = run(localrsi(&project).args(["bench", "verify"]).arg(&path));
    assert_eq!(code(&verified), 0, "{}", said(&verified));

    let b1 = run(localrsi(&project).args(["bench", "b1", "--profile", "smoke"]));
    assert_eq!(code(&b1), 0, "{}", said(&b1));
    let b1_receipt = receipt_in(&project.join("bench/receipts/b1"));
    let b1_value: Value = serde_json::from_slice(&std::fs::read(&b1_receipt).unwrap()).unwrap();
    let replay = b1_value["gates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["gate_id"] == "G-B1-08")
        .unwrap();
    assert_eq!(replay["verdict"], "pass");
    let verified = run(localrsi(&project)
        .args(["bench", "verify"])
        .arg(&b1_receipt));
    assert_eq!(code(&verified), 0, "{}", said(&verified));

    // A raw trial changed after the fact: the hash breaks (8), and a resealed one mismatches (7).
    let mut tampered: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let trial = tampered["raw_trials"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|t| t["unit"].as_str().is_some_and(|u| u.starts_with("sys2/")))
        .unwrap();
    // The cold-start p95 that G-B4-03 reads.
    trial["values"]["p95_ms"] = json!(1.0e6);
    let broken = dir.path().join("broken.json");
    std::fs::write(&broken, serde_json::to_vec_pretty(&tampered).unwrap()).unwrap();
    let invalid = run(localrsi(&project).args(["bench", "verify"]).arg(&broken));
    assert_eq!(code(&invalid), 8, "{}", said(&invalid));
    reseal(&mut tampered);
    std::fs::write(&broken, serde_json::to_vec_pretty(&tampered).unwrap()).unwrap();
    let mismatch = run(localrsi(&project).args(["bench", "verify"]).arg(&broken));
    assert_eq!(code(&mismatch), 7, "{}", said(&mismatch));

    // The release gate: nothing there is NO-GO 8; a failing receipt is NO-GO 7.
    let bench = dir.path().join("benchmarks");
    std::fs::create_dir_all(&bench).unwrap();
    let missing = run(localrsi(&project).env("LOCALRSI_BENCH_DIR", &bench).args([
        "bench",
        "gate",
        "--release",
        "v0.1.0",
    ]));
    assert_eq!(code(&missing), 8, "{}", said(&missing));
    std::fs::write(bench.join("PREREG.toml"), "waive_g_b5b_01 = true\n").unwrap();
    let receipts = bench.join("receipts/b4");
    std::fs::create_dir_all(&receipts).unwrap();
    std::fs::copy(&broken, receipts.join("1-R-MAC.json")).unwrap();
    let failed = run(localrsi(&project).env("LOCALRSI_BENCH_DIR", &bench).args([
        "bench",
        "gate",
        "--release",
        "v0.1.0",
    ]));
    assert_eq!(code(&failed), 7, "{}", said(&failed));
    assert!(bench.join("GATE.json").exists());
}

#[test]
fn e2e_cloud_egress_refusal_and_dollar_cap() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    write_data(&data);
    let started = Instant::now();
    let refused = run(localrsi(&dir.path().join("p"))
        .arg("discover")
        .arg(&data)
        .args([
            "--provider",
            "openrouter",
            "--model",
            "some/model",
            "--api-key-env",
            "NO_SUCH_KEY_VAR",
        ]));
    assert_eq!(code(&refused), 3, "{}", said(&refused));
    assert!(said(&refused).contains("egress"), "{}", said(&refused));
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "refused before any network"
    );
    assert!(
        !dir.path().join("p/runs").exists(),
        "nothing was read or created"
    );
    let bad_cap = run(localrsi(&dir.path().join("p"))
        .arg("discover")
        .arg(&data)
        .args(["--provider", "openrouter", "--max-dollars", "-1"]));
    assert_eq!(code(&bad_cap), 2, "{}", said(&bad_cap));
}
