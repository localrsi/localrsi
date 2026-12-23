//! Regressions of the independent audit (`11`) on run identity, the vault ledger, spending and
//! file modes: H-1, H-2, H-3, M-1 and M-3. Offline: the model is a loopback mock of a llama.cpp
//! server.

use std::{
    net::SocketAddr,
    os::unix::fs::PermissionsExt as _,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    Json, Router,
    extract::State,
    http::header,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};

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

/// Answers every Scout with one claim and every Skeptic with no objection. Counts its answers.
struct Mock {
    addr: SocketAddr,
    turns: Arc<AtomicU64>,
    _runtime: tokio::runtime::Runtime,
}

impl Mock {
    fn start() -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let turns = Arc::new(AtomicU64::new(0));
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({"object": "list", "data": [
                        {"id": "mock-model", "object": "model", "owned_by": "llamacpp"}]}))
                }),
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
            .with_state(turns.clone());
        let listener = runtime
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        runtime.spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            addr,
            turns,
            _runtime: runtime,
        }
    }

    fn turns(&self) -> u64 {
        self.turns.load(Ordering::Relaxed)
    }
}

async fn chat(State(turns): State<Arc<AtomicU64>>, Json(body): Json<Value>) -> Response {
    turns.fetch_add(1, Ordering::Relaxed);
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let system = messages[0]["content"].as_str().unwrap_or_default();
    let first = !messages.iter().any(|m| m["role"] == "assistant");
    let text = if system.contains("You are one of many analysts") && first {
        CLAIM.to_owned()
    } else if system.contains("You examine one claim") || system.contains("You are one of many") {
        json!({"action": "answer", "summary": "no flaw found"}).to_string()
    } else if body.get("response_format").is_some() {
        r#"{"probe_ok": true}"#.to_owned()
    } else {
        "one two three four five six seven eight nine ten".to_owned()
    };
    let usage = json!({"prompt_tokens": 500, "completion_tokens": 50});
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

/// App orders are refunded more often than web orders. `salt` changes the rows, not the columns.
fn write_data(dir: &Path, salt: u64) {
    std::fs::create_dir_all(dir).unwrap();
    let mut customers = String::from("customer_id,region\n");
    for c in 1..=1000 {
        customers.push_str(&format!("{c},{}\n", ["north", "south", "east"][c % 3]));
    }
    std::fs::write(dir.join("customers.csv"), customers).unwrap();
    let mut state = salt;
    let mut draw = move |n: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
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
