//! `train` and `train --resume` from a sealed discovery to a receipt, with everything that the
//! command uses except the machine's plan and the trainer process: the real fabric, stores,
//! verifier, router and tokenizer client against a loopback `llama-server` (`11e`, M-4).
#![allow(clippy::unwrap_used, clippy::panic)]

use std::{
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{Json, Router, extract::State, response::IntoResponse, routing::get, routing::post};
use clap::Parser;
use localrsi_specialize::{adapter_hash, training_data};
use localrsi_types::{
    error::{SidecarError, TrainerError},
    hardware::{Accelerator, RdmaStatus, TierAssignment},
    specialize::{PreflightReport, TrainEvent, TrainMetrics, TrainStream, TrainingCheckpoint},
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::*;
use crate::{
    cli::{Cli, Command},
    exit::exit_of,
    weights::tests::{FIXTURE_HASH, write_fixture},
};

const MODEL: &str = "qwen3-4b";
/// What the run says when its trainer process crashed.
const CRASH: &str = "sidecar restart limit reached";

// ---------------------------------------------------------------- llama-server

/// What the model does with a training task.
#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Abstain,
    /// Tests and claims that the channel explains the refunds, and abstains elsewhere.
    Claim,
}

const TESTED: &str = r#"{"action": "test", "sql": "SELECT channel AS grp, count(*) AS n, avg(refunded) AS mean, var_samp(refunded) AS variance FROM purchases GROUP BY channel", "shape": "grouped_moments", "test": {"method": "welch_t"}, "direction": "two_sided"}"#;
const CLAIMED: &str = r#"{"action": "claim", "statement": "The channel explains the refunds"}"#;

/// One token per character, so that every endpoint agrees on the tokens.
fn tokens(text: &str) -> Vec<u32> {
    text.chars().map(u32::from).collect()
}

/// The LoRA file that [`Trainer`] writes at `step`.
fn adapter_file(step: u64, rank: u32) -> Vec<u8> {
    let data = vec![step as u8; 4 * 2 * rank as usize];
    let header = json!({"layers.0.q_proj.lora_a": {
        "dtype": "F32", "shape": [2, rank], "data_offsets": [0, data.len()],
    }})
    .to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    file
}

/// `llama-server` takes adapters only when it starts, so this one was started with those that
/// [`Trainer`] is going to write. A real one cannot be.
async fn adapters() -> Json<Value> {
    let entry = |step: u64| {
        let hash = adapter_hash(&adapter_file(step, 16));
        json!({"id": step - 1, "path": format!("adapters/{hash}/a.gguf"), "scale": 0.0})
    };
    Json((1..=GRPO_STEPS).map(entry).collect())
}

/// `lora` is whether the server was started with adapters.
async fn serve(policy: Policy, lora: bool) -> String {
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "llamacpp"}]})) }),
        )
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/props",
            get(|| async { Json(json!({"total_slots": 4, "default_generation_settings": {"n_ctx": 8192}})) }),
        )
        .route(
            "/lora-adapters",
            get(move || async move { if lora { adapters().await } else { Json(json!([])) } }),
        )
        .route("/v1/chat/completions", post(chat))
        .route("/apply-template", post(template))
        .route(
            "/tokenize",
            post(|Json(body): Json<Value>| async move {
                Json(json!({"tokens": tokens(body["content"].as_str().unwrap())}))
            }),
        )
        .route("/detokenize", post(detokenize))
        .with_state(policy);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    endpoint
}

async fn template(Json(body): Json<Value>) -> Json<Value> {
    let mut prompt = String::new();
    for message in body["messages"].as_array().unwrap() {
        let (role, content) = (&message["role"], &message["content"]);
        prompt.push_str(&format!(
            "<{}>{}\n",
            role.as_str().unwrap(),
            content.as_str().unwrap()
        ));
    }
    Json(json!({"prompt": prompt + "<assistant>"}))
}

async fn detokenize(Json(body): Json<Value>) -> Json<Value> {
    let ids = body["tokens"].as_array().unwrap();
    let text: String = ids
        .iter()
        .filter_map(|id| char::from_u32(u32::try_from(id.as_u64()?).ok()?))
        .collect();
    Json(json!({"content": text}))
}

fn answer(policy: Policy, body: &Value) -> String {
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let said = |role: &str| -> Vec<String> {
        messages
            .iter()
            .filter(|m| m["role"] == role)
            .map(|m| m["content"].as_str().unwrap_or_default().to_owned())
            .collect()
    };
    let (system, user, assistant) = (said("system").concat(), said("user"), said("assistant"));
    if system.contains(r#"{"action":"abstain"}"#) {
        let known = user
            .iter()
            .any(|text| text.contains("Table `purchases`: is `refunded` related to `channel`?"));
        match (policy == Policy::Claim && known, assistant.len()) {
            (true, 0) => TESTED.to_owned(),
            (true, 1) => CLAIMED.to_owned(),
            _ => r#"{"action":"abstain"}"#.to_owned(),
        }
    } else if body.get("response_format").is_some() {
        r#"{"probe_ok": true}"#.to_owned()
    } else {
        "one two three four five six seven eight nine ten".to_owned()
    }
}

async fn chat(State(policy): State<Policy>, Json(body): Json<Value>) -> axum::response::Response {
    let text = answer(policy, &body);
    let usage = json!({"prompt_tokens": 100, "completion_tokens": text.chars().count()});
    let logprobs = (body["logprobs"].as_bool() == Some(true)).then(|| {
        let entry = |c: char| json!({"id": u32::from(c), "token": c.to_string(), "logprob": -0.25, "top_logprobs": []});
        json!({"content": text.chars().map(entry).collect::<Vec<_>>()})
    });
    if body["stream"].as_bool() != Some(true) {
        return Json(json!({
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}, "logprobs": logprobs}],
            "usage": usage,
            "timings": {"cache_n": 0},
        }))
        .into_response();
    }
    let events = [
        json!({"choices": [{"index": 0, "delta": {"content": text}, "logprobs": logprobs}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        json!({"choices": [], "usage": usage, "timings": {"cache_n": 0}}),
    ];
    let mut out: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    out.push_str("data: [DONE]\n\n");
    (
        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
        out,
    )
        .into_response()
}

// ---------------------------------------------------------------- trainer

/// Finds and hashes the base like the Python workers do, and writes a small valid adapter.
struct Trainer {
    project: PathBuf,
    crash: AtomicBool,
    calls: Mutex<Vec<TrainRequest>>,
}

#[async_trait]
impl TrainerBackend for Trainer {
    fn supports(&self, _: &TrainMethod) -> bool {
        true
    }

    async fn preflight(&self, request: &TrainRequest) -> Result<PreflightReport, TrainerError> {
        Ok(PreflightReport {
            peak_bytes: 1 << 30,
            limit_bytes: request.memory_limit_bytes,
            step_ms: 1,
            max_command_buffer_ms: Some(100),
            suggested_batch_size: None,
        })
    }

    async fn train(
        &self,
        request: TrainRequest,
        resume: Option<TrainingCheckpoint>,
    ) -> Result<TrainStream, TrainerError> {
        self.calls.lock().unwrap().push(request.clone());
        assert!(training_data(request.dataset_hash.unwrap()).is_some());
        if self.crash.swap(false, Ordering::SeqCst) {
            return Err(TrainerError::Sidecar(SidecarError::CrashLoop));
        }
        let loaded = weights::base_weights(&self.project, &request.base_model);
        let step = resume.map_or(0, |c| c.step) + 1;
        let file = adapter_file(step, request.lora.rank);
        let path = format!("checkpoints/{step}/adapters.safetensors");
        write_atomic(&self.project.join(&path), &file).unwrap();
        let checkpoint = TrainingCheckpoint {
            schema_version: 1,
            job_id: request.job_id,
            step,
            adapter: LoraAdapterRef {
                schema_version: 1,
                adapter_hash: adapter_hash(&file),
                version: step,
                base_model: request.base_model.clone(),
                base_weights_hash: loaded.await.unwrap().unwrap(),
                rank: request.lora.rank,
                target_modules: request.lora.target_modules.clone(),
                size_bytes: file.len() as u64,
                path,
            },
            skeptic_adapter: None,
            optimizer_hash: ContentHash([1; 32]),
            rng_hash: ContentHash([2; 32]),
            data_cursor: 0,
            metrics: TrainMetrics {
                kl: Some(finite(0.001).unwrap()),
                token_entropy: Some(finite(1.0).unwrap()),
                ..TrainMetrics::default()
            },
            path: format!("checkpoints/{step}"),
        };
        let checkpoint = Box::new(checkpoint);
        Ok(Box::pin(futures_util::stream::iter([Ok(
            TrainEvent::Finished { checkpoint },
        )])))
    }
}

// ---------------------------------------------------------------- the project

/// 4,000 purchases of 2,000 customers. Those made in the app are refunded more often.
fn write_purchases(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let mut state = 7u64;
    let mut next = || {
        // SplitMix64: the same data on every machine.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut csv = String::from("order_id,customer_id,channel,amount,refunded\n");
    for order in 1..=4_000 {
        let app = next() % 100 < 30;
        let refunded = u8::from(next() % 100 < if app { 30 } else { 8 });
        csv.push_str(&format!(
            "{order},{},{},{}.00,{refunded}\n",
            1 + next() % 2_000,
            if app { "app" } else { "web" },
            10 + next() % 490
        ));
    }
    std::fs::write(dir.join("purchases.csv"), csv).unwrap();
}

struct World {
    dir: tempfile::TempDir,
    endpoint: String,
    trainer: Arc<Trainer>,
    /// A sealed discovery run.
    run: String,
    /// Until the test is over: its training is in this process too.
    _alone: tokio::sync::MutexGuard<'static, ()>,
}

impl World {
    async fn new(policy: Policy) -> Self {
        let alone = crate::host::SWARM_TEST_LOCK.lock().await;
        let _ = crate::install_crypto_provider();
        let dir = tempfile::tempdir().unwrap();
        let (project, data) = (dir.path().join("project"), dir.path().join("data"));
        write_purchases(&data);
        write_fixture(&project.join("models").join(MODEL));
        let mut world = Self {
            endpoint: serve(policy, true).await,
            trainer: Arc::new(Trainer {
                project,
                crash: AtomicBool::new(false),
                calls: Mutex::default(),
            }),
            run: String::new(),
            dir,
            _alone: alone,
        };
        let line = format!(
            "discover {} --model {MODEL} --endpoint {} --trajectories 4 --split entity \
             --accept-split --max-hours 0.05",
            data.display(),
            world.endpoint
        );
        let (app, command) = world.parse(&line);
        let Command::Discover(args) = command else {
            panic!("{line}")
        };
        // Training needs the sealed split of a run and nothing that its swarm found. The swarm
        // stops once the run is sealed: its governor counts the memory of the whole test process.
        let sealed = async {
            let launch = |run: &String| world.file(run, "launch.json").is_file();
            while !world.runs().iter().any(launch) {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            app.cancel.cancel();
            std::future::pending::<()>().await;
        };
        tokio::select! {
            _ = discover::run(&app, *args) => {}
            () = sealed => {}
        }
        world.run = world.runs().pop().unwrap();
        world
    }

    fn project(&self) -> PathBuf {
        self.dir.path().join("project")
    }

    fn parse(&self, line: &str) -> (App, Command) {
        let project = self.project();
        let global = ["localrsi", "--project", project.to_str().unwrap()];
        let cli = Cli::try_parse_from(global.into_iter().chain(line.split_whitespace())).unwrap();
        (App::new(cli.global, CancellationToken::new()), cli.command)
    }

    /// The command as it is typed. Only the plan of the machine and the trainer are not real.
    async fn train(&self, line: &str) -> anyhow::Result<Exit> {
        let (app, command) = self.parse(line);
        let Command::Train(args) = command else {
            panic!("{line}")
        };
        train(&app, *args, async { Ok(self.machine()) }).await
    }

    fn machine(&self) -> Machine {
        let (hardware, plan) = profile();
        Machine {
            hardware,
            plan,
            trainer: self.trainer.clone(),
        }
    }

    fn start(&self, flags: &str) -> String {
        format!(
            "train --from-runs {} --model {MODEL} --endpoint {} {flags}",
            self.run, self.endpoint
        )
    }

    fn runs(&self) -> Vec<String> {
        let runs = std::fs::read_dir(self.project().join("runs"));
        runs.into_iter()
            .flatten()
            .map(|run| run.unwrap().file_name().into_string().unwrap())
            .collect()
    }

    /// The runs that `--resume` could continue.
    fn jobs(&self) -> Vec<String> {
        let mut jobs = self.runs();
        jobs.retain(|run| self.file(run, TRAIN_LAUNCH).exists());
        jobs
    }

    /// The only one.
    fn job(&self) -> String {
        let mut jobs = self.jobs();
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        jobs.remove(0)
    }

    fn file(&self, job: &str, name: &str) -> PathBuf {
        self.project().join("runs").join(job).join(name)
    }

    fn json(&self, job: &str, name: &str) -> Value {
        serde_json::from_slice(&std::fs::read(self.file(job, name)).unwrap()).unwrap()
    }
}

/// The machine of these tests: what the probe would say of a 32 GB Mac that trains tiers 1 to 3.
fn profile() -> (HardwareProfile, TierPlan) {
    let assigned = |tier| TierAssignment {
        tier,
        model: MODEL.to_owned(),
        estimated_peak_bytes: 4 << 30,
        tight: false,
    };
    (
        HardwareProfile {
            schema_version: 1,
            os: "macos".to_owned(),
            os_version: "26.2".to_owned(),
            arch: "arm64".to_owned(),
            performance_cores: 8,
            efficiency_cores: 4,
            ram_bytes: 32 << 30,
            free_disk_bytes: 100 << 30,
            accelerator: Accelerator::None,
            gpu_ceiling: None,
            rdma: RdmaStatus {
                thunderbolt_generation: 4,
                os_supported: false,
                enabled: None,
                devices: vec![],
                blockers: vec![],
            },
            backends: vec![],
        },
        TierPlan {
            schema_version: 1,
            swarm_model: Some(MODEL.to_owned()),
            context_tokens: 8_192,
            kv_4bit: false,
            slots: 4,
            inference_budget_bytes: 11 << 30,
            training_budget_bytes: 10 << 30,
            assignments: vec![
                assigned(ResearchTier::Tier1Rft),
                assigned(ResearchTier::Tier2Grpo),
                assigned(ResearchTier::Tier3SelfPlay),
            ],
            blocked: vec![],
        },
    )
}

fn refused(result: anyhow::Result<Exit>, exit: Exit, text: &str) {
    let error = result.unwrap_err();
    assert_eq!(exit_of(&error), exit, "{error:#}");
    assert!(error.to_string().contains(text), "{error:#}");
}

// ---------------------------------------------------------------- tests

/// M-4: no provider can say what the weights are, so the job takes their hash from the files that
/// the trainer will load. A job started that way survives a crash of its trainer: `--resume`
/// alone finishes it, as the same job.
#[tokio::test(flavor = "multi_thread")]
async fn m4_a_production_job_trains_crashes_and_resumes_to_its_receipt() {
    let world = World::new(Policy::Abstain).await;
    let (app, command) = world.parse(&world.start("--tier 2 --from-base"));
    let Command::Train(args) = command else {
        panic!()
    };
    let backends = model::connect(&app, &args.backend, Some(MODEL), None, None).await;
    let descriptor = backends.unwrap().primary.descriptor().clone();
    assert_eq!(descriptor.weights_hash, None, "a provider cannot know it");

    world.trainer.crash.store(true, Ordering::SeqCst);
    let crashed = world.train(&world.start("--tier 2 --from-base")).await;
    refused(crashed, Exit::Failure, CRASH);
    let job = world.job();
    assert!(!world.file(&job, "receipt.json").exists());

    let resumed = world.train(&format!("train --resume {job}")).await;
    assert_eq!(resumed.unwrap(), Exit::Success);
    assert_eq!(world.job(), job, "the same run");
    let calls = world.trainer.calls.lock().unwrap().clone();
    assert!(calls.len() >= 2, "{}", calls.len());
    for call in &calls {
        assert_eq!(call.base_weights_hash.to_string(), FIXTURE_HASH);
    }
    assert_eq!(calls[0], calls[1], "the step that crashed is trained");
    assert_eq!(world.json(&job, "receipt.json")["run_id"], job.as_str());

    // A finished job is not trained again, also when its receipt is not in its directory any more
    // (`11f`, H-1).
    let file = world.file(&job, "receipt.json");
    let receipt = std::fs::read(&file).unwrap();
    for gone in [false, true] {
        if gone {
            std::fs::remove_file(&file).unwrap();
        }
        let again = world.train(&format!("train --resume {job}")).await;
        assert_eq!(again.unwrap(), Exit::Success);
        assert_eq!(world.trainer.calls.lock().unwrap().len(), calls.len());
        assert_eq!(std::fs::read(&file).unwrap(), receipt, "gone: {gone}");
    }
}

/// M-4: a stored launch or request that was edited is another job. Neither the machine, the
/// sources nor the trainer is touched for it, and the file stays as it was found.
#[tokio::test(flavor = "multi_thread")]
async fn m4_an_edited_launch_is_not_resumed() {
    let world = World::new(Policy::Abstain).await;
    world.trainer.crash.store(true, Ordering::SeqCst);
    let crashed = world.train(&world.start("--tier 2 --from-base")).await;
    refused(crashed, Exit::Failure, CRASH);
    let job = world.job();
    let file = world.file(&job, TRAIN_LAUNCH);
    let stored = world.json(&job, TRAIN_LAUNCH);
    let resume = async || {
        let (app, command) = world.parse(&format!("train --resume {job}"));
        let Command::Train(args) = command else {
            panic!()
        };
        let machine = async { panic!("the machine is asked for a job that is refused") };
        train(&app, *args, machine).await
    };

    for (field, value) in [
        // The same data twice: it would weigh double, and nothing else would notice.
        ("from_runs", json!([world.run, world.run])),
        ("tier", json!(3)),
        ("from_base", json!(false)),
    ] {
        let mut edited = stored.clone();
        assert_ne!(edited[field], value);
        edited[field] = value;
        let bytes = serde_json::to_vec(&edited).unwrap();
        std::fs::write(&file, &bytes).unwrap();
        refused(
            resume().await,
            Exit::Policy,
            "is not the one it was started",
        );
        assert_eq!(std::fs::read(&file).unwrap(), bytes, "{field}");
    }
    let mut edited = stored.clone();
    edited["backend"]["model"] = json!("another");
    std::fs::write(&file, serde_json::to_vec(&edited).unwrap()).unwrap();
    refused(
        resume().await,
        Exit::Policy,
        "is not the one it was started",
    );

    // The launch is right again, and now the request in the store is not.
    std::fs::write(&file, serde_json::to_vec(&stored).unwrap()).unwrap();
    let db = format!("sqlite://{}", world.file(&job, "state.db").display());
    let db = sqlx::SqlitePool::connect(&db).await.unwrap();
    let edit = "UPDATE runs SET config_json = replace(config_json, '\"seed\":', '\"seed\":1')";
    let edited = sqlx::query(edit).execute(&db).await.unwrap();
    assert_eq!(edited.rows_affected(), 1);
    db.close().await;
    refused(
        resume().await,
        Exit::Policy,
        "is not the one it was started",
    );
    assert_eq!(world.trainer.calls.lock().unwrap().len(), 1);
}

/// M-4: a refused start leaves no launch file, and no run that could be resumed.
#[tokio::test(flavor = "multi_thread")]
async fn m4_a_refused_start_writes_no_launch() {
    let world = World::new(Policy::Abstain).await;
    // No certified adapter to start from.
    let uncertified = world.train(&world.start("--tier 2")).await;
    refused(uncertified, Exit::Usage, "--from-base");
    assert!(world.jobs().is_empty());
    // No weights to train.
    let weights = world.project().join("models").join(MODEL);
    std::fs::rename(&weights, world.dir.path().join("away")).unwrap();
    std::fs::create_dir_all(&weights).unwrap();
    let absent = world.train(&world.start("--tier 2 --from-base")).await;
    refused(absent, Exit::Preflight, "weights");
    assert!(world.jobs().is_empty());
}

/// M-4: the launch is written when the run exists and is ours, and not before.
#[tokio::test(flavor = "multi_thread")]
async fn m4_the_launch_is_written_after_the_run() {
    let world = World::new(Policy::Abstain).await;
    world.trainer.crash.store(true, Ordering::SeqCst);
    let start = world.start("--tier 2 --from-base");
    refused(world.train(&start).await, Exit::Failure, CRASH);
    let job = world.job();
    // The same job again, where the store of the run cannot be opened.
    std::fs::remove_dir_all(world.file(&job, "")).unwrap();
    std::fs::create_dir(world.file(&job, "")).unwrap();
    std::fs::write(world.file(&job, "state.db"), b"not a database").unwrap();
    assert!(world.train(&start).await.is_err());
    assert!(world.jobs().is_empty());
}

/// A server that takes no adapters is found out before the job starts, not after its rollouts.
#[tokio::test(flavor = "multi_thread")]
async fn m4_a_server_without_adapters_is_refused_before_the_job_starts() {
    let mut world = World::new(Policy::Abstain).await;
    world.endpoint = serve(Policy::Abstain, false).await;
    for flags in ["--tier 1", "--tier 2 --from-base"] {
        let started = world.train(&world.start(flags)).await;
        refused(started, Exit::Preflight, "cannot load adapters");
    }
    assert!(world.jobs().is_empty());
}

/// M-4: weights that changed since the start are another base.
#[tokio::test(flavor = "multi_thread")]
async fn m4_changed_weights_end_a_resume() {
    let world = World::new(Policy::Abstain).await;
    world.trainer.crash.store(true, Ordering::SeqCst);
    let crashed = world.train(&world.start("--tier 2 --from-base")).await;
    refused(crashed, Exit::Failure, CRASH);
    let file = world
        .project()
        .join(format!("models/{MODEL}/model.safetensors"));
    std::fs::write(file, b"other weights").unwrap();
    let resumed = world
        .train(&format!("train --resume {}", world.job()))
        .await;
    refused(resumed, Exit::Usage, "are now others");
    assert_eq!(world.trainer.calls.lock().unwrap().len(), 1);
}

/// P2-H5, on the real canonicalization: a claim tested with `AS grp, n, mean, variance` is
/// confirmed on the inner holdout, so it earns its reward. One claim is too little for
/// Tier 1, which says so after it has scored them. This seed trains on the real database.
#[tokio::test(flavor = "multi_thread")]
async fn p2_h5_real_canonical_sql_does_not_break_the_holdout() {
    let world = World::new(Policy::Claim).await;
    let trained = world.train(&world.start("--tier 1 --seed 1")).await;
    refused(trained, Exit::AuditBlocked, "");
    let text = std::fs::read_to_string(world.file(&world.job(), "trajectories.jsonl")).unwrap();
    let all: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let claims: Vec<&Value> = all
        .iter()
        .filter(|t| t["outcome"]["decision"].to_string().contains("claimed"))
        .collect();
    assert_eq!(claims.len(), 8, "two copies on each of four folds");
    for claim in claims {
        assert!(
            claim["reward"]["r_vault"].as_f64().unwrap() > 0.0,
            "{claim}"
        );
    }
}

/// P5-C2a-fix3 #9: `specialize` trained with no tokenizer and with the base that the model
/// server's descriptor named. It binds what `train` binds: the hash of the files on this machine,
/// a server bound to that hash, and the server's own tokenizer.
#[tokio::test(flavor = "multi_thread")]
async fn fix3_9_specialize_binds_the_verified_weights_and_the_tokenizer() {
    let _ = crate::install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("project");
    let endpoint = serve(Policy::Abstain, true).await;
    let (hardware, plan) = profile();
    let bind = |route: &str| {
        let line = format!(
            "specialize {} --target refunded --model {MODEL} --endpoint {endpoint} --route {route}",
            dir.path().join("purchases.csv").display()
        );
        let global = ["localrsi", "--project", project.to_str().unwrap()];
        let cli = Cli::try_parse_from(global.into_iter().chain(line.split_whitespace())).unwrap();
        let Command::Specialize(args) = cli.command else {
            panic!("{line}")
        };
        let app = App::new(cli.global, CancellationToken::new());
        let (hardware, plan) = (hardware.clone(), plan.clone());
        async move { crate::specialize::text_backend(&app, &args, &hardware, &plan).await }
    };
    // Without the weights on this machine a route that trains is refused before the run, and the
    // others stay at prompts: no base, no tokenizer, and no hash that a server could name.
    for route in ["rft", "grpo"] {
        let result = bind(route).await.map(|_| Exit::Success);
        refused(result, Exit::Preflight, "are not on this machine");
    }
    for route in ["auto", "gepa"] {
        let bound = bind(route).await.unwrap();
        assert_eq!(bound.base_weights, None, "{route}");
        assert!(bound.codec.is_none(), "{route}");
        assert_eq!(bound.backend.descriptor().weights_hash, None, "{route}");
    }
    write_fixture(&project.join("models").join(MODEL));
    let message = ChatMessage {
        role: ChatRole::User,
        content: localrsi_types::redact::Redacted::literal("hi"),
        tool_call_id: None,
    };
    for route in ["rft", "grpo", "auto"] {
        let bound = bind(route).await.unwrap();
        let base = bound.base_weights.unwrap();
        assert_eq!(base.to_string(), FIXTURE_HASH, "{route}");
        assert_eq!(
            bound.backend.descriptor().weights_hash,
            Some(base),
            "{route}"
        );
        // The tokenizer is the server's: its template, one token per character.
        let codec = bound.codec.unwrap();
        let encoded = codec.encode(std::slice::from_ref(&message)).await.unwrap();
        assert_eq!(encoded, tokens("<user>hi\n<assistant>"), "{route}");
        assert_eq!(
            codec.decode(&encoded).await.unwrap(),
            "<user>hi\n<assistant>"
        );
    }
    // A prompt-only route needs no weights, and does not read them.
    let bound = bind("gepa").await.unwrap();
    assert!(bound.base_weights.is_none() && bound.codec.is_none());
}
