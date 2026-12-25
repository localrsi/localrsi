//! SYS-7 and SYS-8 of `bench systems`: the scheduler overhead and the memory slope of the real
//! swarm (`06` section 5.2, NFR-003 and NFR-011; `11b`, P2-H6).
//!
//! The load is one `discover` run in a process of its own, `localrsi __swarm-soak`, on the path of
//! the command line: the coordinator with 1,000 agents, its SQLite stores, the Vault split, a
//! small DataFusion source, `monty` workers and the memory governor. Only the model is a fake.
//! It waits as long as a model would and gives answers from the whole range of actions.
//!
//! The parent makes the data and the [`Script`] of the model. The process that is weighed only
//! reads them, as `discover <dir>` does: what a generator leaves in the allocator is no part of a
//! swarm (`11f`, section 10).
//!
//! The parent reads the resident set every 5 s and writes the samples into the receipt. The slope
//! is computed from them, by this file, also when a receipt is verified.

use std::{
    collections::VecDeque,
    ffi::OsString,
    path::Path,
    pin::Pin,
    process::{ExitCode, Stdio},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context, anyhow};
use async_trait::async_trait;
use clap::Parser;
use futures_util::{StreamExt, stream};
use localrsi_swarm::{Route, store::private};
use localrsi_types::{
    control::{MemoryLevel, SwarmSnapshot},
    error::InferenceError,
    hardware::{HostSample, ThermalState},
    id::ContentHash,
    inference::{
        BackendKind, ChatRole, CompletionChunk, CompletionRequest, CompletionStream, FinishReason,
        InferenceBackend, LoraAdapterRef, ModelDescriptor, TokenUsage,
    },
    redact::{Redacted, Redactor},
    swarm::RunStatus,
    verify::FalsifierKind,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::{
    Trial,
    b1::{claim_action, ontology},
    trapbench::{self, Claim, Condition, Database, Direction, Measure, Op},
};
use crate::{
    app::{App, write_atomic},
    cli::{Cli, Command, Exit, ProfileArg},
    discover::{self, Launch, Memory, Mode, Source, SourceRecord},
    exit::exit_of,
    model::{self, BackendChoice},
};

const SAMPLE_SECONDS: u64 = 5;
/// A line through fewer samples than these says nothing, and neither does one over a window of
/// which a fifth was not seen, or a minute in a row (`11f`, P2-H6).
const MIN_SAMPLES: u64 = 10;
const MAX_GAP_SECONDS: f64 = if 6 * SAMPLE_SECONDS > 60 {
    (6 * SAMPLE_SECONDS) as f64
} else {
    60.0
};
/// `08` section 2.5: 128 lanes with turns of 6 s, which is more than one Mac can serve.
const LANES: u32 = 128;
const TURNS_PER_SECOND: f64 = 21.0;
/// Turns that are planned at most, after the burst. All agents together have [`AGENT_TURNS`] each.
const TURNS: f64 = 90_000.0;
/// Turns until the context of an agent is full. With this model the first one ends after 175, and the
/// mean is 196.
#[cfg(test)]
const AGENT_TURNS: f64 = 175.0;
/// Mean length of a call in the burst, in milliseconds.
const BURST_CALL_MS: f64 = 200.0;
/// The caches have to be full before the slope is measured. The memo of a run holds 64 MiB, which
/// takes hours to fill at this rate, so it is smaller here. What it does at its limit is the same.
const MEMO_BYTES: u64 = 4 << 20;
/// `06`: 8 hours, with the slope after the first one.
const RELEASE_WARMUP: u64 = 3_600;
const RELEASE_WINDOW: u64 = 7 * 3_600;
/// NFR-003.
pub(super) const MAX_MB_PER_HOUR: f64 = 1.0;
/// NFR-011.
pub(super) const MAX_OVERHEAD_MS: f64 = 5.0;
/// Below this [`load_share`] neither gate can pass.
pub(super) const MIN_LOAD: f64 = 0.8;

/// What a process of [`main`] does.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct Load {
    agents: u32,
    seed: u64,
    /// The first part of the warm-up, with short turns: it fills tables and caches.
    burst_seconds: u64,
    warmup_seconds: u64,
    window_seconds: u64,
}

impl Load {
    pub(super) const fn of(profile: ProfileArg, seed: u64) -> Self {
        let (burst_seconds, warmup_seconds, window_seconds) = match profile {
            ProfileArg::Smoke => (5, 10, 20),
            ProfileArg::Dev => (20, 30, 60),
            ProfileArg::Nightly => (60, 900, 1_800),
            ProfileArg::Gate => (60, RELEASE_WARMUP, RELEASE_WINDOW),
        };
        Self {
            agents: 1_000,
            seed,
            burst_seconds,
            warmup_seconds,
            window_seconds,
        }
    }

    pub(super) const fn seconds(self) -> u64 {
        self.warmup_seconds + self.window_seconds
    }

    /// Mean length of a model call at `since` the start, in milliseconds.
    fn call_ms(self, since: Duration) -> f64 {
        if since.as_secs() < self.burst_seconds {
            return BURST_CALL_MS;
        }
        f64::from(LANES) * 1e3 / turns_per_second(self.seconds() as f64)
    }
}

/// An overnight run has the same agents as a short one, so its turns are longer.
fn turns_per_second(seconds: f64) -> f64 {
    TURNS_PER_SECOND.min(TURNS / seconds.max(1.0))
}

/// The part of the planned model calls that the window really had. A swarm that pauses, for example
/// because the battery is low, has no overhead and its memory stays flat, which proves nothing.
pub(super) fn load_share(overhead: Option<Overhead>, soak: &Map<String, Value>) -> Option<f64> {
    let seconds = |name| super::number(soak, name);
    let (warmup, window) = (seconds("warmup_seconds")?, seconds("window_seconds")?);
    let planned = turns_per_second(warmup + window) * window;
    Some(overhead.map_or(0.0, |overhead| overhead.steps as f64) / planned.max(1.0))
}

// ---------------------------------------------------------------- the process

/// Files that [`prepare`] writes for the process, in its directory.
const DATA: &str = "data";
const ONTOLOGY: &str = "ontology.yaml";
const SCRIPT: &str = "script.json";

/// Makes everything that the process reads. CPU work, and much more memory than a swarm has.
fn prepare(dir: &Path, seed: u64) -> anyhow::Result<()> {
    let db = trapbench::generate(seed, "S1-1", trapbench::Scale::Smoke)
        .map_err(|error| anyhow!(error))?;
    let data = dir.join(DATA);
    private::build(&data)?;
    db.write_csv(&data)?;
    write_atomic(&dir.join(ONTOLOGY), ontology(&db).as_bytes())?;
    let script = serde_json::to_vec(&Script::of(&db))?;
    write_atomic(&dir.join(SCRIPT), &script)
}

/// `localrsi __swarm-soak <dir> <load as JSON>`, after [`prepare`]. Runs until its standard input
/// ends.
pub fn main(arguments: impl Iterator<Item = OsString>) -> ExitCode {
    let arguments: Vec<String> = arguments
        .filter_map(|word| word.into_string().ok())
        .collect();
    crate::logging();
    match serve(&arguments) {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("soak: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn serve(arguments: &[String]) -> anyhow::Result<Value> {
    let [dir, load] = arguments else {
        return Err(anyhow!("usage: __swarm-soak <dir> <load>"));
    };
    let load: Load = serde_json::from_str(load)?;
    crate::install_crypto_provider()?;
    crate::runtime()?.block_on(Box::pin(swarm(Path::new(dir), load)))
}

async fn swarm(dir: &Path, load: Load) -> anyhow::Result<Value> {
    let cancel = CancellationToken::new();
    // The end of the input is the end of the load, also when the parent died.
    let stop = cancel.clone();
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        stop.cancel();
    });
    let script: Script = serde_json::from_slice(&std::fs::read(dir.join(SCRIPT))?)?;
    let (data, ontology_file) = (dir.join(DATA), dir.join(ONTOLOGY));
    let (project, seed, agents) = (dir.join("project"), load.seed, load.agents);
    let line = [
        "localrsi".to_owned(),
        "--json".to_owned(),
        "--project".to_owned(),
        project.to_string_lossy().into_owned(),
        "--seed".to_owned(),
        seed.to_string(),
        "discover".to_owned(),
        data.to_string_lossy().into_owned(),
        "--trajectories".to_owned(),
        agents.to_string(),
        "--split".to_owned(),
        "temporal".to_owned(),
        "--accept-split".to_owned(),
        "--ontology".to_owned(),
        ontology_file.to_string_lossy().into_owned(),
        // The parent ends the run. This is far behind the end of the window.
        "--max-hours".to_owned(),
        "24".to_owned(),
    ];
    let cli = Cli::try_parse_from(line)?;
    let app = App::new(cli.global, cancel.clone());
    let Command::Discover(args) = cli.command else {
        return Err(anyhow!("not a discovery"));
    };
    let name = "soak-fake".to_owned();
    let mut config = discover::swarm_config(&app, &args, name.clone())?;
    // All agents stay until their contexts are full: 1,000 agents is the load that is specified. The
    // model has 600 claims. With the gate, each agent would end as stalled after some 45 turns, and
    // the run 15 minutes later. Without it every claim is measured and examined again, so the window
    // has more work than with it.
    config.control.pruning = false;
    config.control.novelty_gate = false;
    config.agent.max_steps = 1_000;
    config.agent.max_tool_calls = 2_000;
    let launch = Launch {
        schema_version: discover::LAUNCH_SCHEMA,
        name: script.scenario.clone(),
        source: SourceRecord::Files {
            paths: vec![std::path::absolute(&data)?],
        },
        snapshot: false,
        accept_split: true,
        accept_writable_role: false,
        allow_private_net: false,
        ca_cert: None,
        ontology: Some(std::path::absolute(&ontology_file)?),
        backend: BackendChoice::new(&args.backend, Some(&name)),
        routes: Vec::new(),
    };
    let model = Arc::new(Paced::new(name, load, script, app.redactor.clone()));
    let route = Route {
        backend: model.clone(),
        adapter: None,
        max_lanes: LANES,
        cost_milli: 1_000,
        falsify: true,
        price: None,
    };
    let (observer, snapshots) = tokio::sync::oneshot::channel();
    let mode = Mode::Given {
        routes: vec![route],
        meter: None,
        nonce_key: None,
        observer: Some(observer),
    };
    let watch = Arc::new(Mutex::new(Watch::default()));
    let begins = model.gaps().started + Duration::from_secs(load.warmup_seconds);
    let watcher = tokio::spawn(keep_watch(snapshots, begins, Arc::clone(&watch)));
    let memory = Memory {
        memo_bytes: MEMO_BYTES,
        ..Memory::default()
    };
    let opened = discover::open_source(&app, &launch, None, memory).await?;
    let run_id = discover::run_id_of(&config, &opened)?;
    let source = Source::Opened(Box::new(opened));
    let ended = Box::pin(discover::execute(
        &app, run_id, config, launch, mode, source, memory,
    ))
    .await;
    watcher.abort();
    match ended {
        // Paused, because the window is over.
        Err(error) if cancel.is_cancelled() && exit_of(&error) == Exit::Failure => {
            let mut report = model.gaps().report();
            let watch = watch.lock().unwrap_or_else(PoisonError::into_inner);
            report["diagnostics"] = serde_json::to_value(&*watch)?;
            Ok(report)
        }
        Err(error) => Err(error),
        Ok(_) => Err(anyhow!("the run ended before its window")),
    }
}

// ---------------------------------------------------------------- why it stood still

/// What the governor and the machine did to the load in the window. A soak whose load was missing
/// proves nothing, and only this tells why it was (`11f`, P2-H6).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
struct Watch {
    /// Seconds of the window that were watched.
    seconds: f64,
    pauses: u32,
    paused_seconds: f64,
    /// Seconds at each level of the memory governor.
    memory_seconds: Levels,
    peak_governed_bytes: u64,
    on_battery_seconds: f64,
    /// At 20% the run pauses, and at 30% it goes on.
    min_battery_percent: Option<u8>,
    hottest: Option<ThermalState>,
    min_free_disk_bytes: Option<u64>,
    #[serde(skip)]
    paused: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
struct Levels {
    normal: f64,
    soft: f64,
    hard: f64,
    emergency: f64,
}

impl Watch {
    /// The state of the swarm for the last `seconds`.
    fn swarm(&mut self, seconds: f64, now: &SwarmSnapshot) {
        self.seconds += seconds;
        let paused = now.status == RunStatus::Paused;
        self.pauses += u32::from(paused && !self.paused);
        self.paused = paused;
        if paused {
            self.paused_seconds += seconds;
        }
        let levels = &mut self.memory_seconds;
        *match now.memory {
            MemoryLevel::Normal => &mut levels.normal,
            MemoryLevel::Soft => &mut levels.soft,
            MemoryLevel::Hard => &mut levels.hard,
            MemoryLevel::Emergency => &mut levels.emergency,
        } += seconds;
        self.peak_governed_bytes = self.peak_governed_bytes.max(now.governed_bytes);
    }

    fn host(&mut self, seconds: f64, now: &HostSample) {
        if now.on_battery == Some(true) {
            self.on_battery_seconds += seconds;
        }
        let free = self.min_free_disk_bytes.into_iter();
        self.min_free_disk_bytes = free.chain(now.free_disk_bytes).min();
        let percent = self.min_battery_percent.into_iter();
        self.min_battery_percent = percent.chain(now.battery_percent).min();
        let heat = |state: &ThermalState| *state as u8;
        let states = self.hottest.into_iter().chain(now.thermal);
        self.hottest = states.max_by_key(heat);
    }
}

type Snapshots = Arc<dyn localrsi_types::control::SnapshotSource>;

/// Looks at the swarm once per second, and at the machine as often as the parent does.
async fn keep_watch(
    snapshots: tokio::sync::oneshot::Receiver<Snapshots>,
    begins: Instant,
    watch: Arc<Mutex<Watch>>,
) {
    let Ok(snapshots) = snapshots.await else {
        return;
    };
    tokio::time::sleep_until(begins.into()).await;
    let mut every = tokio::time::interval(Duration::from_secs(1));
    let (mut before, mut host_before) = (Instant::now(), Instant::now());
    let seen = |change: &dyn Fn(&mut Watch)| {
        change(&mut watch.lock().unwrap_or_else(PoisonError::into_inner));
    };
    for tick in 0u64.. {
        every.tick().await;
        let now = Instant::now();
        let seconds = now.duration_since(before).as_secs_f64();
        before = now;
        seen(&|watch| watch.swarm(seconds, &snapshots.latest()));
        if tick.is_multiple_of(SAMPLE_SECONDS) {
            let sample = tokio::task::spawn_blocking(localrsi_probe::sample_host).await;
            let seconds = now.duration_since(host_before).as_secs_f64();
            host_before = now;
            if let Ok(sample) = sample {
                seen(&|watch| watch.host(seconds, &sample));
            }
        }
    }
}

// ---------------------------------------------------------------- the model

/// Time from the end of a model call to the start of the next one.
///
/// There are always more agents ready than lanes, so a lane that becomes free is filled at once,
/// and what lies between is the scheduler alone: the end of the call, the reducer, the grant, the
/// commit with both, and the dispatch of a prompt that was put together meanwhile. No model runs on
/// that lane then. Answers are read and queries run beside it. That is the overhead of a step in the
/// sense of NFR-011.
struct Gaps {
    load: Load,
    started: Instant,
    /// Lanes without a call, the oldest first.
    free: VecDeque<Instant>,
    /// Counts by [`Self::bucket`]. A fixed size, because this process is the one that is weighed.
    counts: Box<[u32; Self::BUCKETS]>,
    calls: u64,
}

impl Gaps {
    /// Each bucket is 1% wider than the one before. The last one starts at about 80 s.
    const BUCKETS: usize = 1_830;
    const GROWTH: f64 = 1.01;

    fn new(load: Load) -> Self {
        Self {
            load,
            started: Instant::now(),
            free: VecDeque::with_capacity(LANES as usize),
            counts: Box::new([0; Self::BUCKETS]),
            calls: 0,
        }
    }

    fn bucket(gap: Duration) -> usize {
        let micros = (gap.as_nanos() as f64 / 1e3).max(1.0);
        ((micros.ln() / Self::GROWTH.ln()).ceil() as usize).min(Self::BUCKETS - 1)
    }

    /// Upper edge of a bucket.
    fn edge_ms(bucket: usize) -> f64 {
        Self::GROWTH.powi(bucket as i32) / 1e3
    }

    fn begin(&mut self, now: Instant) {
        self.calls += 1;
        // The first call on a lane follows no other.
        let Some(freed) = self.free.pop_front() else {
            return;
        };
        if freed.duration_since(self.started).as_secs() >= self.load.warmup_seconds {
            self.counts[Self::bucket(now.duration_since(freed))] += 1;
        }
    }

    fn end(&mut self, now: Instant) {
        if self.free.len() < LANES as usize {
            self.free.push_back(now);
        }
    }

    fn report(&self) -> Value {
        let buckets: Vec<(f64, u32)> = self
            .counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
            .map(|(bucket, count)| (Self::edge_ms(bucket), *count))
            .collect();
        json!({"calls": self.calls, "buckets": buckets})
    }
}

/// What the model needs to know of the database, and no row of it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Script {
    scenario: String,
    /// Table, category columns and amount of the queries.
    fact: String,
    groups: Vec<String>,
    amount: String,
    /// Claims with [`Self::HOLE`] where the constant of their condition goes.
    claims: Vec<String>,
}

impl Script {
    /// Constants that a claim can have, from 1.
    const VALUES: u64 = 150;
    /// A number, because the condition has one there. No column has it.
    const HOLE: u64 = 918_273_645;

    fn of(db: &Database) -> Self {
        let fact = db.outcome_table.clone();
        // Every skin has the same columns under other names (`06` section 2.2).
        let columns = db
            .table(&fact)
            .map(|table| table.columns.clone())
            .unwrap_or_default();
        let column = |at: usize| columns.get(at).cloned().unwrap_or_default();
        let claims = [
            (2, Measure::Rate),
            (3, Measure::Rate),
            (2, Measure::MeanAmount),
            (3, Measure::MeanAmount),
        ];
        let claims = claims.map(|(at, measure)| Self::action(db, column(at), measure, Self::HOLE));
        Self {
            scenario: db.scenario.clone(),
            groups: [2, 3, 5, 6].map(column).to_vec(),
            amount: column(7),
            fact,
            claims: claims.to_vec(),
        }
    }

    fn action(db: &Database, column: String, measure: Measure, below: u64) -> String {
        let claim = Claim {
            scenario_id: db.scenario.clone(),
            measure,
            predicate: vec![Condition {
                table: db.outcome_table.clone(),
                column,
                op: Op::Lt,
                value: json!(below),
                lag_days: 0,
            }],
            direction: Direction::Up,
            effect: 0.1,
            adjusted_for: Vec::new(),
        };
        claim_action("SOAK", db, &claim)
    }

    /// One of 600 claims.
    fn claim(&self, pick: u64) -> String {
        let kinds = self.claims.len().max(1) as u64;
        let value = 1 + pick / kinds % Self::VALUES;
        let claim = self.claims.get((pick % kinds) as usize);
        let claim = claim.map_or("", String::as_str);
        claim.replace(&Self::HOLE.to_string(), &value.to_string())
    }

    fn query(&self, group: u64, constant: u64) -> String {
        let (fact, amount) = (&self.fact, &self.amount);
        let group = &self.groups[group as usize % self.groups.len()];
        format!(
            "SELECT {group}, count(*) AS n, avg({amount}) AS mean FROM {fact} \
             WHERE {amount} <> {constant} GROUP BY {group} ORDER BY n DESC, {group} LIMIT 12"
        )
    }

    /// Of 100 turns, 60 ask for one of 400 results, 15 for a new one, 15 make a claim, 5 run a
    /// transform and 5 are not an action.
    fn act(&self, system: &str, turn: usize, dice: u64) -> String {
        if system.contains("You examine one claim") {
            return match FalsifierKind::ALL.get(turn) {
                Some(kind) => json!({"action": "check", "check": {"falsifier": kind}}),
                None => json!({"action": "answer", "summary": "every built-in check has run"}),
            }
            .to_string();
        }
        let (kind, pick) = (dice % 100, dice / 100);
        let transform = system.contains("You may also transform");
        match kind {
            0..60 => json!({"action": "query", "sql": self.query(pick, pick / 4 % 100)}),
            60..75 => json!({"action": "query", "sql": self.query(pick, 1_000_000 + pick % (1 << 40))}),
            75..90 => return self.claim(pick),
            90..95 if transform => {
                let (fact, amount) = (&self.fact, &self.amount);
                let site = &self.groups[0];
                let factor = pick % 5_000;
                json!({"action": "transform",
                    "sql": format!(
                        "SELECT avg({amount}) AS x FROM {fact} GROUP BY {site} ORDER BY {site} LIMIT 40"
                    ),
                    "transform": {
                        "source": format!(
                            "def transform(columns):\n    return {{\"y\": [v * {factor} for v in columns[\"x\"]]}}"
                        ),
                        "inputs": [{"name": "x", "type": "float"}],
                        "outputs": [{"name": "y", "type": "float"}],
                    },
                })
            }
            _ => return "I would rather look at the weather.".to_owned(),
        }
        .to_string()
    }
}

/// A fake model that takes its time. Its answers cover every action, valid and not.
struct Paced {
    descriptor: ModelDescriptor,
    load: Load,
    redactor: Arc<dyn Redactor>,
    script: Script,
    asked: AtomicU64,
    gaps: Arc<Mutex<Gaps>>,
}

impl Paced {
    fn new(name: String, load: Load, script: Script, redactor: Arc<dyn Redactor>) -> Self {
        let mut descriptor = model::generic(&name);
        descriptor.backend = BackendKind::Fake;
        Self {
            descriptor,
            load,
            redactor,
            script,
            asked: AtomicU64::new(0),
            gaps: Arc::new(Mutex::new(Gaps::new(load))),
        }
    }

    fn gaps(&self) -> std::sync::MutexGuard<'_, Gaps> {
        self.gaps.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// `SplitMix64`.
fn mix(seed: u64, n: u64) -> u64 {
    let mut z = seed ^ n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[async_trait]
impl InferenceBackend for Paced {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        LANES
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let now = Instant::now();
        let since = {
            let mut gaps = self.gaps();
            gaps.begin(now);
            now.duration_since(gaps.started)
        };
        let n = self.asked.fetch_add(1, Ordering::Relaxed);
        let system = request
            .messages
            .first()
            .map_or("", |message| message.content.get().as_str());
        let said =
            |message: &&localrsi_types::inference::ChatMessage| message.role == ChatRole::Assistant;
        let turn = request.messages.iter().filter(said).count();
        let text = self.script.act(system, turn, mix(self.load.seed, 2 * n));
        let prompt: usize = request.messages.iter().map(|m| m.content.get().len()).sum();
        // A server has read the prompt long before its answer is there.
        drop(request);
        // Between half and one and a half times the mean, so that the calls do not end in step.
        let share = mix(self.load.seed, 2 * n + 1) as f64 / u64::MAX as f64;
        let call = Duration::from_secs_f64(self.load.call_ms(since) * (0.5 + share) / 1e3);
        let finished = CompletionChunk::Finished {
            reason: FinishReason::Stop,
            usage: TokenUsage {
                prompt_tokens: (prompt / 4) as u32,
                cached_prompt_tokens: 0,
                completion_tokens: (text.len() / 4).max(1) as u32,
            },
        };
        let delta = Redacted::text(&*self.redactor, &text);
        let gaps = Arc::clone(&self.gaps);
        let answer: Pin<Box<_>> = Box::pin(async move {
            tokio::time::sleep(call).await;
            Ok(CompletionChunk::Text { delta })
        });
        let end = async move {
            let mut gaps = gaps.lock().unwrap_or_else(PoisonError::into_inner);
            gaps.end(Instant::now());
            Ok(finished)
        };
        Ok(Box::pin(stream::once(answer).chain(stream::once(end))))
    }

    async fn load_adapter(&self, _adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn unload_adapter(&self, _adapter: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

// ---------------------------------------------------------------- the measurement

/// Runs the load in a process of its own and weighs it.
pub(super) async fn measure(exe: &Path, scratch: &Path, load: Load) -> anyhow::Result<Vec<Trial>> {
    let dir = scratch.join("swarm");
    private::build(&dir)?;
    let (place, seed) = (dir.clone(), load.seed);
    tokio::task::spawn_blocking(move || prepare(&place, seed)).await??;
    let log = dir.join("stderr.log");
    // It can quote whatever the process says, so nobody else reads it, whatever the umask (M-1).
    let stderr = private::create(&log)?;
    let mut child = tokio::process::Command::new(exe)
        .arg("__swarm-soak")
        .arg(&dir)
        .arg(serde_json::to_string(&load)?)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr)
        .kill_on_drop(true)
        .spawn()?;
    let started = Instant::now();
    let by_the_wall = SystemTime::now();
    let pid = child.id().context("the soak has ended at once")?;
    let mut samples: Vec<(f64, u64)> = Vec::new();
    let mut unread = 0u64;
    let mut every = tokio::time::interval(Duration::from_secs(SAMPLE_SECONDS));
    // Samples that are made up for all at once would be no samples of the time that was missed.
    every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let early = loop {
        every.tick().await;
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        let now = started.elapsed().as_secs_f64();
        let rss = tokio::task::spawn_blocking(move || super::rss_of(pid)).await?;
        unread += u64::from(rss.is_none());
        samples.extend(rss.map(|rss| (now, rss)));
        if now >= load.seconds() as f64 {
            break None;
        }
    };
    // The clock of the samples stands still while the machine sleeps. The other one does not.
    let suspended = by_the_wall.elapsed().unwrap_or_default();
    let suspended = suspended.saturating_sub(started.elapsed()).as_secs_f64();
    drop(child.stdin.take());
    let output = tokio::time::timeout(Duration::from_secs(120), child.wait_with_output()).await;
    let trace = output
        .ok()
        .and_then(Result::ok)
        .filter(|output| early.is_none() && output.status.success())
        .and_then(|output| serde_json::from_slice::<Value>(&output.stdout).ok());
    if trace.is_none() {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        let last: Vec<&str> = text.lines().rev().take(5).collect();
        tracing::warn!(?early, ?last, "the soak did not run to its end");
    }
    let status = if trace.is_some() { "ok" } else { "failed" };
    let buckets = trace.as_ref().map(|trace| trace["buckets"].clone());
    let overhead = Overhead::read(buckets.as_ref());
    let window = Window::new(load.warmup_seconds as f64, load.window_seconds as f64);
    let window = window.context("a soak without a window")?;
    let fit = Fit::of(&samples, window);
    // Both trials say what the load was and how well it was seen.
    let conditions = conditions(
        trace.as_ref(),
        Coverage::of(&samples, window),
        unread,
        suspended,
    );
    let trial = |unit: &str, mut values: Value| {
        if let Some(values) = values.as_object_mut() {
            values.extend(conditions.clone());
        }
        Trial {
            status,
            ..Trial::ok("localrsi", unit, load.seed, values)
        }
    };
    Ok(vec![
        trial(
            "sys7/overhead",
            json!({
                "agents": load.agents,
                "lanes": LANES,
                "steps": overhead.map(|o| o.steps),
                "p50_ms": overhead.map(|o| o.p50_ms),
                "p99_ms": overhead.map(|o| o.p99_ms),
                "gap_buckets_ms": buckets,
            }),
        ),
        trial(
            "sys8/soak",
            json!({
                "agents": load.agents,
                "lanes": LANES,
                "memo_bytes": MEMO_BYTES,
                "warmup_seconds": load.warmup_seconds,
                "window_seconds": load.window_seconds,
                "sample_seconds": SAMPLE_SECONDS,
                "mb_per_hour": fit.map(|fit| fit.mb_per_hour),
                "mb_per_hour_low": fit.map(|fit| fit.low),
                "mb_per_hour_high": fit.map(|fit| fit.high),
                "samples": samples,
            }),
        ),
    ])
}

/// What the receipt has to say about a soak whatever its result, in the trials of SYS-7 and SYS-8
/// alike. `trace` is the report of the process, if it came to its end.
fn conditions(
    trace: Option<&Value>,
    coverage: Coverage,
    unread: u64,
    suspended: f64,
) -> Map<String, Value> {
    let of_trace = |name: &str| trace.map_or(Value::Null, |trace| trace[name].clone());
    let entries = [
        ("model_calls", of_trace("calls")),
        ("expected_samples", json!(coverage.expected)),
        ("missing_samples", json!(coverage.missing())),
        ("unread_samples", json!(unread)),
        ("max_gap_seconds", json!(coverage.max_gap_seconds)),
        ("suspended_seconds", json!(suspended)),
        ("diagnostics", of_trace("diagnostics")),
    ];
    let entries = entries.map(|(name, value)| (name.to_owned(), value));
    entries.into_iter().collect()
}

/// The interval that is measured: from the end of the warm-up to the planned end, which is not in it
/// any more. Coverage and slope take their samples from here, so that no sample can be good for one
/// and not for the other (`11f`, P2-H6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Window {
    begins: f64,
    ends: f64,
}

impl Window {
    /// `None` if this is no interval. The numbers may come from a receipt.
    pub(super) fn new(warmup_seconds: f64, window_seconds: f64) -> Option<Self> {
        let ends = warmup_seconds + window_seconds;
        let is_one = warmup_seconds >= 0.0 && window_seconds > 0.0 && ends.is_finite();
        is_one.then_some(Self {
            begins: warmup_seconds,
            ends,
        })
    }

    /// Whole intervals of [`SAMPLE_SECONDS`].
    fn slots(&self) -> u64 {
        ((self.ends - self.begins) / SAMPLE_SECONDS as f64) as u64
    }

    fn slot(&self, at: f64) -> u64 {
        ((at - self.begins) / SAMPLE_SECONDS as f64) as u64
    }

    /// The samples of the window. The last one of a soak comes a moment after the end. It shows that
    /// the process was still there, and it is no measurement of the time before.
    fn samples<'a>(&self, all: &'a [(f64, u64)]) -> impl Iterator<Item = (f64, u64)> + 'a {
        let Self { begins, ends } = *self;
        let inside = move |(at, _): &(f64, u64)| (begins..ends).contains(at);
        all.iter().copied().filter(inside)
    }
}

/// How much of a window the samples show.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Coverage {
    /// Intervals of [`SAMPLE_SECONDS`] with a sample. Several in one of them count once.
    seen: u64,
    expected: u64,
    /// The longest time without a sample, also before the first one and after the last one.
    max_gap_seconds: f64,
    /// Each sample is later than the one before, also in the warm-up.
    ordered: bool,
}

impl Coverage {
    /// `samples` are seconds and bytes.
    fn of(samples: &[(f64, u64)], window: Window) -> Self {
        let expected = window.slots();
        let (mut seen, mut slot) = (0, None);
        let (mut last, mut gap) = (window.begins, 0.0f64);
        for (at, _) in window.samples(samples) {
            gap = gap.max(at - last);
            last = at;
            let this = window.slot(at);
            seen += u64::from(slot != Some(this) && this < expected);
            slot = Some(this);
        }
        Self {
            seen,
            expected,
            max_gap_seconds: gap.max(window.ends - last),
            ordered: samples.iter().all(|(at, _)| at.is_finite())
                && samples.is_sorted_by(|a, b| a.0 < b.0),
        }
    }

    const fn missing(&self) -> u64 {
        self.expected.saturating_sub(self.seen)
    }

    /// Whether a line through the samples says something about the window. The same rule holds for
    /// every profile: a short run may show less, but not from fewer samples than it planned.
    fn holds(&self) -> bool {
        self.ordered
            && self.seen >= MIN_SAMPLES
            && self.seen * 5 >= self.expected * 4
            && self.max_gap_seconds <= MAX_GAP_SECONDS
    }
}

/// The overhead of a step, from the gaps of a trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Overhead {
    pub(super) steps: u64,
    pub(super) p50_ms: f64,
    pub(super) p99_ms: f64,
}

impl Overhead {
    pub(super) fn read(buckets: Option<&Value>) -> Option<Self> {
        let read = |bucket: &Value| Some((bucket.get(0)?.as_f64()?, bucket.get(1)?.as_u64()?));
        let buckets: Vec<(f64, u64)> = buckets?
            .as_array()?
            .iter()
            .map(read)
            .collect::<Option<_>>()?;
        if !buckets.is_sorted_by(|a, b| a.0 < b.0) {
            return None;
        }
        let steps: u64 = buckets.iter().map(|(_, count)| count).sum();
        // Nearest rank, on the upper edge of its bucket.
        let rank = |q: f64| {
            let rank = ((q * steps as f64).ceil() as u64).max(1);
            let mut seen = 0;
            let mut upto = buckets.iter().skip_while(|(_, count)| {
                seen += count;
                seen < rank
            });
            upto.next().map(|(edge, _)| *edge)
        };
        // Below that, the 99th percentile is the maximum.
        (steps >= 100).then_some(())?;
        Some(Self {
            steps,
            p50_ms: rank(0.50)?,
            p99_ms: rank(0.99)?,
        })
    }
}

/// Least-squares line through the resident set in the window, with the 95% confidence interval
/// of its slope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Fit {
    pub(super) mb_per_hour: f64,
    pub(super) low: f64,
    pub(super) high: f64,
    pub(super) hours: f64,
}

impl Fit {
    /// `samples` are seconds and bytes. `None` if they do not cover the window ([`Coverage`]).
    ///
    /// Successive samples are not independent: memory that was taken stays taken. The usual
    /// standard error would be far too small, so this one is Newey and West's, with Bartlett
    /// weights over `1.3 sqrt(n)` lags. An estimate over so many lags varies itself, and the wider
    /// quantile of Kiefer and Vogelsang (2005) allows for that. The resident set moves in pages,
    /// which is an error of its own.
    pub(super) fn of(samples: &[(f64, u64)], window: Window) -> Option<Self> {
        const PAGE_MB: f64 = 16_384.0 / 1e6;
        if !Coverage::of(samples, window).holds() {
            return None;
        }
        let points: Vec<(f64, f64)> = window
            .samples(samples)
            .map(|(at, rss)| (at / 3_600.0, rss as f64 / 1e6))
            .collect();
        let n = points.len() as f64;
        let mean = |of: fn(&(f64, f64)) -> f64| points.iter().map(of).sum::<f64>() / n;
        let (x, y) = (mean(|p| p.0), mean(|p| p.1));
        let sxx: f64 = points.iter().map(|p| (p.0 - x).powi(2)).sum();
        let sxy: f64 = points.iter().map(|p| (p.0 - x) * (p.1 - y)).sum();
        if sxx <= 0.0 {
            return None;
        }
        let slope = sxy / sxx;
        let scores: Vec<f64> = points
            .iter()
            .map(|p| (p.0 - x) * (p.1 - y - slope * (p.0 - x)))
            .collect();
        let lags = (1.3 * n.sqrt()).ceil() as usize;
        let mut variance: f64 = scores.iter().map(|s| s * s).sum();
        for lag in 1..=lags {
            let weight = 1.0 - lag as f64 / (lags as f64 + 1.0);
            let products = scores.iter().zip(&scores[lag.min(scores.len())..]);
            variance += 2.0 * weight * products.map(|(a, b)| a * b).sum::<f64>();
        }
        let freedom = n - 2.0;
        let variance = variance.max(0.0) * n / freedom + sxx * PAGE_MB.powi(2) / 12.0;
        let share = lags as f64 / n;
        let wider = share * (2.9694 + share * (0.4160 - share * 0.5324));
        let error = (student_975(freedom) + wider) * variance.sqrt() / sxx;
        let (first, last) = (points.first()?.0, points.last()?.0);
        Some(Self {
            mb_per_hour: slope,
            low: slope - error,
            high: slope + error,
            hours: last - first,
        })
    }

    pub(super) fn read(values: &Map<String, Value>) -> Option<Self> {
        let read = |sample: &Value| Some((sample.get(0)?.as_f64()?, sample.get(1)?.as_u64()?));
        let samples = values.get("samples")?.as_array()?;
        let samples: Vec<(f64, u64)> = samples.iter().map(read).collect::<Option<_>>()?;
        let warmup = super::number(values, "warmup_seconds")?;
        let window = Window::new(warmup, super::number(values, "window_seconds")?)?;
        Self::of(&samples, window)
    }

    /// `None` if the window is too short to tell. One page of 16 KiB in a minute is 1 MB per hour,
    /// so a short run can only show a gross leak: more in its window than NFR-003 allows in an
    /// hour, beyond doubt.
    pub(super) fn verdict(&self) -> Option<bool> {
        if self.high < MAX_MB_PER_HOUR {
            Some(true)
        } else if self.low >= MAX_MB_PER_HOUR && self.low * self.hours >= MAX_MB_PER_HOUR {
            Some(false)
        } else {
            None
        }
    }
}

/// 97.5% quantile of Student's t, by the expansion of Cornish and Fisher. Within 1% from 3 degrees
/// of freedom.
fn student_975(freedom: f64) -> f64 {
    let z = 1.959_963_984_540_054_f64;
    let terms = [
        (z.powi(3) + z) / 4.0,
        (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / 96.0,
        (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z) / 384.0,
    ];
    let mut power = 1.0;
    terms.iter().fold(z, |sum, term| {
        power *= freedom;
        sum + term / power
    })
}

/// Why the trials cannot carry the release gate G-B4-10, if they cannot.
pub(super) fn too_short_for_a_release(raw: &[Value]) -> Option<String> {
    let soak = super::values(raw, "sys8/soak").next();
    let planned = soak.and_then(|(_, values)| {
        let warmup = super::number(values, "warmup_seconds")?;
        Some((warmup, super::number(values, "window_seconds")?))
    });
    let (warmup, window) = planned.unwrap_or_default();
    if warmup < RELEASE_WARMUP as f64 || window < RELEASE_WINDOW as f64 {
        return Some("SYS-8 needs 8 hours, the first of them as warm-up".to_owned());
    }
    // A sample may come late.
    let slack = 2.0 * SAMPLE_SECONDS as f64;
    let fit = soak.and_then(|(_, values)| Fit::read(values));
    let seen = fit.is_some_and(|fit| fit.hours * 3_600.0 + slack >= RELEASE_WINDOW as f64);
    (!seen).then(|| {
        format!(
            "SYS-8 needs a sample every {SAMPLE_SECONDS} s of its window: in order, at most a \
             fifth missing, and none for more than {MAX_GAP_SECONDS} s"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOAD: Load = Load::of(ProfileArg::Dev, 1);

    /// A sample every 5 s: `base` MB, `rate` MB per hour, and what `noise` adds in MB.
    fn samples(seconds: u64, rate: f64, noise: impl Fn(u64) -> f64) -> Vec<(f64, u64)> {
        (0..=seconds / 5)
            .map(|n| {
                let at = (n * 5) as f64;
                let mb = 40.0 + rate * at / 3_600.0 + noise(n);
                (at, (mb * 1e6) as u64)
            })
            .collect()
    }

    fn window(warmup: f64, seconds: f64) -> Window {
        Window::new(warmup, seconds).unwrap()
    }

    fn wobble(n: u64) -> f64 {
        mix(3, n) as f64 / u64::MAX as f64 - 0.5
    }

    #[test]
    fn sys8_the_slope_is_the_one_after_the_warm_up() {
        let mut grown = samples(3_600, 0.0, wobble);
        for (at, rss) in &mut grown {
            // 20 MB in the first quarter of an hour, and nothing after it.
            *rss += (20e6 * (*at).min(900.0) / 900.0) as u64;
        }
        assert!(Fit::of(&grown, window(0.0, 3_600.0)).unwrap().low > MAX_MB_PER_HOUR);
        let fit = Fit::of(&grown, window(900.0, 2_700.0)).unwrap();
        assert!(fit.mb_per_hour.abs() < 0.5 && (fit.hours - 0.75).abs() < 0.01);
        assert!(fit.low < 0.0 && 0.0 < fit.high && fit.high < 1.0, "{fit:?}");
        assert_eq!(fit.verdict(), Some(true));
    }

    #[test]
    fn sys8_a_leak_fails_and_a_short_window_does_not_pretend() {
        // The nightly window: 3 MB per hour, under noise of 1 MB.
        let leak = Fit::of(&samples(1_800, 3.0, wobble), window(0.0, 1_800.0)).unwrap();
        assert!((leak.mb_per_hour - 3.0).abs() < 1.0, "{leak:?}");
        assert_eq!(leak.verdict(), Some(false));
        // The same in a minute is lost in the noise, and that is no pass.
        let short = Fit::of(&samples(60, 3.0, wobble), window(0.0, 60.0)).unwrap();
        assert_eq!(short.verdict(), None, "{short:?}");
        // A gross leak shows in a minute too: 2 MB of it.
        let gross = Fit::of(&samples(60, 120.0, |n| wobble(n) / 10.0), window(0.0, 60.0)).unwrap();
        assert_eq!(gross.verdict(), Some(false), "{gross:?}");
        // The interval never gets narrower than the pages of the resident set.
        let flat = Fit::of(&samples(60, 0.0, |_| 0.0), window(0.0, 60.0)).unwrap();
        assert!(flat.high > 0.2 && flat.verdict() == Some(true), "{flat:?}");
        assert_eq!(Fit::of(&samples(10, 0.0, |_| 0.0), window(0.0, 10.0)), None);
    }

    /// `11f`, P2-H6: a flat line through a few samples is no proof that memory was flat.
    #[test]
    fn p2_h6_samples_that_do_not_cover_the_window_are_no_measurement() {
        const HOURS_7: f64 = 7.0 * 3_600.0;
        let flat = |at: &[f64]| at.iter().map(|at| (*at, 40_000_000)).collect::<Vec<_>>();
        let every = |seconds: u64| (0..=seconds / 5).map(|n| (n * 5) as f64);
        let read = |samples: &[(f64, u64)], seconds: f64| {
            let values =
                json!({"warmup_seconds": 0, "window_seconds": seconds, "samples": samples});
            Fit::read(values.as_object().unwrap())
        };
        let refused = |samples: &[(f64, u64)], seconds: f64| {
            assert_eq!(Fit::of(samples, window(0.0, seconds)), None);
            assert_eq!(read(samples, seconds), None);
        };
        let whole = flat(&every(7 * 3_600).collect::<Vec<_>>());
        assert_eq!(read(&whole, HOURS_7).unwrap().verdict(), Some(true));

        // Four of 5,040, at the ends and in between.
        refused(&flat(&[0.0, 8_400.0, 16_800.0, HOURS_7]), HOURS_7);
        // As many as were planned, but all at the ends.
        let ends = (0..5_040).map(|n| {
            if n < 2_520 {
                n as f64 / 1e3
            } else {
                HOURS_7 + n as f64
            }
        });
        refused(&flat(&ends.collect::<Vec<_>>()), HOURS_7);
        // Not in order, twice at the same time, and no time at all. In the warm-up as well.
        for (at, seconds) in [(700, 3_490.0), (700, 3_495.0), (700, f64::NAN)] {
            let mut samples = whole.clone();
            samples[at].0 = seconds;
            assert_eq!(Fit::of(&samples, window(0.0, HOURS_7)), None, "{seconds}");
            assert_eq!(Fit::of(&samples, window(3_600.0, HOURS_7 - 3_600.0)), None);
        }
        // Without a minute in the middle, at the beginning or at the end, although 99% are there.
        for hole in [600.0..665.0, -1.0..65.0, HOURS_7 - 65.0..HOURS_7 + 1.0] {
            let mut samples = whole.clone();
            samples.retain(|(at, _)| !hole.contains(at));
            refused(&samples, HOURS_7);
        }
        // Three of four are too few, and five of six are enough, without any long gap.
        let some = |n: usize| {
            let kept = whole.iter().enumerate().filter(|(at, _)| at % n != 0);
            kept.map(|(_, sample)| *sample).collect::<Vec<_>>()
        };
        refused(&some(4), HOURS_7);
        assert!(read(&some(6), HOURS_7).is_some());
        // The same rule holds for a run of a minute.
        let minute = flat(&every(60).collect::<Vec<_>>());
        assert!(read(&minute, 60.0).is_some());
        refused(&minute[..9], 60.0);

        let coverage = Coverage::of(&some(4), window(0.0, HOURS_7));
        assert_eq!((coverage.expected, coverage.missing()), (5_040, 1_260));
        assert!(
            (coverage.max_gap_seconds - 10.0).abs() < 1e-9,
            "{coverage:?}"
        );
    }

    /// `11f`, P2-H6: one slot too few, and the last sample 1 ms after the end. That one used to be a
    /// slot of its own, and the slope passed.
    #[test]
    fn p2_h6_a_sample_after_the_end_is_not_in_the_window() {
        for (profile, seen, slots) in [
            (ProfileArg::Dev, 9, 12),
            (ProfileArg::Nightly, 287, 360),
            (ProfileArg::Gate, 4_031, 5_040),
        ] {
            let load = Load::of(profile, 1);
            let (warmup, seconds) = (load.warmup_seconds as f64, load.window_seconds as f64);
            let here = window(warmup, seconds);
            assert_eq!(here.slots(), slots);
            // Spread out, so that no gap is longer than two slots.
            let left_out = |missing: u64| {
                let slot = move |n: u64| n * slots / missing + 1;
                (0..missing).map(slot).collect::<Vec<_>>()
            };
            let with = |seen: u64| {
                let left_out = left_out(slots - seen);
                let before = (0..load.warmup_seconds / 5).map(|n| (n * 5) as f64);
                let kept = (0..slots).filter(|slot| !left_out.contains(slot));
                let kept = kept.map(|slot| warmup + (slot * 5) as f64);
                let at = before.chain(kept).chain([warmup + seconds + 0.001]);
                at.map(|at| (at, 40_000_000)).collect::<Vec<_>>()
            };
            let read = |samples: &[(f64, u64)]| {
                let values = json!({"warmup_seconds": warmup, "window_seconds": seconds,
                    "samples": samples});
                Fit::read(values.as_object().unwrap())
            };
            let few = with(seen);
            let coverage = Coverage::of(&few, here);
            assert_eq!((coverage.seen, coverage.expected), (seen, slots));
            assert!(coverage.max_gap_seconds <= 10.0 && coverage.ordered);
            assert!(!coverage.holds(), "{coverage:?}");
            assert_eq!((Fit::of(&few, here), read(&few)), (None, None));
            // As many more as you like do not help, nor does one at the very end.
            let mut more = few.clone();
            more.extend((1..100).map(|n| (warmup + seconds + (n * 5) as f64, 40_000_000)));
            assert_eq!(Coverage::of(&more, here), coverage);
            let last = few.len() - 1;
            more = few.clone();
            more[last].0 = warmup + seconds;
            assert_eq!(Coverage::of(&more, here), coverage);

            // One slot more is enough, and what comes after the end does not move the line.
            let enough = with(seen + 1);
            assert!(Coverage::of(&enough, here).holds());
            let fit = read(&enough).unwrap();
            assert!(fit.hours * 3_600.0 < seconds);
            let mut grown = enough.clone();
            grown.extend((1..9).map(|n| (warmup + seconds + (n * 5) as f64, n * 1_000_000_000)));
            assert_eq!(Fit::of(&grown, here), Some(fit));
        }
        // What a receipt may say, and what is no interval.
        for (warmup, seconds) in [
            (-1.0, 60.0),
            (0.0, 0.0),
            (0.0, f64::NAN),
            (f64::MAX, f64::MAX),
        ] {
            assert_eq!(Window::new(warmup, seconds), None);
        }
    }

    /// `11f`, P2-H6: a receipt without a verdict says why the load was missing.
    #[test]
    fn p2_h6_the_receipt_has_calls_gaps_and_pauses() {
        let run = localrsi_types::id::RunId([1; 16]);
        let mut now = (*localrsi_swarm::snapshot_channel(run).1.latest()).clone();
        let mut watch = Watch::default();
        for (status, memory, governed) in [
            (RunStatus::Running, MemoryLevel::Normal, 20),
            (RunStatus::Paused, MemoryLevel::Emergency, 50),
            (RunStatus::Paused, MemoryLevel::Emergency, 49),
            (RunStatus::Running, MemoryLevel::Soft, 36),
            (RunStatus::Paused, MemoryLevel::Soft, 36),
        ] {
            (now.status, now.memory, now.governed_bytes) = (status, memory, governed);
            watch.swarm(2.0, &now);
        }
        let host = |percent: Option<u8>, thermal| HostSample {
            on_battery: percent.map(|percent| percent < 50),
            battery_percent: percent,
            thermal,
            free_disk_bytes: Some(7),
            ..HostSample::default()
        };
        watch.host(5.0, &host(Some(60), Some(ThermalState::Fair)));
        watch.host(5.0, &host(Some(13), Some(ThermalState::Serious)));
        watch.host(5.0, &host(None, None));
        let trace = json!({"calls": 77, "buckets": [], "diagnostics": watch});
        let samples = samples(60, 0.0, |_| 0.0);
        let coverage = Coverage::of(&samples[..11], window(0.0, 60.0));
        let said = Value::Object(conditions(Some(&trace), coverage, 2, 0.5));
        assert_eq!(
            said,
            json!({
                "model_calls": 77, "expected_samples": 12, "missing_samples": 1,
                "unread_samples": 2, "max_gap_seconds": 10.0, "suspended_seconds": 0.5,
                "diagnostics": {
                    "seconds": 10.0, "pauses": 2, "paused_seconds": 6.0,
                    "memory_seconds": {"normal": 2.0, "soft": 4.0, "hard": 0.0, "emergency": 4.0},
                    "peak_governed_bytes": 50, "on_battery_seconds": 5.0,
                    "min_battery_percent": 13, "hottest": "serious", "min_free_disk_bytes": 7,
                },
            })
        );
        // Also when the process died: then only the parent knows something.
        let said = conditions(None, coverage, 0, 0.0);
        assert_eq!(said["model_calls"], Value::Null);
        assert_eq!(said["missing_samples"], json!(1));
    }

    /// M-1: what the process says on its standard error is for its owner alone, whatever the umask
    /// is and whoever made the file.
    #[cfg(unix)]
    #[tokio::test]
    async fn m1_the_log_of_the_soak_is_private() {
        use std::os::unix::fs::PermissionsExt as _;
        let scratch = tempfile::tempdir().unwrap();
        let log = scratch.path().join("swarm/stderr.log");
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        std::fs::write(&log, "older").unwrap();
        std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o666)).unwrap();
        // A process that ends at once. Its trials have failed, and its log is there.
        let load = Load::of(ProfileArg::Smoke, 1);
        let ended = measure(Path::new("/usr/bin/false"), scratch.path(), load).await;
        let trials = ended.unwrap();
        assert!(trials.iter().all(|trial| trial.status == "failed"));
        for trial in &trials {
            assert_eq!(trial.values["missing_samples"], json!(4), "{}", trial.unit);
        }
        let mode = std::fs::metadata(&log).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(std::fs::read(&log).unwrap(), b"");
    }

    /// Memory that was taken stays taken, so neighbours are alike. With the usual standard error
    /// most of these walks, which have no trend, would be called a leak.
    #[test]
    fn sys8_the_interval_allows_for_samples_that_depend_on_each_other() {
        let mut alarms = 0;
        for walk in 0..200u64 {
            let mut level = 0.0;
            let points: Vec<(f64, u64)> = (0..360u64)
                .map(|n| {
                    let step = mix(walk, n) as f64 / u64::MAX as f64 - 0.5;
                    level = 0.7 * level + step;
                    ((n * 5) as f64, ((40.0 + level) * 1e6) as u64)
                })
                .collect();
            let fit = Fit::of(&points, window(0.0, 1_800.0)).unwrap();
            alarms += u32::from(fit.low > 0.0 || fit.high < 0.0);
        }
        // In 3,000 walks of this length it is 8.5%, and 5.8% at the length of a release.
        assert!((1..30).contains(&alarms), "{alarms} of 200");
    }

    #[test]
    fn student_quantiles_match_the_table() {
        for (freedom, expected) in [(4.0, 2.776), (11.0, 2.201), (30.0, 2.042), (1e6, 1.960)] {
            let found = student_975(freedom);
            assert!(
                (found - expected).abs() < 0.01 * expected,
                "{freedom}: {found}"
            );
        }
    }

    #[test]
    fn sys7_gaps_run_from_an_end_to_the_next_start() {
        let load = Load {
            warmup_seconds: 0,
            ..LOAD
        };
        let mut gaps = Gaps::new(load);
        let ms = |n: u64| gaps_start() + Duration::from_millis(n);
        // Two lanes are filled for the first time, which is no gap.
        gaps.started = ms(0);
        gaps.begin(ms(0));
        gaps.begin(ms(0));
        for n in 1..=100 {
            gaps.end(ms(100 * n));
            let gap = if n == 50 { 40 } else { 2 };
            gaps.begin(ms(100 * n + gap));
        }
        let report = gaps.report();
        assert_eq!(report["calls"], json!(102));
        let overhead = Overhead::read(Some(&report["buckets"])).unwrap();
        assert_eq!(overhead.steps, 100);
        assert!((2.0..2.03).contains(&overhead.p50_ms), "{overhead:?}");
        assert!((2.0..2.03).contains(&overhead.p99_ms), "{overhead:?}");
        gaps.end(ms(20_000));
        gaps.begin(ms(20_041));
        let report = gaps.report();
        let overhead = Overhead::read(Some(&report["buckets"])).unwrap();
        assert!((40.0..42.0).contains(&overhead.p99_ms), "{overhead:?}");
        // What happens in the warm-up does not count.
        let mut warm = Gaps::new(LOAD);
        warm.started = ms(0);
        warm.end(ms(1));
        warm.begin(ms(2));
        assert_eq!(warm.report()["buckets"], json!([]));
        assert_eq!(Overhead::read(Some(&json!([[1.0, 5]]))), None, "too few");
        assert_eq!(Overhead::read(Some(&json!([[2.0, 500], [1.0, 5]]))), None);
    }

    fn gaps_start() -> Instant {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        *START.get_or_init(Instant::now)
    }

    /// A run that has used up its agents ends before its window, and nothing is measured.
    #[test]
    fn the_agents_last_until_the_end_of_every_profile() {
        for profile in [
            ProfileArg::Smoke,
            ProfileArg::Dev,
            ProfileArg::Nightly,
            ProfileArg::Gate,
        ] {
            let load = Load::of(profile, 1);
            let seconds = load.seconds() as f64;
            // No machine is faster than its lanes.
            let burst = load.burst_seconds as f64 * f64::from(LANES) * 1e3 / BURST_CALL_MS;
            let turns = burst + turns_per_second(seconds) * seconds;
            let there = f64::from(load.agents) * AGENT_TURNS;
            assert!(1.25 * turns < there, "{turns} of {there}");
        }
    }

    /// `11f`, section 10: the process that is weighed reads what its parent has made: the claims it
    /// would have made itself, and little enough to keep.
    #[test]
    fn the_script_says_what_the_database_would() {
        let scratch = tempfile::tempdir().unwrap();
        prepare(scratch.path(), 1).unwrap();
        let text = std::fs::read(scratch.path().join(SCRIPT)).unwrap();
        assert!(text.len() < 16 * 1_024, "{} bytes", text.len());
        let script: Script = serde_json::from_slice(&text).unwrap();
        let db = trapbench::generate(1, "S1-1", trapbench::Scale::Smoke).unwrap();
        assert_eq!(script, Script::of(&db));
        let columns = &db.table(&db.outcome_table).unwrap().columns;
        let mut different = std::collections::BTreeSet::new();
        for pick in 0..600 {
            let measure = [Measure::Rate, Measure::MeanAmount][(pick / 2 % 2) as usize];
            let column = columns[2 + (pick % 2) as usize].clone();
            let claim = script.claim(pick);
            assert_eq!(claim, Script::action(&db, column, measure, 1 + pick / 4));
            different.insert(claim);
        }
        assert_eq!(different.len(), 600);
        assert_eq!(script.claim(600), script.claim(0));
        assert!(scratch.path().join(DATA).is_dir() && scratch.path().join(ONTOLOGY).is_file());
    }

    /// Found when a battery at 13% paused the swarm: no step was slow and no byte was added.
    #[test]
    fn a_swarm_that_stood_still_proves_nothing() {
        let soak = json!({"warmup_seconds": 30, "window_seconds": 60});
        let share = |steps| {
            let overhead = Overhead {
                steps,
                p50_ms: 1.0,
                p99_ms: 2.0,
            };
            load_share(Some(overhead), soak.as_object().unwrap()).unwrap()
        };
        assert!((share(1_260) - 1.0).abs() < 1e-9);
        assert!(share(1_100) >= MIN_LOAD && share(900) < MIN_LOAD);
        assert_eq!(load_share(None, soak.as_object().unwrap()), Some(0.0));
        assert_eq!(load_share(None, &Map::new()), None);
    }

    #[test]
    fn a_release_needs_the_whole_soak() {
        let of = |warmup: u64, seconds: u64, samples: &[(f64, u64)]| {
            vec![json!({"unit": "sys8/soak", "status": "ok",
                "values": {"warmup_seconds": warmup, "samples": samples,
                    "window_seconds": seconds.saturating_sub(warmup)}})]
        };
        let raw = |warmup: u64, seconds: u64| of(warmup, seconds, &samples(seconds, 0.0, |_| 0.0));
        assert_eq!(too_short_for_a_release(&raw(3_600, 8 * 3_600)), None);
        assert!(too_short_for_a_release(&raw(3_600, 600)).is_some());
        assert!(too_short_for_a_release(&raw(900, 2_700)).is_some());
        assert!(too_short_for_a_release(&raw(0, 8 * 3_600)).is_some());
        // The first and the last sample alone do not make 8 hours.
        let few = [3_600.0, 12_000.0, 20_400.0, 28_800.0].map(|at| (at, 40_000_000));
        let refused = too_short_for_a_release(&of(3_600, 8 * 3_600, &few));
        assert!(refused.unwrap().contains("every 5 s"));
        assert!(too_short_for_a_release(&[]).is_some());
        let gate = Load::of(ProfileArg::Gate, 1);
        assert_eq!(gate.seconds(), 8 * 3_600);
        assert_eq!(Load::of(ProfileArg::Nightly, 1).window_seconds, 30 * 60);
    }

    /// An overnight soak has as many agents as a short one, and they must last until its end.
    #[test]
    fn the_agents_last_as_long_as_the_soak() {
        for profile in [ProfileArg::Dev, ProfileArg::Nightly, ProfileArg::Gate] {
            let load = Load::of(profile, 1);
            let turns: f64 = (0..load.seconds())
                .map(|at| f64::from(LANES) * 1e3 / load.call_ms(Duration::from_secs(at)))
                .sum();
            assert!(turns < 1.5 * TURNS, "{turns}");
            let last = load.call_ms(Duration::from_secs(load.seconds()));
            assert!((6_000.0..60_000.0).contains(&last), "{last}");
        }
    }
}
