//! Phase 3B only: the load of the memory gate (`07` section 7.4, design in `02` section 5.2).
//!
//! 1,000 live agents move through the arena while the real stores, schema and recipes carry every
//! transition. The model and the tools are timers with seeded jitter. This is a load, not the
//! scheduler: order of service is first in, first out, and there is no policy.

use std::{
    io,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicU64, atomic::Ordering},
    time::Duration,
};

use localrsi_types::{
    control::{AgentActivity as State, AgentCell},
    error::Cause,
    id::{AgentId, ContentHash, HypothesisId, RunId, StepId},
    inference::TokenUsage,
    schema,
    swarm::{StepKind, SwarmEvent, SwarmEventKind},
    time::UnixMillis,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use sqlx::{SqliteConnection, SqlitePool};
use tokio::{
    sync::{Semaphore, broadcast, mpsc},
    time::{Instant, interval, sleep, sleep_until},
};

use crate::{
    SnapshotWriter,
    core::arena::{AgentSlot, NONE, SLOTS, arena},
    snapshot_channel,
    store::{
        access::Packed,
        recipes::Recipe,
        sqlite::{Databases, Value, change, execute},
    },
};

/// `02` section 5.2.
const LANES: usize = 128;
const FIRST_MESSAGES: u16 = 20;
const LAST_MESSAGES: u16 = 24;
const MESSAGE_BYTES: usize = 4096;
/// ARC-20.
const PROMPTS: usize = 8;
const WRITE_QUEUE: usize = 256;
const GROUP: usize = 64;
const EPOCH_TURNS: u32 = 64;
const ISLANDS: u8 = 8;
const CALL_TOKENS: i64 = 9_000;

#[derive(Debug, Clone, Copy)]
pub struct Load {
    /// At most 1,000. With 0 the stores, tasks and channels exist and nothing moves.
    pub agents: u32,
    pub seconds: u64,
    pub seed: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Report {
    pub agents: u32,
    pub seconds: u64,
    pub seed: u64,
    /// Creating the agents and their first 20 messages. Not part of `seconds`.
    pub setup_ms: u64,
    /// Changes of `AgentSlot::state`.
    pub transitions: u64,
    pub model_steps: u64,
    pub tool_steps: u64,
    pub slots_reused: u64,
    pub transactions: u64,
    pub epochs: u32,
    pub events_seen: u64,
    pub events_lagged: u64,
    pub snapshots: u64,
    pub peak_busy_lanes: usize,
    pub peak_awaiting_tool: usize,
    pub state_db_bytes: u64,
    pub wal_peak_bytes: u64,
}

/// A message as it is stored: its hash is taken over the plain text.
struct Message {
    hash: ContentHash,
    raw_bytes: usize,
    zstd: Vec<u8>,
}

/// Everything one slot asks the writer to make durable together. At most one per slot is on its
/// way, so the ingress of the coordinator cannot fill up while the writer waits for it.
struct Write {
    slot: u32,
    ops: Vec<Op>,
}

enum Op {
    Open(Step),
    Close {
        step: Step,
        message: Message,
        position: u16,
    },
    /// A tool result supports one hypothesis and ends the turn of `model_step`.
    Evidence {
        model_step: StepId,
        hypothesis: HypothesisId,
        agent: AgentId,
        island: u8,
        score: f64,
        epoch: u32,
    },
    /// The next agent starts from the first messages of the last one: same prompt, same blobs.
    Replace {
        finished: AgentId,
        next: AgentId,
        island: u8,
    },
    CloseEpoch {
        epoch: u32,
    },
}

#[derive(Clone, Copy)]
struct Step {
    id: StepId,
    agent: AgentId,
    index: u16,
    kind: StepKind,
    input: ContentHash,
    visible_epoch: u32,
}

enum Event {
    Durable { slot: u32 },
    Generated { slot: u32, message: Message },
    ToolDone { slot: u32, message: Message },
    Failed(Cause),
}

/// Runs the load in `project_dir`, then checks what the stores contain.
pub async fn run(project_dir: &Path, load: Load) -> Result<Report, Cause> {
    if load.agents > 1000 {
        return Err("at most 1,000 agents".into());
    }
    let run_id = RunId::derive(&[b"soak", &load.seed.to_le_bytes()]);
    let databases = Arc::new(Databases::open(project_dir, run_id).await?);
    let started = Instant::now();
    let slots = set_up(&databases.state, run_id, load).await?;
    databases.checkpoint(true).await?;
    let setup_ms = millis(started.elapsed());

    let (events, observer) = broadcast::channel(1024);
    let (snapshots, source) = snapshot_channel(run_id);
    let watched = tokio::spawn(watch_events(observer));
    let screen = tokio::spawn(async move {
        // The TUI redraws at 30 frames per second and must never hold up the coordinator.
        let mut ticks = interval(Duration::from_millis(33));
        loop {
            ticks.tick().await;
            std::hint::black_box(source.latest().agents.len());
        }
    });
    let (ingress, inbox) = mpsc::channel(SLOTS);
    let (writes, queue) = mpsc::channel(WRITE_QUEUE);
    let transactions = Arc::new(AtomicU64::new(0));
    let writer = tokio::spawn(write_groups(
        databases.clone(),
        run_id,
        queue,
        ingress.clone(),
        events,
        transactions.clone(),
    ));
    let run_dir = project_dir.join("runs").join(run_id.to_string());
    let (epoch_closed, epochs) = mpsc::channel(1);
    let checkpoints = tokio::spawn(checkpoint(
        databases.clone(),
        run_dir.join("state.db-wal"),
        epochs,
    ));
    let coordinator = Coordinator {
        run_id,
        load,
        slots,
        ready: Fifo::default(),
        busy_lanes: 0,
        awaiting_tool: 0,
        epoch: 1,
        applied: 0,
        report: Report {
            agents: load.agents,
            seconds: load.seconds,
            seed: load.seed,
            setup_ms,
            ..Report::default()
        },
        effects: Effects {
            seed: load.seed,
            readers: databases.readers.clone(),
            prompts: Arc::new(Semaphore::new(PROMPTS)),
            ingress,
        },
        writes,
        epoch_closed,
        snapshots,
    };
    let mut report = coordinator.drive(inbox).await?;
    writer.await??;
    report.wal_peak_bytes = checkpoints.await??;
    screen.abort();
    (report.events_seen, report.events_lagged) = watched.await?;
    report.transactions = transactions.load(Ordering::Relaxed);
    check(&databases.state, run_id, &report).await?;
    databases.close().await;
    report.state_db_bytes = std::fs::metadata(run_dir.join("state.db"))?.len();
    Ok(report)
}

// ---------------------------------------------------------------- coordinator

/// Intrusive list through `AgentSlot::queue_next`.
struct Fifo {
    head: u32,
    tail: u32,
}

impl Default for Fifo {
    fn default() -> Self {
        Self {
            head: NONE,
            tail: NONE,
        }
    }
}

impl Fifo {
    fn push(&mut self, slots: &mut [AgentSlot], slot: u32) {
        slots[slot as usize].queue_next = NONE;
        slots[slot as usize].queue_prev = self.tail;
        match self.tail {
            NONE => self.head = slot,
            tail => slots[tail as usize].queue_next = slot,
        }
        self.tail = slot;
    }

    fn pop(&mut self, slots: &mut [AgentSlot]) -> Option<u32> {
        let slot = self.head;
        if slot == NONE {
            return None;
        }
        self.head = slots[slot as usize].queue_next;
        match self.head {
            NONE => self.tail = NONE,
            head => slots[head as usize].queue_prev = NONE,
        }
        slots[slot as usize].queue_next = NONE;
        Some(slot)
    }
}

/// The only owner of the arena.
struct Coordinator {
    run_id: RunId,
    load: Load,
    slots: Box<[AgentSlot]>,
    ready: Fifo,
    busy_lanes: usize,
    awaiting_tool: usize,
    epoch: u32,
    applied: u32,
    report: Report,
    effects: Effects,
    writes: mpsc::Sender<Write>,
    epoch_closed: mpsc::Sender<()>,
    snapshots: SnapshotWriter,
}

impl Coordinator {
    async fn drive(mut self, mut inbox: mpsc::Receiver<Event>) -> Result<Report, Cause> {
        let end = Instant::now() + Duration::from_secs(self.load.seconds);
        let mut frames = interval(Duration::from_millis(250));
        for slot in 0..self.load.agents {
            self.enter(slot, State::Ready);
            self.ready.push(&mut self.slots, slot);
        }
        while Instant::now() < end {
            while self.busy_lanes < LANES
                && let Some(slot) = self.ready.pop(&mut self.slots)
            {
                self.busy_lanes += 1;
                self.report.peak_busy_lanes = self.report.peak_busy_lanes.max(self.busy_lanes);
                self.enter(slot, State::Leased);
                let step = self.new_step(slot, StepKind::Model);
                self.write(slot, vec![Op::Open(step)]).await?;
            }
            tokio::select! {
                Some(event) = inbox.recv() => self.on(event).await?,
                _ = frames.tick() => self.publish(),
                () = sleep_until(end) => {}
            }
        }
        // Nothing new starts. Every step in flight still ends, so the final state is quiet.
        while self.slots.iter().any(|slot| in_flight(slot.state)) {
            match inbox.recv().await {
                Some(event) => self.on(event).await?,
                None => break,
            }
        }
        self.report.epochs = self.epoch - 1;
        Ok(self.report)
    }

    fn enter(&mut self, slot: u32, state: State) {
        self.slots[slot as usize].state = state;
        self.slots[slot as usize].state_since_ms = now().0;
        self.report.transitions += 1;
    }

    async fn write(&self, slot: u32, ops: Vec<Op>) -> Result<(), Cause> {
        let sent = self.writes.send(Write { slot, ops }).await;
        sent.map_err(|_| "the writer stopped".into())
    }

    fn new_step(&mut self, slot: u32, kind: StepKind) -> Step {
        let agent = &mut self.slots[slot as usize];
        let index = agent.next_step;
        let id = StepId::derive(&[
            &self.run_id.0,
            &agent.agent_id.0,
            &index.to_le_bytes(),
            kind_name(kind).as_bytes(),
            &agent.transcript_head.0,
        ]);
        agent.next_step += 1;
        if kind == StepKind::Model {
            agent.step_id = id;
            agent.visible_epoch = self.epoch - 1;
        }
        agent.input_hash = agent.transcript_head;
        Step {
            id,
            agent: agent.agent_id,
            index,
            kind,
            input: agent.input_hash,
            visible_epoch: self.epoch - 1,
        }
    }

    /// The step that `new_step` made last for this slot.
    fn open_step(&self, slot: u32, kind: StepKind) -> Step {
        let agent = &self.slots[slot as usize];
        let index = agent.next_step - 1;
        Step {
            id: StepId::derive(&[
                &self.run_id.0,
                &agent.agent_id.0,
                &index.to_le_bytes(),
                kind_name(kind).as_bytes(),
                &agent.input_hash.0,
            ]),
            agent: agent.agent_id,
            index,
            kind,
            input: agent.input_hash,
            visible_epoch: self.epoch - 1,
        }
    }

    fn append(&mut self, slot: u32, message: &Message) -> u16 {
        let agent = &mut self.slots[slot as usize];
        let position = agent.transcript_len;
        agent.transcript_len += 1;
        let parts: [&[u8]; 2] = [&agent.transcript_head.0, &message.hash.0];
        agent.transcript_head = ContentHash::of_parts("localrsi.transcript.v1", &parts);
        agent.tail.rotate_left(1);
        agent.tail[3] = message.hash;
        position
    }

    async fn on(&mut self, event: Event) -> Result<(), Cause> {
        match event {
            Event::Failed(cause) => Err(cause),
            Event::Durable { slot: NONE } => Ok(()),
            Event::Durable { slot } => self.durable(slot).await,
            Event::Generated { slot, message } => {
                self.busy_lanes -= 1;
                self.report.model_steps += 1;
                let step = self.open_step(slot, StepKind::Model);
                let position = self.append(slot, &message);
                let tool = self.new_step(slot, StepKind::Sql);
                self.enter(slot, State::Held);
                let close = Op::Close {
                    step,
                    message,
                    position,
                };
                self.write(slot, vec![close, Op::Open(tool)]).await
            }
            Event::ToolDone { slot, message } => self.tool_done(slot, message).await,
        }
    }

    /// What follows once the last write of a slot is on disk.
    async fn durable(&mut self, slot: u32) -> Result<(), Cause> {
        let agent = &self.slots[slot as usize];
        match agent.state {
            State::Leased => {
                self.effects.generate(slot, agent);
                self.enter(slot, State::Generating);
            }
            State::Held => {
                self.effects.query(slot, agent);
                self.awaiting_tool += 1;
                self.report.peak_awaiting_tool =
                    self.report.peak_awaiting_tool.max(self.awaiting_tool);
                self.enter(slot, State::AwaitSql);
            }
            State::AwaitVerify if agent.transcript_len >= LAST_MESSAGES => {
                let next = AgentId::derive(&[
                    &self.run_id.0,
                    &slot.to_le_bytes(),
                    &(agent.generation + 1).to_le_bytes(),
                ]);
                let (finished, island) = (agent.agent_id, agent.island);
                self.enter(slot, State::Finished);
                let replace = Op::Replace {
                    finished,
                    next,
                    island,
                };
                self.write(slot, vec![replace]).await?;
            }
            State::Finished => {
                let agent = &mut self.slots[slot as usize];
                let next = AgentId::derive(&[
                    &self.run_id.0,
                    &slot.to_le_bytes(),
                    &(agent.generation + 1).to_le_bytes(),
                ]);
                *agent = AgentSlot {
                    agent_id: next,
                    generation: agent.generation + 1,
                    island: agent.island,
                    transcript_head: ContentHash::of_parts("localrsi.transcript.v1", &[&next.0]),
                    transcript_len: FIRST_MESSAGES,
                    ..AgentSlot::vacant()
                };
                self.report.slots_reused += 1;
                self.enter(slot, State::Ready);
                self.ready.push(&mut self.slots, slot);
            }
            _ => {
                self.enter(slot, State::Ready);
                self.ready.push(&mut self.slots, slot);
            }
        }
        Ok(())
    }

    async fn tool_done(&mut self, slot: u32, message: Message) -> Result<(), Cause> {
        self.awaiting_tool -= 1;
        self.report.tool_steps += 1;
        let step = self.open_step(slot, StepKind::Sql);
        let hash = message.hash;
        let position = self.append(slot, &message);
        self.enter(slot, State::AwaitVerify);
        let agent = &mut self.slots[slot as usize];
        agent.hypotheses += 1;
        agent.tool_calls += 1;
        let evidence = Op::Evidence {
            model_step: agent.step_id,
            hypothesis: HypothesisId::derive(&[&self.run_id.0, &agent.agent_id.0, &hash.0]),
            agent: agent.agent_id,
            island: agent.island,
            score: f64::from(hash.0[0]) / 255.0,
            epoch: self.epoch,
        };
        let close = Op::Close {
            step,
            message,
            position,
        };
        self.write(slot, vec![close, evidence]).await?;
        self.applied += 1;
        if self.applied == EPOCH_TURNS {
            self.applied = 0;
            let epoch = self.epoch;
            self.epoch += 1;
            self.write(NONE, vec![Op::CloseEpoch { epoch }]).await?;
            // A checkpoint that still runs covers this epoch too.
            self.epoch_closed.try_send(()).ok();
        }
        Ok(())
    }

    fn publish(&mut self) {
        let live = &self.slots[..self.load.agents as usize];
        let agents = live.iter().map(|slot| AgentCell {
            activity: slot.state,
            skeptic: false,
            island: slot.island,
            rung: slot.rung,
            step: slot.next_step,
            route: slot.backend,
            class: slot.class,
        });
        let agents = agents.collect();
        self.snapshots.update(|snapshot| {
            snapshot.at = now();
            snapshot.agents = agents;
        });
        self.report.snapshots += 1;
    }
}

const fn in_flight(state: State) -> bool {
    !matches!(state, State::Parked | State::Ready)
}

// ---------------------------------------------------------------- effects

/// Starts the tasks that stand for the model and the database.
struct Effects {
    seed: u64,
    readers: SqlitePool,
    prompts: Arc<Semaphore>,
    ingress: mpsc::Sender<Event>,
}

impl Effects {
    fn random(&self, agent: &AgentSlot) -> ChaCha8Rng {
        ChaCha8Rng::from_seed(
            ContentHash::of_parts(
                "soak",
                &[
                    &self.seed.to_le_bytes(),
                    &agent.agent_id.0,
                    &agent.next_step.to_le_bytes(),
                ],
            )
            .0,
        )
    }

    fn generate(&self, slot: u32, agent: &AgentSlot) {
        let mut random = self.random(agent);
        let (agent_id, readers) = (agent.agent_id, self.readers.clone());
        let (prompts, ingress) = (self.prompts.clone(), self.ingress.clone());
        tokio::spawn(async move {
            let work = async {
                let permit = prompts.acquire().await?;
                std::hint::black_box(prompt(&readers, agent_id).await?);
                drop(permit);
                sleep(Duration::from_millis(random.random_range(250..750))).await;
                encode(&text(&mut random))
            };
            let event = match work.await {
                Ok(message) => Event::Generated { slot, message },
                Err(cause) => Event::Failed(cause),
            };
            ingress.send(event).await.ok();
        });
    }

    fn query(&self, slot: u32, agent: &AgentSlot) {
        let mut random = self.random(agent);
        let ingress = self.ingress.clone();
        tokio::spawn(async move {
            sleep(Duration::from_millis(random.random_range(20..200))).await;
            let event = match encode(&text(&mut random)) {
                Ok(message) => Event::ToolDone { slot, message },
                Err(cause) => Event::Failed(cause),
            };
            ingress.send(event).await.ok();
        });
    }
}

/// Reads the transcript and builds the request body, about 96 KB of text and as much JSON.
async fn prompt(readers: &SqlitePool, agent: AgentId) -> Result<String, Cause> {
    #[derive(Serialize)]
    struct Line {
        role: &'static str,
        content: String,
    }
    let rows: Vec<(i64, Vec<u8>)> = sqlx::query_as(
        "SELECT b.raw_bytes, b.body FROM agent_messages AS m JOIN blobs AS b ON b.blob_hash = m.blob_hash \
         WHERE m.agent_id = ?1 ORDER BY m.position",
    )
    .bind(agent.0.to_vec())
    .fetch_all(readers)
    .await?;
    if rows.len() < usize::from(FIRST_MESSAGES) {
        return Err(format!("transcript of {} messages", rows.len()).into());
    }
    let mut lines = Vec::with_capacity(rows.len());
    for (raw_bytes, body) in rows {
        let plain = zstd::bulk::decompress(&body, usize::try_from(raw_bytes)?)?;
        lines.push(Line {
            role: "user",
            content: String::from_utf8(plain)?,
        });
    }
    Ok(serde_json::to_string(&lines)?)
}

/// Words, so that `zstd` finds what it finds in real transcripts.
fn text(random: &mut ChaCha8Rng) -> String {
    const WORDS: [&str; 32] = [
        "revenue",
        "churn",
        "region",
        "cohort",
        "refund",
        "order",
        "customer",
        "week",
        "select",
        "from",
        "where",
        "group",
        "by",
        "median",
        "p95",
        "increase",
        "decrease",
        "because",
        "partition",
        "null",
        "rate",
        "country",
        "device",
        "plan",
        "trial",
        "join",
        "count",
        "distinct",
        "the",
        "of",
        "in",
        "is",
    ];
    let mut text = String::with_capacity(MESSAGE_BYTES + 32);
    while text.len() < MESSAGE_BYTES {
        text.push_str(WORDS[random.random_range(0..WORDS.len())]);
        text.push(' ');
        if random.random_range(0..6) == 0 {
            text.push_str(&random.random_range(0..1_000_000_u32).to_string());
            text.push(' ');
        }
    }
    text.truncate(MESSAGE_BYTES);
    text
}

fn encode(text: &str) -> Result<Message, Cause> {
    Ok(Message {
        hash: ContentHash::of_parts("localrsi.blob.v1", &[text.as_bytes()]),
        raw_bytes: text.len(),
        zstd: zstd::bulk::compress(text.as_bytes(), 1)?,
    })
}

async fn watch_events(mut events: broadcast::Receiver<SwarmEvent>) -> (u64, u64) {
    let (mut seen, mut lagged) = (0, 0);
    loop {
        match events.recv().await {
            Ok(event) => seen += u64::from(event.seq > 0),
            Err(broadcast::error::RecvError::Lagged(missed)) => lagged += missed,
            Err(broadcast::error::RecvError::Closed) => return (seen, lagged),
        }
    }
}

// ---------------------------------------------------------------- writer

/// CP-14: `PASSIVE` after each epoch, `TRUNCATE` above 64 MiB. Returns the largest WAL seen.
async fn checkpoint(
    databases: Arc<Databases>,
    wal: PathBuf,
    mut epochs: mpsc::Receiver<()>,
) -> Result<u64, Cause> {
    let mut peak = 0;
    while epochs.recv().await.is_some() {
        let bytes = std::fs::metadata(&wal)?.len();
        peak = peak.max(bytes);
        databases.checkpoint(bytes > 64 << 20).await?;
    }
    Ok(peak)
}

/// One transaction for everything that waits, up to 64 writes. Events go out after the commit.
async fn write_groups(
    databases: Arc<Databases>,
    run_id: RunId,
    mut queue: mpsc::Receiver<Write>,
    ingress: mpsc::Sender<Event>,
    events: broadcast::Sender<SwarmEvent>,
    transactions: Arc<AtomicU64>,
) -> Result<(), Cause> {
    let mut group = Vec::with_capacity(GROUP);
    let mut log = Log {
        run_id,
        lsn: 0,
        epoch: 1,
        chain: ContentHash([0; 32]),
        finished: Vec::new(),
    };
    while queue.recv_many(&mut group, GROUP).await > 0 {
        let result = async {
            let mut transaction = databases.state.begin_with("BEGIN IMMEDIATE").await?;
            let fenced = log
                .change(&mut transaction, Recipe::Fence, &[("epoch", Value::Int(1))])
                .await?;
            fenced.ok_or("lease lost")?;
            for write in &group {
                for op in &write.ops {
                    log.apply(&mut transaction, op).await?;
                }
            }
            transaction.commit().await?;
            Ok::<_, Cause>(())
        }
        .await;
        if let Err(cause) = result {
            ingress.send(Event::Failed(cause)).await.ok();
            return Ok(());
        }
        transactions.fetch_add(1, Ordering::Relaxed);
        for event in log.finished.drain(..) {
            events.send(event).ok();
        }
        for write in group.drain(..) {
            ingress.send(Event::Durable { slot: write.slot }).await.ok();
        }
    }
    Ok(())
}

struct Log {
    run_id: RunId,
    lsn: i64,
    epoch: u32,
    chain: ContentHash,
    /// Events of the open transaction.
    finished: Vec<SwarmEvent>,
}

impl Log {
    /// `:run` and `:now` are bound for every recipe.
    async fn run(
        &self,
        connection: &mut SqliteConnection,
        recipe: Recipe,
        values: &[(&str, Value<'_>)],
    ) -> Result<Option<sqlx::sqlite::SqliteRow>, sqlx::Error> {
        execute(connection, recipe, &self.with_run(values)).await
    }

    /// `None` if it changed no row.
    async fn change(
        &self,
        connection: &mut SqliteConnection,
        recipe: Recipe,
        values: &[(&str, Value<'_>)],
    ) -> Result<Option<u64>, sqlx::Error> {
        let changed = change(connection, recipe, &self.with_run(values)).await?;
        Ok((changed > 0).then_some(changed))
    }

    fn with_run<'a>(&'a self, values: &[(&'a str, Value<'a>)]) -> Vec<(&'a str, Value<'a>)> {
        let mut all = Vec::with_capacity(values.len() + 2);
        all.extend_from_slice(values);
        all.push(("run", Value::Blob(&self.run_id.0)));
        all.push(("now", Value::Int(now().0)));
        all
    }

    async fn apply(&mut self, db: &mut SqliteConnection, op: &Op) -> Result<(), Cause> {
        match op {
            Op::Open(step) => self.open(db, step).await?,
            Op::Close {
                step,
                message,
                position,
            } => {
                put_message(db, step.agent, *position, message).await?;
                self.close(db, step, message.hash).await?;
            }
            Op::Evidence {
                model_step,
                hypothesis,
                agent,
                island,
                score,
                epoch,
            } => {
                self.epoch = *epoch;
                let claim = format!("{{\"agent\":\"{agent}\",\"statement\":\"{hypothesis}\"}}");
                let hash = ContentHash::of_parts("localrsi.claim.v1", &[claim.as_bytes()]);
                let id = Value::Blob(&hypothesis.0);
                let values = [
                    ("hypothesis", id),
                    ("claim_hash", Value::Blob(&hash.0)),
                    ("claim", Value::Text(&claim)),
                    ("claim_version", Value::Int(1)),
                ];
                let new = self.change(db, Recipe::RegisterHypothesis, &values).await?;
                new.ok_or("duplicate hypothesis")?;
                let one = [("new", Value::Int(1))];
                self.change(db, Recipe::CountHypothesis, &one).await?;
                let band = i64::from(hash.0[1] % 10);
                let values = [
                    ("island", Value::Int(i64::from(*island))),
                    ("entity", Value::Text("orders")),
                    ("family", Value::Text("revenue")),
                    ("method", Value::Text("mann_whitney_u")),
                    ("band", Value::Int(band)),
                    ("complexity", Value::Int(i64::from(hash.0[2] % 4))),
                    ("elite", id),
                    ("score", Value::Real(*score)),
                ];
                self.run(db, Recipe::OfferElite, &values).await?;
                let values = [
                    ("step", Value::Blob(&model_step.0)),
                    ("epoch", Value::Int(i64::from(*epoch))),
                ];
                let applied = self.change(db, Recipe::ApplyTurn, &values).await?;
                applied.ok_or("turn applied twice")?;
            }
            Op::Replace {
                finished,
                next,
                island,
            } => {
                sqlx::query("UPDATE agents SET phase = 'finished' WHERE agent_id = ?1")
                    .bind(finished.0.to_vec())
                    .execute(&mut *db)
                    .await?;
                put_agent(db, self.run_id, *next, *island).await?;
                sqlx::query(
                    "INSERT INTO agent_messages (agent_id, position, blob_hash) \
                     SELECT ?1, position, blob_hash FROM agent_messages WHERE agent_id = ?2 AND position < ?3",
                )
                .bind(next.0.to_vec())
                .bind(finished.0.to_vec())
                .bind(i64::from(FIRST_MESSAGES))
                .execute(&mut *db)
                .await?;
            }
            Op::CloseEpoch { epoch } => {
                let values = [
                    ("epoch", Value::Int(i64::from(*epoch))),
                    ("lsn", Value::Int(self.lsn)),
                    ("closed_by", Value::Text("turns")),
                    ("turns", Value::Int(i64::from(EPOCH_TURNS))),
                    ("active_target", Value::Int(LANES as i64)),
                    ("routes_up", Value::Int(1)),
                    ("islands_held", Value::Int(0)),
                    ("state_hash", Value::Blob(&self.chain.0)),
                    ("search_hash", Value::Blob(&self.chain.0)),
                ];
                self.run(db, Recipe::CloseEpoch, &values).await?;
            }
        }
        Ok(())
    }

    async fn open(&self, db: &mut SqliteConnection, step: &Step) -> Result<(), Cause> {
        let model = step.kind == StepKind::Model;
        let tokens = if model { CALL_TOKENS } else { 0 };
        let budget = [("spend", Value::Int(0)), ("tokens", Value::Int(tokens))];
        let reserved = self.change(db, Recipe::Reserve, &budget).await?;
        reserved.ok_or("budget exhausted")?;
        let weights = [7; 32];
        let (epoch, base) = if model {
            let epoch = Value::Int(i64::from(step.visible_epoch));
            (epoch, Value::Blob(&weights))
        } else {
            (Value::Null, Value::Null)
        };
        let values = [
            ("step", Value::Blob(&step.id.0)),
            ("agent", Value::Blob(&step.agent.0)),
            ("step_index", Value::Int(i64::from(step.index))),
            ("kind", Value::Text(kind_name(step.kind))),
            ("input_hash", Value::Blob(&step.input.0)),
            ("spend", Value::Int(0)),
            ("tokens", Value::Int(tokens)),
            ("visible_epoch", epoch),
            ("base_weights_hash", base),
            ("adapter_hash", Value::Null),
            ("adapter_version", Value::Int(0)),
        ];
        self.run(db, Recipe::OpenStep, &values).await?;
        Ok(())
    }

    async fn close(
        &mut self,
        db: &mut SqliteConnection,
        step: &Step,
        output: ContentHash,
    ) -> Result<(), Cause> {
        let usage = if step.kind == StepKind::Model {
            TokenUsage {
                prompt_tokens: 7_000,
                cached_prompt_tokens: 6_000,
                completion_tokens: 1_000,
            }
        } else {
            TokenUsage::default()
        };
        let total = i64::from(usage.prompt_tokens) + i64::from(usage.completion_tokens);
        let values = [
            ("step", Value::Blob(&step.id.0)),
            ("actual_spend", Value::Int(0)),
            ("actual_tokens", Value::Int(total)),
            ("output_hash", Value::Blob(&output.0)),
            ("prompt_tokens", Value::Int(usage.prompt_tokens.into())),
            (
                "cached_tokens",
                Value::Int(usage.cached_prompt_tokens.into()),
            ),
            (
                "completion_tokens",
                Value::Int(usage.completion_tokens.into()),
            ),
            ("tool_deadline", Value::Int(0)),
        ];
        let settled = self.change(db, Recipe::SettleRun, &values).await?;
        settled.ok_or("the step was not open")?;
        let closed = self.change(db, Recipe::FinishStep, &values).await?;
        closed.ok_or("the step was closed twice")?;

        let kind = SwarmEventKind::StepCompleted {
            step_id: step.id,
            step_kind: step.kind,
            usage,
            error: None,
        };
        let body = serde_json::to_string(&kind)?;
        self.lsn += 1;
        let parts: [&[u8]; 2] = [&self.chain.0, body.as_bytes()];
        self.chain = ContentHash::of_parts("localrsi.control.v1", &parts);
        let values = [
            ("event", Value::Text("step_completed")),
            ("body", Value::Text(&body)),
            ("lsn", Value::Int(self.lsn)),
            ("at", Value::Int(now().0)),
            ("epoch", Value::Int(i64::from(self.epoch))),
            ("kind", Value::Text("step_completed")),
            ("chain", Value::Blob(&self.chain.0)),
        ];
        self.run(db, Recipe::AppendEvent, &values).await?;
        self.run(db, Recipe::AppendControl, &values).await?;
        self.finished.push(SwarmEvent {
            schema_version: schema::SWARM_EVENT,
            run_id: self.run_id,
            seq: self.lsn.unsigned_abs(),
            at: now(),
            kind,
        });
        Ok(())
    }
}

async fn put_message(
    db: &mut SqliteConnection,
    agent: AgentId,
    position: u16,
    message: &Message,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO blobs (blob_hash, codec, raw_bytes, body) VALUES (?1, 'zstd', ?2, ?3) \
         ON CONFLICT DO NOTHING",
    )
    .bind(message.hash.0.to_vec())
    .bind(message.raw_bytes as i64)
    .bind(message.zstd.clone())
    .execute(&mut *db)
    .await?;
    sqlx::query("INSERT INTO agent_messages (agent_id, position, blob_hash) VALUES (?1, ?2, ?3)")
        .bind(agent.0.to_vec())
        .bind(i64::from(position))
        .bind(message.hash.0.to_vec())
        .execute(&mut *db)
        .await?;
    Ok(())
}

async fn put_agent(
    db: &mut SqliteConnection,
    run_id: RunId,
    agent: AgentId,
    island: u8,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO agents (agent_id, run_id, role, island, phase) VALUES (?1, ?2, 'scout', ?3, 'ready')",
    )
    .bind(agent.0.to_vec())
    .bind(run_id.0.to_vec())
    .bind(i64::from(island))
    .execute(&mut *db)
    .await?;
    Ok(())
}

// ---------------------------------------------------------------- set-up and final check

async fn set_up(state: &SqlitePool, run_id: RunId, load: Load) -> Result<Box<[AgentSlot]>, Cause> {
    let mut slots = arena();
    sqlx::query(
        "INSERT INTO runs (run_id, command, config_json, config_hash, code_version, phase, status, created_ms, updated_ms) \
         VALUES (?1, 'discover', '{}', zeroblob(32), 'soak', 'scout', 'running', 0, 0)",
    )
    .bind(run_id.0.to_vec())
    .execute(state)
    .await?;
    let mut db = state.acquire().await?;
    let lease = [
        ("run", Value::Blob(&run_id.0)),
        ("owner", Value::Text("soak")),
        ("now", Value::Int(now().0)),
        ("expires", Value::Int(i64::MAX)),
    ];
    execute(&mut db, Recipe::AcquireLease, &lease).await?;
    drop(db);
    for first in (0..load.agents).step_by(16) {
        let mut transaction = state.begin().await?;
        for index in first..(first + 16).min(load.agents) {
            let slot = &mut slots[index as usize];
            let agent = AgentId::derive(&[&run_id.0, &index.to_le_bytes(), &0_u32.to_le_bytes()]);
            slot.agent_id = agent;
            slot.island = u8::try_from(index % u32::from(ISLANDS))?;
            slot.transcript_head = ContentHash::of_parts("localrsi.transcript.v1", &[&agent.0]);
            // Started at different ages, so agents do not all end together.
            let messages = FIRST_MESSAGES + 2 * u16::try_from(index % 2)?;
            slot.transcript_len = messages;
            put_agent(&mut transaction, run_id, agent, slot.island).await?;
            let seed = ContentHash::of_parts("soak", &[&load.seed.to_le_bytes(), &agent.0]);
            let mut random = ChaCha8Rng::from_seed(seed.0);
            for position in 0..messages {
                let message = encode(&text(&mut random))?;
                put_message(&mut transaction, agent, position, &message).await?;
            }
        }
        transaction.commit().await?;
    }
    Ok(slots)
}

/// The counters in memory and the rows on disk must agree.
async fn check(state: &SqlitePool, run_id: RunId, report: &Report) -> Result<(), Cause> {
    let steps = i64::try_from(report.model_steps + report.tool_steps)?;
    let agents = i64::try_from(u64::from(report.agents) + report.slots_reused)?;
    let expected = [
        ("SELECT COUNT(*) FROM steps WHERE state <> 'ok'", 0),
        ("SELECT COUNT(*) FROM steps", steps),
        ("SELECT COUNT(*) FROM run_events", steps),
        ("SELECT COUNT(*) FROM control_log", steps),
        ("SELECT last_seq FROM runs", steps),
        ("SELECT m_run FROM runs", i64::try_from(report.tool_steps)?),
        (
            "SELECT COUNT(*) FROM hypotheses",
            i64::try_from(report.tool_steps)?,
        ),
        ("SELECT tokens_reserved FROM runs", 0),
        ("SELECT COUNT(*) FROM agents", agents),
        ("SELECT COUNT(*) FROM epochs", i64::from(report.epochs)),
        ("SELECT COUNT(*) FROM pragma_foreign_key_check", 0),
    ];
    for (query, expected) in expected {
        let found: i64 = sqlx::query_scalar(query).fetch_one(state).await?;
        if found != expected {
            let message = format!("run {run_id}: `{query}` is {found}, expected {expected}");
            return Err(io::Error::other(message).into());
        }
    }
    if report.events_seen + report.events_lagged != report.model_steps + report.tool_steps {
        return Err("the subscriber missed events without being told".into());
    }
    Ok(())
}

/// The warm cache of the coordinator, for the test that compares what it says with what the allocator
/// counts. Only the CLI has the allocator that can (NFR-003).
#[derive(Default)]
pub struct WarmCache(crate::runtime::prompt::WarmCache);

impl WarmCache {
    pub const LIMIT: usize = crate::runtime::prompt::WARM_BYTES;

    /// Keeps a copy of the text, compressed if that makes it shorter, and returns its key.
    pub fn put(&mut self, text: Vec<u8>) -> ContentHash {
        let blob = Packed::of(text);
        self.0.put(&blob);
        blob.hash
    }

    pub fn get(&mut self, key: ContentHash) -> bool {
        self.0.get(key).is_some()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.0.bytes()
    }
}

const fn kind_name(kind: StepKind) -> &'static str {
    match kind {
        StepKind::Model => "model",
        StepKind::Sql => "sql",
        StepKind::Transform => "transform",
        StepKind::Verify => "verify",
    }
}

fn now() -> UnixMillis {
    let elapsed = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
    UnixMillis(i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_short_load_leaves_consistent_stores() {
        let dir = tempfile::tempdir().unwrap();
        let load = Load {
            agents: 40,
            seconds: 2,
            seed: 1,
        };
        let report = run(dir.path(), load).await.unwrap();
        assert!(report.tool_steps > 40, "{report:?}");
        assert!(report.slots_reused > 0, "{report:?}");
    }
}
