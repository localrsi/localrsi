//! Tasks between the swarm and the screen.
//!
//! They run on the runtime and never on the drawing thread. If the terminal stalls, their
//! bounded channels fill, the broadcast receiver lags, and the events are read from the store
//! later. The swarm does not notice (CP-114 to CP-116).

use std::{sync::Arc, time::Duration};

use localrsi_types::{
    control::{
        AgentActivity, AgentCell, CommandAck, CommandEnvelope, ControlPort, IslandView,
        MemoryLevel, PoolView, SwarmSnapshot,
    },
    error::StoreError,
    id::RunId,
    schema,
    store::{ProjectStore, RunRecord, RunStore},
    swarm::{AgentPhase, AgentRole, AgentSnapshot, HypothesisStatus, SwarmEvent},
    time::UnixMillis,
};
use tokio::{
    sync::{broadcast, mpsc, watch},
    time::{Instant, sleep},
};

use crate::{
    fmt::clean,
    model::{Elite, Finding, Freeze, StoreView, by_p, status_rank},
};

const PAGE: u32 = 512;
/// Between two looks at the store when no events arrive by themselves.
const POLL: Duration = Duration::from_millis(500);
const REFRESH: Duration = Duration::from_secs(1);
const RETRIES: u32 = 3;
/// Findings kept for the table, best first.
pub const MAX_FINDINGS: usize = 2_000;

#[derive(Debug, Default)]
pub struct Batch {
    pub events: Vec<SwarmEvent>,
    /// Sequence numbers that neither the channel nor the store had.
    pub missed: u64,
    /// The history is complete up to here.
    pub caught_up: bool,
}

/// Follows the event log from its start, without gaps while the store is readable.
pub struct Follower {
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    out: mpsc::Sender<Batch>,
    last: u64,
}

/// The screen is gone.
struct Closed;

impl Follower {
    #[must_use]
    pub fn new(run_id: RunId, runs: Arc<dyn RunStore>, out: mpsc::Sender<Batch>) -> Self {
        Self {
            run_id,
            runs,
            out,
            last: 0,
        }
    }

    pub async fn run(mut self, live: Option<broadcast::Receiver<SwarmEvent>>) {
        let _ = self.follow(live).await;
    }

    async fn follow(
        &mut self,
        live: Option<broadcast::Receiver<SwarmEvent>>,
    ) -> Result<(), Closed> {
        self.catch_up().await?;
        if let Some(mut live) = live {
            self.follow_live(&mut live).await?;
        }
        loop {
            sleep(POLL).await;
            self.catch_up().await?;
        }
    }

    async fn follow_live(
        &mut self,
        live: &mut broadcast::Receiver<SwarmEvent>,
    ) -> Result<(), Closed> {
        loop {
            let mut batch = Batch::default();
            match live.recv().await {
                Ok(event) => self.accept(event, &mut batch).await?,
                Err(broadcast::error::RecvError::Lagged(_)) => self.catch_up().await?,
                Err(broadcast::error::RecvError::Closed) => return Ok(()),
            }
            while batch.events.len() < PAGE as usize {
                match live.try_recv() {
                    Ok(event) => self.accept(event, &mut batch).await?,
                    // The next `recv` reports a lag or the end again, or waits.
                    Err(broadcast::error::TryRecvError::Lagged(_)) => {
                        self.send(std::mem::take(&mut batch)).await?;
                        self.catch_up().await?;
                    }
                    Err(_) => break,
                }
            }
            self.send(batch).await?;
        }
    }

    async fn accept(&mut self, event: SwarmEvent, batch: &mut Batch) -> Result<(), Closed> {
        if event.run_id != self.run_id || event.seq <= self.last {
            return Ok(());
        }
        if event.seq > self.last + 1 {
            self.send(std::mem::take(batch)).await?;
            self.catch_up().await?;
            if event.seq <= self.last {
                return Ok(());
            }
            batch.missed += event.seq - self.last - 1;
        }
        self.last = event.seq;
        batch.events.push(event);
        Ok(())
    }

    async fn catch_up(&mut self) -> Result<(), Closed> {
        let mut failures = 0;
        loop {
            match self.runs.events(self.run_id, self.last, PAGE).await {
                Ok(events) => {
                    let full = events.len() >= PAGE as usize;
                    let mut batch = Batch {
                        caught_up: !full,
                        ..Batch::default()
                    };
                    for event in events {
                        if event.seq > self.last {
                            batch.missed += event.seq - self.last - 1;
                            self.last = event.seq;
                            batch.events.push(event);
                        }
                    }
                    let progress = !batch.events.is_empty();
                    self.send(batch).await?;
                    if !full || !progress {
                        return Ok(());
                    }
                }
                Err(StoreError::NotImplemented(_)) => return Ok(()),
                Err(_) if failures < RETRIES => {
                    failures += 1;
                    sleep(POLL / 4).await;
                }
                // The poller shows the error of the store.
                Err(_) => return Ok(()),
            }
        }
    }

    /// Waits for the screen, never for the swarm.
    async fn send(&self, batch: Batch) -> Result<(), Closed> {
        if batch.events.is_empty() && batch.missed == 0 && !batch.caught_up {
            return if self.out.is_closed() {
                Err(Closed)
            } else {
                Ok(())
            };
        }
        self.out.send(batch).await.map_err(|_| Closed)
    }
}

/// Rereads the documents once per second if the run has moved, for at most a tenth of the time.
pub async fn poll_store(
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    project: Option<Arc<dyn ProjectStore>>,
    read_only: bool,
    out: watch::Sender<Arc<StoreView>>,
) {
    let mut view = StoreView::default();
    let mut seen = None;
    while !out.is_closed() {
        let started = Instant::now();
        let mut error = None;
        let mut changed = false;
        match runs.run(run_id).await {
            Ok(record) => {
                let stamp = (record.last_seq, record.phase, record.status);
                if seen != Some(stamp) {
                    match read_documents(&*runs, &record, read_only).await {
                        Ok(fresh) => {
                            view = StoreView {
                                nodes: std::mem::take(&mut view.nodes),
                                ..fresh
                            };
                            seen = Some(stamp);
                            changed = true;
                        }
                        Err(e) => error = Some(e),
                    }
                }
                changed |= view.record.as_ref() != Some(&record);
                view.record = Some(record);
            }
            Err(e) => error = Some(e),
        }
        if let Some(project) = &project {
            match project.nodes().await {
                Ok(mut nodes) => {
                    for node in &mut nodes {
                        node.name = clean(&node.name);
                        node.address = clean(&node.address);
                    }
                    changed |= view.nodes != nodes;
                    view.nodes = nodes;
                }
                Err(e) => error = error.or(Some(e)),
            }
        }
        let error = error.map(|e| clean(&e.to_string()));
        if changed || view.error != error {
            view.error = error;
            out.send_replace(Arc::new(view.clone()));
        }
        sleep(REFRESH.max(started.elapsed() * 9)).await;
    }
}

async fn read_documents(
    runs: &dyn RunStore,
    record: &RunRecord,
    read_only: bool,
) -> Result<StoreView, StoreError> {
    let run_id = record.run.run_id;
    let mut findings: Vec<Finding> = Vec::new();
    for status in [
        HypothesisStatus::Certified,
        HypothesisStatus::VaultRejected,
        HypothesisStatus::Finalist,
        HypothesisStatus::Survived,
        HypothesisStatus::Candidate,
        HypothesisStatus::Refuted,
    ] {
        let rows = runs.hypotheses(run_id, Some(status)).await?;
        findings.extend(rows.iter().map(Finding::from));
    }
    let count = |status| findings.iter().filter(|f| f.status == status).count() as u32;
    let counts = (
        count(HypothesisStatus::Candidate),
        count(HypothesisStatus::Survived),
        count(HypothesisStatus::Refuted),
    );
    let findings_total = findings.len();
    findings.sort_by(|a, b| {
        status_rank(a.status)
            .cmp(&status_rank(b.status))
            .then_with(|| by_p(a, b))
    });
    findings.truncate(MAX_FINDINGS);

    let elites: Vec<Elite> = runs
        .archive(run_id)
        .await?
        .iter()
        .map(Elite::from)
        .collect();
    let frozen = runs.frozen(run_id).await?;
    let mut freeze = None;
    if let (Some(frozen), Some(hash)) = (&frozen, record.freeze_hash) {
        freeze = Some(Freeze {
            hash,
            finalists: frozen.finalists.len() as u64,
            m_run: frozen.m_run,
        });
        for finding in findings.iter_mut().filter(|f| f.code.is_none()) {
            finding.code = frozen
                .finalists
                .iter()
                .find(|f| f.registration.hypothesis_id == finding.id)
                .map(|f| clean(&f.finding));
        }
    }
    let snapshot = if read_only {
        let agents = runs.agents(run_id).await?;
        Some(Arc::new(stored_snapshot(record, &agents, &elites, counts)))
    } else {
        None
    };
    Ok(StoreView {
        record: None,
        findings,
        findings_total,
        elites,
        freeze,
        certificates: runs.certificates(run_id).await?,
        checkpoint: runs.latest_checkpoint(run_id).await?,
        nodes: Vec::new(),
        snapshot,
        error: None,
    })
}

/// The part of a snapshot that the store knows. It has no lanes, memory, shares or rungs, and
/// the views say so.
fn stored_snapshot(
    record: &RunRecord,
    agents: &[AgentSnapshot],
    elites: &[Elite],
    (candidates, survived, refuted): (u32, u32, u32),
) -> SwarmSnapshot {
    let mut islands: Vec<IslandView> = Vec::new();
    let island = |islands: &mut Vec<IslandView>, id: u32| match islands
        .binary_search_by_key(&id, |i| i.island)
    {
        Ok(at) => at,
        Err(at) => {
            islands.insert(
                at,
                IslandView {
                    island: id,
                    ..IslandView::default()
                },
            );
            at
        }
    };
    for agent in agents {
        let at = island(&mut islands, agent.island);
        if let Some(view) = islands.get_mut(at) {
            view.live += u32::from(!agent.phase.is_terminal());
            view.active +=
                u32::from(!agent.phase.is_terminal() && agent.phase != AgentPhase::Ready);
        }
    }
    for elite in elites {
        let at = island(&mut islands, elite.island);
        if let Some(view) = islands.get_mut(at) {
            view.cells += 1;
        }
    }
    let agents = agents
        .iter()
        .map(|agent| AgentCell {
            activity: match agent.phase {
                AgentPhase::Ready => AgentActivity::Ready,
                AgentPhase::AwaitingModel => AgentActivity::Generating,
                AgentPhase::AwaitingTool => AgentActivity::AwaitSql,
                AgentPhase::AwaitingVerifier => AgentActivity::AwaitVerify,
                AgentPhase::Finished => AgentActivity::Finished,
                AgentPhase::BudgetExhausted => AgentActivity::BudgetExhausted,
                AgentPhase::Quarantined => AgentActivity::Quarantined,
                AgentPhase::Failed => AgentActivity::Failed,
                AgentPhase::Cancelled => AgentActivity::Cancelled,
            },
            skeptic: agent.role == AgentRole::Skeptic,
            island: u8::try_from(agent.island).unwrap_or(u8::MAX),
            rung: 0,
            step: u16::try_from(agent.next_step).unwrap_or(u16::MAX),
            route: 0,
            class: 0,
        })
        .collect();
    SwarmSnapshot {
        schema_version: schema::SWARM_SNAPSHOT,
        run_id: record.run.run_id,
        seq: record.last_seq,
        at: UnixMillis(0),
        phase: record.phase,
        status: record.status,
        epoch: 0,
        m_run: record.m_run,
        candidates,
        survived,
        refuted,
        near_rejections: 0,
        tokens: record.spend.tokens,
        spend: record.spend.settled,
        diversity_milli: 0,
        governed_bytes: 0,
        memory: MemoryLevel::Normal,
        islands,
        routes: Vec::new(),
        pools: PoolView::default(),
        agents,
    }
}

/// Submits commands one after the other, in the order of the keys.
pub async fn send_commands(
    control: Arc<dyn ControlPort>,
    mut commands: mpsc::Receiver<CommandEnvelope>,
    acks: mpsc::Sender<(u64, CommandAck)>,
) {
    while let Some(envelope) = commands.recv().await {
        let id = envelope.command_id;
        let ack = control.submit(envelope).await;
        if acks.send((id, ack)).await.is_err() {
            return;
        }
    }
}
