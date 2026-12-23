//! Keeps the screen's copy of the run store current.
//!
//! The work of one pass follows what has changed and never the length of the run (P2-H7): at most
//! [`MAX_FINDINGS`] rows are held, only changed rows are read again, and documents that are
//! written once are read once.

use std::{collections::HashMap, sync::Arc, time::Duration};

use localrsi_types::{
    control::{AgentActivity, AgentCell, IslandView, MemoryLevel, PoolView, SwarmSnapshot},
    error::StoreError,
    id::{HypothesisId, RunId},
    schema,
    store::{FindingRow, ProjectStore, RunRecord, RunStore},
    swarm::{AgentPhase, AgentRole, AgentSnapshot, HypothesisStatus, RunPhase, RunStatus},
    time::UnixMillis,
};
use tokio::{
    sync::watch,
    time::{Instant, sleep},
};

use crate::{
    fmt::clean,
    meter::Meter,
    model::{Elite, Finding, Freeze, StoreView, by_place},
};

const REFRESH: Duration = Duration::from_secs(1);
/// Findings kept for the table, best first.
pub const MAX_FINDINGS: usize = 2_000;
/// The table may shrink to this before a whole load fills it again.
pub const MIN_FINDINGS: usize = 1_500;

/// Rereads what has changed once per second if the run has moved, for at most a tenth of the time.
pub async fn poll_store(
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    project: Option<Arc<dyn ProjectStore>>,
    read_only: bool,
    out: watch::Sender<Arc<StoreView>>,
    meter: Arc<Meter>,
) {
    let mut reader = Reader::new(run_id, runs, read_only);
    while !out.is_closed() {
        let started = Instant::now();
        let (mut changed, mut error) = reader.refresh().await;
        if let Some(project) = &project {
            match project.nodes().await {
                Ok(mut nodes) => {
                    for node in &mut nodes {
                        node.name = clean(&node.name);
                        node.address = clean(&node.address);
                    }
                    if *reader.view.nodes != nodes {
                        reader.view.nodes = Arc::new(nodes);
                        changed = true;
                    }
                }
                Err(e) => error = error.or(Some(e)),
            }
        }
        let error = error.map(|e| clean(&e.to_string()));
        if changed || reader.view.error != error {
            reader.view.error = error;
            meter.set_store(reader.view.heap_bytes());
            // The rows are shared, so this copies a few pointers.
            out.send_replace(Arc::new(reader.view.clone()));
        }
        sleep(REFRESH.max(started.elapsed() * 9)).await;
    }
}

/// The best findings of the run, sorted.
#[derive(Default)]
struct Best {
    rows: Arc<Vec<Arc<Finding>>>,
    /// Every finding that is not in `rows` comes after this place. `None`: `rows` has all.
    edge: Option<Arc<Finding>>,
}

impl Best {
    /// The answer to a query with the limit [`MAX_FINDINGS`].
    fn load(rows: Vec<FindingRow>) -> Self {
        let full = rows.len() >= MAX_FINDINGS;
        let mut rows: Vec<_> = rows
            .into_iter()
            .map(|r| Arc::new(Finding::from(r)))
            .collect();
        rows.sort_by(|a, b| by_place(a, b));
        let edge = if full { rows.last().cloned() } else { None };
        Self {
            rows: Arc::new(rows),
            edge,
        }
    }

    /// Returns `false` if too many rows have left the table. Then it has to be loaded again.
    fn merge(&mut self, changed: Vec<FindingRow>) -> bool {
        let mut changed: HashMap<HypothesisId, Arc<Finding>> = changed
            .into_iter()
            .map(|row| (row.hypothesis_id, Arc::new(Finding::from(row))))
            .collect();
        let mut rows: Vec<Arc<Finding>> = Vec::with_capacity(self.rows.len() + changed.len());
        for old in &*self.rows {
            rows.push(changed.remove(&old.id).unwrap_or_else(|| Arc::clone(old)));
        }
        rows.extend(changed.into_values());
        rows.sort_by(|a, b| by_place(a, b));
        // Behind the edge there may be better rows that are not held.
        if let Some(edge) = &self.edge {
            rows.truncate(rows.partition_point(|row| by_place(row, edge).is_le()));
        }
        if rows.len() > MAX_FINDINGS {
            rows.truncate(MAX_FINDINGS);
            self.edge = rows.last().cloned();
        }
        rows.shrink_to_fit();
        self.rows = Arc::new(rows);
        self.edge.is_none() || self.rows.len() >= MIN_FINDINGS
    }
}

/// One pass after the other over the store of one run.
pub struct Reader {
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    read_only: bool,
    /// The run at the last pass without an error.
    seen: Option<(u64, RunPhase, RunStatus)>,
    best: Best,
    counts: Vec<(HypothesisStatus, u64)>,
    /// The epoch whose archive the view has.
    epoch: Option<u32>,
    pub view: StoreView,
}

impl Reader {
    pub fn new(run_id: RunId, runs: Arc<dyn RunStore>, read_only: bool) -> Self {
        Self {
            run_id,
            runs,
            read_only,
            seen: None,
            best: Best::default(),
            counts: Vec::new(),
            epoch: None,
            view: StoreView::default(),
        }
    }

    /// Whether the view is another one now, and what went wrong. After an error the next pass
    /// reads the same changes again, which is harmless.
    pub async fn refresh(&mut self) -> (bool, Option<StoreError>) {
        let record = match self.runs.run(self.run_id).await {
            Ok(record) => record,
            Err(e) => return (false, Some(e)),
        };
        let stamp = (record.last_seq, record.phase, record.status);
        let moved = self.seen != Some(stamp);
        let mut error = None;
        if moved {
            match self.documents(&record).await {
                Ok(()) => self.seen = Some(stamp),
                Err(e) => error = Some(e),
            }
        }
        // Spend can change without an event.
        let changed = moved || self.view.record.as_ref() != Some(&record);
        self.view.record = Some(record);
        (changed, error)
    }

    async fn documents(&mut self, record: &RunRecord) -> Result<(), StoreError> {
        self.findings(record.last_seq).await?;
        // A discovery run changes its archive only when it closes an epoch.
        let epoch = self.runs.closed_epoch(self.run_id).await?;
        if self.epoch != Some(epoch) {
            let cells = self.runs.archive(self.run_id).await?;
            self.view.elites = Arc::new(cells.iter().map(Elite::from).collect());
            self.epoch = Some(epoch);
        }
        // Both are written once.
        if self.view.freeze.is_none()
            && let Some(hash) = record.freeze_hash
            && let Some(frozen) = self.runs.frozen(self.run_id).await?
        {
            self.view.freeze = Some(Freeze {
                hash,
                finalists: frozen.finalists.len() as u64,
                m_run: frozen.m_run,
            });
        }
        if self.view.certificates.is_empty() && record.phase >= RunPhase::Gate {
            self.view.certificates = Arc::new(self.runs.certificates(self.run_id).await?);
        }
        self.view.checkpoint = self
            .runs
            .latest_checkpoint(self.run_id)
            .await?
            .map(Arc::new);
        if self.read_only {
            let agents = self.runs.agents(self.run_id).await?;
            let snapshot = stored_snapshot(record, &agents, &self.view.elites, |status| {
                self.count(status)
            });
            self.view.snapshot = Some(Arc::new(snapshot));
        }
        Ok(())
    }

    async fn findings(&mut self, last_seq: u64) -> Result<(), StoreError> {
        let limit = MAX_FINDINGS as u32;
        let mut whole = true;
        if let Some((seq, ..)) = self.seen {
            if seq == last_seq {
                return Ok(());
            }
            let changed = self.runs.findings(self.run_id, Some(seq), limit).await?;
            if changed.is_empty() {
                return Ok(());
            }
            // A full answer may have been cut.
            whole = changed.len() >= MAX_FINDINGS || !self.best.merge(changed);
        }
        if whole {
            self.best = Best::load(self.runs.findings(self.run_id, None, limit).await?);
        }
        self.counts = self.runs.finding_counts(self.run_id).await?;
        self.view.findings = Arc::clone(&self.best.rows);
        self.view.findings_total = self.counts.iter().map(|(_, count)| count).sum();
        Ok(())
    }

    fn count(&self, status: HypothesisStatus) -> u32 {
        let found = self.counts.iter().find(|(one, _)| *one == status);
        found.map_or(0, |(_, count)| u32::try_from(*count).unwrap_or(u32::MAX))
    }
}

/// The part of a snapshot that the store knows. It has no lanes, memory, shares or rungs, and
/// the views say so.
fn stored_snapshot(
    record: &RunRecord,
    agents: &[AgentSnapshot],
    elites: &[Elite],
    count: impl Fn(HypothesisStatus) -> u32,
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
        candidates: count(HypothesisStatus::Candidate),
        survived: count(HypothesisStatus::Survived),
        refuted: count(HypothesisStatus::Refuted),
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
