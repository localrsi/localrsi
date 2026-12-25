//! State of the observatory and what each key does. No I/O and no clock.

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use localrsi_types::{
    control::{
        CommandAck, CommandActor, CommandEnvelope, CommandRefusal, ControlCommand, SwarmSnapshot,
    },
    hardware::{HardwareProfile, TierPlan},
    id::{ContentHash, HypothesisId, RunId},
    num::MicroUsd,
    schema,
    specialize::TrainMetrics,
    swarm::{RunPhase, RunStatus, StepKind, SwarmEvent, SwarmEventKind},
    time::UnixMillis,
    verify::CheckId,
};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use crate::{
    events::{EventLog, ack_text, command_text},
    feed::Batch,
    meter,
    model::{Finding, Grid, GridAxis, StoreView, Totals, by_p, by_place},
};

const BANNER_MS: u64 = 6_000;
const PULSE_MS: u64 = 2_000;
const MAX_REFUTED: usize = 8_192;
const MAX_TRAINING_POINTS: usize = 512;
/// Hard cap of `L` (`08`, section 3.1).
const MAX_LANES: u32 = 128;
const MAX_INFLIGHT: usize = 16;
const BOOST_FACTOR_MILLI: u32 = 2_000;
const BOOST_EPOCHS: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tab {
    #[default]
    Overview,
    Islands,
    Findings,
    Training,
    Events,
}

impl Tab {
    pub const ALL: [Self; 5] = [
        Self::Overview,
        Self::Islands,
        Self::Findings,
        Self::Training,
        Self::Events,
    ];

    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Islands => "Islands",
            Self::Findings => "Findings",
            Self::Training => "Training",
            Self::Events => "Events",
        }
    }

    fn step(self, by: usize) -> Self {
        let count = Self::ALL.len();
        Self::ALL
            .get((self as usize + by) % count)
            .copied()
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overlay {
    #[default]
    None,
    Help,
    ConfirmFreeze,
    /// Typing the event filter.
    Filter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Info,
    Good,
    Bad,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Banner {
    pub tone: Tone,
    pub text: String,
    until: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FindingSort {
    #[default]
    Status,
    PValue,
    Effect,
    Island,
}

impl FindingSort {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Status => "status",
            Self::PValue => "p",
            Self::Effect => "|effect|",
            Self::Island => "island",
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::Status => Self::PValue,
            Self::PValue => Self::Effect,
            Self::Effect => Self::Island,
            Self::Island => Self::Status,
        }
    }

    fn compare(self, a: &Finding, b: &Finding) -> std::cmp::Ordering {
        let effect = |f: &Finding| f.effect.map_or(-1.0, f64::abs);
        match self {
            Self::Status => return by_place(a, b),
            Self::PValue => std::cmp::Ordering::Equal,
            Self::Effect => effect(b).total_cmp(&effect(a)),
            Self::Island => a.island.cmp(&b.island),
        }
        .then_with(|| by_p(a, b))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Migration {
    pub from: u32,
    pub to: u32,
    pub elites: usize,
    until: u64,
}

/// Time to draw one frame, in powers of two from 64 µs (NFR-010).
#[derive(Debug, Clone, Default)]
pub struct FrameStats {
    buckets: [u64; 12],
    pub frames: u64,
}

impl FrameStats {
    pub fn record(&mut self, micros: u64) {
        let bucket = (micros / 64).checked_ilog2().map_or(0, |b| b as usize + 1);
        if let Some(slot) = self.buckets.get_mut(bucket.min(11)) {
            *slot += 1;
        }
        self.frames += 1;
    }

    /// Upper edge of the bucket that holds this share of the frames, in microseconds.
    #[must_use]
    pub fn quantile(&self, percent: u64) -> u64 {
        let mut left = (self.frames * percent).div_ceil(100);
        for (edge, count) in self.buckets.iter().enumerate() {
            if left <= *count {
                return 64 << edge;
            }
            left -= count;
        }
        64 << 11
    }
}

/// Facts about the machine and the training topology that do not come from the run store.
#[derive(Debug, Clone, Default)]
pub struct Machine {
    pub hardware: Option<HardwareProfile>,
    pub plan: Option<TierPlan>,
}

pub struct App {
    pub run_id: RunId,
    /// `false`: the run belongs to another process, and commands are not possible.
    pub live: bool,
    pub machine: Machine,
    pub tab: Tab,
    pub overlay: Overlay,
    pub snapshot: Arc<SwarmSnapshot>,
    pub totals: Totals,
    pub store: Arc<StoreView>,
    pub log: EventLog,
    /// SQL steps in the whole history, if [`Self::history_complete`].
    pub sql_steps: u64,
    pub missed_events: u64,
    pub caught_up: bool,
    pub refuted: HashMap<HypothesisId, CheckId>,
    refuted_order: VecDeque<HypothesisId>,
    pub finalists: Option<u64>,
    pub migration: Option<Migration>,
    /// Checkpoints seen since the observatory was opened.
    pub training: VecDeque<(u64, TrainMetrics)>,

    pub island: usize,
    pub all_islands: bool,
    pub axis: GridAxis,
    pub grid: Grid,
    /// Indices into `store.findings`.
    pub order: Vec<usize>,
    pub sort: FindingSort,
    selected: Option<HypothesisId>,
    /// Position in `order`.
    pub finding: usize,
    /// First line of each tab. The views clamp it.
    pub scroll: [usize; 5],
    /// Set when the island selection moved: the view scrolls to it once.
    pub reveal: bool,

    pub banner: Option<Banner>,
    pause_target: Option<bool>,
    lane_target: Option<u32>,
    inflight: VecDeque<(u64, ControlCommand)>,
    commands_sent: u64,
    now_ms: u64,
    pub frames: FrameStats,
    pub dirty: bool,
    pub quit: bool,
}

fn empty_snapshot(run_id: RunId) -> SwarmSnapshot {
    SwarmSnapshot {
        schema_version: schema::SWARM_SNAPSHOT,
        run_id,
        seq: 0,
        at: UnixMillis(0),
        phase: RunPhase::Connect,
        status: RunStatus::Running,
        epoch: 0,
        m_run: 0,
        candidates: 0,
        survived: 0,
        refuted: 0,
        near_rejections: 0,
        tokens: 0,
        spend: MicroUsd(0),
        diversity_milli: 0,
        governed_bytes: 0,
        memory: localrsi_types::control::MemoryLevel::Normal,
        islands: Vec::new(),
        routes: Vec::new(),
        pools: localrsi_types::control::PoolView::default(),
        agents: Vec::new(),
    }
}

/// The table of `08`, section 10. The coordinator decides; this only answers sooner.
fn refusal(snapshot: &SwarmSnapshot, command: &ControlCommand) -> Option<CommandRefusal> {
    use ControlCommand as C;
    let phase = snapshot.phase;
    match command {
        C::Pause | C::Resume | C::DrainGracefully | C::DumpDiagnostics => None,
        _ if phase >= RunPhase::Freeze => Some(CommandRefusal::Frozen),
        C::BoostIsland { .. } | C::MuteIsland { .. } => {
            (phase != RunPhase::Scout).then_some(CommandRefusal::WrongPhase)
        }
        C::SetLlmConcurrency { .. } | C::TriggerEarlyFreeze => {
            (phase < RunPhase::Scout).then_some(CommandRefusal::WrongPhase)
        }
    }
}

impl App {
    #[must_use]
    pub fn new(run_id: RunId, live: bool, machine: Machine) -> Self {
        Self {
            run_id,
            live,
            machine,
            tab: Tab::default(),
            overlay: Overlay::default(),
            snapshot: Arc::new(empty_snapshot(run_id)),
            totals: Totals::default(),
            store: Arc::default(),
            log: EventLog::default(),
            sql_steps: 0,
            missed_events: 0,
            caught_up: false,
            refuted: HashMap::new(),
            refuted_order: VecDeque::new(),
            finalists: None,
            migration: None,
            training: VecDeque::new(),
            island: 0,
            all_islands: true,
            axis: GridAxis::default(),
            grid: Grid::default(),
            order: Vec::new(),
            sort: FindingSort::default(),
            selected: None,
            finding: 0,
            scroll: [0; 5],
            reveal: false,
            banner: None,
            pause_target: None,
            lane_target: None,
            inflight: VecDeque::new(),
            commands_sent: 0,
            now_ms: 0,
            frames: FrameStats::default(),
            dirty: true,
            quit: false,
        }
    }

    // ------------------------------------------------------------ inputs from the swarm

    pub fn on_snapshot(&mut self, snapshot: Arc<SwarmSnapshot>) {
        if Arc::ptr_eq(&snapshot, &self.snapshot) {
            return;
        }
        let selected = self.selected_island();
        self.totals = Totals::of(&snapshot);
        // What the operator asked for counts until the swarm shows it, or answered and moved on.
        let answered = self.inflight.is_empty() && snapshot.seq > self.snapshot.seq;
        let paused = snapshot.status == RunStatus::Paused;
        if answered || self.pause_target == Some(paused) {
            self.pause_target = None;
        }
        if answered || self.lane_target == Some(self.totals.lanes) {
            self.lane_target = None;
        }
        self.snapshot = snapshot;
        // The selection belongs to an island, not to a row.
        self.island = selected
            .and_then(|id| self.snapshot.islands.iter().position(|i| i.island == id))
            .unwrap_or(self.island)
            .min(self.snapshot.islands.len().saturating_sub(1));
        if self.selected_island() != selected && !self.all_islands {
            self.rebuild_grid();
        }
        self.dirty = true;
    }

    pub fn on_store(&mut self, store: Arc<StoreView>) {
        if let Some(checkpoint) = &store.checkpoint
            && self
                .training
                .back()
                .is_none_or(|(step, _)| *step < checkpoint.step)
        {
            if self.training.len() == MAX_TRAINING_POINTS {
                self.training.pop_front();
            }
            self.training
                .push_back((checkpoint.step, checkpoint.metrics));
        }
        if let Some(freeze) = store.freeze {
            self.finalists = Some(freeze.finalists);
        }
        if let Some(snapshot) = &store.snapshot {
            self.on_snapshot(Arc::clone(snapshot));
        }
        let old = std::mem::replace(&mut self.store, store);
        if !Arc::ptr_eq(&old.findings, &self.store.findings) {
            self.sort_findings();
        }
        if !Arc::ptr_eq(&old.elites, &self.store.elites) {
            self.rebuild_grid();
        }
        self.dirty = true;
    }

    /// Of the collections. The snapshot of a live run belongs to the swarm, and the rows from the
    /// store are counted where they are read.
    pub fn heap_bytes(&self) -> usize {
        const REFUTED: usize = size_of::<(HypothesisId, CheckId)>() + 1;
        self.log.heap_bytes()
            + self.refuted.capacity() * REFUTED
            + meter::deque(&self.refuted_order)
            + meter::deque(&self.training)
            + meter::vec(&self.order)
            + meter::vec(&self.grid.rows)
            + self
                .grid
                .rows
                .iter()
                .map(|r| r.label.capacity())
                .sum::<usize>()
    }

    pub fn on_events(&mut self, batch: &Batch) {
        self.missed_events += batch.missed;
        self.caught_up |= batch.caught_up;
        for event in &batch.events {
            self.on_event(event);
        }
        self.dirty = true;
    }

    fn on_event(&mut self, event: &SwarmEvent) {
        self.log.push(event);
        match &event.kind {
            SwarmEventKind::StepCompleted {
                step_kind: StepKind::Sql,
                ..
            } => self.sql_steps += 1,
            SwarmEventKind::Refuted {
                hypothesis_id,
                check,
            } if self.refuted.insert(*hypothesis_id, *check).is_none() => {
                self.refuted_order.push_back(*hypothesis_id);
                if self.refuted_order.len() > MAX_REFUTED
                    && let Some(old) = self.refuted_order.pop_front()
                {
                    self.refuted.remove(&old);
                }
            }
            SwarmEventKind::FinalistsFrozen { finalists, .. } => self.finalists = Some(*finalists),
            SwarmEventKind::Migrated { from, to, elites } => {
                self.migration = Some(Migration {
                    from: *from,
                    to: *to,
                    elites: elites.len(),
                    until: self.now_ms + PULSE_MS,
                });
            }
            _ => {}
        }
    }

    /// `id` came from an envelope of [`Self::on_key`].
    pub fn on_ack(&mut self, id: u64, ack: CommandAck) {
        let Some(at) = self.inflight.iter().position(|(i, _)| *i == id) else {
            return;
        };
        let Some((_, command)) = self.inflight.remove(at) else {
            return;
        };
        let tone = if let CommandAck::Refused { .. } = ack {
            match command {
                ControlCommand::Pause | ControlCommand::Resume => self.pause_target = None,
                ControlCommand::SetLlmConcurrency { .. } => self.lane_target = None,
                _ => {}
            }
            Tone::Bad
        } else {
            Tone::Good
        };
        self.say(
            tone,
            format!("{}: {}", command_text(&command), ack_text(&ack)),
        );
    }

    /// `now_ms` is monotonic, from any start.
    pub fn on_tick(&mut self, now_ms: u64) {
        self.now_ms = now_ms;
        if self.banner.as_ref().is_some_and(|b| b.until <= now_ms) {
            self.banner = None;
            self.dirty = true;
        }
        if let Some(migration) = &mut self.migration
            && migration.until != 0
            && migration.until <= now_ms
        {
            migration.until = 0;
            self.dirty = true;
        }
    }

    // ------------------------------------------------------------ derived

    #[must_use]
    pub fn selected_island(&self) -> Option<u32> {
        self.snapshot.islands.get(self.island).map(|i| i.island)
    }

    #[must_use]
    pub fn selected_finding(&self) -> Option<&Finding> {
        self.order
            .get(self.finding)
            .and_then(|i| self.store.findings.get(*i))
            .map(Arc::as_ref)
    }

    /// Whether counters over the event history cover all of it.
    #[must_use]
    pub const fn history_complete(&self) -> bool {
        self.caught_up && self.missed_events == 0
    }

    #[must_use]
    pub fn pulses(&self, island: u32) -> bool {
        self.migration
            .is_some_and(|m| m.until != 0 && (m.from == island || m.to == island))
    }

    #[must_use]
    pub fn waiting_commands(&self) -> usize {
        self.inflight.len()
    }

    fn sort_findings(&mut self) {
        let findings = &self.store.findings;
        let sort = self.sort;
        self.order = (0..findings.len()).collect();
        self.order
            .sort_by(|a, b| match (findings.get(*a), findings.get(*b)) {
                (Some(a), Some(b)) => sort.compare(a, b),
                _ => std::cmp::Ordering::Equal,
            });
        let kept = self.selected.and_then(|id| {
            self.order
                .iter()
                .position(|i| findings.get(*i).is_some_and(|f| f.id == id))
        });
        self.select_finding(kept.unwrap_or(self.finding));
    }

    fn select_finding(&mut self, at: usize) {
        self.finding = at.min(self.order.len().saturating_sub(1));
        self.selected = self.selected_finding().map(|f| f.id);
    }

    fn rebuild_grid(&mut self) {
        let island = if self.all_islands {
            None
        } else {
            self.selected_island()
        };
        self.grid = Grid::build(&self.store.elites, island, self.axis);
    }

    fn say(&mut self, tone: Tone, text: String) {
        self.banner = Some(Banner {
            tone,
            text,
            until: self.now_ms + BANNER_MS,
        });
        self.dirty = true;
    }

    // ------------------------------------------------------------ keys

    /// Returns a command to submit. If it cannot be queued, call [`Self::on_ack`] with `Busy`.
    pub fn on_key(&mut self, key: KeyEvent) -> Option<CommandEnvelope> {
        if key.kind == KeyEventKind::Release {
            return None;
        }
        self.dirty = true;
        // Raw mode turns Ctrl-C into a key. It detaches in every state; the terminal is normal
        // again afterwards, and the next Ctrl-C is a SIGINT for the owner of the run (CP-164).
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') => self.quit = true,
                KeyCode::Char('d') => self.scroll_by(10),
                KeyCode::Char('u') => self.scroll_by(-10),
                _ => {}
            }
            return None;
        }
        match self.overlay {
            Overlay::Filter => {
                self.filter_key(key.code);
                None
            }
            Overlay::ConfirmFreeze => {
                self.overlay = Overlay::None;
                if matches!(key.code, KeyCode::Char('y' | 'Y')) {
                    self.command(ControlCommand::TriggerEarlyFreeze)
                } else {
                    self.say(Tone::Info, "early freeze cancelled".to_owned());
                    None
                }
            }
            Overlay::Help => {
                self.overlay = Overlay::None;
                None
            }
            Overlay::None => self.main_key(key.code),
        }
    }

    fn filter_key(&mut self, code: KeyCode) {
        let mut needle = self.log.needle().to_owned();
        match code {
            KeyCode::Enter => self.overlay = Overlay::None,
            KeyCode::Esc => {
                self.overlay = Overlay::None;
                self.log.set_needle("");
            }
            KeyCode::Backspace => {
                needle.pop();
                self.log.set_needle(&needle);
            }
            KeyCode::Char(c) if needle.len() < 64 && !c.is_control() => {
                needle.push(c);
                self.log.set_needle(&needle);
            }
            _ => {}
        }
    }

    fn main_key(&mut self, code: KeyCode) -> Option<CommandEnvelope> {
        match code {
            KeyCode::Char('q') => self.quit = true,
            KeyCode::Char('?') => self.overlay = Overlay::Help,
            KeyCode::Esc => self.banner = None,
            KeyCode::Char(c @ '1'..='5') => {
                let at = c as usize - '1' as usize;
                self.tab = Tab::ALL.get(at).copied().unwrap_or_default();
            }
            KeyCode::Tab => self.tab = self.tab.step(1),
            KeyCode::BackTab => self.tab = self.tab.step(Tab::ALL.len() - 1),
            KeyCode::Char('j') | KeyCode::Down => self.move_by(1),
            KeyCode::Char('k') | KeyCode::Up => self.move_by(-1),
            KeyCode::PageDown => self.scroll_by(10),
            KeyCode::PageUp => self.scroll_by(-10),
            KeyCode::Char('g') | KeyCode::Home => self.scroll_by(-isize::MAX),
            KeyCode::Char('G') | KeyCode::End => {
                if self.tab == Tab::Events {
                    self.log.follow();
                } else {
                    self.scroll_by(isize::MAX);
                }
            }
            KeyCode::Char('[') | KeyCode::Left => self.select_island(-1),
            KeyCode::Char(']') | KeyCode::Right => self.select_island(1),
            KeyCode::Char(c) => return self.letter(c),
            _ => {}
        }
        None
    }

    fn letter(&mut self, c: char) -> Option<CommandEnvelope> {
        match (c, self.tab) {
            (' ', Tab::Events) if self.log.is_following() => self.log.hold(),
            (' ', Tab::Events) => self.log.follow(),
            ('/', Tab::Events) => self.overlay = Overlay::Filter,
            ('c', Tab::Events) => self.log.next_class(),
            ('s', Tab::Findings) => {
                self.sort = self.sort.next();
                self.sort_findings();
            }
            ('i', Tab::Islands) => {
                self.all_islands = !self.all_islands;
                self.rebuild_grid();
            }
            ('x', Tab::Islands) => {
                self.axis = match self.axis {
                    GridAxis::Niche => GridAxis::Complexity,
                    GridAxis::Complexity => GridAxis::Niche,
                };
                self.rebuild_grid();
            }
            ('p', _) => {
                let paused = self
                    .pause_target
                    .unwrap_or(self.snapshot.status == RunStatus::Paused);
                return self.command(if paused {
                    ControlCommand::Resume
                } else {
                    ControlCommand::Pause
                });
            }
            ('+' | '=', _) => return self.change_lanes(1),
            ('-' | '_', _) => return self.change_lanes(-1),
            ('b', _) => {
                let island = self.island_for_command()?;
                return self.command(ControlCommand::BoostIsland {
                    island,
                    factor_milli: BOOST_FACTOR_MILLI,
                    epochs: BOOST_EPOCHS,
                });
            }
            ('m', _) => {
                let island = self.island_for_command()?;
                let muted = self
                    .snapshot
                    .islands
                    .get(self.island)
                    .is_some_and(|i| i.muted);
                // A mute without an end lasts until a boost; factor 1 only ends it.
                return self.command(if muted {
                    ControlCommand::BoostIsland {
                        island,
                        factor_milli: 1_000,
                        epochs: 1,
                    }
                } else {
                    ControlCommand::MuteIsland {
                        island,
                        epochs: None,
                    }
                });
            }
            ('f', _) => {
                if self.permits(&ControlCommand::TriggerEarlyFreeze) {
                    self.overlay = Overlay::ConfirmFreeze;
                }
            }
            ('d', _) => return self.command(ControlCommand::DrainGracefully),
            ('w', _) => return self.command(ControlCommand::DumpDiagnostics),
            _ => {}
        }
        None
    }

    fn move_by(&mut self, by: isize) {
        match self.tab {
            Tab::Islands => self.select_island(by),
            Tab::Findings => self.select_finding(self.finding.saturating_add_signed(by)),
            _ => self.scroll_by(by),
        }
    }

    fn scroll_by(&mut self, by: isize) {
        match self.tab {
            Tab::Events => self.log.scroll(by),
            Tab::Findings => self.select_finding(self.finding.saturating_add_signed(by)),
            _ => {
                if let Some(scroll) = self.scroll.get_mut(self.tab as usize) {
                    *scroll = scroll.saturating_add_signed(by);
                }
            }
        }
    }

    fn select_island(&mut self, by: isize) {
        let last = self.snapshot.islands.len().saturating_sub(1);
        self.island = self.island.saturating_add_signed(by).min(last);
        self.reveal = true;
        if !self.all_islands {
            self.rebuild_grid();
        }
        if self.tab != Tab::Islands
            && let Some(island) = self.selected_island()
        {
            self.say(Tone::Info, format!("island {island} selected"));
        }
    }

    fn island_for_command(&mut self) -> Option<u32> {
        let island = self.selected_island();
        if island.is_none() {
            self.say(Tone::Bad, "the run has no islands yet".to_owned());
        }
        island
    }

    fn change_lanes(&mut self, by: i32) -> Option<CommandEnvelope> {
        let current = self.lane_target.unwrap_or(self.totals.lanes);
        if current == 0 {
            self.say(Tone::Bad, "no LLM lanes reported yet".to_owned());
            return None;
        }
        let most = self
            .machine
            .plan
            .as_ref()
            .map_or(MAX_LANES, |plan| plan.slots.clamp(1, MAX_LANES));
        // More lanes than the local plan are possible with worker Macs. Never cut them on `+`.
        let lanes = current
            .saturating_add_signed(by)
            .clamp(1, most.max(current));
        if lanes == current {
            self.say(
                Tone::Info,
                format!("{current} LLM lanes is already the limit"),
            );
            return None;
        }
        self.command(ControlCommand::SetLlmConcurrency { lanes })
    }

    fn permits(&mut self, command: &ControlCommand) -> bool {
        let why = if !self.live {
            Some("read-only: another process owns this run".to_owned())
        } else if !matches!(self.snapshot.status, RunStatus::Running | RunStatus::Paused) {
            Some("the run has ended".to_owned())
        } else {
            refusal(&self.snapshot, command).map(|reason| {
                format!(
                    "{}: {}",
                    command_text(command),
                    ack_text(&CommandAck::Refused { reason })
                )
            })
        };
        let permitted = why.is_none();
        if let Some(why) = why {
            self.say(Tone::Bad, why);
        }
        permitted
    }

    fn command(&mut self, command: ControlCommand) -> Option<CommandEnvelope> {
        if !self.permits(&command) {
            return None;
        }
        if self.inflight.len() >= MAX_INFLIGHT {
            self.say(Tone::Bad, "earlier commands are still waiting".to_owned());
            return None;
        }
        match command {
            ControlCommand::Pause => self.pause_target = Some(true),
            ControlCommand::Resume => self.pause_target = Some(false),
            ControlCommand::SetLlmConcurrency { lanes } => self.lane_target = Some(lanes),
            _ => {}
        }
        let command_id = self.command_id(&command);
        self.inflight.push_back((command_id, command.clone()));
        self.say(Tone::Info, format!("{}: sent", command_text(&command)));
        Some(CommandEnvelope {
            schema_version: schema::CONTROL_COMMAND,
            command_id,
            actor: CommandActor::Tui,
            command,
        })
    }

    /// Unique without a clock or random numbers. The swarm remembers IDs across a restart, so a
    /// plain counter would get the answer of an earlier session (CP-161).
    fn command_id(&mut self, command: &ControlCommand) -> u64 {
        self.commands_sent += 1;
        let hash = ContentHash::of_parts(
            "localrsi.tui.command.v1",
            &[
                &self.run_id.0,
                &self.snapshot.at.0.to_le_bytes(),
                &self.snapshot.seq.to_le_bytes(),
                &self.commands_sent.to_le_bytes(),
                format!("{command:?}").as_bytes(),
            ],
        );
        hash.0
            .iter()
            .take(8)
            .fold(0, |id, byte| id << 8 | u64::from(*byte))
    }
}
