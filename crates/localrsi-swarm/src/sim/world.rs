//! The simulated machine: one thread, virtual time, and the production kernel in the middle.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap, HashMap, VecDeque},
};

use localrsi_sql_vault::flight::{self, Flight, FlightAction, FlightEvent};
use localrsi_types::{
    control::{CommandActor, ControlCommand, PoolView},
    error::ErrorClass,
    id::ContentHash,
    swarm::StopReason,
};

use super::{
    content::{self, Dice, Text},
    disk::SimDisk,
    oracle::{Check, Inv, Oracle, Violation, ensure},
    profile::{CrashPlan, FaultProfile},
};
use crate::{
    core::{
        arena::{AgentSlot, SlotState},
        event::{
            Action, BackendChange, Cause, ControlEvent, Fault, HostReading, Stamped, StopScope,
            TimerKey, ToolOutcome, ToolResult, TurnKey, TurnOutcome, TurnResult, Usage,
        },
        fsm, hash,
        reducer::REAP_MS,
        state::{Mutant, RunHeader, SwarmState, tests::header},
    },
    runtime::{
        kernel::{Kernel, replay},
        memory::{AHEAD, LedgerInputs, MB, ledger},
        observe::{self, Meter},
        turn,
    },
    scheduler::drr,
};

const ZERO: ContentHash = ContentHash([0; 32]);
const START: i64 = 1_000_000;
const HOST_MS: i64 = 10_000;
/// Section 7.1: queries that run at once.
const LEADERS: usize = 4;
/// CP-142: a lease of a silent worker ends after this time.
const LEASE_MS: i64 = 6_000;
const STALL_MS: i64 = 30_000;
/// Results that both tiers of the memo keep. So few that popular queries run again.
const MEMO: usize = 8;

#[derive(Debug, Clone)]
pub(super) struct Setup {
    pub(super) seed: u64,
    pub(super) agents: u32,
    pub(super) islands: u8,
    pub(super) tables: usize,
    pub(super) lanes: u32,
    pub(super) profile: FaultProfile,
    pub(super) mutant: Option<Mutant>,
    /// `None` runs without an observer.
    pub(super) observer: Option<(u32, u32)>,
    /// Writes every batch to real SQLite files too.
    pub(super) sqlite: bool,
    /// Slow checks that need a second replay at each crash.
    pub(super) deep: bool,
    /// Replays the finished run with another timing (INV-10).
    pub(super) second: bool,
}

impl Setup {
    pub(super) fn header(&self) -> RunHeader {
        let mut header = header(
            self.seed,
            self.agents,
            self.islands,
            self.tables,
            self.lanes,
        );
        header.routes[0].hot_swap = true;
        // Both kinds of servers: only the second one frees a lane before the end of its turn.
        header.routes[0].lane_cache = self.seed.is_multiple_of(2);
        header
    }
}

/// Measured results of a run.
#[derive(Debug, Clone, Default)]
pub(super) struct Report {
    pub(super) events: u64,
    /// Events of all replays. Every one starts at the first event.
    pub(super) replayed: u64,
    pub(super) crashes: u32,
    pub(super) power_losses: u32,
    pub(super) turns: u64,
    pub(super) m_run: u64,
    pub(super) survived: u32,
    pub(super) refuted: u32,
    pub(super) skeptics: u32,
    pub(super) quarantined: u32,
    pub(super) epochs: u32,
    pub(super) virtual_ms: i64,
    pub(super) longest_wait_ms: i64,
    pub(super) peak_ledger: u64,
    pub(super) coalesced: u64,
    pub(super) memo_hits: u64,
    pub(super) fenced: u64,
    pub(super) cancelled_queries: u64,
    pub(super) reaped: u64,
    pub(super) snapshots: u64,
    /// Grants to an agent that was expected to get the next lane, and grants while one was.
    pub(super) foreseen: (u64, u64),
    pub(super) finalists: u32,
    pub(super) true_finalists: u32,
    pub(super) openings: u32,
    /// Length of the run in percent of the ideal, without outages.
    pub(super) stretch: i64,
    /// The replay with another timing was possible, and gave the same result.
    pub(super) second: bool,
}

#[derive(Debug)]
enum SimEvent {
    /// A completion or another message for the coordinator.
    Deliver(ControlEvent),
    Timer(TimerKey),
    /// The batch in flight is on disk.
    Durable,
    Flush,
    /// A model call ends on the server, which frees its lane there.
    CallEnds {
        key: TurnKey,
        outcome: Box<TurnOutcome>,
    },
    /// The answer of a call that has ended is read.
    Read {
        key: TurnKey,
        outcome: Box<TurnOutcome>,
    },
    Landed {
        generation: u64,
        cancelled: bool,
    },
    Host,
    Observe,
    Restart,
    LeaseEnds {
        key: TurnKey,
        token: u64,
    },
    /// A worker Mac hands in a result.
    Submit {
        key: TurnKey,
        token: u64,
        outcome: Box<TurnOutcome>,
    },
}

impl SimEvent {
    /// Lost when the process dies.
    const fn is_of_process(&self) -> bool {
        !matches!(
            self,
            Self::Host | Self::Observe | Self::Restart | Self::Submit { .. }
        )
    }

    /// Something that can move the run forward (INV-01).
    const fn is_progress(&self) -> bool {
        !matches!(self, Self::Host | Self::Observe)
    }
}

struct Item {
    at: i64,
    order: u64,
    event: SimEvent,
}

impl PartialEq for Item {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
/// The earliest is the greatest. Ties go by insertion.
impl Ord for Item {
    fn cmp(&self, other: &Self) -> Ordering {
        (other.at, other.order).cmp(&(self.at, self.order))
    }
}

/// One query of the coalescer that is running or queued.
struct Run {
    key: ContentHash,
    waiters: Vec<TurnKey>,
    started: bool,
    cancelled: bool,
    failure: Option<(ErrorClass, bool)>,
}

/// A flight, the result it stands for, and the area a claim is about.
type Asked = (u64, ContentHash, Option<(u16, u16)>);

#[derive(Default)]
struct SimSql {
    flights: HashMap<ContentHash, Flight>,
    runs: BTreeMap<u64, Run>,
    waiting: VecDeque<u64>,
    /// Both tiers of the memo. The second one survives a crash.
    memo: VecDeque<ContentHash>,
    fresh: u64,
    /// The flight each waiting turn has joined, and what it asked for.
    joined: BTreeMap<TurnKey, Asked>,
}

#[derive(Default)]
struct SimServer {
    /// The call that each lane is working on.
    lanes: BTreeMap<u16, TurnKey>,
    /// Tokens of an agent's last prompt, and when it was sent.
    kept: HashMap<u32, (u32, u32, u64)>,
    shared: HashMap<u64, u64>,
    clock: u64,
}

pub(super) struct World {
    pub(super) setup: Setup,
    pub(super) now: i64,
    heap: BinaryHeap<Item>,
    order: u64,
    /// Events in the heap that can move the run forward.
    moving: usize,
    pub(super) disk: SimDisk,
    pub(super) kernel: Option<Kernel>,
    batch: Option<crate::runtime::kernel::Batch>,
    backlog: VecDeque<ControlEvent>,
    flushing: bool,
    run_epoch: u64,
    server: SimServer,
    sql: SimSql,
    pub(super) texts: HashMap<ContentHash, Text>,
    /// Current lease of each turn that a worker holds (section 9.1).
    leases: BTreeMap<TurnKey, u64>,
    tokens: u64,
    /// Timing and faults only. Contents never come from here.
    timing: Dice,
    faults: Dice,
    pressure: (u64, i64),
    pub(super) oracle: Oracle,
    pub(super) report: Report,
    /// The newest events, for a failure report.
    recent: VecDeque<Stamped>,
    /// Who is expected to get the next lane.
    next: Option<u32>,
    adapters: u64,
    commands: u64,
    pub(super) readers: super::vault::Readers,
    /// Work per agent and of all lanes, for the bound on the length of a run (INV-02).
    chains: HashMap<(u32, u32), i64>,
    work_ms: i64,
    sql_ms: i64,
    down_ms: i64,
    mirror: Option<super::mirror::Mirror>,
}

impl World {
    pub(super) fn new(setup: Setup) -> Self {
        let seed = setup.seed;
        Self {
            now: START,
            heap: BinaryHeap::new(),
            order: 0,
            moving: 0,
            disk: SimDisk::default(),
            kernel: None,
            batch: None,
            backlog: VecDeque::new(),
            flushing: false,
            run_epoch: 1,
            server: SimServer::default(),
            sql: SimSql::default(),
            texts: HashMap::new(),
            leases: BTreeMap::new(),
            tokens: 0,
            timing: Dice::new(&[seed, 101]),
            faults: Dice::new(&[seed, 102]),
            pressure: (0, 0),
            oracle: Oracle::new(usize::from(setup.islands)),
            report: Report::default(),
            recent: VecDeque::new(),
            next: None,
            adapters: 0,
            commands: 0,
            readers: super::vault::Readers::new(setup.tables),
            chains: HashMap::new(),
            work_ms: 0,
            sql_ms: 0,
            down_ms: 0,
            mirror: setup
                .sqlite
                .then(|| super::mirror::Mirror::new(setup.header())),
            setup,
        }
    }

    pub(super) fn state(&self) -> &SwarmState {
        &self.kernel.as_ref().unwrap().state
    }

    fn mutated(&self, mutant: Mutant) -> bool {
        self.setup.mutant == Some(mutant)
    }

    fn at(&mut self, at: i64, event: SimEvent) {
        self.order += 1;
        self.moving += usize::from(event.is_progress());
        self.heap.push(Item {
            at: at.max(self.now),
            order: self.order,
            event,
        });
    }

    fn after(&mut self, delay: i64, event: SimEvent) {
        self.at(self.now + delay, event);
    }

    /// Runs the swarm to its freeze.
    pub(super) fn run(&mut self) -> Result<(), Violation> {
        self.go().map_err(|(invariant, what)| {
            let shown = std::env::var("DST_EVENTS")
                .ok()
                .and_then(|count| count.parse().ok())
                .unwrap_or(8);
            let line = |event: &Stamped| {
                let line = format!("{} {} {:?}", event.lsn, event.at.0 - START, event.event);
                line.chars().take(260).collect::<String>()
            };
            let recent: Vec<String> = self
                .recent
                .iter()
                .rev()
                .take(shown)
                .rev()
                .map(line)
                .collect();
            Violation {
                invariant,
                lsn: self.kernel.as_ref().map_or(0, |kernel| kernel.state.lsn),
                at: self.now - START,
                what: format!("{what}\nlast events:\n{}", recent.join("\n")),
            }
        })
    }

    fn go(&mut self) -> Check {
        let mut kernel = Kernel::open(self.setup.header(), self.now, None).unwrap();
        kernel.state.mutant = self.setup.mutant;
        self.kernel = Some(kernel);
        self.after(HOST_MS, SimEvent::Host);
        if self.setup.observer.is_some() {
            self.after(0, SimEvent::Observe);
        }
        self.pump()?;
        while !self.kernel.as_ref().is_some_and(Kernel::is_over) {
            let Some(item) = self.heap.pop() else {
                return Err((Inv::NoDeadlock, "nothing will ever happen again".to_owned()));
            };
            self.moving -= usize::from(item.event.is_progress());
            self.now = self.now.max(item.at);
            self.handle(item.event)?;
            if let Some(kernel) = &self.kernel {
                let state = &kernel.state;
                let waits = state.live() > 0 && state.searching() && !Oracle::is_paused(state);
                // Memory pressure ends with a host sample.
                let held = state.governor.closes_admission();
                ensure(!waits || held || self.moving > 0, Inv::NoDeadlock, || {
                    format!(
                        "{} agents are live and no event is pending: {:?}",
                        state.live(),
                        state.counts
                    )
                })?;
            }
        }
        self.finish()
    }

    fn finish(&mut self) -> Check {
        // Only stale messages can be left. They must not change anything any more.
        let state = &self.kernel.as_ref().unwrap().state;
        self.disk
            .tables
            .matches(state)
            .map_err(|what| (Inv::Recovery, what))?;
        self.disk
            .tables
            .balance()
            .map_err(|what| (Inv::Conservation, what))?;
        self.oracle.at_epoch(state, self.ledger())?;
        self.oracle.at_end(state, &self.disk)?;
        let working = self
            .server
            .lanes
            .values()
            .any(|key| !self.oracle.is_reaped(*key));
        ensure(!working, Inv::Conservation, || {
            "the server still works on a call".to_owned()
        })?;
        let counters = state.counters;
        let report = &mut self.report;
        report.events = state.lsn;
        report.turns = counters.turns;
        report.m_run = counters.m_run;
        (report.survived, report.refuted) = (counters.survived, counters.refuted);
        (report.skeptics, report.quarantined) = (counters.skeptics, counters.quarantined);
        report.epochs = state.epoch - 1;
        report.virtual_ms = self.now - START;
        report.longest_wait_ms = self.oracle.longest_wait;
        report.peak_ledger = self.oracle.peak_ledger;
        self.report.stretch = self.stretch()?;
        if let Some(mirror) = &self.mirror {
            let totals = mirror.totals();
            ensure(
                totals == [0, self.report.m_run as i64, 0, 0],
                Inv::Conservation,
                || format!("SQLite ends with {totals:?}"),
            )?;
        }
        if self.setup.second {
            self.report.second = super::replay::check(self)?;
        }
        self.pass_gate()
    }

    /// INV-02: the run takes at most four times what its calls need on busy lanes, and what the
    /// longest agent needs alone, plus the time in which nothing could run.
    fn stretch(&self) -> Check<i64> {
        let longest = self.chains.values().max().copied().unwrap_or(0);
        let (lanes, leaders) = (i64::from(self.setup.lanes), LEADERS as i64);
        let ideal = (self.work_ms / lanes).max(self.sql_ms / leaders) + longest;
        let lost = self.oracle.blocked_ms.max(self.oracle.closed_ms) + self.down_ms;
        let took = self.now - START - lost;
        ensure(took <= 4 * ideal, Inv::NoLivelock, || {
            format!("the run took {took} ms, {ideal} ms are ideal")
        })?;
        Ok(took * 100 / ideal.max(1))
    }

    /// Hands out what is left on the heap after the coordinator is gone.
    pub(super) fn drain(&mut self) -> Check {
        let left = std::mem::take(&mut self.heap);
        for item in left.into_sorted_vec().into_iter().rev() {
            if !matches!(
                item.event,
                SimEvent::Host | SimEvent::Observe | SimEvent::Restart
            ) {
                self.handle(item.event)?;
            }
        }
        Ok(())
    }

    fn ledger(&self) -> u64 {
        let state = self.state();
        ledger(&LedgerInputs {
            state: state.heap_bytes() as u64,
            lanes: u64::from(self.setup.lanes),
            builders: 8 + AHEAD as u64,
            islands: u64::from(self.setup.islands),
            warm_cache: 2 * 1_024 * 1_024,
            batches: 2 * 64 * 8 * 1_024,
        })
    }

    fn handle(&mut self, event: SimEvent) -> Check {
        match event {
            SimEvent::Deliver(event) => {
                if let ControlEvent::ToolEnded { key, .. } = &event
                    && !self.oracle.answered(*key)
                {
                    return Err((
                        Inv::Conservation,
                        format!("the tool of {key:?} ended twice"),
                    ));
                }
                self.feed(event)
            }
            SimEvent::Timer(timer) => {
                if self
                    .kernel
                    .as_ref()
                    .is_none_or(|kernel| !kernel.state.is_due(timer))
                {
                    return Ok(());
                }
                if let TimerKey::Reaper { key } = timer {
                    self.report.reaped += 1;
                    self.oracle.reaped(key);
                    // As after a crash, the turn was on its second try.
                    let slot = &self.kernel.as_ref().unwrap().state.slots[key.slot as usize];
                    let lost = slot.reserved_spend;
                    return self.feed(ControlEvent::Reaped { key, lost });
                }
                self.feed(ControlEvent::TimerFired { timer })
            }
            SimEvent::Durable => self.durable(),
            SimEvent::Flush => {
                self.flushing = false;
                self.flush()
            }
            SimEvent::CallEnds { key, outcome } => self.call_ends(key, *outcome),
            SimEvent::Read { key, outcome } => self.turn_ends(key, *outcome),
            SimEvent::Landed {
                generation,
                cancelled,
            } => self.landed(generation, cancelled),
            SimEvent::Host => self.host(),
            SimEvent::Observe => {
                self.report.snapshots += u64::from(self.kernel.is_some());
                self.look()?;
                let lag = self.setup.observer.unwrap_or((0, 0));
                // Its own stream, so an observer cannot shift the draws of anything else.
                let wait = Dice::new(&[self.setup.seed, 103, self.now as u64]).spread(lag);
                self.after(wait.max(100), SimEvent::Observe);
                Ok(())
            }
            SimEvent::Restart => self.restart(),
            SimEvent::LeaseEnds { key, token } => {
                if self.leases.get(&key) == Some(&token) {
                    self.lease(key);
                }
                Ok(())
            }
            SimEvent::Submit {
                key,
                token,
                outcome,
            } => self.submit(key, token, *outcome),
        }
    }

    /// What the coordinator builds for a reader. It only borrows the state.
    fn look(&self) -> Check {
        let Some(kernel) = self.kernel.as_ref().filter(|_| self.setup.deep) else {
            return Ok(());
        };
        let state = &kernel.state;
        let meters: Vec<Meter> = state
            .header
            .routes
            .iter()
            .map(|_| Meter::default())
            .collect();
        let view = observe::snapshot(state, &meters, PoolView::default());
        let same = (view.m_run, view.epoch) == (state.counters.m_run, state.epoch);
        ensure(same, Inv::Independence, || {
            "a snapshot shows another state".to_owned()
        })
    }

    /// Everything the coordinator did, in one number (INV-12).
    pub(super) fn log_hash(&self) -> ContentHash {
        let lines: Vec<String> = self
            .disk
            .log
            .iter()
            .map(|event| format!("{event:?}"))
            .collect();
        let lines: Vec<&[u8]> = lines.iter().map(String::as_bytes).collect();
        ContentHash::of_parts("test.log", &lines)
    }

    // ------------------------------------------------------------------------ coordinator

    fn feed(&mut self, event: ControlEvent) -> Check {
        let Some(kernel) = &self.kernel else {
            return Ok(());
        };
        if kernel.is_full() {
            self.backlog.push_back(event);
            return Ok(());
        }
        self.ingest(event)?;
        self.pump()
    }

    fn ingest(&mut self, event: ControlEvent) -> Check {
        let kernel = self.kernel.as_mut().unwrap();
        let granted = match &event {
            ControlEvent::Granted { key, .. } => {
                self.oracle.before_grant(&kernel.state, *key)?;
                if let Some(next) = self.next.take() {
                    self.report.foreseen.0 += u64::from(next == key.slot);
                    self.report.foreseen.1 += 1;
                }
                Some((key.slot, kernel.state.slot(key.slot).map(turn::Text::of)))
            }
            _ => None,
        };
        kernel
            .ingest(event, self.now, None)
            .map_err(|error| (Inv::Conservation, error.to_string()))?;
        // CP-36a: or the messages that were made before the grant would not be those of the turn.
        if let Some((slot, text)) = granted {
            let same = kernel.state.slot(slot).map(turn::Text::of) == text;
            ensure(same, Inv::Independence, || {
                "a grant has changed what the prompt says".to_owned()
            })?;
        }
        let logged = kernel.newest().unwrap();
        if self.recent.len() == 50 {
            self.recent.pop_front();
        }
        self.recent.push_back(logged.event.clone());
        self.oracle
            .after_event(&kernel.state, &logged.event.event, &logged.records)?;
        if matches!(logged.event.event, ControlEvent::EpochClosed { .. }) {
            self.at_epoch()?;
        }
        self.read_prompts(&self.kernel.as_ref().unwrap().newest().unwrap().records)
    }

    fn at_epoch(&mut self) -> Check {
        let ledger = self.ledger();
        let state = &self.kernel.as_ref().unwrap().state;
        self.oracle.at_epoch(state, ledger)
    }

    /// The coordinator's own events, one by one, so that the oracle sees each.
    fn pump(&mut self) -> Check {
        loop {
            while let Some(kernel) = &self.kernel
                && !kernel.is_full()
                && let Some(event) = kernel.next()
            {
                self.ingest(event)?;
            }
            let full = self.kernel.as_ref().is_none_or(Kernel::is_full);
            let Some(event) = (!full).then(|| self.backlog.pop_front()).flatten() else {
                break;
            };
            self.ingest(event)?;
        }
        self.next = self
            .kernel
            .as_ref()
            .and_then(|kernel| drr::upcoming::<1>(&kernel.state)[0]);
        self.flush()
    }

    fn flush(&mut self) -> Check {
        let Some(kernel) = &mut self.kernel else {
            return Ok(());
        };
        if self.setup.mutant == Some(Mutant::EffectsBeforeCommit) {
            for action in kernel.release_early() {
                self.perform(action)?;
            }
        }
        let Some(kernel) = &mut self.kernel else {
            return Ok(());
        };
        if let Some(batch) = kernel.take(self.now) {
            // Section 2.5: a commit takes well under a millisecond, with a sync about five.
            let delay = if batch.barrier {
                5
            } else {
                i64::from(self.timing.below(2))
            };
            self.batch = Some(batch);
            self.after(delay, SimEvent::Durable);
        } else if let Some(at) = kernel.flush_at().filter(|_| !self.flushing) {
            self.flushing = true;
            self.at(at, SimEvent::Flush);
        }
        Ok(())
    }

    fn commit(&mut self, mut batch: crate::runtime::kernel::Batch) -> Check {
        if let Some(mirror) = &mut self.mirror {
            mirror
                .commit(&mut batch)
                .map_err(|what| (Inv::Recovery, what))?;
        }
        self.disk
            .commit(batch)
            .map_err(|what| (Inv::Recovery, what))
    }

    fn durable(&mut self) -> Check {
        let Some(batch) = self.batch.take() else {
            return Ok(());
        };
        if self.crashes(batch.entries.len() as u32) {
            // Half of the crashes come before the transaction, half before anyone hears of it.
            let lost = if self.faults.below(2) == 0 {
                batch.entries.into_iter().map(|entry| entry.event).collect()
            } else {
                self.commit(batch)?;
                Vec::new()
            };
            return self.crash(lost);
        }
        self.commit(batch)?;
        let actions = self.kernel.as_mut().unwrap().committed();
        for action in actions {
            self.perform(action)?;
        }
        self.pump()
    }

    fn crashes(&mut self, events: u32) -> bool {
        match self.setup.profile.crashes {
            CrashPlan::None => false,
            CrashPlan::Random {
                per_million_events, ..
            } => self.faults.below(1_000_000) < per_million_events * events,
        }
    }

    /// `kill -9`. What the kernel had not written is lost, and so is every open connection.
    fn crash(&mut self, mut lost: Vec<Stamped>) -> Check {
        let CrashPlan::Random { power_loss, .. } = self.setup.profile.crashes else {
            return Ok(());
        };
        self.report.crashes += 1;
        if let Some(mirror) = &mut self.mirror {
            mirror.crash();
        }
        let kernel = self.kernel.take().unwrap();
        self.check_world(&kernel)?;
        lost.extend(kernel.unwritten());
        let before = self
            .setup
            .deep
            .then(|| hash::state_hash(&kernel.state, hash::search_hash(&kernel.state)));
        let lost_power = self.faults.below(100) < power_loss;
        if lost_power {
            self.report.power_losses += 1;
            self.disk.lose_power();
        } else if let Some(hash) = before {
            // INV-09: recovery starts from the last durable event. With the lost tail added, the
            // rebuilt state is the one that died.
            let mut state = self.rebuild(&mut |_| Ok(()))?;
            replay::<crate::core::event::ReducerError>(&mut state, &lost, |_| Ok(()))
                .map_err(|error| (Inv::Recovery, error.to_string()))?;
            ensure(
                hash::state_hash(&state, hash::search_hash(&state)) == hash,
                Inv::Recovery,
                || "the replayed state differs from the one that died".to_owned(),
            )?;
        }
        self.oracle.crashed();
        (self.batch, self.flushing, self.next) = (None, false, None);
        self.backlog.clear();
        self.server = SimServer::default();
        self.sql = SimSql {
            memo: std::mem::take(&mut self.sql.memo),
            fresh: self.sql.fresh,
            ..SimSql::default()
        };
        self.leases.clear();
        let items = std::mem::take(&mut self.heap).into_vec();
        self.heap = items
            .into_iter()
            .filter(|item| !item.event.is_of_process())
            .collect();
        self.moving = self
            .heap
            .iter()
            .filter(|item| item.event.is_progress())
            .count();
        let delay = 1_000 + i64::from(self.timing.below(20_000));
        self.down_ms += delay;
        self.after(delay, SimEvent::Restart);
        Ok(())
    }

    /// INV-09: everything that happened outside has a row on disk that says so.
    fn check_world(&self, kernel: &Kernel) -> Check {
        for key in self.server.lanes.values().chain(self.leases.keys()) {
            let known = kernel.state.slot(key.slot).is_none_or(|slot| {
                slot.generation != key.generation
                    || self.disk.tables.steps.contains_key(&slot.step_id)
            });
            ensure(known, Inv::Recovery, || {
                "a model call was made that no row on disk knows".to_owned()
            })?;
        }
        Ok(())
    }

    fn rebuild(
        &mut self,
        records: &mut dyn FnMut(&[crate::core::event::Record]) -> Result<(), String>,
    ) -> Check<SwarmState> {
        let mut state = SwarmState::new(self.setup.header(), START);
        state.mutant = self.setup.mutant;
        self.report.replayed += self.disk.log.len() as u64;
        let mut epochs = 0;
        for event in &self.disk.log {
            let (effects, error) = crate::core::reducer::step(&mut state, event);
            if let Some(error) = error {
                return Err((Inv::Recovery, error.to_string()));
            }
            let effects: Vec<_> = effects
                .into_iter()
                .filter_map(|effect| match effect {
                    crate::core::event::Effect::Record(record) => Some(record),
                    crate::core::event::Effect::Act(_) => None,
                })
                .collect();
            for record in &effects {
                if let crate::core::event::Record::Epoch(summary) = record {
                    let stored = self.disk.tables.epochs.get(epochs);
                    ensure(
                        stored.is_none_or(|stored| stored == &**summary),
                        Inv::Replay,
                        || format!("epoch {} differs in the replay", summary.epoch),
                    )?;
                    epochs += 1;
                }
            }
            records(&effects).map_err(|what| (Inv::Recovery, what))?;
        }
        Ok(state)
    }

    /// Section 8.1.
    fn restart(&mut self) -> Check {
        let lost = self.disk.tables.epochs.is_empty() && self.disk.tables.steps.is_empty();
        let state = if lost && !self.disk.log.is_empty() {
            // After power loss the tables are written again along the shorter log.
            let mut rebuilt = std::mem::take(&mut self.disk);
            let mut tables = SimDisk::default();
            self.disk.log = std::mem::take(&mut rebuilt.log);
            let state = self.rebuild(&mut |records| tables.rewrite(records))?;
            self.disk.tables = tables.tables;
            self.disk.sync();
            state
        } else {
            self.rebuild(&mut |_| Ok(()))?
        };
        self.disk
            .tables
            .matches(&state)
            .map_err(|what| (Inv::Recovery, what))?;
        self.disk
            .tables
            .balance()
            .map_err(|what| (Inv::Recovery, what))?;
        hash::audit(&state).map_err(|what| (Inv::Recovery, what.to_owned()))?;
        if let Some(mirror) = &mut self.mirror {
            mirror
                .recover(&state)
                .map_err(|what| (Inv::Recovery, what))?;
        }
        self.oracle.recovered(&state);
        self.run_epoch += 1;
        // Every turn in flight was on its second try, and the first one may be billed too.
        let twice = |slot: &AgentSlot| (slot.step_id, 2 * slot.reserved_spend);
        let in_flight = state.slots.iter().filter(|slot| slot.reserved_spend > 0);
        let attempts = in_flight.map(twice).collect();
        let kernel = if self.disk.log.is_empty() {
            Kernel::open(self.setup.header(), self.now, None)
        } else {
            Kernel::resume(state, self.run_epoch, attempts, self.now)
        };
        let mut kernel = kernel.map_err(|error| (Inv::Recovery, error.to_string()))?;
        kernel.state.mutant = self.setup.mutant;
        self.kernel = Some(kernel);
        self.pump()
    }

    // ------------------------------------------------------------------------ effects

    fn perform(&mut self, action: Action) -> Check {
        match action {
            Action::Send { key, lane, .. } => self.send(key, lane),
            Action::Query { key, output, claim } => {
                self.released(key, SlotState::AwaitSql, claim)?;
                self.query(key, output)
            }
            Action::Transform { key, claim, output } => {
                self.released(key, SlotState::AwaitTransform, claim)?;
                // Some programs kill every worker they run in.
                let poison = self.setup.profile.sandbox_kill > 0 && output.0[0] < 6;
                let died = poison || self.faults.chance(self.setup.profile.sandbox_kill);
                let result = if died {
                    ToolResult::Error {
                        class: ErrorClass::Transient,
                        worker_died: true,
                        cause: Cause::Other,
                    }
                } else {
                    ToolResult::Transformed
                };
                let delay = self.timing.spread((20, 1_500));
                self.tool_ends(key, delay, result, false);
                Ok(())
            }
            Action::Test { key, output, claim } => {
                self.released(key, SlotState::AwaitVerify, Some(claim))?;
                let Some(Text::Claim(facts)) = self.texts.get(&output).copied() else {
                    return Err((
                        Inv::Recovery,
                        "the claim of a test is not stored".to_owned(),
                    ));
                };
                let result = ToolResult::Tested(content::evidence(self.setup.seed, &facts));
                let delay = self.timing.spread((5, 300));
                self.tool_ends(key, delay, result, false);
                Ok(())
            }
            Action::Check {
                key,
                output,
                target,
            } => {
                self.released(key, SlotState::AwaitVerify, None)?;
                let Some(Text::Check { falsifier }) = self.texts.get(&output).copied() else {
                    return Err((
                        Inv::Recovery,
                        "the proposal of a check is not stored".to_owned(),
                    ));
                };
                let result =
                    content::check_result(self.setup.seed, target, falsifier, self.is_real(target));
                let delay = self.timing.spread((5, 300));
                self.tool_ends(key, delay, result, false);
                Ok(())
            }
            Action::Cancel { key } => self.cancel(key),
            Action::Arm { timer, at } => {
                self.at(at.0, SimEvent::Timer(timer));
                Ok(())
            }
            Action::Probe { route } => {
                let ok = !self.outage()
                    && self
                        .server
                        .lanes
                        .values()
                        .all(|key| !self.is_abandoned(*key));
                self.after(
                    20,
                    SimEvent::Deliver(ControlEvent::Backend {
                        route,
                        change: BackendChange::Health { ok },
                    }),
                );
                Ok(())
            }
            Action::Restart { .. }
            | Action::Memory { .. }
            | Action::Checkpoint
            | Action::Diagnostics => Ok(()),
        }
    }

    fn released(
        &mut self,
        key: TurnKey,
        state: SlotState,
        claim: Option<localrsi_types::id::HypothesisId>,
    ) -> Check {
        // INV-09: a crash right now would find every effect in a row.
        let slot = self
            .state()
            .slot(key.slot)
            .filter(|slot| slot.generation == key.generation);
        let known = slot.is_none_or(|slot| self.disk.tables.steps.contains_key(&slot.step_id));
        ensure(known, Inv::Recovery, || {
            format!("the effect of {key:?} left before its step was on disk")
        })?;
        self.oracle.released(&self.disk, key, state, claim)
    }

    /// The server works on a call that the coordinator has given up.
    fn is_abandoned(&self, key: TurnKey) -> bool {
        self.kernel
            .as_ref()
            .is_some_and(|kernel| kernel.state.fresh(key).is_none())
    }

    fn is_real(&self, target: localrsi_types::id::HypothesisId) -> bool {
        self.texts.values().any(|text| match text {
            Text::Claim(facts) => {
                facts.hypothesis == target && content::is_real(self.setup.seed, facts)
            }
            _ => false,
        })
    }

    fn outage(&self) -> bool {
        let since = self.now - START;
        self.setup
            .profile
            .llm_outage
            .is_some_and(|(from, until)| (from..until).contains(&since))
    }

    fn send(&mut self, key: TurnKey, lane: u16) -> Check {
        self.released(key, SlotState::Leased, None)?;
        let before = self.server.lanes.insert(lane, key);
        ensure(before.is_none(), Inv::Conservation, || {
            format!("lane {lane} works on two calls")
        })?;
        if self.setup.profile.workers > 0 {
            self.lease(key);
            return Ok(());
        }
        let (started, ended, outcome) = self.generate(key);
        self.work_ms += ended;
        *self.chains.entry((key.slot, key.generation)).or_default() += ended;
        if let Some(started) = started {
            self.after(
                started,
                SimEvent::Deliver(ControlEvent::TurnStarted { key }),
            );
        }
        self.after(
            ended,
            SimEvent::CallEnds {
                key,
                outcome: Box::new(outcome),
            },
        );
        Ok(())
    }

    /// When the request is out, when the call ends, and how.
    fn generate(&mut self, key: TurnKey) -> (Option<i64>, i64, TurnOutcome) {
        let profile = self.setup.profile;
        let total = self.timing.spread(profile.llm_latency_ms);
        // The prompt leaves the memory at once. The first token takes its time.
        let sent = 5;
        let first = sent + total / 8;
        let failed = |fault, class| TurnOutcome::failed(class, fault, Usage::default());
        if self.outage() {
            return (None, 50, failed(Fault::Connect, ErrorClass::Transient));
        }
        if self.faults.chance(profile.llm_stall) {
            return (None, STALL_MS, failed(Fault::Stall, ErrorClass::Transient));
        }
        if self.faults.chance(profile.llm_transient) {
            return (
                Some(sent),
                first + 1,
                failed(Fault::Server, ErrorClass::Transient),
            );
        }
        if self.faults.chance(profile.llm_oom) {
            return (None, 200, failed(Fault::OutOfMemory, ErrorClass::Transient));
        }
        let state = &self.kernel.as_ref().unwrap().state;
        let slot = &state.slots[key.slot as usize];
        let answer = content::answer(state, slot);
        // The prefix cache holds the most recent tokens.
        let capacity = u64::from(self.setup.lanes) * 16_384;
        let server = &mut self.server;
        let own = server
            .kept
            .get(&key.slot)
            .filter(|kept| kept.0 == key.generation && server.clock - kept.2 < capacity);
        let shared = server
            .shared
            .get(&slot.prefix[1])
            .filter(|sent| server.clock - **sent < capacity);
        let prompt = slot.prompt_tokens;
        let cached = own
            .map_or(0, |kept| kept.1)
            .max(shared.map_or(0, |_| 6_900))
            .min(prompt);
        let usage = Usage {
            prompt,
            cached,
            completion: answer.completion,
        };
        server.clock += u64::from(prompt - cached + answer.completion);
        server.kept.insert(
            key.slot,
            (key.generation, prompt + answer.completion, server.clock),
        );
        server.shared.insert(slot.prefix[1], server.clock);
        let output = ContentHash::of_parts("sim.output", &[&slot.step_id.0]);
        self.texts.insert(output, answer.text);
        let outcome = TurnOutcome {
            usage,
            spend: 0,
            output,
            output_bytes: answer.completion * 4,
            decode_ms: total as u32,
            result: answer.result,
        };
        (Some(sent), first + total, outcome)
    }

    fn call_ends(&mut self, key: TurnKey, outcome: TurnOutcome) -> Check {
        let Some(lane) = self
            .server
            .lanes
            .iter()
            .find(|(_, call)| **call == key)
            .map(|(lane, _)| *lane)
        else {
            return Ok(());
        };
        self.server.lanes.remove(&lane);
        // The answer of some turns takes a while to read, and the lane does not wait for it.
        let cached = self.setup.header().routes[0].lane_cache;
        let well = !matches!(
            outcome.result,
            TurnResult::Error { .. } | TurnResult::Cancelled
        );
        if !cached && well && key.turn.is_multiple_of(2) {
            let delay = 1 + i64::from(self.timing.below(40));
            let (usage, decode_ms) = (outcome.usage, outcome.decode_ms);
            let outcome = Box::new(outcome);
            self.after(delay, SimEvent::Read { key, outcome });
            return self.feed(ControlEvent::CallEnded {
                key,
                usage,
                decode_ms,
            });
        }
        self.turn_ends(key, outcome)
    }

    fn turn_ends(&mut self, key: TurnKey, outcome: TurnOutcome) -> Check {
        if !self.oracle.answered(key) {
            return Err((Inv::Conservation, format!("{key:?} ended twice")));
        }
        let event = ControlEvent::TurnEnded {
            key,
            outcome: Box::new(outcome),
        };
        if self.faults.chance(self.setup.profile.duplicate_completion) {
            let delay = i64::from(self.timing.below(500));
            self.after(delay, SimEvent::Deliver(event.clone()));
        }
        self.feed(event)
    }

    fn cancel(&mut self, key: TurnKey) -> Check {
        if self.server.lanes.values().any(|call| *call == key) {
            self.leases.remove(&key);
            // Dropping the stream ends the call. Some servers take their time.
            let slow = self.faults.chance(10 * self.setup.profile.late_completion);
            let delay = if slow {
                REAP_MS + 1_500
            } else {
                5 + i64::from(self.timing.below(200))
            };
            let usage = Usage {
                prompt: 100,
                cached: 0,
                completion: 10,
            };
            self.after(
                delay,
                SimEvent::CallEnds {
                    key,
                    outcome: Box::new(TurnOutcome::cancelled(usage, 0)),
                },
            );
            return Ok(());
        }
        if let Some((generation, sealed, _)) = self.sql.joined.remove(&key) {
            if let Some(run) = self.sql.runs.get_mut(&generation) {
                run.waiters.retain(|waiter| *waiter != key);
            }
            let (next, action) = flight::step(
                self.sql.flights.get(&sealed).copied(),
                FlightEvent::Leave { generation },
            );
            self.keep(sealed, next);
            if let FlightAction::Cancel { generation } = action {
                self.report.cancelled_queries += 1;
                let run = self.sql.runs.get_mut(&generation).unwrap();
                ensure(run.waiters.is_empty(), Inv::Singleflight, || {
                    "a query with waiters was cancelled".to_owned()
                })?;
                run.cancelled = true;
                let slowest = self.setup.profile.sql_latency_ms.1 / 4;
                let delay = 5 + i64::from(self.timing.below(slowest));
                self.after(
                    delay,
                    SimEvent::Landed {
                        generation,
                        cancelled: true,
                    },
                );
            }
            self.tool_ends(
                key,
                1,
                ToolResult::Error {
                    class: ErrorClass::Cancelled,
                    worker_died: false,
                    cause: Cause::Other,
                },
                false,
            );
        }
        // A transform or a test runs to its end, and its result is dropped.
        Ok(())
    }

    fn tool_ends(&mut self, key: TurnKey, delay: i64, result: ToolResult, memo: bool) {
        self.tool_ends_with(key, delay, result, memo, false);
    }

    fn tool_ends_with(
        &mut self,
        key: TurnKey,
        delay: i64,
        result: ToolResult,
        memo: bool,
        deadline: bool,
    ) {
        let failed = matches!(result, ToolResult::Error { .. });
        let message = match &result {
            _ if failed => ZERO,
            ToolResult::Queried { sealed, .. } => ContentHash::of_parts("sim.rows", &[&sealed.0]),
            ToolResult::Tested(evidence) => {
                ContentHash::of_parts("sim.test", &[&evidence.receipt.0])
            }
            ToolResult::Checked { receipt, .. } => {
                ContentHash::of_parts("sim.checked", &[&receipt.0])
            }
            _ => ContentHash::of_parts("sim.transform", &[b"rows"]),
        };
        let outcome = ToolOutcome {
            message,
            message_bytes: if failed { 0 } else { 600 },
            elapsed_ms: delay.min(1_000_000) as u32,
            memo,
            deadline,
            result,
        };
        *self.chains.entry((key.slot, key.generation)).or_default() += delay;
        self.after(
            delay,
            SimEvent::Deliver(ControlEvent::ToolEnded {
                key,
                outcome: Box::new(outcome),
            }),
        );
    }

    // ------------------------------------------------------------------------ queries

    fn keep(&mut self, sealed: ContentHash, flight: Option<Flight>) {
        match flight {
            Some(flight) => self.sql.flights.insert(sealed, flight),
            None => self.sql.flights.remove(&sealed),
        };
    }

    /// Section 7.1, with the production state machine.
    fn query(&mut self, key: TurnKey, output: ContentHash) -> Check {
        let (sealed, tables) = match self.texts.get(&output) {
            Some(Text::Query { sealed, tables }) => (*sealed, Some(*tables)),
            Some(Text::Claim(facts)) => (
                ContentHash::of_parts("sim.measure", &[&facts.hypothesis.0]),
                None,
            ),
            _ => {
                return Err((
                    Inv::Recovery,
                    "the text of a query is not stored".to_owned(),
                ));
            }
        };
        if self.sql.memo.contains(&sealed) {
            self.report.memo_hits += 1;
            let result = content::query_result(self.setup.seed, sealed, tables);
            self.tool_ends(key, 1, result, true);
            return Ok(());
        }
        self.sql.fresh += 1;
        let before = self.sql.flights.get(&sealed).copied();
        if self.mutated(Mutant::JoinCancelled)
            && let Some(Flight::Cancelling { generation }) = before
        {
            self.join(key, generation, sealed, tables);
            return Ok(());
        }
        let (next, action) = flight::step(
            before,
            FlightEvent::Join {
                fresh: self.sql.fresh,
            },
        );
        self.keep(sealed, next);
        match action {
            FlightAction::Start { generation } => {
                let twin = self
                    .sql
                    .runs
                    .values()
                    .any(|run| run.key == sealed && !run.cancelled);
                ensure(!twin, Inv::Singleflight, || {
                    "a query runs twice at once".to_owned()
                })?;
                let run = Run {
                    key: sealed,
                    waiters: Vec::new(),
                    started: false,
                    cancelled: false,
                    failure: None,
                };
                self.sql.runs.insert(generation, run);
                self.join(key, generation, sealed, tables);
                self.sql.waiting.push_back(generation);
                self.start_queries();
            }
            FlightAction::Wait { generation } => {
                self.report.coalesced += 1;
                self.join(key, generation, sealed, tables);
            }
            FlightAction::None | FlightAction::Cancel { .. } => {
                return Err((Inv::Singleflight, "a join gave no flight".to_owned()));
            }
        }
        Ok(())
    }

    fn join(
        &mut self,
        key: TurnKey,
        generation: u64,
        sealed: ContentHash,
        tables: Option<(u16, u16)>,
    ) {
        self.sql.joined.insert(key, (generation, sealed, tables));
        if let Some(run) = self.sql.runs.get_mut(&generation) {
            run.waiters.push(key);
        }
    }

    fn start_queries(&mut self) {
        while self.sql.runs.values().filter(|run| run.started).count() < LEADERS
            && let Some(generation) = self.sql.waiting.pop_front()
        {
            let profile = self.setup.profile;
            let delay = self.timing.spread(profile.sql_latency_ms);
            let failed = self.faults.chance(profile.sql_failure);
            let kind = self.faults.below(10);
            let Some(run) = self
                .sql
                .runs
                .get_mut(&generation)
                .filter(|run| !run.cancelled)
            else {
                continue;
            };
            run.started = true;
            self.sql_ms += delay;
            for key in &run.waiters {
                *self.chains.entry((key.slot, key.generation)).or_default() += delay;
            }
            run.failure = failed.then_some(match kind {
                0..=4 => (ErrorClass::Transient, false),
                5 => (ErrorClass::Transient, true),
                _ => (ErrorClass::Permanent, false),
            });
            self.after(
                delay,
                SimEvent::Landed {
                    generation,
                    cancelled: false,
                },
            );
        }
    }

    fn landed(&mut self, generation: u64, cancelled: bool) -> Check {
        if self
            .sql
            .runs
            .get(&generation)
            .is_none_or(|run| run.cancelled != cancelled)
        {
            return Ok(());
        }
        let run = self.sql.runs.remove(&generation).unwrap();
        self.sql.waiting.retain(|waiting| *waiting != generation);
        let (next, _) = flight::step(
            self.sql.flights.get(&run.key).copied(),
            FlightEvent::Landed { generation },
        );
        self.keep(run.key, next);
        // INV-08: whoever stayed gets a result.
        ensure(
            !cancelled || run.waiters.is_empty(),
            Inv::Singleflight,
            || {
                format!(
                    "{} turns wait for a query that was cancelled",
                    run.waiters.len()
                )
            },
        )?;
        if !cancelled && run.failure.is_none() {
            let ran_again = self.sql.memo.contains(&run.key);
            ensure(!ran_again, Inv::Singleflight, || {
                "a query in the memo ran again".to_owned()
            })?;
            if self.sql.memo.len() == MEMO {
                self.sql.memo.pop_front();
            }
            self.sql.memo.push_back(run.key);
        }
        for key in run.waiters {
            let Some((_, _, tables)) = self.sql.joined.remove(&key) else {
                continue;
            };
            let (result, deadline) = match run.failure {
                Some((class, deadline)) => (
                    ToolResult::Error {
                        class,
                        worker_died: false,
                        cause: Cause::Other,
                    },
                    deadline,
                ),
                None => (
                    content::query_result(self.setup.seed, run.key, tables),
                    false,
                ),
            };
            self.tool_ends_with(key, 0, result, false, deadline);
        }
        self.start_queries();
        Ok(())
    }

    // ------------------------------------------------------------------------ worker Macs

    /// CP-140 to CP-145. Every lease of a turn has its own token, and tokens only grow.
    fn lease(&mut self, key: TurnKey) {
        self.tokens += 1;
        let token = self.run_epoch << 40 | self.tokens;
        self.leases.insert(key, token);
        let (started, ended, outcome) = self.generate(key);
        self.work_ms += ended;
        *self.chains.entry((key.slot, key.generation)).or_default() += ended;
        let outcome = Box::new(outcome);
        if self.faults.chance(self.setup.profile.node_partition) {
            // The worker is cut off or asleep. It works on, and later hands in what it has.
            let silent = i64::from(self.timing.below(20_000));
            self.after(LEASE_MS, SimEvent::LeaseEnds { key, token });
            self.after(
                ended + LEASE_MS + silent,
                SimEvent::Submit {
                    key,
                    token,
                    outcome,
                },
            );
            return;
        }
        if let Some(started) = started {
            self.after(
                started,
                SimEvent::Deliver(ControlEvent::TurnStarted { key }),
            );
        }
        self.after(
            ended,
            SimEvent::Submit {
                key,
                token,
                outcome,
            },
        );
    }

    fn submit(&mut self, key: TurnKey, token: u64, outcome: TurnOutcome) -> Check {
        let current = self.leases.get(&key).copied();
        if current != Some(token) {
            if !self.mutated(Mutant::AnyToken) || current.is_none() {
                self.report.fenced += 1;
                return Ok(());
            }
            return Err((
                Inv::Independence,
                format!("a result with token {token} was accepted, {current:?} is current"),
            ));
        }
        self.leases.remove(&key);
        // A cut worker's successor may not have reported that its request is out.
        let kernel = self.kernel.as_ref();
        if kernel
            .and_then(|kernel| kernel.state.fresh(key))
            .is_some_and(|slot| slot.state == SlotState::Leased)
            && !matches!(outcome.result, TurnResult::Error { .. })
        {
            self.feed(ControlEvent::TurnStarted { key })?;
        }
        self.call_ends(key, outcome)
    }

    // ------------------------------------------------------------------------ host, operator

    fn host(&mut self) -> Check {
        self.after(HOST_MS, SimEvent::Host);
        let profile = self.setup.profile;
        let slept = self.faults.chance(profile.clock_jump);
        if slept {
            self.now += 120_000;
        }
        if self.now >= self.pressure.1 && self.faults.chance(profile.memory_pressure) {
            let level = [37, 46, 49][self.faults.below(3) as usize];
            self.pressure = (
                level * MB,
                self.now + 20_000 + i64::from(self.timing.below(90_000)),
            );
        }
        if self.kernel.is_none() {
            return Ok(());
        }
        let governed = if self.now < self.pressure.1 {
            self.pressure.0
        } else {
            20 * MB
        };
        let reading = HostReading {
            governed_bytes: Some(governed),
            free_disk_bytes: Some(100_000 * MB),
            slept,
            ..HostReading::default()
        };
        self.feed(ControlEvent::Host { reading })?;
        if profile.workers > 0 && self.faults.chance(100) {
            self.adapters += 1;
            let adapter = ContentHash::of_parts("sim.adapter", &[&self.adapters.to_le_bytes()]);
            let change = BackendChange::AdapterReady {
                version: self.adapters,
                adapter,
            };
            self.feed(ControlEvent::Backend { route: 0, change })?;
        }
        if self.faults.chance(profile.operator) {
            self.operate()?;
        }
        Ok(())
    }

    fn operate(&mut self) -> Check {
        self.commands += 1;
        let islands = u32::from(self.setup.islands);
        let island = self.faults.below(islands);
        let command = match self.faults.below(16) {
            0..=2 => ControlCommand::BoostIsland {
                island,
                factor_milli: 2_000,
                epochs: 4,
            },
            3..=5 => ControlCommand::MuteIsland {
                island,
                epochs: Some(1 + self.faults.below(8)),
            },
            6 => ControlCommand::MuteIsland {
                island,
                epochs: None,
            },
            7 => ControlCommand::SetLlmConcurrency {
                lanes: 1 + self.faults.below(self.setup.lanes),
            },
            8 => ControlCommand::DumpDiagnostics,
            9 if self.now - START > 1_800_000 => ControlCommand::TriggerEarlyFreeze,
            _ => {
                // An agent that is waiting for a query, if there is one.
                let state = self.state();
                let from = self.faults_index(state.slots.len());
                let order = (from..state.slots.len()).chain(0..from);
                let find = |wanted: &dyn Fn(SlotState) -> bool| {
                    order.clone().find(|index| {
                        !state.slots[*index].is_vacant() && wanted(state.slots[*index].state)
                    })
                };
                let slot =
                    find(&|state| state == SlotState::AwaitSql).or_else(|| find(&fsm::in_flight));
                let Some(slot) = slot else { return Ok(()) };
                let generation = state.slots[slot].generation;
                let scope = StopScope::Agent {
                    slot: slot as u32,
                    generation,
                };
                return self.feed(ControlEvent::Stop {
                    scope,
                    reason: StopReason::Operator,
                });
            }
        };
        let command = Box::new(command);
        self.feed(ControlEvent::Operator {
            id: self.commands,
            actor: CommandActor::Tui,
            command,
        })
    }

    fn faults_index(&self, bound: usize) -> usize {
        Dice::new(&[self.setup.seed, 104, self.commands]).below(bound as u32) as usize
    }
}
