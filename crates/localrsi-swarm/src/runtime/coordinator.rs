//! The shell around the kernel: it brings events and the time, writes batches, and carries out
//! actions once their batch is durable (spec `08`, sections 2.5, 7.2 and 10).
//!
//! One task owns the state (CP-10). Effects run in tasks of their own and answer through the
//! ingress, for which each holds a place from the start, so an answer never waits (CP-108).

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque},
    future::Future,
    pin::Pin,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use localrsi_types::{
    control::{CommandAck, CommandRefusal, MemoryLevel, PoolView, SwarmSnapshot},
    error::{ErrorClass, StoreError, SwarmError},
    hardware::{HostPort, HostSample, ThermalState},
    id::StepId,
    schema,
    store::{Lease, RunStore},
    swarm::SwarmEvent,
    time::Clock,
};
use tokio::{
    sync::{broadcast, mpsc, oneshot},
    task::{AbortHandle, JoinSet},
    time::{Instant, timeout},
};
use tokio_util::sync::CancellationToken;

use super::{
    engine::{Engines, Failed},
    kernel::{Batch, Kernel},
    memory::{AHEAD, LedgerInputs, MB, ledger},
    observe::{self, Meter},
    tool::{self, ToolJob},
    turn::{self, Ahead, Text, Told, TurnJob},
};
use crate::{
    PendingCommand, SnapshotWriter,
    core::{
        arena::SlotState,
        event::{
            Action, BackendChange, Cause, ControlEvent, Fault, HostReading, Stamped, TimerKey,
            TurnKey, TurnOutcome, Usage,
        },
        state::{Answered, SwarmState, payload_digest},
    },
    scheduler::drr,
    store::control::{ControlStore, Side},
};

/// One place per agent, one per lane for `TurnStarted` and one for `CallEnded`, 32 for everything else.
const INGRESS: usize = 1_312;
/// Events that are read before the kernel decides again.
const DRAIN: usize = 64;
const RECENT: usize = 256;
/// CP-114.
const SNAPSHOT_MS: i64 = 50;
/// Section 7.3. Four times as often from level Soft on.
const HOST_MS: i64 = 1_000;
/// A reading that changes nothing is logged this often, because it also moves the time.
const HOST_LOG_MS: i64 = 10_000;
/// ARC-38.
pub(crate) const LEASE_MS: u64 = 15_000;
const RENEW_MS: i64 = 5_000;
/// Section 8.4.
const SLEPT_MS: i64 = 60_000;
/// Section 10, `DrainGracefully`.
const DRAIN_MS: i64 = 60_000;
/// CP-124.
const RESTARTS: usize = 3;
const RESTART_WINDOW_MS: i64 = 600_000;
const HEALTH: Duration = Duration::from_secs(5);
/// How long the reaper waits for the task that it aborted. One that never comes back has nothing
/// more to send.
const GONE_MS: i64 = 1_000;
/// Work that cannot be stopped, such as a computation, gets this long to end.
const LAST_WORK: Duration = Duration::from_secs(30);

/// What the coordinator talks to, apart from the engines of the agents.
pub(crate) struct Ports {
    pub(crate) store: Arc<dyn ControlStore>,
    pub(crate) runs: Arc<dyn RunStore>,
    pub(crate) clock: Arc<dyn Clock>,
    pub(crate) host: Arc<dyn HostPort>,
    pub(crate) events: broadcast::Sender<SwarmEvent>,
    pub(crate) snapshots: SnapshotWriter,
    pub(crate) commands: mpsc::Receiver<PendingCommand>,
}

type Arrival = (ControlEvent, Option<Box<Side>>);

/// The place in the ingress for the one answer of an effect. If its task ends without one, for
/// example by a panic, the agent gets a failure and does not wait forever.
struct Reply {
    place: Option<mpsc::OwnedPermit<Arrival>>,
    lost: Option<ControlEvent>,
}

impl Reply {
    fn send(mut self, event: ControlEvent, side: Box<Side>) {
        if let Some(place) = self.place.take() {
            place.send((event, Some(side)));
        }
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if let (Some(place), Some(lost)) = (self.place.take(), self.lost.take()) {
            place.send((lost, None));
        }
    }
}

/// The answer to a command whose log row is not on the disk yet.
struct Waiting {
    lsn: u64,
    known: Answered,
    answer: oneshot::Sender<CommandAck>,
}

/// The batch at the writer, and what observers get when it is durable.
type Written = Result<(Batch, Vec<SwarmEvent>), StoreError>;
type Writing = Pin<Box<dyn Future<Output = Written> + Send>>;

/// Never ends without a batch.
async fn done(writing: &mut Option<Writing>) -> Written {
    let Some(batch) = writing else {
        return std::future::pending().await;
    };
    let written = batch.await;
    *writing = None;
    written
}

/// Work of the coordinator itself.
enum Chore {
    Renewed(Result<Lease, StoreError>),
    Sampled(HostSample),
    /// What the journal says about the tries of every open turn. `lost` is the answer that the
    /// task of `key` left behind, and `None` if the reaper asks.
    Tried {
        key: TurnKey,
        lost: Option<Box<TurnOutcome>>,
        tries: Result<Vec<(StepId, u64)>, StoreError>,
    },
    Checkpointed(Result<(), StoreError>),
    Done(Result<(), StoreError>),
}

struct Running {
    cancel: CancellationToken,
    task: AbortHandle,
    /// Of a turn that waits for its grant to be durable.
    go: Option<oneshot::Sender<()>>,
}

/// The messages for an agent that is expected to get one of the next lanes (CP-36a).
struct Next {
    slot: u32,
    text: Text,
    /// Its last message is on disk when this event is.
    since: u64,
    work: Option<(Ahead, AbortHandle)>,
}

/// Why [`Coordinator::run_until`] came back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Halt {
    Reached,
    /// `DrainGracefully`. The run can be resumed.
    Drained,
}

pub(crate) struct Coordinator {
    kernel: Kernel,
    engines: Arc<Engines>,
    lease: Lease,
    ports: Ports,
    post: mpsc::Sender<Arrival>,
    inbox: mpsc::Receiver<Arrival>,
    effects: JoinSet<()>,
    running: BTreeMap<TurnKey, Running>,
    /// Turns that the reaper has aborted, until their task is gone.
    reaping: BTreeSet<TurnKey>,
    /// At most [`AHEAD`].
    next: Vec<Next>,
    /// The event after which `next` was last looked up. `None` if it has to be looked up again.
    looked: Option<u64>,
    chores: JoinSet<Chore>,
    /// Not a chore: every agent waits for it, and each change of the thread takes longer than a
    /// statement (NFR-011).
    writing: Option<Writing>,
    timers: BinaryHeap<Reverse<(i64, TimerKey)>>,
    /// Answers that wait until their command is durable.
    acks: VecDeque<Waiting>,
    /// Sent with the batch that it belongs to.
    view: Option<SwarmSnapshot>,
    seq: u64,
    recent: VecDeque<Stamped>,
    meters: Vec<Meter>,
    restarts: BTreeMap<u8, VecDeque<i64>>,
    probing: u8,
    /// Lanes that each backend reported last.
    slots: Vec<u32>,
    /// Batches are still written, but nothing is started any more.
    closing: bool,
    commands_open: bool,
    checkpointing: bool,
    sampling: bool,
    snapshot_at: i64,
    host_at: i64,
    logged: (i64, HostReading),
    /// What the levels were last measured by.
    governed: u64,
    renew_at: i64,
    draining_since: Option<i64>,
    /// Wall and monotonic time of the last sample. They part when the machine sleeps.
    clocks: (i64, Instant),
}

/// What the levels are measured by: the memory of the process without its data plane, or what the
/// ledger alone accounts for if that is more. A sample that failed says nothing, least of all that
/// memory is free. So it can raise what was in effect `before`, whatever that came from, and only a
/// sample that works can lower it (`11f`, P2-M2).
fn governed(before: u64, sample: &HostSample, ledger: u64) -> u64 {
    let known = sample
        .rss_bytes
        .map_or(before, |rss| rss.saturating_sub(sample.data_plane_bytes));
    known.max(ledger)
}

fn broken(what: &str) -> SwarmError {
    crate::store::sqlite::backend(what.to_owned()).into()
}

impl Coordinator {
    pub(crate) fn new(kernel: Kernel, engines: Arc<Engines>, lease: Lease, ports: Ports) -> Self {
        let (post, inbox) = mpsc::channel(INGRESS);
        let now = ports.clock.now().0;
        Self {
            meters: kernel
                .state
                .routes
                .iter()
                .map(|_| Meter::default())
                .collect(),
            slots: kernel
                .state
                .header
                .routes
                .iter()
                .map(|route| route.lanes)
                .collect(),
            // A process that continues a run knows from the log what the one before it had seen.
            governed: kernel.state.governor.governed,
            kernel,
            engines,
            lease,
            ports,
            post,
            inbox,
            effects: JoinSet::new(),
            running: BTreeMap::new(),
            reaping: BTreeSet::new(),
            next: Vec::with_capacity(AHEAD),
            looked: None,
            chores: JoinSet::new(),
            writing: None,
            timers: BinaryHeap::new(),
            acks: VecDeque::new(),
            view: None,
            seq: 0,
            recent: VecDeque::with_capacity(RECENT),
            restarts: BTreeMap::new(),
            probing: 0,
            closing: false,
            commands_open: true,
            checkpointing: false,
            sampling: false,
            snapshot_at: now - SNAPSHOT_MS,
            host_at: now,
            logged: (now - HOST_LOG_MS, HostReading::default()),
            renew_at: now,
            draining_since: None,
            clocks: (now, Instant::now()),
        }
    }

    fn now(&self) -> i64 {
        self.ports.clock.now().0
    }

    /// Runs the swarm until `reached` holds for the durable state. An error means that this
    /// process must stop writing. The next start recovers from disk (CP-13).
    pub(crate) async fn run_until(
        &mut self,
        reached: impl Fn(&SwarmState) -> bool,
        cancel: &CancellationToken,
    ) -> Result<Halt, SwarmError> {
        for route in 0..self.slots.len() as u8 {
            self.count_slots(route)?;
        }
        let breached = self.engines.shared.breach.told.clone();
        loop {
            let now = self.now();
            self.fire(now)?;
            self.kernel.drive(now)?;
            self.write(now)?;
            self.look_ahead();
            let written = !self.kernel.is_writing() && self.kernel.durable == self.kernel.state.lsn;
            if written && reached(&self.kernel.state) {
                return Ok(Halt::Reached);
            }
            if self.kernel.state.draining {
                let since = *self.draining_since.get_or_insert(now);
                if self.kernel.is_over() || now - since >= DRAIN_MS {
                    self.stop_effects().await;
                    return Ok(Halt::Drained);
                }
            }
            self.chores(now);
            while self.effects.try_join_next().is_some() {}
            let wake = Duration::from_millis(self.wake(now));
            let open = !self.kernel.is_full();
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    self.stop_effects().await;
                    return Err(SwarmError::Cancelled);
                }
                () = breached.cancelled() => {
                    self.stop_effects().await;
                    let error = self.engines.shared.breach.take();
                    return Err(error.map_or(SwarmError::Cancelled, SwarmError::Data));
                }
                written = done(&mut self.writing) => {
                    let (batch, events) = written?;
                    self.durable(&batch, events)?;
                }
                Some(chore) = self.chores.join_next() => {
                    self.finished(chore.map_err(crate::store::sqlite::backend)?)?;
                }
                Some(arrival) = self.inbox.recv(), if open => {
                    self.accept(arrival)?;
                    for _ in 1..DRAIN {
                        if self.kernel.is_full() {
                            break;
                        }
                        let Ok(arrival) = self.inbox.try_recv() else { break };
                        self.accept(arrival)?;
                    }
                }
                command = self.ports.commands.recv(), if open && self.commands_open => match command {
                    Some(command) => self.command(command).await?,
                    None => self.commands_open = false,
                },
                () = tokio::time::sleep(wake) => {}
            }
        }
    }

    /// Ends the search and writes what is left. The caller gets the state, and nothing that could
    /// run an agent exists any more.
    pub(crate) async fn finish(mut self) -> Result<(SwarmState, Arc<Engines>, Ports), SwarmError> {
        self.closing = true;
        self.stop_effects().await;
        loop {
            // First, because a chore may wait for the writer.
            if self.writing.is_some() {
                let (batch, events) = done(&mut self.writing).await?;
                self.durable(&batch, events)?;
            }
            while let Some(chore) = self.chores.join_next().await {
                self.finished(chore.map_err(crate::store::sqlite::backend)?)?;
            }
            // Everything is due.
            self.write(self.now() + SNAPSHOT_MS)?;
            if !self.kernel.is_writing() {
                break;
            }
        }
        self.show(self.now());
        self.publish();
        Ok((self.kernel.state, self.engines, self.ports))
    }

    async fn stop_effects(&mut self) {
        for running in self.running.values() {
            running.cancel.cancel();
        }
        // Whatever still runs may need the connection that the batch has.
        if self.writing.is_some()
            && let Ok(written) = timeout(LAST_WORK, done(&mut self.writing)).await
        {
            self.writing = Some(Box::pin(std::future::ready(written)));
        }
        self.next.clear();
        self.effects.shutdown().await;
        self.running.clear();
        // What they answered is not read any more. A resume finds their steps open.
        while self.inbox.try_recv().is_ok() {}
        // Shared queries end when their last waiter has gone, and a computation runs to its end.
        let limit = Instant::now() + LAST_WORK;
        while Arc::strong_count(&self.engines) > 1 && Instant::now() < limit {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    // ------------------------------------------------------------------------ time

    /// Milliseconds until something has to be done although nothing arrives.
    fn wake(&self, now: i64) -> u64 {
        let timer = self.timers.peek().map(|Reverse((at, _))| *at);
        let busy = |on: bool, at: i64| (!on).then_some(at);
        let drain = self.draining_since.map(|since| since + DRAIN_MS);
        let times = [
            timer,
            self.kernel.flush_at(),
            busy(self.sampling, self.host_at),
            Some(self.renew_at),
            drain,
        ];
        let next = times.into_iter().flatten().min().unwrap_or(now);
        u64::try_from(next - now).unwrap_or(0).clamp(1, 1_000)
    }

    fn fire(&mut self, now: i64) -> Result<(), SwarmError> {
        while let Some(Reverse((at, timer))) = self.timers.peek().copied()
            && at <= now
            && !self.kernel.is_full()
        {
            self.timers.pop();
            if !self.kernel.state.is_due(timer) {
                continue;
            }
            if let TimerKey::Reaper { key } = timer {
                self.reap(key, now);
                continue;
            }
            self.ingest(ControlEvent::TimerFired { timer }, None)?;
        }
        Ok(())
    }

    /// Ends the turn of a stopped agent that did not end by itself. Its router may have been billed
    /// more than the step has reserved, and until its task is gone it can still send a request. So
    /// this waits for that, and then for the journal (`11f`, H-4).
    fn reap(&mut self, key: TurnKey, now: i64) {
        if let Some(running) = self.running.remove(&key) {
            running.task.abort();
            self.reaping.insert(key);
            let again = TimerKey::Reaper { key };
            self.timers.push(Reverse((now + GONE_MS, again)));
        } else {
            // The task is gone, or it does not react.
            self.reaping.remove(&key);
            self.look_up(key, None);
        }
    }

    fn look_up(&mut self, key: TurnKey, lost: Option<Box<TurnOutcome>>) {
        let (store, run) = (Arc::clone(&self.ports.store), self.lease.run_id);
        self.chores.spawn(async move {
            let tries = store.attempts(run).await;
            Chore::Tried { key, lost, tries }
        });
    }

    /// Settles a turn whose task left no answer of its own.
    fn tried(
        &mut self,
        key: TurnKey,
        lost: Option<Box<TurnOutcome>>,
        tries: &[(StepId, u64)],
    ) -> Result<(), SwarmError> {
        // Its own answer may have come in between. After the end of the search nobody waits.
        let Some(slot) = self.kernel.state.fresh(key).filter(|_| !self.closing) else {
            return Ok(());
        };
        let beyond = slot.lost(tries);
        match lost {
            Some(mut outcome) => {
                outcome.spend = slot.reserved_spend.saturating_add(beyond);
                self.ended(ControlEvent::TurnEnded { key, outcome }, None)
            }
            None if self.kernel.state.is_due(TimerKey::Reaper { key }) => {
                let reaped = ControlEvent::Reaped { key, lost: beyond };
                self.ingest(reaped, None)
            }
            None => Ok(()),
        }
    }

    fn chores(&mut self, now: i64) {
        if now >= self.renew_at {
            self.renew_at = now + RENEW_MS;
            let (runs, lease) = (Arc::clone(&self.ports.runs), self.lease.clone());
            self.chores
                .spawn(async move { Chore::Renewed(runs.renew_lease(&lease, LEASE_MS).await) });
        }
        if now >= self.host_at && !self.sampling {
            self.sampling = true;
            let host = Arc::clone(&self.ports.host);
            self.chores
                .spawn_blocking(move || Chore::Sampled(host.sample()));
        }
    }

    fn finished(&mut self, chore: Chore) -> Result<(), SwarmError> {
        match chore {
            Chore::Renewed(lease) => {
                self.lease = lease?;
                Ok(())
            }
            Chore::Sampled(_) if self.closing => Ok(()),
            Chore::Sampled(sample) => self.sampled(&sample),
            Chore::Tried { key, lost, tries } => self.tried(key, lost, &tries?),
            Chore::Checkpointed(done) => {
                self.checkpointing = false;
                self.minor("checkpoint", done);
                Ok(())
            }
            Chore::Done(done) => {
                self.minor("maintenance", done);
                Ok(())
            }
        }
    }

    /// The run can go on without it, and the next one may work.
    fn minor(&self, what: &'static str, done: Result<(), StoreError>) {
        if let Err(error) = done {
            tracing::warn!(what, %error, "background work of the run failed");
        }
    }

    // ------------------------------------------------------------------------ log

    fn ingest(&mut self, event: ControlEvent, side: Option<Box<Side>>) -> Result<(), SwarmError> {
        let now = self.now();
        Ok(self.kernel.ingest(event, now, side)?)
    }

    /// FR-035: a backend that ran out of memory admits fewer turns.
    fn count_slots(&mut self, route: u8) -> Result<(), SwarmError> {
        let index = usize::from(route);
        let (Some(served), Some(known)) =
            (self.engines.served.get(index), self.slots.get_mut(index))
        else {
            return Ok(());
        };
        let most = self
            .engines
            .header
            .routes
            .get(index)
            .map_or(1, |route| route.lanes);
        let lanes = served.backend.slots().clamp(1, most.max(1));
        if std::mem::replace(known, lanes) == lanes {
            return Ok(());
        }
        self.ingest(
            ControlEvent::Backend {
                route,
                change: BackendChange::Slots { lanes },
            },
            None,
        )
    }

    fn accept(&mut self, (event, side): Arrival) -> Result<(), SwarmError> {
        match event {
            // The task of the turn ended without an answer, so only the journal knows its tries.
            ControlEvent::TurnEnded { key, outcome } if side.is_none() => {
                self.running.remove(&key);
                let reaped = self.reaping.remove(&key);
                if self.kernel.state.fresh(key).is_some() {
                    self.look_up(key, (!reaped).then_some(outcome));
                }
                Ok(())
            }
            event => self.ended(event, side),
        }
    }

    fn ended(&mut self, event: ControlEvent, side: Option<Box<Side>>) -> Result<(), SwarmError> {
        let ended = match &event {
            ControlEvent::TurnEnded { key, .. } => {
                self.kernel.state.fresh(*key).map(|slot| slot.backend)
            }
            _ => None,
        };
        match &event {
            ControlEvent::TurnEnded { key, outcome } => {
                self.running.remove(key);
                self.reaping.remove(key);
                if let Some(slot) = self.kernel.state.fresh(*key)
                    && let Some(meter) = self.meters.get_mut(usize::from(slot.backend))
                {
                    meter.count(self.kernel.state.now, outcome.usage);
                }
            }
            ControlEvent::ToolEnded { key, .. } => drop(self.running.remove(key)),
            ControlEvent::Backend {
                route,
                change: BackendChange::Health { .. },
            } => self.probing &= !(1 << route),
            _ => {}
        }
        self.ingest(event, side)?;
        ended.map_or(Ok(()), |route| self.count_slots(route))
    }

    /// Gives the writer its next batch. It has one at a time.
    fn write(&mut self, now: i64) -> Result<(), SwarmError> {
        let Some(batch) = self.kernel.take(now) else {
            return Ok(());
        };
        for entry in &batch.entries {
            if self.recent.len() == RECENT {
                self.recent.pop_front();
            }
            self.recent.push_back(entry.event.clone());
        }
        if now - self.snapshot_at >= SNAPSHOT_MS && self.ports.snapshots.is_watched() {
            self.show(now);
        }
        let (store, lease) = (Arc::clone(&self.ports.store), self.lease.clone());
        let header = Arc::clone(&self.engines.header);
        self.writing = Some(Box::pin(async move {
            let written = store.commit(&lease, &header, &batch).await;
            written.map(|events| (batch, events))
        }));
        // Their prompts can be ready by the time that the batch is durable (NFR-011).
        if !self.closing {
            for key in self.kernel.granted() {
                self.prepare(key)?;
            }
        }
        Ok(())
    }

    /// The state of this moment is what the batch at the writer makes durable (CP-114).
    fn show(&mut self, now: i64) {
        self.snapshot_at = now;
        let shared = &self.engines.shared;
        let ((sql_running, sql_waiting), (sandbox_running, _), (verifier_running, _)) = (
            shared.sql.load(),
            shared.transforms.load(),
            shared.cpu.load(),
        );
        let pools = PoolView {
            sql_running,
            sql_waiting,
            sql_coalesced: shared.coalesced.load(Ordering::Relaxed),
            sandbox_running,
            verifier_running,
        };
        self.view = Some(observe::snapshot(&self.kernel.state, &self.meters, pools));
    }

    fn publish(&mut self) {
        if let Some(mut view) = self.view.take() {
            view.seq = self.seq;
            self.ports.snapshots.update(|current| *current = view);
        }
    }

    fn durable(&mut self, batch: &Batch, events: Vec<SwarmEvent>) -> Result<(), SwarmError> {
        let actions = self.kernel.committed();
        debug_assert_eq!(self.kernel.durable, batch.last_lsn());
        if let Some(meter) = &self.engines.meter {
            for step in batch.settled() {
                meter.settle_step(step);
            }
        }
        for event in events {
            self.seq = event.seq;
            // Nobody has to listen.
            drop(self.ports.events.send(event));
        }
        self.publish();
        while self
            .acks
            .front()
            .is_some_and(|waiting| waiting.lsn <= self.kernel.durable)
        {
            if let Some(Waiting { known, answer, .. }) = self.acks.pop_front() {
                let _ = answer.send(known.ack);
            }
        }
        for action in actions {
            if !self.closing {
                self.perform(action)?;
            }
        }
        Ok(())
    }

    /// CP-161: a repeated ID gets the first answer, and is refused if the command is another one.
    /// All answers of commands wait for the disk.
    async fn command(&mut self, (envelope, answer): PendingCommand) -> Result<(), SwarmError> {
        let refuse = |reason| CommandAck::Refused { reason };
        if envelope.schema_version != schema::CONTROL_COMMAND {
            let _ = answer.send(refuse(CommandRefusal::OutOfRange));
            return Ok(());
        }
        let (id, actor) = (envelope.command_id, envelope.actor);
        let digest = payload_digest(&envelope.command);
        // Memory has the newest answers and those that still wait for the disk, the store all others.
        let waiting = |acks: &VecDeque<Waiting>| {
            let same = |entry: &&Waiting| (entry.known.actor, entry.known.id) == (actor, id);
            acks.iter().find(same).map(|entry| entry.known)
        };
        let recent = self.kernel.state.answered(actor, id).copied();
        let known = match recent.or_else(|| waiting(&self.acks)) {
            Some(known) => Some(known),
            None => match self
                .ports
                .store
                .answered(self.lease.run_id, actor, id)
                .await
            {
                Ok(known) => known,
                Err(error) => {
                    // It may have been applied before, so it is not applied now.
                    tracing::warn!(%error, "the answers to earlier commands cannot be read");
                    let _ = answer.send(refuse(CommandRefusal::Busy));
                    return Ok(());
                }
            },
        };
        let known = match known {
            Some(known) => Answered {
                ack: known.repeat(digest),
                ..known
            },
            None => {
                let command = Box::new(envelope.command);
                self.ingest(ControlEvent::Operator { id, actor, command }, None)?;
                let state = &self.kernel.state;
                let known = state.answered(actor, id).copied();
                known.ok_or_else(|| broken("a command without an answer"))?
            }
        };
        let lsn = self.kernel.state.lsn;
        if lsn <= self.kernel.durable {
            let _ = answer.send(known.ack);
        } else {
            self.acks.push_back(Waiting { lsn, known, answer });
        }
        Ok(())
    }

    // ------------------------------------------------------------------------ host

    fn ledger(&self) -> LedgerInputs {
        let state = &self.kernel.state;
        LedgerInputs {
            state: state.heap_bytes() as u64,
            lanes: state
                .header
                .routes
                .iter()
                .map(|route| u64::from(route.lanes))
                .sum(),
            builders: u64::from(state.governor.builders())
                + u64::from(state.governor.works_ahead()) * AHEAD as u64,
            islands: self.engines.levels.bytes() as u64 / 26_000 + 1,
            warm_cache: self.engines.warm_bytes(),
            batches: 2 * 64 * 8 * 1_024,
        }
    }

    fn sampled(&mut self, sample: &HostSample) -> Result<(), SwarmError> {
        self.sampling = false;
        let now = self.now();
        let calm = self.kernel.state.governor.level == MemoryLevel::Normal;
        self.host_at = now + if calm { HOST_MS } else { HOST_MS / 4 };
        let (wall, monotonic) = self.clocks;
        self.clocks = (now, Instant::now());
        let slept = now - wall - monotonic.elapsed().as_millis() as i64 > SLEPT_MS;
        if slept {
            // The next commit checks the lease too. This one also keeps it.
            self.renew_at = now;
        }
        let counted = ledger(&self.ledger());
        self.governed = governed(self.governed, sample, counted);
        let reading = HostReading {
            governed_bytes: Some(self.governed),
            free_disk_bytes: sample.free_disk_bytes,
            swap_used_bytes: sample.swap_used_bytes,
            thermal: sample.thermal.map(|thermal| match thermal {
                ThermalState::Nominal => 0,
                ThermalState::Fair => 1,
                ThermalState::Serious => 2,
                ThermalState::Critical => 3,
            }),
            battery: sample
                .battery_percent
                .filter(|_| sample.on_battery == Some(true)),
            slept,
        };
        let (at, last) = self.logged;
        let least = self.kernel.state.header.budget.min_free_disk_bytes;
        if self.kernel.is_full() || (now - at < HOST_LOG_MS && !matters(&last, &reading, least)) {
            return Ok(());
        }
        self.logged = (now, reading);
        self.ingest(ControlEvent::Host { reading }, None)
    }

    fn keep_memory(&mut self, level: MemoryLevel) {
        let percent = match level {
            MemoryLevel::Normal => 100,
            MemoryLevel::Soft => 50,
            MemoryLevel::Hard | MemoryLevel::Emergency => 0,
        };
        if level != MemoryLevel::Normal {
            self.engines.cool();
        }
        let (host, store) = (Arc::clone(&self.ports.host), Arc::clone(&self.ports.store));
        self.chores.spawn(async move {
            let limited = tokio::task::spawn_blocking(move || host.limit_memo(percent)).await;
            let limited = limited.map_err(crate::store::sqlite::backend);
            Chore::Done(if level == MemoryLevel::Normal {
                limited
            } else {
                limited.and(store.shrink().await)
            })
        });
    }

    // ------------------------------------------------------------------------ actions

    fn place(&self) -> Result<mpsc::OwnedPermit<Arrival>, SwarmError> {
        // There are more places than effects, so this is a bug and not a wait.
        self.post
            .clone()
            .try_reserve_owned()
            .map_err(|_| broken("the ingress has no place for an effect"))
    }

    fn effect(
        &mut self,
        key: TurnKey,
        lost: ControlEvent,
        work: impl FnOnce(
            CancellationToken,
            Reply,
        ) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>>,
    ) -> Result<(), SwarmError> {
        let reply = Reply {
            place: Some(self.place()?),
            lost: Some(lost),
        };
        let cancel = CancellationToken::new();
        let task = self.effects.spawn(work(cancel.clone(), reply));
        let go = None;
        self.running.insert(key, Running { cancel, task, go });
        Ok(())
    }

    /// Starts a turn that puts its prompt together and then waits for [`Action::Send`].
    fn prepare(&mut self, key: TurnKey) -> Result<(), SwarmError> {
        // The agent may have ended since its grant.
        let Some(slot) = self.kernel.state.fresh(key) else {
            return Ok(());
        };
        let job = TurnJob::new(key, slot);
        let own = self.next.iter().position(|next| next.text == job.text);
        let next = own.map(|own| self.next.swap_remove(own));
        if next.is_some() {
            self.looked = None;
        }
        let ahead = next.and_then(|next| next.work).map(|(made, _)| made);
        let engines = Arc::clone(&self.engines);
        let (first, last) = (self.place()?, self.place()?);
        let outcome = TurnOutcome::failed(ErrorClass::Transient, Fault::Request, Usage::default());
        let lost = ControlEvent::TurnEnded {
            key,
            outcome: Box::new(outcome),
        };
        let (go, granted) = oneshot::channel();
        self.effect(key, lost, |cancel, reply| {
            Box::pin(async move {
                let told = Told {
                    started: |event| drop(first.send((event, None))),
                    call_ended: |event| drop(last.send((event, None))),
                };
                let ended = turn::run(&engines, &job, &cancel, granted, ahead, told).await;
                // The answer frees the agent, and then nothing may still hold the engines for it.
                drop(engines);
                if let Some((outcome, side)) = ended {
                    let outcome = Box::new(outcome);
                    reply.send(ControlEvent::TurnEnded { key, outcome }, side);
                }
            })
        })?;
        if let Some(running) = self.running.get_mut(&key) {
            running.go = Some(go);
        }
        Ok(())
    }

    /// Has the messages of the next prompts made while every lane is still busy. A long transcript is
    /// hundreds of messages to read, and a free lane would wait for them (NFR-011).
    ///
    /// Reading has no effect, so this needs no grant (CP-11). What `Text` holds decides every word,
    /// and a turn takes only the messages of its own. So a wrong guess costs time and nothing else.
    fn look_ahead(&mut self) {
        let state = &self.kernel.state;
        if self.looked != Some(state.lsn) {
            self.looked = Some(state.lsn);
            let slots = if state.governor.works_ahead() {
                drr::upcoming::<AHEAD>(state)
            } else {
                [None; AHEAD]
            };
            let found = slots.map(|slot| slot.and_then(|slot| state.slot(slot)).map(Text::of));
            self.next.retain(|next| {
                // One that has its lane already is needed as soon as the grant is written.
                let has_lane = state.slot(next.slot).is_some_and(|slot| {
                    slot.state == SlotState::Leased && Text::of(slot) == next.text
                });
                let stays = has_lane || found.contains(&Some(next.text));
                if !stays && let Some((_, task)) = &next.work {
                    task.abort();
                }
                stays
            });
            for (slot, text) in slots.into_iter().zip(found) {
                if let (Some(slot), Some(text)) = (slot, text)
                    && self.next.len() < AHEAD
                    && !self.next.iter().any(|next| next.text == text)
                {
                    self.next.push(Next {
                        slot,
                        text,
                        since: state.lsn,
                        work: None,
                    });
                }
            }
        }
        for next in &mut self.next {
            if next.work.is_some() || self.kernel.durable < next.since {
                continue;
            }
            let (text, engines) = (next.text, Arc::clone(&self.engines));
            let (tell, made) = oneshot::channel();
            let task = self.effects.spawn(async move {
                let messages = turn::messages(&engines, text).await;
                // A turn that has them must not find the engines still in use here.
                drop(engines);
                let _not_wanted = tell.send(messages);
            });
            next.work = Some((made, task));
        }
    }

    fn perform(&mut self, action: Action) -> Result<(), SwarmError> {
        match action {
            Action::Send { key, .. } => {
                let Some(go) = self.running.get_mut(&key).and_then(|turn| turn.go.take()) else {
                    return Ok(());
                };
                // The agent may have ended while its grant was written. Then the turn ends without
                // a request, and without an answer that anybody waits for.
                if self.kernel.state.fresh(key).is_some() {
                    // It fails if the turn was cancelled in between.
                    let _cancelled = go.send(());
                } else {
                    self.running.remove(&key);
                }
                Ok(())
            }
            Action::Query { key, .. }
            | Action::Transform { key, .. }
            | Action::Test { key, .. }
            | Action::Check { key, .. } => {
                let state = &self.kernel.state;
                let Some(slot) = state.fresh(key) else {
                    return Ok(());
                };
                let lingers = state.lanes.lingering_for(key.slot).is_some();
                let Some(job) = ToolJob::new(&action, slot, lingers) else {
                    return Ok(());
                };
                let engines = Arc::clone(&self.engines);
                let lost = tool::failure(key, &Failed::new(ErrorClass::Transient, Cause::Other), 0);
                self.effect(key, lost, |cancel, reply| {
                    Box::pin(async move {
                        let (event, side) = tool::run(&engines, &job, &cancel).await;
                        drop(engines);
                        reply.send(event, side);
                    })
                })
            }
            Action::Cancel { key } => {
                if let Some(running) = self.running.get(&key) {
                    running.cancel.cancel();
                }
                Ok(())
            }
            Action::Arm { timer, at } => {
                self.timers.push(Reverse((at.0, timer)));
                Ok(())
            }
            Action::Probe { route } => self.probe(route),
            Action::Restart { route } => self.restart(route),
            Action::Memory { level } => {
                self.keep_memory(level);
                Ok(())
            }
            Action::Checkpoint => {
                if !self.checkpointing {
                    self.checkpointing = true;
                    let store = Arc::clone(&self.ports.store);
                    self.chores
                        .spawn(async move { Chore::Checkpointed(store.checkpoint().await) });
                }
                Ok(())
            }
            Action::Diagnostics => {
                let state = &self.kernel.state;
                let report =
                    observe::diagnostics(state, &self.recent, &self.ledger(), self.kernel.durable);
                let (store, name) = (
                    Arc::clone(&self.ports.store),
                    format!("diagnostics-{}.json", state.lsn),
                );
                self.chores.spawn(async move {
                    Chore::Done(store.save(&name, report.to_string().into_bytes()).await)
                });
                Ok(())
            }
        }
    }

    /// One at a time per route.
    fn probe(&mut self, route: u8) -> Result<(), SwarmError> {
        let Some(served) = self.engines.served.get(usize::from(route)) else {
            return Ok(());
        };
        if self.probing & (1 << route) != 0 {
            return Ok(());
        }
        self.probing |= 1 << route;
        let answer = move |ok| ControlEvent::Backend {
            route,
            change: BackendChange::Health { ok },
        };
        let reply = Reply {
            place: Some(self.place()?),
            lost: Some(answer(false)),
        };
        let backend = Arc::clone(&served.backend);
        self.effects.spawn(async move {
            let ok = matches!(
                tokio::time::timeout(HEALTH, backend.health()).await,
                Ok(Ok(()))
            );
            reply.send(answer(ok), Box::default());
        });
        Ok(())
    }

    /// CP-124. A server of the user answers `Unsupported`, and is left alone.
    fn restart(&mut self, route: u8) -> Result<(), SwarmError> {
        let now = self.now();
        let Some(served) = self.engines.served.get(usize::from(route)) else {
            return Ok(());
        };
        let past = self.restarts.entry(route).or_default();
        while past.front().is_some_and(|at| now - at >= RESTART_WINDOW_MS) {
            past.pop_front();
        }
        if past.len() >= RESTARTS {
            tracing::warn!(
                route,
                "the model server keeps failing and is not restarted again"
            );
            return Ok(());
        }
        past.push_back(now);
        let backend = Arc::clone(&served.backend);
        let place = self.place()?;
        self.effects.spawn(async move {
            if backend.restart().await.is_ok() {
                place.send((
                    ControlEvent::Backend {
                        route,
                        change: BackendChange::Restarted,
                    },
                    None,
                ));
            }
        });
        Ok(())
    }
}

/// Whether a reading can change what a rule of sections 7.3 and 8.4 decides.
fn matters(last: &HostReading, new: &HostReading, least_disk: u64) -> bool {
    let level = |reading: &HostReading| {
        let bytes = reading.governed_bytes.unwrap_or(0);
        [32, 35, 42, 45, 48]
            .into_iter()
            .filter(|mark| bytes >= mark * MB)
            .count()
    };
    let disk = |reading: &HostReading| {
        let free = reading.free_disk_bytes.unwrap_or(u64::MAX);
        (
            free < least_disk,
            free < least_disk.saturating_add(least_disk / 4),
        )
    };
    let charge =
        |reading: &HostReading| reading.battery.map(|percent| (percent < 20, percent < 30));
    let swap = |reading: &HostReading| reading.swap_used_bytes.map(|bytes| bytes / (64 * MB));
    new.slept
        || level(last) != level(new)
        || disk(last) != disk(new)
        || charge(last) != charge(new)
        || last.thermal != new.thermal
        || swap(last) != swap(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readings_that_can_change_a_decision_are_logged_at_once() {
        let calm = HostReading {
            governed_bytes: Some(20 * MB),
            free_disk_bytes: Some(100_000 * MB),
            ..HostReading::default()
        };
        let least = 2_000 * MB;
        assert!(!matters(
            &calm,
            &HostReading {
                governed_bytes: Some(31 * MB),
                ..calm
            },
            least
        ));
        assert!(matters(
            &calm,
            &HostReading {
                governed_bytes: Some(35 * MB),
                ..calm
            },
            least
        ));
        assert!(!matters(
            &calm,
            &HostReading {
                free_disk_bytes: Some(50_000 * MB),
                ..calm
            },
            least
        ));
        assert!(matters(
            &calm,
            &HostReading {
                free_disk_bytes: Some(1_999 * MB),
                ..calm
            },
            least
        ));
        assert!(matters(
            &calm,
            &HostReading {
                battery: Some(19),
                ..calm
            },
            least
        ));
        assert!(matters(
            &calm,
            &HostReading {
                thermal: Some(2),
                ..calm
            },
            least
        ));
        assert!(matters(
            &calm,
            &HostReading {
                slept: true,
                ..calm
            },
            least
        ));
    }

    /// `11f`, P2-M2: a sample without the memory of the process does not end the pressure, whether
    /// the process or the ledger had raised it.
    #[test]
    fn p2_m2_a_failed_sample_keeps_what_was_in_effect() {
        let sample = |rss: Option<u64>| HostSample {
            rss_bytes: rss,
            data_plane_bytes: 30 * MB,
            ..HostSample::default()
        };
        let mut before = 0;
        let mut next = |rss: Option<u64>, ledger: u64| {
            before = governed(before, &sample(rss), ledger * MB);
            before / MB
        };
        // Nothing is known yet but what the swarm counted itself.
        assert_eq!(next(None, 4), 4);
        assert_eq!(next(Some(90 * MB), 4), 60);
        for _ in 0..3 {
            assert_eq!(next(None, 4), 60);
        }
        // The ledger is still the least, and what it raised stays when it falls again.
        assert_eq!(next(None, 70), 70);
        for _ in 0..3 {
            assert_eq!(next(None, 5), 70);
        }
        // A sample that works counts at once, also when it is lower.
        assert_eq!(next(Some(50 * MB), 5), 20);
        assert_eq!(next(None, 5), 20);
        assert_eq!(next(Some(50 * MB), 48), 48);
        assert_eq!(next(None, 5), 48);
        assert_eq!(next(Some(50 * MB), 5), 20);
    }

    #[tokio::test]
    async fn an_effect_that_dies_still_answers() {
        let (post, mut inbox) = mpsc::channel::<Arrival>(2);
        let key = TurnKey {
            slot: 3,
            generation: 1,
            turn: 9,
        };
        let reply = Reply {
            place: Some(post.clone().try_reserve_owned().unwrap()),
            lost: Some(tool::failure(
                key,
                &Failed::new(ErrorClass::Transient, Cause::Other),
                0,
            )),
        };
        let task = tokio::spawn(async move {
            let _reply = reply;
            std::future::pending::<()>().await;
        });
        tokio::task::yield_now().await;
        task.abort();
        let (event, side) = inbox.recv().await.unwrap();
        assert!(matches!(event, ControlEvent::ToolEnded { key: answered, .. } if answered == key));
        assert!(side.is_none());
        assert!(inbox.try_recv().is_err(), "exactly one answer");
    }
}
