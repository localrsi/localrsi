//! The coordinator without its input and output (spec `08`, section 2.5).
//!
//! Production and the simulation run this same code. The shell around it brings events and the
//! time, writes batches, and carries out actions once their batch is durable (CP-11).

use localrsi_types::{
    id::StepId,
    swarm::{AgentRole, RunPhase, StepKind, StopReason},
    time::UnixMillis,
};

use crate::{
    core::{
        arena::{Archetype, SlotState, flag},
        epoch,
        event::{Action, ControlEvent, Effect, Record, ReducerError, Stamped, StopScope, TurnKey},
        fsm,
        reducer::{self, agent_id},
        state::{RunHeader, SwarmState},
    },
    scheduler::drr,
    search::archetype,
    store::control::Side,
};

/// Section 2.5, "batch full".
const FULL_EVENTS: usize = 64;
const FULL_BYTES: usize = 512 * 1_024;
const OLDEST_MS: i64 = 50;

/// One event with what it caused.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Logged {
    pub(crate) event: Stamped,
    /// The epoch that was open when it arrived.
    pub(crate) epoch: u32,
    /// Texts and documents that came with it. The log holds only their hashes.
    pub(crate) side: Option<Box<Side>>,
    pub(crate) records: Vec<Record>,
}

/// The events of one transaction, in log order.
#[derive(Debug, Default)]
pub(crate) struct Batch {
    pub(crate) entries: Vec<Logged>,
    /// It has to survive power loss (CP-15).
    pub(crate) barrier: bool,
    actions: Vec<Action>,
    since: i64,
    bytes: usize,
    gating: bool,
}

impl Batch {
    pub(crate) fn last_lsn(&self) -> u64 {
        self.entries.last().map_or(0, |entry| entry.event.lsn)
    }

    /// The model steps that end in it, with their cost.
    pub(crate) fn settled(&self) -> impl Iterator<Item = StepId> {
        let records = self.entries.iter().flat_map(|entry| &entry.records);
        records.filter_map(|record| match record {
            Record::EndStep(end) if end.kind == StepKind::Model => Some(end.step),
            _ => None,
        })
    }
}

pub(crate) struct Kernel {
    pub(crate) state: SwarmState,
    /// Every event up to here is on disk.
    pub(crate) durable: u64,
    fill: Batch,
    /// Last position and actions of the batch that is being written.
    writing: Option<(u64, Vec<Action>)>,
    /// Archetypes by island and place on the island.
    mixes: Vec<Vec<Archetype>>,
}

impl Kernel {
    /// A new run. Its first batch holds `RunOpened` and, in `side`, the shared parts of the prompts.
    pub(crate) fn open(
        header: RunHeader,
        now: i64,
        side: Option<Box<Side>>,
    ) -> Result<Self, ReducerError> {
        let event = ControlEvent::RunOpened {
            header: Box::new(header.clone()),
        };
        let mut kernel = Self::around(SwarmState::new(header, now));
        kernel.ingest(event, now, side)?;
        Ok(kernel)
    }

    /// Continues a log that [`replay`] has read, with a newer lease (section 8.1). `attempts` is
    /// what the store knows of the tries of turns whose end is not in the log.
    pub(crate) fn resume(
        state: SwarmState,
        run_epoch: u64,
        attempts: Vec<(StepId, u64)>,
        now: i64,
    ) -> Result<Self, ReducerError> {
        let mut kernel = Self::around(state);
        kernel.durable = kernel.state.lsn;
        let event = ControlEvent::Recovered {
            run_epoch,
            attempts,
        };
        kernel.ingest(event, now, None)?;
        Ok(kernel)
    }

    fn around(state: SwarmState) -> Self {
        let islands = state.islands.len() as u32;
        let scouts = state.header.trajectories;
        let mixes = (0..islands)
            .map(|island| {
                let count = scouts / islands + u32::from(island < scouts % islands);
                archetype::mix(island as u8, count)
            })
            .collect();
        Self {
            state,
            durable: 0,
            fill: Batch::default(),
            writing: None,
            mixes,
        }
    }

    /// Applies one event. An illegal one ends its agent and is reported in the diagnostics; every
    /// other error means that this process must stop (CP-13).
    pub(crate) fn ingest(
        &mut self,
        event: ControlEvent,
        at: i64,
        side: Option<Box<Side>>,
    ) -> Result<(), ReducerError> {
        let epoch = self.state.epoch;
        let bytes = side.as_ref().map_or(0, |side| side.bytes());
        let event = Stamped {
            lsn: self.state.lsn + 1,
            at: UnixMillis(at.max(self.state.now)),
            event,
        };
        let (effects, error) = reducer::step(&mut self.state, &event);
        if let Some(error) = error
            && !matches!(error, ReducerError::Illegal { .. })
        {
            return Err(error);
        }
        let batch = &mut self.fill;
        if batch.entries.is_empty() {
            batch.since = at;
        }
        batch.barrier |= event.event.is_barrier();
        batch.gating |= matches!(
            event.event,
            ControlEvent::Operator { .. }
                | ControlEvent::PhaseAdvanced { .. }
                | ControlEvent::EpochClosed { .. }
        );
        batch.bytes += bytes + 330;
        let mut records = Vec::with_capacity(effects.len());
        for effect in effects {
            match effect {
                Effect::Record(record) => {
                    batch.bytes += 128;
                    batch.gating |= matches!(record, Record::Register { .. } | Record::EndStep(_));
                    // CP-15: a priced request must not be forgotten.
                    batch.barrier |= match &record {
                        Record::OpenStep(step) => step.spend > 0,
                        Record::RetryStep { spend, .. } => *spend > 0,
                        _ => false,
                    };
                    records.push(record);
                }
                Effect::Act(action) => {
                    batch.gating = true;
                    batch.actions.push(action);
                }
            }
        }
        batch.entries.push(Logged {
            event,
            epoch,
            side,
            records,
        });
        Ok(())
    }

    /// Adds every event that the coordinator itself decides on, until none is left.
    pub(crate) fn drive(&mut self, at: i64) -> Result<(), ReducerError> {
        while !self.is_full()
            && let Some(event) = self.next()
        {
            self.ingest(event, at, None)?;
        }
        Ok(())
    }

    /// With both buffers full, the shell stops reading events until the writer is done.
    pub(crate) fn is_full(&self) -> bool {
        self.fill.entries.len() >= FULL_EVENTS || self.fill.bytes >= FULL_BYTES
    }

    /// The next batch to write, or `None` while there is no reason to or the writer is busy.
    pub(crate) fn take(&mut self, now: i64) -> Option<Batch> {
        let fill = &self.fill;
        let due = fill.gating || self.is_full() || now - fill.since >= OLDEST_MS;
        if self.writing.is_some() || fill.entries.is_empty() || !due {
            return None;
        }
        let mut batch = std::mem::take(&mut self.fill);
        self.writing = Some((batch.last_lsn(), std::mem::take(&mut batch.actions)));
        Some(batch)
    }

    /// When [`Self::take`] has to be asked again although no event came.
    pub(crate) fn flush_at(&self) -> Option<i64> {
        (self.writing.is_none() && !self.fill.entries.is_empty())
            .then_some(self.fill.since + OLDEST_MS)
    }

    pub(crate) const fn is_writing(&self) -> bool {
        self.writing.is_some()
    }

    /// The turns that the batch at the writer grants.
    pub(crate) fn granted(&self) -> Vec<TurnKey> {
        let actions = self.writing.iter().flat_map(|(_, actions)| actions);
        let keys = actions.filter_map(|action| match action {
            Action::Send { key, .. } => Some(*key),
            _ => None,
        });
        keys.collect()
    }

    /// The batch from [`Self::take`] is durable. Its actions may run now.
    pub(crate) fn committed(&mut self) -> Vec<Action> {
        let Some((lsn, actions)) = self.writing.take() else {
            return Vec::new();
        };
        self.durable = lsn;
        actions
    }

    /// Events that a crash would lose, apart from the batch at the writer.
    #[cfg(test)]
    pub(crate) fn unwritten(&self) -> Vec<Stamped> {
        self.fill
            .entries
            .iter()
            .map(|entry| entry.event.clone())
            .collect()
    }

    /// The planted bug of section 11.3: actions of events that nothing has written yet.
    #[cfg(test)]
    pub(crate) fn release_early(&mut self) -> Vec<Action> {
        std::mem::take(&mut self.fill.actions)
    }

    /// The last event and its records.
    #[cfg(test)]
    pub(crate) fn newest(&self) -> Option<&Logged> {
        self.fill.entries.last()
    }

    /// Nothing runs and nothing waits for the disk.
    pub(crate) fn is_quiet(&self) -> bool {
        self.writing.is_none() && self.fill.entries.is_empty() && self.state.in_flight() == 0
    }

    /// The search is over, or a drain is complete.
    pub(crate) fn is_over(&self) -> bool {
        self.is_quiet() && (self.state.phase == RunPhase::Freeze || self.state.draining)
    }

    /// The next event that follows from the state alone. Pure.
    pub(crate) fn next(&self) -> Option<ControlEvent> {
        let state = &self.state;
        if state.phase == RunPhase::Profile {
            return Some(ControlEvent::PhaseAdvanced {
                to: RunPhase::Scout,
            });
        }
        if !state.searching() || state.draining {
            return None;
        }
        if let Some(stop) = self.budget_stop() {
            return Some(stop);
        }
        if state.phase == RunPhase::Scout
            && let Some(admission) = self.admission()
        {
            return Some(admission);
        }
        if let Some(trigger) = epoch::due(state) {
            return Some(ControlEvent::EpochClosed {
                epoch: state.epoch,
                trigger,
                inputs: epoch::inputs(state),
            });
        }
        self.phase_over()
            .or_else(|| self.muted_end())
            .or_else(|| self.grant())
    }

    /// Section 8.4, wall time at 100%.
    fn budget_stop(&self) -> Option<ControlEvent> {
        let state = &self.state;
        let stop = |scope| {
            Some(ControlEvent::Stop {
                scope,
                reason: StopReason::RunBudget,
            })
        };
        if state.budget.wall_is_over() && state.budget.scouts_stopped_at.is_none() {
            return stop(StopScope::Scouts);
        }
        (state.budget.grace_is_over() && self.anyone_stays()).then(|| stop(StopScope::Run))?
    }

    fn anyone_stays(&self) -> bool {
        self.state.slots.iter().any(|slot| {
            !slot.is_vacant() && !fsm::is_terminal(slot.state) && !slot.has(flag::STOPPING)
        })
    }

    /// CP-61: by ordinal, one island after the other.
    fn admission(&self) -> Option<ControlEvent> {
        let state = &self.state;
        let ordinal = state.counters.scouts;
        let closed =
            state.early_freeze || state.budget.is_ending() || state.governor.closes_admission();
        if ordinal >= state.header.trajectories || closed {
            return None;
        }
        let islands = state.islands.len() as u32;
        let (island, place) = (ordinal % islands, ordinal / islands);
        Some(ControlEvent::Admitted {
            slot: *state.free.last()?,
            agent: agent_id(state.header.run_id, AgentRole::Scout, ordinal),
            archetype: *self.mixes.get(island as usize)?.get(place as usize)?,
            island: island as u8,
            stream: ordinal,
        })
    }

    fn admission_is_over(&self) -> bool {
        let state = &self.state;
        state.counters.scouts >= state.header.trajectories
            || state.early_freeze
            || state.budget.is_ending()
    }

    fn phase_over(&self) -> Option<ControlEvent> {
        let state = &self.state;
        let settled =
            state.applied.is_empty() && state.ended.is_empty() && state.boundary.is_none();
        let to = match state.phase {
            RunPhase::Scout if state.scouts_live() == 0 && self.admission_is_over() => {
                RunPhase::Challenge
            }
            // The last close has seen every result and created no Skeptic, so none will come.
            RunPhase::Challenge if state.live() == 0 && settled => RunPhase::Freeze,
            _ => return None,
        };
        Some(ControlEvent::PhaseAdvanced { to })
    }

    /// The only agents left are on islands that stay muted.
    fn muted_end(&self) -> Option<ControlEvent> {
        let state = &self.state;
        if !state.stuck
            || state.active() > 0
            || state.pause != 0
            || state.governor.closes_admission()
        {
            return None;
        }
        let muted = |island: &usize| {
            state.islands[*island].is_muted(state.epoch) && self.waits_on(*island as u8)
        };
        let island = (0..state.islands.len()).find(muted)? as u8;
        Some(ControlEvent::Stop {
            scope: StopScope::Island { island },
            reason: StopReason::Operator,
        })
    }

    fn waits_on(&self, island: u8) -> bool {
        self.state.slots.iter().any(|slot| {
            !slot.is_vacant()
                && slot.island == island
                && matches!(
                    slot.state,
                    SlotState::Parked | SlotState::AtRung | SlotState::Held
                )
        })
    }

    /// Section 3.6. A grant that the budget would refuse is not made (CP-128).
    fn grant(&self) -> Option<ControlEvent> {
        let state = &self.state;
        let plan = drr::plan(state)?;
        let (spend, tokens) = state.reservation(plan.key.slot);
        if state.budget.refuses(spend, tokens).is_some() {
            // What the turns in flight give back may be enough. If none is, the run is over.
            let last = state.in_flight() == 0;
            return last.then_some(ControlEvent::Stop {
                scope: StopScope::Run,
                reason: StopReason::RunBudget,
            });
        }
        Some(ControlEvent::Granted {
            key: plan.key,
            lane: plan.lane,
            visible_epoch: state.epoch - 1,
        })
    }
}

/// Applies a log to an empty state. `check` sees each epoch summary, so the caller can compare it
/// with the stored one (section 8.1, step 3).
pub(crate) fn replay<'a, E: From<ReducerError>>(
    state: &mut SwarmState,
    log: impl IntoIterator<Item = &'a Stamped>,
    mut check: impl FnMut(&crate::core::event::EpochSummary) -> Result<(), E>,
) -> Result<(), E> {
    for event in log {
        let (effects, error) = reducer::step(state, event);
        if let Some(error) = error
            && !matches!(error, ReducerError::Illegal { .. })
        {
            return Err(error.into());
        }
        for effect in &effects {
            if let Effect::Record(Record::Epoch(summary)) = effect {
                check(summary)?;
            }
        }
    }
    Ok(())
}
