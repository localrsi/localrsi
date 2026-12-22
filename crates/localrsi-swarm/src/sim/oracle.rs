//! The 12 invariants of spec `08`, section 11.2, as seen from outside the coordinator.

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use localrsi_types::{
    id::{AgentId, HypothesisId},
    swarm::RunPhase,
};

use super::disk::SimDisk;
use crate::{
    core::{
        arena::{NONE, SlotState},
        event::{ControlEvent, Record, TurnKey},
        fx::{ONE, Q32},
        hash,
        note::Note,
        state::{SwarmState, pause},
    },
    runtime::memory::MB,
    scheduler::{
        affinity::MAX_BYPASS,
        drr::{self, AGE_MS, class},
        lanes::{LaneUse, MAX_LANES},
    },
    search::bandit::floor_share,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Inv {
    NoDeadlock = 1,
    NoLivelock,
    NoStarvation,
    Memory,
    ExactM,
    ClosedVault,
    Isolation,
    Singleflight,
    Recovery,
    Replay,
    Conservation,
    Independence,
}

impl fmt::Display for Inv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "INV-{:02} ({self:?})", *self as u8)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Violation {
    pub(super) invariant: Inv,
    pub(super) lsn: u64,
    pub(super) at: i64,
    pub(super) what: String,
}

pub(super) type Check<T = ()> = Result<T, (Inv, String)>;

pub(super) fn ensure(holds: bool, invariant: Inv, what: impl FnOnce() -> String) -> Check {
    if holds {
        Ok(())
    } else {
        Err((invariant, what()))
    }
}

/// A turn or an end of an agent has to happen this often while a backend is up.
const LONGEST_QUIET_MS: i64 = 600_000;
/// The next event may come this much later than the ageing it triggers.
const AGE_SLACK_MS: i64 = 65_000;

pub(super) struct Oracle {
    /// Effects handed out and not answered yet.
    in_flight: HashMap<TurnKey, SlotState>,
    /// Calls that the reaper has ended. Their own report is stale.
    reaped: HashSet<TurnKey>,
    /// Keys that were answered, for the check that each turn ends once.
    seen: HashSet<HypothesisId>,
    last_progress: (u64, usize),
    quiet_ms: i64,
    before: i64,
    /// Time in which the run was paused, or no route was up.
    pub(super) blocked_ms: i64,
    /// Time lost to closed lanes, in units of all lanes.
    pub(super) closed_ms: i64,
    /// `floor * places - own places` per island, and its lowest value since the island was last
    /// left out (CP-58).
    owed: Vec<(Q32, Q32)>,
    m_run: u64,
    pub(super) peak_ledger: u64,
    pub(super) longest_wait: i64,
}

impl Oracle {
    pub(super) fn new(islands: usize) -> Self {
        Self {
            in_flight: HashMap::new(),
            reaped: HashSet::new(),
            seen: HashSet::new(),
            last_progress: (0, 0),
            quiet_ms: 0,
            before: 0,
            blocked_ms: 0,
            closed_ms: 0,
            owed: vec![(0, 0); islands],
            m_run: 0,
            peak_ledger: 0,
            longest_wait: 0,
        }
    }

    /// After every event.
    pub(super) fn after_event(
        &mut self,
        state: &SwarmState,
        event: &ControlEvent,
        records: &[Record],
    ) -> Check {
        let counters = &state.counters;
        ensure(counters.illegal == 0, Inv::Conservation, || {
            format!("illegal event {event:?}")
        })?;

        // INV-02.
        let step = if self.before == 0 {
            0
        } else {
            state.now - self.before
        };
        self.before = state.now;
        let up = state
            .routes
            .iter()
            .any(|route| !route.removed && route.breaker.admits());
        let held = state.governor.closes_admission() || state.suspects > 0;
        let progress = (
            counters.turns,
            records
                .iter()
                .filter(|record| matches!(record, Record::Stopped { .. }))
                .count(),
        );
        if progress.0 != self.last_progress.0 || progress.1 > 0 {
            (self.last_progress, self.quiet_ms) = (progress, 0);
        } else if up
            && state.pause == 0
            && !held
            && state.live() > 0
            && !matches!(event, ControlEvent::Recovered { .. })
        {
            self.quiet_ms += step.min(60_000);
        } else {
            self.blocked_ms += step;
        }
        // Lanes that a breaker, heat, memory or the operator has closed do no work.
        let open: u32 = state
            .routes
            .iter()
            .map(|route| route.lanes.min(route.breaker.lane_limit()))
            .sum();
        let all: u32 = state.header.routes.iter().map(|route| route.lanes).sum();
        self.closed_ms +=
            step * i64::from(all.saturating_sub(open.min(state.lane_limit()))) / i64::from(all);
        ensure(self.quiet_ms < LONGEST_QUIET_MS, Inv::NoLivelock, || {
            format!(
                "no turn and no end of an agent for {} s",
                self.quiet_ms / 1_000
            )
        })?;

        // INV-04, the parts that change with every event.
        ensure(
            state.lanes.all.len() <= MAX_LANES
                && state.commands.len() <= 64
                && state.applied.len() <= 1_024,
            Inv::Memory,
            || "a collection is larger than its bound".to_owned(),
        )?;

        // INV-05: M never falls.
        ensure(counters.m_run >= self.m_run, Inv::ExactM, || {
            format!("M fell from {} to {}", self.m_run, counters.m_run)
        })?;
        self.m_run = counters.m_run;

        for record in records {
            if let Record::Note { note, agent, .. } = record
                && matches!(**note, Note::Opening { .. })
            {
                self.placed(state, *agent)?;
            }
        }
        Ok(())
    }

    /// CP-58: every unmuted island gets at least `floor(T / 4I) - 2` of any `T` new places.
    fn placed(&mut self, state: &SwarmState, agent: AgentId) -> Check {
        let floor = floor_share(state.islands.len());
        let island = state
            .slots
            .iter()
            .find(|slot| slot.agent_id == agent)
            .map(|slot| usize::from(slot.island));
        for (index, entry) in state.islands.iter().enumerate() {
            let waits = entry
                .parked
                .iter()
                .any(|(_, slot)| state.slots[*slot as usize].rung == 0);
            let (debt, lowest) = &mut self.owed[index];
            if Some(index) == island {
                *debt += floor - ONE;
            } else if waits && !entry.is_muted(state.epoch + 1) && !entry.is_muted(state.epoch) {
                *debt += floor;
            } else {
                (*debt, *lowest) = (0, 0);
            }
            *lowest = (*lowest).min(*debt);
            ensure(*debt - *lowest < 3 * ONE, Inv::NoStarvation, || {
                format!("island {index} is owed {} places", (*debt - *lowest) >> 32)
            })?;
        }
        Ok(())
    }

    /// Before a grant is applied (INV-03).
    pub(super) fn before_grant(&mut self, state: &SwarmState, key: TurnKey) -> Check {
        let Some(slot) = state.slot(key.slot) else {
            return Ok(());
        };
        let wait = state.now - slot.state_since_ms;
        self.longest_wait = self.longest_wait.max(wait);
        let mut at = state.flows.head(drr::flow_of(slot.class, slot.island));
        while at != NONE {
            let slot = &state.slots[at as usize];
            // CP-32: an entry that was passed over 8 times is the next one.
            ensure(slot.bypassed <= MAX_BYPASS, Inv::NoStarvation, || {
                format!("a turn was passed over {} times in its flow", slot.bypassed)
            })?;
            at = slot.queue_next;
        }
        let ages = matches!(slot.class, class::BREADTH) && wait > AGE_MS + AGE_SLACK_MS;
        ensure(
            !ages || state.now - state.aged_at > AGE_SLACK_MS,
            Inv::NoStarvation,
            || format!("a turn waited {} s in the lowest class", wait / 1_000),
        )
    }

    /// Effects that leave the coordinator. INV-05 and INV-11.
    pub(super) fn released(
        &mut self,
        disk: &SimDisk,
        key: TurnKey,
        state: SlotState,
        claim: Option<HypothesisId>,
    ) -> Check {
        if let Some(claim) = claim {
            ensure(disk.tables.hypotheses.contains(&claim), Inv::ExactM, || {
                "a claim is measured before it is registered".to_owned()
            })?;
            self.seen.insert(claim);
        }
        ensure(
            self.in_flight.insert(key, state).is_none(),
            Inv::Conservation,
            || format!("{key:?} was sent twice"),
        )
    }

    /// The first answer to an effect. Later copies are not counted.
    pub(super) fn answered(&mut self, key: TurnKey) -> bool {
        self.in_flight.remove(&key).is_some() || self.reaped.remove(&key)
    }

    pub(super) fn reaped(&mut self, key: TurnKey) {
        self.in_flight.remove(&key);
        self.reaped.insert(key);
    }

    pub(super) fn is_reaped(&self, key: TurnKey) -> bool {
        self.reaped.contains(&key)
    }

    pub(super) fn crashed(&mut self) {
        self.in_flight.clear();
        self.reaped.clear();
    }

    /// After power loss, M is what the shorter log says. Nothing on disk was based on the rest.
    pub(super) fn recovered(&mut self, state: &SwarmState) {
        self.m_run = state.counters.m_run;
        self.seen.retain(|claim| state.hyps.find(*claim).is_some());
        self.owed.fill((0, 0));
        self.quiet_ms = 0;
        self.before = state.now;
    }

    /// Everything that is too slow for every event: at each epoch close and at the end.
    pub(super) fn at_epoch(&mut self, state: &SwarmState, ledger: u64) -> Check {
        hash::audit(state).map_err(|what| (Inv::Conservation, what.to_owned()))?;
        self.peak_ledger = self.peak_ledger.max(ledger);
        ensure(ledger < 40 * MB, Inv::Memory, || {
            format!("the ledger is at {ledger} bytes")
        })?;
        let bounded = state.hyps.rows.len() <= crate::core::hyps::MAX_CLAIMS
            && state.archive.cells.len() <= state.header.archive_max_cells as usize
            && state.board.cards.len() <= 256;
        ensure(bounded, Inv::Memory, || {
            "a table is larger than its bound".to_owned()
        })
    }

    /// After the last event.
    pub(super) fn at_end(&mut self, state: &SwarmState, disk: &SimDisk) -> Check {
        ensure(state.phase == RunPhase::Freeze, Inv::NoDeadlock, || {
            format!("the run ended in {:?}", state.phase)
        })?;
        ensure(self.in_flight.is_empty(), Inv::Conservation, || {
            format!("{} effects were never answered", self.in_flight.len())
        })?;
        let busy = state
            .lanes
            .all
            .iter()
            .filter(|lane| lane.state == LaneUse::Busy)
            .count();
        ensure(
            busy == 0 && state.live() == 0 && state.budget.tokens_reserved == 0,
            Inv::Conservation,
            || "lanes, agents or reservations are left at the end".to_owned(),
        )?;
        ensure(disk.tables.open_steps() == 0, Inv::Conservation, || {
            "steps are still open at the end".to_owned()
        })?;
        let tables = &disk.tables;
        ensure(tables.m_run() == state.counters.m_run, Inv::ExactM, || {
            format!(
                "M is {} in the state and {} on disk",
                state.counters.m_run,
                tables.m_run()
            )
        })?;
        ensure(self.seen.is_subset(&tables.hypotheses), Inv::ExactM, || {
            "a claim that was measured is not in M".to_owned()
        })
    }

    pub(super) fn is_paused(state: &SwarmState) -> bool {
        state.pause & !(pause::BACKEND | pause::MEMORY) != 0
    }
}
