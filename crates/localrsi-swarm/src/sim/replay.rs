//! INV-10: the log replayed bit for bit, and the transcripts replayed with another timing.

use std::collections::BTreeMap;

use localrsi_types::{
    error::ErrorClass,
    id::{AgentId, ContentHash},
    swarm::StopReason,
};

use super::{
    content::Dice,
    oracle::{Check, Inv, ensure},
    vault::finalists,
    world::World,
};
use crate::{
    core::{
        arena::{SlotState, flag},
        event::{
            BackendChange, ControlEvent, Effect, Fault, Record, StopScope, TimerKey, ToolOutcome,
            ToolResult, TurnKey, TurnOutcome, TurnResult, Usage,
        },
        fsm, reducer,
        state::SwarmState,
    },
    scheduler::lanes::MAX_LANES,
};

/// What one agent does, without when.
#[derive(Debug, Clone)]
enum Act {
    Grant {
        visible: u32,
    },
    Model(Box<TurnOutcome>),
    Tool(Box<ToolOutcome>),
    /// Its program killed too many workers.
    Poisoned,
    Stop(StopReason),
    /// The effect of a stopped agent has ended.
    Ended,
}

#[derive(Default)]
struct EpochScript {
    agents: BTreeMap<AgentId, Vec<Act>>,
    /// Events of the run as a whole, in order.
    run: Vec<ControlEvent>,
    close: Option<ControlEvent>,
}

/// `transcripts.jsonl` in memory (section 2.6).
struct Script {
    epochs: Vec<EpochScript>,
    hashes: Vec<ContentHash>,
    m_run: u64,
    finalists: Vec<localrsi_types::id::HypothesisId>,
    /// Turns may be moved to the epoch in which they were applied.
    movable: bool,
    skip: bool,
}

/// R1. Every epoch must give the stored `state_hash`. Also reads the script of R2 off the way.
fn read(world: &World) -> Check<Script> {
    let mut state = SwarmState::new(world.setup.header(), world.disk.log[0].at.0);
    state.mutant = world.setup.mutant;
    let mut script = Script {
        epochs: vec![EpochScript::default()],
        hashes: vec![],
        m_run: 0,
        finalists: vec![],
        movable: true,
        skip: false,
    };
    // The open turn of each slot: its acts and the epochs they happened in.
    let mut open: BTreeMap<u32, Vec<(u32, Act)>> = BTreeMap::new();
    for event in &world.disk.log {
        let epoch = state.epoch;
        let named = match &event.event {
            ControlEvent::TurnEnded { key, .. } | ControlEvent::ToolEnded { key, .. } => {
                state.fresh(*key).map(|_| *key)
            }
            ControlEvent::TimerFired {
                timer: TimerKey::Reaper { key },
            } => state.fresh(*key).map(|_| *key),
            _ => None,
        };
        let was_stopping =
            named.is_some_and(|key| state.slots[key.slot as usize].has(flag::STOPPING));
        let stops: Vec<u8> = match &event.event {
            ControlEvent::Stop { .. } | ControlEvent::Operator { .. } => {
                state.slots.iter().map(|slot| slot.stop).collect()
            }
            _ => Vec::new(),
        };
        let quarantined = state.counters.quarantined;
        let (effects, error) = reducer::step(&mut state, event);
        if let Some(error) = error {
            return Err((Inv::Replay, error.to_string()));
        }

        for (index, before) in stops.iter().enumerate() {
            let slot = &state.slots[index];
            if *before == 0
                && let Some(reason) = fsm::stop_reason(slot.stop)
            {
                let turn = open.entry(index as u32).or_default();
                turn.push((epoch, Act::Stop(reason)));
                if fsm::is_terminal(slot.state) {
                    turn.push((epoch, Act::Ended));
                }
            }
        }
        match &event.event {
            ControlEvent::Granted {
                key, visible_epoch, ..
            } => {
                let turn = open.entry(key.slot).or_default();
                if turn.is_empty() {
                    turn.push((
                        epoch,
                        Act::Grant {
                            visible: *visible_epoch,
                        },
                    ));
                }
            }
            ControlEvent::EpochClosed { inputs, .. } => {
                script.skip |= inputs.islands_held != 0;
                script.epochs.last_mut().unwrap().close = Some(event.event.clone());
                script.epochs.push(EpochScript::default());
            }
            ControlEvent::Backend {
                change: BackendChange::AdapterReady { .. },
                ..
            } => {
                script.movable = false;
                script
                    .epochs
                    .last_mut()
                    .unwrap()
                    .run
                    .push(event.event.clone());
            }
            ControlEvent::Admitted { .. }
            | ControlEvent::Operator { .. }
            | ControlEvent::PhaseAdvanced { .. } => {
                script
                    .epochs
                    .last_mut()
                    .unwrap()
                    .run
                    .push(event.event.clone());
            }
            ControlEvent::Recovered { .. } => {
                script.skip |= state.counters.quarantined > quarantined
            }
            _ => {}
        }
        if let Some(key) = named {
            let slot = &state.slots[key.slot as usize];
            let act = match &event.event {
                _ if was_stopping => Some(Act::Ended),
                _ if slot.state == SlotState::Quarantined => Some(Act::Poisoned),
                // A transcript has no failed tries.
                ControlEvent::TurnEnded { .. } if slot.state == SlotState::Backoff => None,
                ControlEvent::TurnEnded { outcome, .. } => {
                    let mut outcome = outcome.clone();
                    if slot.state == SlotState::Failed {
                        *outcome = TurnOutcome::failed(
                            ErrorClass::Permanent,
                            Fault::Request,
                            Usage::default(),
                        );
                    }
                    Some(Act::Model(outcome))
                }
                ControlEvent::ToolEnded { .. } if slot.state == SlotState::Backoff => None,
                ControlEvent::ToolEnded { outcome, .. } => Some(Act::Tool(outcome.clone())),
                _ => None,
            };
            if let Some(act) = act {
                open.entry(key.slot).or_default().push((epoch, act));
            }
        }
        for effect in effects {
            let Effect::Record(record) = effect else {
                continue;
            };
            match record {
                Record::ApplyTurn { epoch: applied, .. } => {
                    let Some(key) = named else { continue };
                    let agent = state.slots[key.slot as usize].agent_id;
                    let mut dice = Dice::of(world.setup.seed, 201, &agent.0);
                    let moves = script.movable && dice.chance(5_000);
                    for (at, act) in open.remove(&key.slot).unwrap_or_default() {
                        let at = if moves { applied } else { at };
                        script.epochs[at as usize - 1]
                            .agents
                            .entry(agent)
                            .or_default()
                            .push(act);
                    }
                }
                // Stopped by the close while it waited. In the replay its turn may be under way.
                Record::Stopped { agent, .. }
                    if matches!(event.event, ControlEvent::EpochClosed { .. }) =>
                {
                    script
                        .epochs
                        .last_mut()
                        .unwrap()
                        .agents
                        .entry(agent)
                        .or_default()
                        .push(Act::Ended);
                }
                Record::Epoch(summary) => {
                    let stored = world.disk.tables.epochs.get(script.hashes.len());
                    ensure(stored == Some(&*summary), Inv::Replay, || {
                        format!("epoch {} differs when the log is replayed", summary.epoch)
                    })?;
                    script.hashes.push(summary.search_hash);
                }
                _ => {}
            }
        }
        // Turns that will never be applied stay in the epochs in which they happened.
        let over: Vec<u32> = open
            .keys()
            .copied()
            .filter(|slot| {
                fsm::is_terminal(state.slots[*slot as usize].state)
                    && !state.slots[*slot as usize].is_vacant()
            })
            .collect();
        for slot in over {
            let agent = state.slots[slot as usize].agent_id;
            // A stopped turn that a crash ended has no answer in the log.
            let end = (state.epoch, Act::Ended);
            for (at, act) in open
                .remove(&slot)
                .unwrap_or_default()
                .into_iter()
                .chain([end])
            {
                script.epochs[at as usize - 1]
                    .agents
                    .entry(agent)
                    .or_default()
                    .push(act);
            }
        }
    }
    script.m_run = state.counters.m_run;
    script.finalists = finalists(&state);
    Ok(script)
}

/// The state of a replay, and a clock that only counts.
struct Second {
    state: SwarmState,
    at: i64,
    hashes: Vec<ContentHash>,
}

impl Second {
    fn feed(&mut self, event: ControlEvent) -> Check {
        self.at += 7;
        let lsn = self.state.lsn + 1;
        let what = format!("{event:?}");
        let stamped = crate::core::event::Stamped {
            lsn,
            at: localrsi_types::time::UnixMillis(self.at),
            event,
        };
        let (effects, error) = reducer::step(&mut self.state, &stamped);
        if let Some(error) = error {
            let live = self
                .state
                .slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| !slot.is_vacant() && !fsm::is_terminal(slot.state));
            let live: Vec<_> = live
                .map(|(index, slot)| (index, slot.agent_id, slot.state, slot.stop))
                .take(4)
                .collect();
            let what: String = what.chars().take(200).collect();
            return Err((
                Inv::Replay,
                format!(
                    "{error}: {what}, live: {live:?}, applied {}",
                    self.state.applied.len()
                ),
            ));
        }
        self.hashes
            .extend(effects.into_iter().filter_map(|effect| match effect {
                Effect::Record(Record::Epoch(summary)) => Some(summary.search_hash),
                _ => None,
            }));
        Ok(())
    }

    fn act(&mut self, agent: AgentId, act: Act) -> Check {
        let find = |state: &SwarmState| {
            state
                .slots
                .iter()
                .position(|slot| slot.agent_id == agent)
                .map(|slot| slot as u32)
        };
        let Some(index) = find(&self.state) else {
            // It was idle here when it was stopped, so it is gone already.
            return ensure(matches!(act, Act::Ended), Inv::Replay, || {
                format!("the agent of {act:?} is missing")
            });
        };
        let slot = &self.state.slots[index as usize];
        if fsm::is_terminal(slot.state) {
            return Ok(());
        }
        let key = slot.key(index);
        match act {
            Act::Grant { visible } => {
                let lane = self.state.lanes.pick(slot.backend, u8::MAX);
                let Some(lane) = lane else {
                    return Err((Inv::Replay, "no lane is free".to_owned()));
                };
                let key = TurnKey {
                    turn: key.turn + 1,
                    ..key
                };
                self.feed(ControlEvent::Granted {
                    key,
                    lane,
                    visible_epoch: visible,
                })?;
                self.feed(ControlEvent::TurnStarted { key })
            }
            Act::Model(outcome) => {
                self.feed(ControlEvent::TurnEnded { key, outcome })?;
                self.free(index)
            }
            Act::Tool(outcome) => self.feed(ControlEvent::ToolEnded { key, outcome }),
            Act::Poisoned => {
                for _ in 0..4 {
                    let slot = &self.state.slots[index as usize];
                    let key = slot.key(index);
                    match slot.state {
                        SlotState::Backoff => {
                            self.feed(ControlEvent::TimerFired {
                                timer: TimerKey::Backoff { key },
                            })?;
                        }
                        SlotState::Quarantined => break,
                        _ => {}
                    }
                    let key = self.state.slots[index as usize].key(index);
                    self.feed(ControlEvent::ToolEnded {
                        key,
                        outcome: Box::new(failure(ErrorClass::Transient, true)),
                    })?;
                }
                Ok(())
            }
            Act::Stop(reason) => {
                let scope = StopScope::Agent {
                    slot: index,
                    generation: key.generation,
                };
                self.feed(ControlEvent::Stop { scope, reason })
            }
            Act::Ended if !slot.has(flag::STOPPING) => Ok(()),
            Act::Ended => {
                let model = matches!(slot.state, SlotState::Leased | SlotState::Generating);
                if model {
                    let outcome = Box::new(TurnOutcome {
                        usage: Usage::default(),
                        spend: 0,
                        output: ContentHash([0; 32]),
                        output_bytes: 0,
                        decode_ms: 0,
                        result: TurnResult::Cancelled,
                    });
                    return self.feed(ControlEvent::TurnEnded { key, outcome });
                }
                self.feed(ControlEvent::ToolEnded {
                    key,
                    outcome: Box::new(failure(ErrorClass::Cancelled, false)),
                })
            }
        }
    }

    /// Nobody waits for a lane here.
    fn free(&mut self, index: u32) -> Check {
        let Some(lane) = self.state.lanes.lingering_for(index) else {
            return Ok(());
        };
        let stamp = self.state.lanes.all[usize::from(lane)].stamp;
        self.feed(ControlEvent::TimerFired {
            timer: TimerKey::Linger { lane, stamp },
        })
    }
}

fn failure(class: ErrorClass, worker_died: bool) -> ToolOutcome {
    ToolOutcome {
        message: ContentHash([0; 32]),
        message_bytes: 0,
        elapsed_ms: 1,
        memo: false,
        deadline: false,
        result: ToolResult::Error {
            class,
            worker_died,
            cause: Default::default(),
        },
    }
}

/// Both replays. Returns whether the second one was possible.
pub(super) fn check(world: &World) -> Check<bool> {
    let script = read(world)?;
    if script.skip {
        return Ok(false);
    }
    let mut header = world.setup.header();
    header.routes[0].lanes = MAX_LANES as u32;
    let mut state = SwarmState::new(header.clone(), 0);
    state.mutant = world.setup.mutant;
    let mut second = Second {
        state,
        at: 0,
        hashes: vec![],
    };
    second.feed(ControlEvent::RunOpened {
        header: Box::new(header),
    })?;
    let mut dice = Dice::new(&[world.setup.seed, 202]);
    for (number, epoch) in script.epochs.into_iter().enumerate() {
        // Agents take their steps in a random order, each agent its own ones in sequence.
        let (first, later): (Vec<_>, Vec<_>) = epoch
            .run
            .into_iter()
            .partition(|event| matches!(event, ControlEvent::Admitted { .. }));
        let opens = later.first().is_some_and(|event| {
            matches!(
                event,
                ControlEvent::PhaseAdvanced {
                    to: localrsi_types::swarm::RunPhase::Scout
                }
            )
        });
        let mut later = later.into_iter();
        if opens && let Some(event) = later.next() {
            second.feed(event)?;
        }
        for event in first {
            second.feed(event)?;
        }
        let mut agents: Vec<(AgentId, std::vec::IntoIter<Act>)> = epoch
            .agents
            .into_iter()
            .map(|(agent, acts)| (agent, acts.into_iter()))
            .collect();
        while !agents.is_empty() {
            let place = dice.below(agents.len() as u32) as usize;
            let (agent, acts) = &mut agents[place];
            match acts.next() {
                Some(act) => second.act(*agent, act)?,
                None => drop(agents.swap_remove(place)),
            }
        }
        for event in later {
            second.feed(event)?;
        }
        if let Some(close) = epoch.close {
            second.feed(close)?;
            ensure(
                second.hashes.last() == script.hashes.get(number),
                Inv::Replay,
                || {
                    format!(
                        "epoch {} found something else when agents finished in another order",
                        number + 1
                    )
                },
            )?;
        }
    }
    ensure(
        second.state.counters.m_run == script.m_run,
        Inv::Replay,
        || {
            format!(
                "M is {} and was {}",
                second.state.counters.m_run, script.m_run
            )
        },
    )?;
    ensure(
        finalists(&second.state) == script.finalists,
        Inv::Replay,
        || "other finalists are frozen".to_owned(),
    )?;
    Ok(true)
}
