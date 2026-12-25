//! The single writer of [`SwarmState`] (spec `08`, section 2.5).
//!
//! `apply_event` is pure: the same state and event always give the same state and effects. A
//! handler checks the transition before it changes anything, so a refused event leaves no trace.

use localrsi_types::{
    control::{BreakerState, CommandAck, CommandRefusal, ControlCommand, MemoryLevel},
    error::{ErrorClass, SqlRejection},
    id::{AgentId, ContentHash, StepId},
    swarm::{AgentRole, HypothesisStatus, RunPhase, RunStatus, StepKind, StopReason},
    time::UnixMillis,
    verify::CheckId,
};

use super::{
    arena::{Archetype, NONE, SlotState, flag},
    epoch,
    event::{
        Action, AgentRow, BackendChange, Cause, ClaimFacts, CloseTrigger, ControlEvent, Effect,
        Fault, HostReading, Record, ReducerError, Stamped, StepEnd, StepRow, StopScope, TimerKey,
        ToolOutcome, ToolResult, TurnKey, TurnOutcome, TurnResult, Usage,
    },
    fsm::{self, Trigger as T},
    hyps::Counted,
    note::{Known, Note},
    rng::Stream,
    state::{
        Answered, Applied, AppliedResult, COMMANDS, Ended, Mutant, SwarmState, pause,
        payload_digest,
    },
};
use crate::{
    scheduler::{
        drr::{self, class},
        lanes::LaneUse,
        warm::Finished,
    },
    search::{
        archetype::may_transform,
        blackboard::CardFact,
        island::Focus,
        novelty::{self, Gate},
        route,
    },
};

/// Tries of one step that may fail while the breaker is closed (section 8.3).
pub(crate) const MAX_TRIES: u16 = 8;
const LONGEST_BACKOFF_MS: u64 = 60_000;
/// CP-37.
pub(crate) const REAP_MS: i64 = 2_000;
/// CP-50.
const REFOCUS_AFTER: u16 = 3;
/// CP-125.
const OUTAGE_MS: i64 = 120_000;
const PROBE_MS: i64 = 30_000;
/// CP-126.
pub(crate) const REROUTE_MS: i64 = 60_000;
/// Section 8.4.
const HOT_LIMIT_MS: i64 = 300_000;
const SWAP_LIMIT: u64 = 256_000_000;
const SWAP_WINDOW_MS: i64 = 60_000;
/// CP-122: how often a suspect looks whether the one before it is done.
const SUSPECT_WAIT_MS: i64 = 250;
const AGEING_MS: i64 = 1_000;

/// Applies one event of the log. If it was illegal, its agent ends as `Failed` (CP-08).
pub(crate) fn step(state: &mut SwarmState, event: &Stamped) -> (Vec<Effect>, Option<ReducerError>) {
    match apply_event(state, event) {
        Ok(effects) => (effects, None),
        Err(error @ ReducerError::Illegal { .. }) => {
            let mut reduce = Reduce {
                state,
                out: Vec::new(),
            };
            reduce.state.counters.illegal += 1;
            if let Some(slot) = named_slot(&event.event) {
                reduce.fail_illegal(slot);
            }
            reduce.act(Action::Diagnostics);
            (reduce.out, Some(error))
        }
        Err(error) => (Vec::new(), Some(error)),
    }
}

const fn named_slot(event: &ControlEvent) -> Option<u32> {
    match event {
        ControlEvent::Granted { key, .. }
        | ControlEvent::TurnStarted { key }
        | ControlEvent::CallEnded { key, .. }
        | ControlEvent::TurnEnded { key, .. }
        | ControlEvent::ToolEnded { key, .. }
        | ControlEvent::Reaped { key, .. }
        | ControlEvent::TimerFired {
            timer:
                TimerKey::Backoff { key } | TimerKey::WarmExpired { key } | TimerKey::Reaper { key },
        } => Some(key.slot),
        ControlEvent::Stop {
            scope: StopScope::Agent { slot, .. },
            ..
        } => Some(*slot),
        _ => None,
    }
}

/// Pure. No I/O, clock, shared generator, lock, float or `HashMap`.
pub(crate) fn apply_event(
    state: &mut SwarmState,
    event: &Stamped,
) -> Result<Vec<Effect>, ReducerError> {
    if event.lsn != state.lsn + 1 {
        return Err(ReducerError::OutOfOrder {
            expected: state.lsn + 1,
            found: event.lsn,
        });
    }
    state.lsn = event.lsn;
    let before = state.now;
    state.now = before.max(event.at.0);
    if state.searching() {
        let now = state.now;
        state.budget.tick(before, now);
        if now - state.aged_at >= AGEING_MS && !state.mutated(Mutant::SkipAging) {
            state.aged_at = now;
            drr::age(state, now);
        }
    }
    let mut reduce = Reduce {
        state,
        out: Vec::new(),
    };
    match &event.event {
        ControlEvent::RunOpened { header } => {
            if event.lsn != 1 || **header != reduce.state.header {
                return Err(invalid("a run is opened once, by its first event"));
            }
        }
        ControlEvent::Admitted {
            slot,
            agent,
            archetype,
            island,
            stream,
        } => {
            reduce.admitted(*slot, *agent, *archetype, *island, *stream)?;
        }
        ControlEvent::Granted {
            key,
            lane,
            visible_epoch,
        } => reduce.granted(*key, *lane, *visible_epoch)?,
        ControlEvent::TurnStarted { key } => match reduce.state.fresh(*key) {
            Some(_) => drop(reduce.go(key.slot, T::Started)?),
            None => reduce.stale(),
        },
        ControlEvent::CallEnded {
            key,
            usage,
            decode_ms,
        } => reduce.call_ended(*key, *usage, *decode_ms),
        ControlEvent::TurnEnded { key, outcome } => reduce.turn_ended(*key, outcome)?,
        ControlEvent::ToolEnded { key, outcome } => reduce.tool_ended(*key, outcome)?,
        ControlEvent::TimerFired { timer } => reduce.timer(*timer)?,
        ControlEvent::Reaped { key, lost } => reduce.reaped(*key, *lost)?,
        ControlEvent::Backend { route, change } => reduce.backend(*route, *change)?,
        ControlEvent::Host { reading } => reduce.host(reading),
        ControlEvent::Operator { id, actor, command } => {
            // The coordinator has asked `control_commands` before it logged the event, so this
            // finds only what one process repeats in one go.
            if reduce.state.answered(*actor, *id).is_none() {
                let ack = reduce.operator(command)?;
                if reduce.state.commands.len() == COMMANDS {
                    reduce.state.commands.pop_front();
                }
                reduce.state.commands.push_back(Answered {
                    id: *id,
                    actor: *actor,
                    digest: payload_digest(command),
                    ack,
                });
                let command = command.clone();
                reduce.record(Record::Command {
                    id: *id,
                    actor: *actor,
                    command,
                    ack,
                });
            }
        }
        ControlEvent::Stop { scope, reason } => reduce.stop(*scope, *reason)?,
        ControlEvent::EpochClosed {
            epoch,
            trigger,
            inputs,
        } => {
            epoch::close(&mut reduce, *epoch, *trigger, inputs)?;
        }
        ControlEvent::PhaseAdvanced { to } => reduce.advance(*to)?,
        ControlEvent::Recovered {
            run_epoch,
            attempts,
        } => reduce.recovered(*run_epoch, attempts)?,
    }
    Ok(reduce.out)
}

pub(crate) const fn invalid(reason: &'static str) -> ReducerError {
    ReducerError::Invalid { reason }
}

/// The state together with what the current event has produced so far.
pub(crate) struct Reduce<'a> {
    pub(crate) state: &'a mut SwarmState,
    pub(crate) out: Vec<Effect>,
}

impl Reduce<'_> {
    pub(crate) fn record(&mut self, record: Record) {
        self.out.push(Effect::Record(record));
    }

    pub(crate) fn act(&mut self, action: Action) {
        self.out.push(Effect::Act(action));
    }

    fn arm(&mut self, timer: TimerKey, at: i64) {
        self.act(Action::Arm {
            timer,
            at: UnixMillis(at),
        });
    }

    fn stale(&mut self) {
        self.state.counters.stale += 1;
    }

    fn check(&self, slot: u32, trigger: T) -> Result<SlotState, ReducerError> {
        let state = self.state.slots[slot as usize].state;
        fsm::next(state, trigger).ok_or(ReducerError::Illegal { state, trigger })
    }

    pub(crate) fn go(&mut self, slot: u32, trigger: T) -> Result<SlotState, ReducerError> {
        let next = self.check(slot, trigger)?;
        self.state.set_state(slot, next);
        Ok(next)
    }

    /// The row of `agents` as it is now.
    pub(crate) fn agent_row(&mut self, index: u32) {
        let slot = &self.state.slots[index as usize];
        let row = AgentRow {
            agent: slot.agent_id,
            archetype: slot.archetype,
            island: slot.island,
            rung: slot.rung,
            phase: fsm::durable_phase(slot.state, slot.origin()),
            stop: fsm::stop_reason(slot.stop),
            next_step: slot.next_step,
            tool_calls: slot.tool_calls,
            tokens: slot.tokens_used,
            target: slot.is_skeptic().then_some(slot.target),
        };
        self.record(Record::Agent(Box::new(row)));
    }

    // ------------------------------------------------------------------------ admission

    fn admitted(
        &mut self,
        index: u32,
        agent: AgentId,
        archetype: Archetype,
        island: u8,
        stream: u32,
    ) -> Result<(), ReducerError> {
        let state = &mut *self.state;
        if !state.searching() || state.draining || usize::from(island) >= state.islands.len() {
            return Err(invalid("no agent can be admitted now"));
        }
        let Some(place) = state.free.iter().rposition(|free| *free == index) else {
            return Err(invalid("the slot is in use"));
        };
        state.free.remove(place);
        self.occupy(index, agent, archetype, island, stream);
        self.state.islands[usize::from(island)]
            .parked
            .insert((stream, index));
        self.agent_row(index);
        Ok(())
    }

    /// Fills a free slot. Only the generation survives.
    pub(crate) fn occupy(
        &mut self,
        index: u32,
        agent: AgentId,
        archetype: Archetype,
        island: u8,
        stream: u32,
    ) {
        let state = &mut *self.state;
        let now = state.now;
        let slot = &mut state.slots[index as usize];
        let generation = slot.generation;
        *slot = super::arena::AgentSlot::vacant();
        slot.generation = generation;
        slot.agent_id = agent;
        slot.archetype = archetype;
        slot.island = island;
        slot.rng_stream = stream;
        slot.state_since_ms = now;
        slot.kv_lane = u8::MAX;
        state.counts[SlotState::Parked as usize] += 1;
        if archetype == Archetype::Skeptic {
            state.live_skeptics += 1;
            state.counters.skeptics += 1;
        } else {
            state.live_scouts[0] += 1;
            state.counters.scouts += 1;
        }
    }

    // ------------------------------------------------------------------------ grants

    fn granted(&mut self, key: TurnKey, lane: u16, visible_epoch: u32) -> Result<(), ReducerError> {
        let index = key.slot;
        let Some(slot) = self.state.slot(index).filter(|slot| {
            slot.generation == key.generation
                && slot.turn.wrapping_add(1) == key.turn
                && !slot.is_vacant()
        }) else {
            return Err(invalid("a grant names an agent that is not waiting"));
        };
        let route = slot.backend;
        self.check(index, T::Grant)?;
        let free = self
            .state
            .lanes
            .get(lane)
            .is_some_and(|lane| lane.state == LaneUse::Free && lane.route == route);
        if !self.state.searching() || !free || visible_epoch >= self.state.epoch {
            return Err(invalid(
                "a grant needs an open search, a free lane and a closed epoch",
            ));
        }
        let planned = drr::plan(self.state).filter(|plan| plan.key == key && plan.lane == lane);
        let ring = planned.map_or_else(|| drr::forced(self.state, index), |plan| plan.ring);
        self.pass_over(index);
        let state = &mut *self.state;
        state.flows.ring = ring;
        state.flows.dequeue(&mut state.slots, index);
        let clock = state.routes[usize::from(route)].kv.clock;
        state.lanes.take(lane, index, state.now, clock);
        let prefix = state.slots[index as usize].prefix;
        state.routes[usize::from(route)].recent.push(&prefix);
        let server = state.header.routes[usize::from(route)].server;
        let tenure = &mut state.tenure[usize::from(server) % state.tenure.len()];
        if tenure.route == route && tenure.turns > 0 {
            tenure.turns += 1;
        } else {
            (tenure.route, tenure.turns, tenure.since) = (route, 1, state.now);
        }

        self.go(index, T::Grant)?;
        let slot = &mut self.state.slots[index as usize];
        slot.turn = key.turn;
        slot.kv_lane = lane.min(255) as u8;
        slot.bypassed = 0;
        self.open_model_step(index, visible_epoch);
        let step = self.state.slots[index as usize].step_id;
        self.agent_row(index);
        self.act(Action::Send {
            key,
            lane,
            route,
            step,
        });
        Ok(())
    }

    /// CP-32: everyone ahead of the chosen entry who could have run was passed over once.
    fn pass_over(&mut self, chosen: u32) {
        if self.state.suspects > 0 {
            // CP-122: only suspects can run, in the order of their seniority.
            return;
        }
        let open = self.state.open_routes();
        let slot = &self.state.slots[chosen as usize];
        let mut at = self.state.flows.head(drr::flow_of(slot.class, slot.island));
        while at != NONE && at != chosen {
            let slot = &mut self.state.slots[at as usize];
            slot.bypassed = slot.bypassed.saturating_add(u16::from(open.allows(slot)));
            at = slot.queue_next;
        }
    }

    fn open_model_step(&mut self, index: u32, visible_epoch: u32) {
        let slot = &self.state.slots[index as usize];
        let max_output = self.state.max_output(slot.backend);
        let tokens = slot.prompt_tokens.saturating_add(max_output);
        let price = self.state.header.routes[usize::from(slot.backend)]
            .price(u64::from(slot.prompt_tokens), u64::from(max_output));
        if slot.has(flag::STEP_OPEN) {
            if slot.has(flag::DIED) {
                let (step, attempt) = (slot.step_id, slot.attempt);
                self.reserve(index, price, tokens);
                self.state.slots[index as usize].set(flag::DIED, false);
                self.record(Record::RetryStep {
                    step,
                    spend: price,
                    tokens: u64::from(tokens),
                    attempt,
                });
            }
            return;
        }
        self.follow_adapter(index);
        let input = self.input_hash(index);
        let slot = &mut self.state.slots[index as usize];
        slot.input_hash = input;
        slot.visible_epoch = visible_epoch;
        slot.set(flag::STEP_OPEN, true);
        (slot.wasted_spend, slot.wasted_tokens) = (0, 0);
        let (agent, step_index, route) = (slot.agent_id, slot.next_step, slot.backend);
        let step = self.step_id(agent, step_index, StepKind::Model, input);
        self.state.slots[index as usize].step_id = step;
        self.reserve(index, price, tokens);
        let adapter_version = self.state.slots[index as usize].adapter_version;
        self.record(Record::OpenStep(Box::new(StepRow {
            step,
            agent,
            index: step_index,
            kind: StepKind::Model,
            input,
            spend: price,
            tokens: u64::from(tokens),
            visible_epoch: Some(visible_epoch),
            route,
            adapter: self.state.adapter_of(route, adapter_version),
            adapter_version,
        })));
    }

    /// A new step uses the route's current adapter. An open one keeps the version it began with.
    fn follow_adapter(&mut self, index: u32) {
        let slot = &self.state.slots[index as usize];
        let version = self.state.routes[usize::from(slot.backend)].adapter_version;
        if slot.adapter_version != version {
            self.bind_route(index, slot.backend);
        }
    }

    /// Moves an agent to a route. Nothing it had in a cache is of use there.
    pub(crate) fn bind_route(&mut self, index: u32, route: u8) {
        let slot = &self.state.slots[index as usize];
        let prefix = self.state.prefixes(route, slot.island, slot.archetype);
        let version = self.state.routes[usize::from(route)].adapter_version;
        let slot = &mut self.state.slots[index as usize];
        (slot.backend, slot.prefix, slot.adapter_version) = (route, prefix, version);
        (slot.kv_stamp, slot.kv_tokens, slot.kv_lane) = (0, 0, u8::MAX);
    }

    fn reserve(&mut self, index: u32, spend: u64, tokens: u32) {
        self.state.budget.reserve(spend, u64::from(tokens));
        let slot = &mut self.state.slots[index as usize];
        (slot.reserved_spend, slot.reserved_tokens) = (spend, tokens);
    }

    /// CP-20. The prompt is a function of its shared levels, the message list and the point up to
    /// which old results are shortened, so their hashes stand for the rendered text.
    fn input_hash(&self, index: u32) -> ContentHash {
        let slot = &self.state.slots[index as usize];
        let model = self.state.header.routes[usize::from(slot.backend)].model_hash;
        let max = self.state.max_output(slot.backend);
        ContentHash::of_parts(
            "localrsi.input.v1",
            &[
                &model.0,
                &slot.prefix[2].to_le_bytes(),
                &slot.transcript_head.0,
                &slot.compacted_at.to_le_bytes(),
                &slot.temperature_milli.to_le_bytes(),
                &slot.top_p_milli.to_le_bytes(),
                &max.to_le_bytes(),
            ],
        )
    }

    pub(crate) fn step_id(
        &self,
        agent: AgentId,
        index: u16,
        kind: StepKind,
        input: ContentHash,
    ) -> StepId {
        let kind = match kind {
            StepKind::Model => "model",
            StepKind::Sql => "sql",
            StepKind::Transform => "transform",
            StepKind::Verify => "verify",
        };
        StepId::derive(&[
            &self.state.header.run_id.0,
            &agent.0,
            &u32::from(index).to_le_bytes(),
            kind.as_bytes(),
            &input.0,
        ])
    }

    // ------------------------------------------------------------------------ model outcomes

    /// The next turn does not wait until the answer is judged. The turn itself goes on without a
    /// lane until [`Self::turn_ended`].
    fn call_ended(&mut self, key: TurnKey, usage: Usage, decode_ms: u32) {
        let index = key.slot;
        let slot = self.state.fresh(key);
        let slot = slot.filter(|slot| slot.state == SlotState::Generating);
        // Where the cache is in the lane, the lane may wait for this agent. The answer decides that.
        let shared = |route: u8| !self.state.header.routes[usize::from(route)].lane_cache;
        let lane = slot
            .filter(|slot| shared(slot.backend))
            .and_then(|_| self.state.lanes.held_by(index));
        let Some(lane) = lane else {
            self.stale();
            return;
        };
        self.learn(index, lane, usage, decode_ms);
        self.state.lanes.set(lane, LaneUse::Free);
    }

    fn turn_ended(&mut self, key: TurnKey, outcome: &TurnOutcome) -> Result<(), ReducerError> {
        let index = key.slot;
        let Some(slot) = self.state.fresh(key) else {
            self.stale();
            return Ok(());
        };
        let stopping = slot.stopping();
        let trigger = match (&outcome.result, stopping) {
            (_, Some(stopped)) => stopped,
            (TurnResult::Query | TurnResult::Claim(_), _) => T::ToSql,
            (TurnResult::Transform, _) => T::ToTransform,
            (TurnResult::Check { .. }, _) => T::ToVerify,
            (TurnResult::Answer, _) => T::Answered,
            (TurnResult::Invalid { .. }, _) => T::TurnDone,
            (TurnResult::Error { .. } | TurnResult::Cancelled, _) => T::Retry,
        };
        if !matches!(slot.state, SlotState::Leased | SlotState::Generating) {
            return Err(ReducerError::Illegal {
                state: slot.state,
                trigger,
            });
        }
        self.check(index, trigger)?;

        // A second copy of this outcome is stale from here on.
        self.state.slots[index as usize].turn = key.turn.wrapping_add(1);
        // Without a lane, the end of the call was told before.
        let lane = self.state.lanes.held_by(index);
        if let Some(lane) = lane {
            self.learn(index, lane, outcome.usage, outcome.decode_ms);
            self.state.lanes.set(lane, LaneUse::Free);
        }
        let counts = self.judge(index, outcome);

        if let Some(stopped) = stopping {
            self.keep_output(
                index,
                outcome,
                Some((ErrorClass::Cancelled, "swarm.stopped")),
            );
            return self.end_stopped(index, stopped);
        }
        match &outcome.result {
            TurnResult::Error {
                class,
                fault,
                retry_after_ms,
            } => self.model_failed(index, outcome, *class, *fault, *retry_after_ms, counts),
            TurnResult::Cancelled => self.model_failed(
                index,
                outcome,
                ErrorClass::Transient,
                Fault::Request,
                0,
                true,
            ),
            result => {
                self.keep_output(index, outcome, None);
                // Attempts and retries count per step, and the tool is another one.
                let slot = &mut self.state.slots[index as usize];
                (slot.attempt, slot.retries) = (0, 0);
                self.clear_suspect(index);
                self.act_on(index, result, outcome.output, lane)
            }
        }
    }

    /// Cache clock, scheduler correction and cost of a finished call.
    fn learn(&mut self, index: u32, lane: u16, usage: Usage, decode_ms: u32) {
        let state = &mut *self.state;
        let route = usize::from(state.slots[index as usize].backend);
        let estimated = drr::cost(state, &state.slots[index as usize]);
        let (granted, dispatched) = state
            .lanes
            .get(lane)
            .map_or((state.now, 0), |lane| (lane.since, lane.clock));
        let slot = &state.slots[index as usize];
        let whole_ms = state.now - granted;
        let decode_ms = i64::from(decode_ms).min(whole_ms);
        if usage.prompt > 0 {
            let finished = Finished {
                prompt: usage.prompt,
                cached: usage.cached,
                completion: usage.completion,
                kv_tokens: slot.kv_tokens,
                kv_stamp: slot.kv_stamp,
                dispatched,
                warm: slot.has(flag::WARM),
                lingered: slot.has(flag::LINGERED),
                prefill_ms: whole_ms - decode_ms,
                decode_ms,
                now: state.now,
            };
            let kv = &mut state.routes[route].kv;
            let stamp = kv.finish(&finished);
            let uncached = usage.prompt.saturating_sub(usage.cached);
            let actual = i64::from(uncached) / kv.rho() as i64 + i64::from(usage.completion);
            let weight = state.header.routes[route].cost_milli;
            let slot = &mut state.slots[index as usize];
            slot.kv_stamp = stamp;
            slot.kv_tokens = usage.prompt.saturating_add(usage.completion);
            slot.turn_cost =
                route::cost(uncached, usage.completion, weight).min(u64::from(u32::MAX)) as u32;
            slot.prompt_tokens = slot.kv_tokens;
            drr::settle(state, index, estimated, actual);
        }
        let now = state.now;
        let slot = &mut state.slots[index as usize];
        slot.set(flag::WARM, false);
        slot.set(flag::LINGERED, false);
        slot.tool_started_ms = now;
    }

    /// Feeds the breaker. Returns whether a failure counts as a try of the step.
    fn judge(&mut self, index: u32, outcome: &TurnOutcome) -> bool {
        let route = self.state.slots[index as usize].backend;
        let now = self.state.now;
        let was_closed =
            self.state.routes[usize::from(route)].breaker.state == BreakerState::Closed;
        let fault = match &outcome.result {
            TurnResult::Error { fault, .. } => *fault,
            TurnResult::Cancelled => return true,
            _ => {
                if self.state.routes[usize::from(route)].breaker.succeeded() {
                    self.breaker_changed(route);
                }
                return true;
            }
        };
        match fault {
            Fault::Request => true,
            Fault::Connect | Fault::Stall | Fault::Deadline | Fault::Server | Fault::Stream => {
                self.state.routes[usize::from(route)].troubled = true;
                if self.state.routes[usize::from(route)].breaker.failed(now) {
                    self.opened(route);
                }
                if fault == Fault::Stall {
                    self.act(Action::Probe { route });
                }
                was_closed
            }
            Fault::OutOfMemory => {
                self.halve(route);
                self.forget_cache(route);
                false
            }
            Fault::RateLimited => {
                self.halve(route);
                was_closed
            }
            Fault::Refused => {
                self.remove_route(route);
                false
            }
        }
    }

    fn model_failed(
        &mut self,
        index: u32,
        outcome: &TurnOutcome,
        class: ErrorClass,
        fault: Fault,
        retry_after_ms: u32,
        counts: bool,
    ) -> Result<(), ReducerError> {
        let slot = &mut self.state.slots[index as usize];
        if counts {
            slot.retries = slot.retries.saturating_add(1);
        }
        // The route failed, not the request, so another try can succeed whatever the class is.
        let elsewhere = matches!(
            fault,
            Fault::Refused | Fault::OutOfMemory | Fault::RateLimited | Fault::Deadline
        );
        if (class == ErrorClass::Transient || elsewhere) && slot.retries < MAX_TRIES {
            slot.waste(outcome.spend, outcome.usage.total());
            let (step, billable) = (slot.step_id, slot.reserved_spend.max(outcome.spend) > 0);
            self.state.counters.wasted_tokens += outcome.usage.total();
            if billable {
                self.record(Record::TurnFailed { step });
            }
            return self.back_off(index, i64::from(retry_after_ms));
        }
        self.keep_output(index, outcome, Some((class, "swarm.model_failed")));
        let next = self.go(index, T::Permanent)?;
        self.ended(index, next);
        Ok(())
    }

    /// Settles the model step. `error` is set when its output is not used.
    fn keep_output(
        &mut self,
        index: u32,
        outcome: &TurnOutcome,
        error: Option<(ErrorClass, &'static str)>,
    ) {
        let has_output = outcome.output != ZERO;
        let error = if has_output {
            None
        } else {
            error.or(Some((ErrorClass::Permanent, "swarm.no_output")))
        };
        self.settle(
            index,
            outcome.usage,
            outcome.spend,
            has_output.then_some(outcome.output),
            error,
        );
        if has_output {
            self.message(index, outcome.output, outcome.output_bytes);
            // The output is in `usage.completion` already.
            let slot = &mut self.state.slots[index as usize];
            if outcome.usage.prompt > 0 {
                slot.prompt_tokens = outcome
                    .usage
                    .prompt
                    .saturating_add(outcome.usage.completion);
            }
        }
    }

    fn settle(
        &mut self,
        index: u32,
        usage: Usage,
        spend: u64,
        output: Option<ContentHash>,
        error: Option<(ErrorClass, &'static str)>,
    ) {
        let slot = &mut self.state.slots[index as usize];
        if !slot.has(flag::STEP_OPEN) {
            return;
        }
        let spend = spend + slot.wasted_spend;
        let tokens = usage.total() + u64::from(slot.wasted_tokens);
        let reserved = (slot.reserved_spend, u64::from(slot.reserved_tokens));
        slot.set(flag::STEP_OPEN, false);
        slot.set(flag::DIED, false);
        (slot.reserved_spend, slot.reserved_tokens) = (0, 0);
        slot.tokens_used += tokens;
        slot.spend_used += spend;
        let step = slot.step_id;
        self.state.budget.settle(reserved, (spend, tokens));
        self.record(Record::EndStep(Box::new(StepEnd {
            step,
            kind: StepKind::Model,
            output,
            error,
            usage,
            spend,
            tokens,
            deadline: false,
        })));
    }

    /// Appends a message whose blob is, or will be, in the store.
    fn message(&mut self, index: u32, hash: ContentHash, bytes: u32) {
        let (agent, position) = self.append(index, hash, bytes);
        self.record(Record::Message {
            agent,
            position,
            hash,
        });
    }

    /// Appends a message that the reducer writes itself.
    pub(crate) fn note(&mut self, index: u32, note: Note) -> Result<(), ReducerError> {
        let hash = note.hash()?;
        let bytes = 60 + 24 * note.lines() as u32;
        let (agent, position) = self.append(index, hash, bytes);
        self.record(Record::Note {
            agent,
            position,
            hash,
            note: Box::new(note),
        });
        Ok(())
    }

    fn append(&mut self, index: u32, hash: ContentHash, bytes: u32) -> (AgentId, u32) {
        let slot = &mut self.state.slots[index as usize];
        slot.transcript_head = chain(slot.transcript_head, hash);
        let position = u32::from(slot.transcript_len);
        slot.transcript_len = slot.transcript_len.saturating_add(1);
        slot.context_bytes = slot.context_bytes.saturating_add(bytes);
        slot.prompt_tokens = slot.prompt_tokens.saturating_add(bytes.div_ceil(3));
        slot.tail.rotate_right(1);
        slot.tail[0] = hash;
        (slot.agent_id, position)
    }

    fn act_on(
        &mut self,
        index: u32,
        result: &TurnResult,
        output: ContentHash,
        lane: Option<u16>,
    ) -> Result<(), ReducerError> {
        let slot = &self.state.slots[index as usize];
        let (skeptic, transforms) = (slot.is_skeptic(), may_transform(slot.archetype));
        let spent = slot.tool_calls >= self.state.tool_limit(slot);
        // CP-43: each archetype has its own actions.
        let allowed = match result {
            TurnResult::Transform => transforms,
            TurnResult::Claim(facts) => !skeptic && (transforms || !facts.transform),
            TurnResult::Check { falsifier } => skeptic && *falsifier < 5,
            _ => true,
        };
        match result {
            _ if !allowed => self.invalid_action(index, false, None),
            TurnResult::Invalid { security, cause } => {
                self.invalid_action(index, *security, *cause)
            }
            TurnResult::Answer => self.complete(index, Done::of(AppliedResult::Answered)),
            _ if spent => self.complete(
                index,
                Done {
                    limit: true,
                    ..Done::of(AppliedResult::Explored(None))
                },
            ),
            TurnResult::Query => self.start_tool(index, SlotState::AwaitSql, output, lane),
            TurnResult::Transform => {
                self.start_tool(index, SlotState::AwaitTransform, output, lane)
            }
            TurnResult::Check { .. } => {
                self.start_tool(index, SlotState::AwaitVerify, output, lane)
            }
            TurnResult::Claim(facts) => self.claim(index, facts, output, lane),
            TurnResult::Error { .. } | TurnResult::Cancelled => Ok(()),
        }
    }

    fn invalid_action(
        &mut self,
        index: u32,
        security: bool,
        cause: Option<SqlRejection>,
    ) -> Result<(), ReducerError> {
        let slot = &mut self.state.slots[index as usize];
        slot.invalid_total = slot.invalid_total.saturating_add(1);
        slot.invalid_run = slot.invalid_run.saturating_add(1);
        if security {
            slot.set(flag::SECURITY, true);
        }
        self.note(index, Note::Invalid { cause })?;
        self.complete(index, Done::of(AppliedResult::Invalid))
    }

    /// The novelty gate, then the registration, then the measurement (section 6.3).
    fn claim(
        &mut self,
        index: u32,
        facts: &ClaimFacts,
        output: ContentHash,
        lane: Option<u16>,
    ) -> Result<(), ReducerError> {
        let state = &mut *self.state;
        let slot = &state.slots[index as usize];
        let (ordinal, step) = (u64::from(slot.rng_stream), u64::from(slot.next_step));
        let mut audited = false;
        if state.header.policy.novelty_gate {
            let tight = slot.visible_epoch >= state.tight_since;
            let threshold = if tight {
                novelty::NEAR_TIGHT
            } else {
                novelty::NEAR
            };
            let refines = slot.rung >= 1;
            let own =
                |row: u32| refines && (slot.claims.contains(&row) || slot.parents.contains(&row));
            let known = match novelty::gate(
                &state.hyps,
                facts,
                slot.visible_epoch,
                threshold,
                |row, _| own(row),
            ) {
                Gate::New => None,
                Gate::Duplicate(row) => Some((row, true)),
                Gate::Near(row) => {
                    let mut stream = Stream::new(state.header.seed, "audit", ordinal, step);
                    audited = stream.chance(1, novelty::AUDIT_ONE_IN);
                    (!audited).then_some((row, false))
                }
            };
            if let Some((row, exact)) = known {
                return self.known_claim(index, row, exact);
            }
        }
        let route = slot.backend;
        let Some((row, new)) = state.hyps.register(facts, route) else {
            // The table holds more claims than all agents together can make.
            return self.complete(
                index,
                Done {
                    limit: true,
                    ..Done::of(AppliedResult::Explored(None))
                },
            );
        };
        if new {
            state.counters.m_run += 1;
        } else {
            state.counters.duplicates += 1;
        }
        // Who gets the credit for a new hypothesis is decided when the epoch closes.
        let slot = &mut state.slots[index as usize];
        slot.claims.rotate_right(1);
        slot.claims[0] = row;
        (slot.novelty_rejects, slot.invalid_run) = (0, 0);
        slot.set(flag::CLAIM, true);
        slot.set(flag::TRANSFORM, facts.transform);
        slot.set(flag::AUDIT, audited);
        if !self.state.mutated(Mutant::RegisterAfterResult) {
            self.record(Record::Register {
                hypothesis: facts.hypothesis,
                claim_hash: facts.claim_hash,
            });
        }
        self.start_tool(index, SlotState::AwaitSql, output, lane)
    }

    /// CP-49 and CP-50.
    fn known_claim(&mut self, index: u32, row: u32, exact: bool) -> Result<(), ReducerError> {
        let state = &mut *self.state;
        if exact {
            state.counters.duplicates += 1;
        } else {
            state.counters.near_rejections += 1;
        }
        let slot = &mut state.slots[index as usize];
        slot.novelty_rejects = slot.novelty_rejects.saturating_add(1);
        slot.novelty_total = slot.novelty_total.saturating_add(1);
        slot.invalid_run = 0;
        let mut refocus = None;
        if slot.novelty_rejects == REFOCUS_AFTER {
            // Not from the island's cursor: that one moves only at an epoch close (CP-17).
            let foci = &state.header.space.islands[usize::from(slot.island)].foci;
            let mut stream = Stream::new(
                state.header.seed,
                "refocus",
                u64::from(slot.rng_stream),
                u64::from(slot.next_step),
            );
            refocus = foci.get(stream.below(foci.len() as u64) as usize).copied();
            if let Some(focus) = refocus {
                set_focus(slot, focus);
            }
        }
        let known = state
            .hyps
            .get(row)
            .map(Known::of)
            .ok_or(invalid("the novelty index names a missing row"))?;
        self.note(
            index,
            Note::Repeat {
                known,
                exact,
                refocus,
            },
        )?;
        self.complete(index, Done::of(AppliedResult::Repeated))
    }

    // ------------------------------------------------------------------------ tools

    fn tool_row(&self, index: u32, stage: SlotState) -> StepRow {
        let slot = &self.state.slots[index as usize];
        let kind = match stage {
            SlotState::AwaitSql => StepKind::Sql,
            SlotState::AwaitTransform => StepKind::Transform,
            _ => StepKind::Verify,
        };
        // The newest message is the model's action, because results come after the pipeline.
        let input = slot.tail[0];
        StepRow {
            step: self.step_id(slot.agent_id, slot.next_step, kind, input),
            agent: slot.agent_id,
            index: slot.next_step,
            kind,
            input,
            spend: 0,
            tokens: 0,
            visible_epoch: None,
            route: slot.backend,
            adapter: None,
            adapter_version: 0,
        }
    }

    /// First tool of a turn. The lane may wait for the agent (section 3.3).
    fn start_tool(
        &mut self,
        index: u32,
        stage: SlotState,
        output: ContentHash,
        lane: Option<u16>,
    ) -> Result<(), ReducerError> {
        if output == ZERO {
            return Err(invalid("an action without a stored message"));
        }
        let state = &mut *self.state;
        let slot = &mut state.slots[index as usize];
        slot.tool_calls = slot.tool_calls.saturating_add(1);
        let (route, kv_tokens) = (usize::from(slot.backend), slot.kv_tokens);
        if state.header.routes[route].lane_cache
            && let Some(lane) = lane
            && let Some(wait) = state.routes[route].kv.linger(tool_index(stage), kv_tokens)
        {
            state.lanes.set(lane, LaneUse::Linger);
            if let Some(entry) = state.lanes.all.get_mut(usize::from(lane)) {
                entry.slot = index;
                let (stamp, at) = (entry.stamp, state.now + wait);
                self.arm(TimerKey::Linger { lane, stamp }, at);
            }
        }
        self.dispatch(index, stage, true)
    }

    /// Sends the agent's current action to a pool. `open` writes a new step row.
    fn dispatch(&mut self, index: u32, stage: SlotState, open: bool) -> Result<(), ReducerError> {
        let trigger = match (self.state.slots[index as usize].state, stage) {
            (SlotState::Backoff, SlotState::AwaitSql) => T::TimerSql,
            (SlotState::Backoff, SlotState::AwaitTransform) => T::TimerTransform,
            (SlotState::Backoff, _) => T::TimerVerify,
            (_, SlotState::AwaitSql) => T::ToSql,
            (_, SlotState::AwaitTransform) => T::ToTransform,
            _ => T::ToVerify,
        };
        self.go(index, trigger)?;
        let row = self.tool_row(index, stage);
        let slot = &mut self.state.slots[index as usize];
        slot.turn = slot.turn.wrapping_add(1);
        slot.set_origin(SlotState::Parked);
        let died = slot.has(flag::DIED);
        slot.set(flag::DIED, false);
        let (key, output, attempt) = (slot.key(index), row.input, slot.attempt);
        let claim = slot.has(flag::CLAIM).then_some(slot.claims[0]);
        let target = slot.target;
        if open {
            self.record(Record::OpenStep(Box::new(row)));
        } else if died {
            self.record(Record::RetryStep {
                step: row.step,
                spend: 0,
                tokens: 0,
                attempt,
            });
        }
        let claim = claim
            .and_then(|row| self.state.hyps.get(row))
            .map(|row| row.id);
        self.agent_row(index);
        self.act(match (stage, claim) {
            (SlotState::AwaitSql, claim) => Action::Query { key, output, claim },
            (SlotState::AwaitTransform, claim) => Action::Transform { key, output, claim },
            (_, Some(claim)) => Action::Test { key, output, claim },
            (_, None) => Action::Check {
                key,
                output,
                target,
            },
        });
        Ok(())
    }

    fn tool_ended(&mut self, key: TurnKey, outcome: &ToolOutcome) -> Result<(), ReducerError> {
        let index = key.slot;
        let Some(slot) = self.state.fresh(key) else {
            self.stale();
            return Ok(());
        };
        let stage = slot.state;
        let stopping = slot.stopping();
        let fits = match (&outcome.result, stage) {
            (ToolResult::Queried { .. }, SlotState::AwaitSql) => true,
            (ToolResult::Transformed, SlotState::AwaitTransform) => true,
            (ToolResult::Tested(_), SlotState::AwaitVerify) => slot.has(flag::CLAIM),
            (ToolResult::Checked { .. }, SlotState::AwaitVerify) => !slot.has(flag::CLAIM),
            (ToolResult::Error { .. }, _) => {
                matches!(
                    stage,
                    SlotState::AwaitSql | SlotState::AwaitTransform | SlotState::AwaitVerify
                )
            }
            _ => false,
        };
        if !fits {
            let trigger = stopping.unwrap_or(T::TurnDone);
            return Err(ReducerError::Illegal {
                state: stage,
                trigger,
            });
        }
        let row = self.tool_row(index, stage);
        // MT-04: the other groups count before anyone sees them. The answer of an agent that is
        // about to stop is shown to nobody.
        let counted = match &outcome.result {
            ToolResult::Queried {
                sealed, implicit, ..
            } if *implicit > 0 && stopping.is_none() => {
                Some((*sealed, *implicit, self.state.hyps.count_sealed(*sealed)))
            }
            _ => None,
        };
        let slot = &mut self.state.slots[index as usize];
        slot.turn = key.turn.wrapping_add(1);
        let route = usize::from(slot.backend);
        self.state.routes[route]
            .kv
            .tool_took(tool_index(stage), outcome.memo, outcome.elapsed_ms);

        if let ToolResult::Error {
            class,
            worker_died,
            cause,
        } = outcome.result
        {
            if stopping.is_none() {
                return self.tool_failed(index, stage, &row, outcome, (class, cause), worker_died);
            }
            self.end_tool(
                &row,
                None,
                Some((ErrorClass::Cancelled, "swarm.stopped")),
                outcome.deadline,
            );
        } else if let Some((_, _, Counted::CapacityExceeded)) = counted {
            return self.uncountable(index, &row, outcome);
        } else {
            self.end_tool(&row, Some(outcome.message), None, outcome.deadline);
        }
        if let Some(reason) = stopping {
            return self.end_stopped(index, reason);
        }
        self.state.slots[index as usize].attempt = 0;
        self.state.slots[index as usize].retries = 0;
        self.clear_suspect(index);

        let slot = &self.state.slots[index as usize];
        let claims = slot.has(flag::CLAIM);
        let row = slot.claims[0];
        match &outcome.result {
            ToolResult::Queried {
                dead_join, receipt, ..
            } => {
                if let Some((sealed, count, Counted::New)) = counted {
                    self.state.counters.m_run += u64::from(count);
                    self.record(Record::Implicit { sealed, count });
                }
                if !claims {
                    self.message(index, outcome.message, outcome.message_bytes);
                    let explored = AppliedResult::Explored(*dead_join);
                    return self.complete(
                        index,
                        Done {
                            receipt: *receipt,
                            ..Done::of(explored)
                        },
                    );
                }
                let next = if self.state.slots[index as usize].has(flag::TRANSFORM) {
                    SlotState::AwaitTransform
                } else {
                    SlotState::AwaitVerify
                };
                self.dispatch(index, next, true)
            }
            ToolResult::Transformed if claims => self.dispatch(index, SlotState::AwaitVerify, true),
            ToolResult::Transformed => {
                self.message(index, outcome.message, outcome.message_bytes);
                self.complete(index, Done::of(AppliedResult::Explored(None)))
            }
            ToolResult::Tested(evidence) => {
                if self.state.mutated(Mutant::RegisterAfterResult)
                    && let Some(hypothesis) = self.state.hyps.get(row).map(|row| row.id)
                {
                    self.record(Record::Register {
                        hypothesis,
                        claim_hash: ZERO,
                    });
                }
                self.state.hyps.record(row, evidence);
                self.message(index, outcome.message, outcome.message_bytes);
                self.complete(
                    index,
                    Done {
                        claim: row,
                        card: evidence.card,
                        receipt: evidence.receipt,
                        ..Done::of(AppliedResult::Tested {
                            rejected: evidence.rejected(),
                        })
                    },
                )
            }
            ToolResult::Checked {
                confirmed,
                card,
                receipt,
            } => {
                self.message(index, outcome.message, outcome.message_bytes);
                self.complete(
                    index,
                    Done {
                        card: *card,
                        receipt: *receipt,
                        ..Done::of(AppliedResult::Checked {
                            confirmed: *confirmed,
                        })
                    },
                )
            }
            ToolResult::Error { .. } => Ok(()),
        }
    }

    /// The table of counted queries is full, so the groups of this answer cannot enter `M`. Nobody
    /// may see them then: the agent gets no answer, and its limit is reached. `M` stays exact, and
    /// the search ends the way any other limit ends it.
    fn uncountable(
        &mut self,
        index: u32,
        row: &StepRow,
        outcome: &ToolOutcome,
    ) -> Result<(), ReducerError> {
        let error = (ErrorClass::Budget, "swarm.hypothesis_capacity");
        self.end_tool(row, None, Some(error), outcome.deadline);
        self.clear_suspect(index);
        self.state.counters.uncountable += 1;
        let slot = &self.state.slots[index as usize];
        let claim = slot.has(flag::CLAIM).then_some(slot.claims[0]);
        let result = claim.map_or(AppliedResult::Explored(None), |_| AppliedResult::Abandoned);
        self.complete(
            index,
            Done {
                claim: claim.unwrap_or(NONE),
                limit: true,
                ..Done::of(result)
            },
        )
    }

    fn end_tool(
        &mut self,
        row: &StepRow,
        output: Option<ContentHash>,
        error: Option<(ErrorClass, &'static str)>,
        deadline: bool,
    ) {
        self.record(Record::EndStep(Box::new(StepEnd {
            step: row.step,
            kind: row.kind,
            output,
            error,
            usage: Usage::default(),
            spend: 0,
            tokens: 0,
            deadline,
        })));
    }

    /// T-17, T-18 and T-28.
    fn tool_failed(
        &mut self,
        index: u32,
        stage: SlotState,
        row: &StepRow,
        outcome: &ToolOutcome,
        (class, cause): (ErrorClass, Cause),
        worker_died: bool,
    ) -> Result<(), ReducerError> {
        let limit = self.state.header.limits.max_step_attempts.clamp(1, 255) as u8;
        let slot = &mut self.state.slots[index as usize];
        if worker_died {
            slot.attempt = slot.attempt.saturating_add(1);
            slot.set(flag::DIED, true);
            if slot.attempt >= limit {
                self.record(Record::QuarantineStep { step: row.step });
                return self.quarantine(index);
            }
        } else {
            slot.retries = slot.retries.saturating_add(1);
        }
        // A missed deadline is told to the agent and not repeated: the query is too expensive.
        if class == ErrorClass::Transient && !outcome.deadline && slot.retries < MAX_TRIES {
            slot.set_origin(stage);
            return self.back_off(index, 0);
        }
        self.end_tool(
            row,
            None,
            Some((class, "swarm.tool_failed")),
            outcome.deadline,
        );
        self.clear_suspect(index);
        let slot = &mut self.state.slots[index as usize];
        if class == ErrorClass::Security {
            slot.set(flag::SECURITY, true);
        }
        let claim = slot.has(flag::CLAIM).then_some(slot.claims[0]);
        self.note(
            index,
            Note::ToolFailed {
                class,
                deadline: outcome.deadline,
                cause,
            },
        )?;
        let result = if claim.is_some() {
            AppliedResult::Abandoned
        } else {
            AppliedResult::Explored(None)
        };
        self.complete(
            index,
            Done {
                claim: claim.unwrap_or(NONE),
                ..Done::of(result)
            },
        )
    }

    // ------------------------------------------------------------------------ end of a turn

    /// The turn is complete: it joins the open epoch, and the agent goes where the first matching
    /// row of section 2.4 sends it.
    fn complete(&mut self, index: u32, done: Done) -> Result<(), ReducerError> {
        let state = &mut *self.state;
        let arrival = state.applied.len() as u32;
        let slot = &mut state.slots[index as usize];
        let context = if slot.is_skeptic() {
            route::Context::Falsify
        } else if slot.rung == 0 {
            route::Context::Breadth
        } else {
            route::Context::Depth
        };
        let applied = Applied {
            step: slot.step_id,
            slot: index,
            agent: slot.agent_id,
            stream: slot.rng_stream,
            island: slot.island,
            route: slot.backend,
            context: context as u8,
            cost: slot.turn_cost,
            claim: done.claim,
            result: done.result,
            card: done.card,
            receipt: done.receipt,
            audited: slot.has(flag::AUDIT),
            arrival,
        };
        slot.next_step = slot.next_step.saturating_add(1);
        (slot.attempt, slot.retries, slot.turn_cost) = (0, 0, 0);
        for bit in [flag::CLAIM, flag::TRANSFORM, flag::AUDIT, flag::DIED] {
            slot.set(bit, false);
        }
        slot.set_origin(SlotState::Parked);
        if !matches!(
            done.result,
            AppliedResult::Invalid | AppliedResult::Repeated
        ) {
            slot.invalid_run = 0;
        }
        state.applied.push(applied);
        state.counters.turns += 1;
        state.stuck = false;
        let epoch = state.epoch;
        self.record(Record::ApplyTurn {
            step: applied.step,
            epoch,
        });
        self.clear_suspect(index);

        let state = &*self.state;
        let slot = &state.slots[index as usize];
        let room = state.header.routes[usize::from(slot.backend)]
            .context_tokens
            .min(state.header.limits.context_tokens);
        let full = slot
            .prompt_tokens
            .saturating_add(state.max_output(slot.backend))
            > room;
        let trigger = if done.result == AppliedResult::Answered {
            T::Answered
        } else if done.limit || full || slot.next_step >= state.last_turn(slot) {
            T::LimitReached
        } else if slot.next_step >= state.turn_limit(slot) {
            T::RungDone
        } else if slot.has(flag::HOLDING) {
            T::HoldDone
        } else {
            T::TurnDone
        };
        let next = self.go(index, trigger)?;
        self.state.slots[index as usize].set(flag::HOLDING, false);
        match next {
            SlotState::Ready => {
                self.enqueue(index, true);
                self.agent_row(index);
            }
            next if fsm::is_terminal(next) => self.ended(index, next),
            _ => self.agent_row(index),
        }
        if next != SlotState::Ready {
            self.free_linger(index);
        }
        Ok(())
    }

    /// Puts a `Ready` agent into its flow. `fresh` starts its seniority anew.
    pub(crate) fn enqueue(&mut self, index: u32, fresh: bool) {
        let state = &mut *self.state;
        let (now, lsn) = (state.now, state.lsn);
        let lingered = state.lanes.lingering_for(index);
        if let Some(lane) = lingered {
            state.lanes.set(lane, LaneUse::Free);
        }
        let base = state.base_class(index);
        let slot = &state.slots[index as usize];
        let ttl = state.routes[usize::from(slot.backend)].kv.ttl(
            slot.kv_tokens.min(slot.prompt_tokens),
            slot.kv_stamp,
            now - slot.tool_started_ms,
        );
        let slot = &mut state.slots[index as usize];
        slot.set(flag::LINGERED, lingered.is_some());
        slot.set(flag::AGED, false);
        slot.set(flag::WARM, ttl.is_some());
        slot.class = if ttl.is_some() { class::WARM } else { base };
        slot.bypassed = 0;
        if fresh {
            slot.ready_lsn = lsn;
        }
        let (key, skeptic, route) = (slot.key(index), slot.is_skeptic(), slot.backend);
        state.flows.enqueue(&mut state.slots, index);
        if skeptic && state.lanes.pick(route, u8::MAX).is_none() {
            // CP-25: a Skeptic does not wait for a lane that is only kept.
            let kept = state
                .lanes
                .all
                .iter()
                .position(|lane| lane.route == route && lane.state == LaneUse::Linger);
            if let Some(lane) = kept {
                state.lanes.set(lane as u16, LaneUse::Free);
            }
        }
        if let Some(ttl) = ttl {
            self.arm(TimerKey::WarmExpired { key }, now + ttl);
        }
    }

    fn free_linger(&mut self, index: u32) {
        if let Some(lane) = self.state.lanes.lingering_for(index) {
            self.state.lanes.set(lane, LaneUse::Free);
        }
    }

    fn another_suspect_runs(&self, index: u32) -> bool {
        self.state.slots.iter().enumerate().any(|(other, slot)| {
            other != index as usize && slot.has(flag::SUSPECT) && fsm::in_flight(slot.state)
        })
    }

    pub(crate) fn clear_suspect(&mut self, index: u32) {
        let slot = &mut self.state.slots[index as usize];
        if slot.has(flag::SUSPECT) {
            slot.set(flag::SUSPECT, false);
            self.state.suspects = self.state.suspects.saturating_sub(1);
        }
    }

    /// Section 8.3, with full jitter.
    fn back_off(&mut self, index: u32, at_least_ms: i64) -> Result<(), ReducerError> {
        let state = &*self.state;
        let slot = &state.slots[index as usize];
        let tries = slot.retries.max(u16::from(slot.attempt)).max(1);
        let longest = (1_000u64 << tries.min(6)).min(LONGEST_BACKOFF_MS);
        let step = u64::from(slot.rng_stream) << 32 | u64::from(slot.next_step);
        let mut stream = Stream::new(state.header.seed, "backoff", step, u64::from(slot.turn));
        // The jitter comes on top of the server's wait. As a lower bound that wait would hide it:
        // all agents that one limit refused would come back in the same millisecond (`10b`).
        let wait = at_least_ms
            .max(0)
            .saturating_add(1 + stream.below(longest) as i64);
        self.retry_after(index, wait)
    }

    fn retry_after(&mut self, index: u32, wait_ms: i64) -> Result<(), ReducerError> {
        self.go(index, T::Retry)?;
        let at = self.state.now + wait_ms;
        let slot = &mut self.state.slots[index as usize];
        slot.tool_started_ms = at;
        let key = slot.key(index);
        self.free_linger(index);
        self.agent_row(index);
        if !self.state.mutated(Mutant::ForgetBackoff) {
            self.arm(TimerKey::Backoff { key }, at);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------ ends of agents

    /// Bookkeeping after an agent has reached a terminal state.
    pub(crate) fn ended(&mut self, index: u32, next: SlotState) {
        self.clear_suspect(index);
        self.free_linger(index);
        let state = &mut *self.state;
        let slot = &mut state.slots[index as usize];
        for bit in [flag::STOPPING, flag::HOLDING, flag::WARM, flag::CLAIM] {
            slot.set(bit, false);
        }
        slot.set_origin(SlotState::Parked);
        let ended = Ended {
            agent: slot.agent_id,
            slot: index,
        };
        let reason = fsm::stop_reason(slot.stop);
        state.ended.push(ended);
        state.stuck = false;
        if next == SlotState::Quarantined {
            state.counters.quarantined += 1;
        }
        self.agent_row(index);
        if let Some(reason) = reason {
            self.record(Record::Stopped {
                agent: ended.agent,
                reason,
            });
        }
        let counters = &self.state.counters;
        if next == SlotState::Quarantined
            && counters.quarantined >= 3
            && counters.quarantined * 20 >= counters.scouts + counters.skeptics
        {
            // CP-123: the fault is not in the agents.
            self.set_pause(pause::FAULTS, true);
        }
    }

    fn quarantine(&mut self, index: u32) -> Result<(), ReducerError> {
        let next = self.go(index, T::AttemptLimit)?;
        self.ended(index, next);
        Ok(())
    }

    /// T-27: the effect of a stopped agent has ended. Its result is on disk and changes nothing.
    fn end_stopped(&mut self, index: u32, stopped: T) -> Result<(), ReducerError> {
        let next = self.go(index, stopped)?;
        self.ended(index, next);
        Ok(())
    }

    fn fail_illegal(&mut self, index: u32) {
        let Some(slot) = self
            .state
            .slot(index)
            .filter(|slot| !slot.is_vacant() && !fsm::is_terminal(slot.state))
        else {
            return;
        };
        let (state, key) = (slot.state, slot.key(index));
        let turn = matches!(state, SlotState::Leased | SlotState::Generating);
        if turn && slot.reserved_spend > 0 {
            // Only the end of its turn, or the journal after it, says what was billed.
            if !slot.has(flag::STOPPING) {
                self.state.slots[index as usize].stop = fsm::STOP_ILLEGAL;
                self.interrupt(index, key);
            }
            return;
        }
        if fsm::in_flight(state) {
            self.act(Action::Cancel { key });
        }
        if let Some(lane) = self.state.lanes.held_by(index) {
            self.state.lanes.set(lane, LaneUse::Free);
        }
        self.leave_lists(index);
        self.close_open_steps(index, (ErrorClass::Permanent, "swarm.illegal"));
        self.state.slots[index as usize].turn = key.turn.wrapping_add(1);
        self.state.set_state(index, SlotState::Failed);
        self.ended(index, SlotState::Failed);
    }

    /// Removes an idle agent from the list that its state puts it in.
    pub(crate) fn leave_lists(&mut self, index: u32) {
        let state = &mut *self.state;
        let slot = &state.slots[index as usize];
        let (place, island, rung, agent) = (
            slot.state,
            usize::from(slot.island),
            slot.rung,
            slot.agent_id,
        );
        match place {
            SlotState::Ready => state.flows.dequeue(&mut state.slots, index),
            SlotState::Parked => {
                let key = (state.slots[index as usize].rng_stream, index);
                state.islands[island].parked.remove(&key);
            }
            _ => {}
        }
        if state.slots[index as usize].has(flag::RANKED) {
            state.slots[index as usize].set(flag::RANKED, false);
            if let Some(book) = state.rungs.get_mut(usize::from(rung)) {
                book.leave(agent);
            }
        }
    }

    /// Ends the rows of a step that nobody will finish.
    pub(crate) fn close_open_steps(&mut self, index: u32, error: (ErrorClass, &'static str)) {
        let slot = &self.state.slots[index as usize];
        if slot.has(flag::STEP_OPEN) {
            // What was reserved counts as spent, unless the step already failed without cost.
            let (spend, tokens) = if fsm::in_flight(slot.state) {
                (slot.reserved_spend, slot.reserved_tokens)
            } else {
                (0, 0)
            };
            let usage = Usage {
                prompt: tokens,
                cached: 0,
                completion: 0,
            };
            self.settle(index, usage, spend, None, Some(error));
        } else {
            let stage = match slot.state {
                SlotState::Backoff => slot.origin(),
                state @ (SlotState::AwaitSql
                | SlotState::AwaitTransform
                | SlotState::AwaitVerify) => Some(state),
                _ => None,
            };
            if let Some(stage) = stage {
                let row = self.tool_row(index, stage);
                self.end_tool(&row, None, Some(error), false);
            }
        }
    }

    fn stop(&mut self, scope: StopScope, reason: StopReason) -> Result<(), ReducerError> {
        if scope == StopScope::Scouts && reason == StopReason::RunBudget {
            let elapsed = self.state.budget.elapsed_ms;
            self.state.budget.scouts_stopped_at.get_or_insert(elapsed);
        }
        for index in 0..self.state.slots.len() as u32 {
            let slot = &self.state.slots[index as usize];
            if slot.is_vacant() || fsm::is_terminal(slot.state) {
                continue;
            }
            let hit = match scope {
                StopScope::Run => true,
                StopScope::Scouts => !slot.is_skeptic(),
                StopScope::Island { island } => slot.island == island,
                StopScope::Agent {
                    slot: other,
                    generation,
                } => index == other && slot.generation == generation,
            };
            if hit {
                self.stop_agent(index, reason)?;
            }
        }
        Ok(())
    }

    /// T-25 and T-26.
    pub(crate) fn stop_agent(
        &mut self,
        index: u32,
        reason: StopReason,
    ) -> Result<(), ReducerError> {
        let slot = &self.state.slots[index as usize];
        if slot.is_vacant() || fsm::is_terminal(slot.state) || slot.has(flag::STOPPING) {
            return Ok(());
        }
        let (state, key) = (slot.state, slot.key(index));
        let started = slot.next_step > 0 || slot.has(flag::STEP_OPEN);
        if fsm::in_flight(state) {
            self.go(index, T::StopInFlight)?;
            self.state.mark_stop(index, reason);
            if matches!(state, SlotState::Leased | SlotState::Generating) {
                self.interrupt(index, key);
                if self.state.mutated(Mutant::FreeLaneOnCancel)
                    && let Some(lane) = self.state.lanes.held_by(index)
                {
                    self.state.lanes.set(lane, LaneUse::Free);
                }
            } else {
                self.state.slots[index as usize].set(flag::STOPPING, true);
                self.act(Action::Cancel { key });
            }
            return Ok(());
        }
        let trigger = fsm::stop_triggers(reason, started).0;
        self.check(index, trigger)?;
        self.leave_lists(index);
        self.close_open_steps(index, (ErrorClass::Cancelled, "swarm.stopped"));
        self.state.slots[index as usize].turn = key.turn.wrapping_add(1);
        self.state.mark_stop(index, reason);
        let next = self.go(index, trigger)?;
        self.ended(index, next);
        Ok(())
    }

    /// The turn in flight ends soon, or the reaper ends it.
    fn interrupt(&mut self, index: u32, key: TurnKey) {
        self.state.slots[index as usize].set(flag::STOPPING, true);
        self.act(Action::Cancel { key });
        let at = self.state.now + REAP_MS;
        self.arm(TimerKey::Reaper { key }, at);
    }

    /// The turn of a stopped agent did not end. `lost` is what its tries can have cost beyond the
    /// reservation of its step.
    fn reaped(&mut self, key: TurnKey, lost: u64) -> Result<(), ReducerError> {
        let index = key.slot;
        let slot = self.state.fresh(key);
        let Some((slot, stopped)) = slot.and_then(|slot| Some((slot, slot.stopping()?))) else {
            self.stale();
            return Ok(());
        };
        let (route, spend) = (slot.backend, slot.reserved_spend.saturating_add(lost));
        let usage = Usage {
            prompt: slot.reserved_tokens,
            cached: 0,
            completion: 0,
        };
        self.state.slots[index as usize].turn = key.turn.wrapping_add(1);
        if let Some(lane) = self.state.lanes.held_by(index) {
            self.state.lanes.set(lane, LaneUse::Suspect);
        }
        self.act(Action::Probe { route });
        self.settle(
            index,
            usage,
            spend,
            None,
            Some((ErrorClass::Cancelled, "swarm.reaped")),
        );
        self.end_stopped(index, stopped)
    }

    // ------------------------------------------------------------------------ timers

    fn timer(&mut self, timer: TimerKey) -> Result<(), ReducerError> {
        match timer {
            TimerKey::Backoff { key } => {
                let index = key.slot;
                let Some(slot) = self
                    .state
                    .fresh(key)
                    .filter(|slot| slot.state == SlotState::Backoff)
                else {
                    self.stale();
                    return Ok(());
                };
                if slot.has(flag::SUSPECT) && self.another_suspect_runs(index) {
                    let at = self.state.now + SUSPECT_WAIT_MS;
                    self.state.slots[index as usize].tool_started_ms = at;
                    self.arm(TimerKey::Backoff { key }, at);
                    return Ok(());
                }
                if let Some(stage) = slot.origin() {
                    return self.dispatch(index, stage, false);
                }
                let breaker = &self.state.routes[usize::from(slot.backend)].breaker;
                if !breaker.admits() {
                    // T-20: the wait goes on until the breaker lets a turn through.
                    let at = breaker.until.max(self.state.now) + 1;
                    self.state.slots[index as usize].tool_started_ms = at;
                    self.arm(TimerKey::Backoff { key }, at);
                    return Ok(());
                }
                self.go(index, T::TimerModel)?;
                self.enqueue(index, true);
                self.agent_row(index);
                Ok(())
            }
            TimerKey::WarmExpired { key } => {
                let index = key.slot;
                let warm = |slot: &&super::arena::AgentSlot| {
                    slot.state == SlotState::Ready && slot.has(flag::WARM)
                };
                if self.state.fresh(key).filter(warm).is_none() {
                    self.stale();
                    return Ok(());
                }
                let base = self.state.base_class(index);
                let state = &mut *self.state;
                state.flows.dequeue(&mut state.slots, index);
                let slot = &mut state.slots[index as usize];
                slot.set(flag::WARM, false);
                slot.class = base;
                state.flows.enqueue(&mut state.slots, index);
                Ok(())
            }
            TimerKey::Linger { lane, stamp } => {
                let kept = |lane: &&crate::scheduler::lanes::Lane| {
                    lane.state == LaneUse::Linger && lane.stamp == stamp
                };
                if self.state.lanes.get(lane).filter(kept).is_some() {
                    self.state.lanes.set(lane, LaneUse::Free);
                } else {
                    self.stale();
                }
                Ok(())
            }
            // The coordinator reads the journal first and sends `Reaped`.
            TimerKey::Reaper { key } => self.reaped(key, 0),
            TimerKey::Breaker { route, opening } => {
                let Some(entry) = self.state.routes.get_mut(usize::from(route)) else {
                    return Err(invalid("a timer names an unknown route"));
                };
                if entry.breaker.half_open(opening) {
                    self.breaker_changed(route);
                    self.act(Action::Probe { route });
                } else {
                    self.stale();
                }
                Ok(())
            }
        }
    }

    // ------------------------------------------------------------------------ backends

    fn backend(&mut self, route: u8, change: BackendChange) -> Result<(), ReducerError> {
        let index = usize::from(route);
        let (Some(header), true) = (
            self.state.header.routes.get(index),
            index < self.state.routes.len(),
        ) else {
            return Err(invalid("the route does not exist"));
        };
        let most = header.lanes;
        let now = self.state.now;
        self.state.stuck = false;
        match change {
            BackendChange::Slots { lanes } => {
                let entry = &mut self.state.routes[index];
                let before = entry.lanes;
                entry.ceiling = lanes.min(most);
                entry.lanes = entry.lanes.min(entry.ceiling.max(1));
                if entry.lanes != before {
                    self.breaker_changed(route);
                }
            }
            BackendChange::Health { ok: true } => {
                for lane in &mut self.state.lanes.all {
                    if lane.route == route && lane.state == LaneUse::Suspect {
                        (lane.state, lane.slot) = (LaneUse::Free, NONE);
                    }
                }
                self.set_pause(pause::BACKEND, false);
            }
            BackendChange::Health { ok: false } => {
                let entry = &mut self.state.routes[index];
                entry.troubled = true;
                if entry.breaker.refuse(now) {
                    self.opened(route);
                }
                if self.state.header.routes[index].owned {
                    self.act(Action::Restart { route });
                }
            }
            BackendChange::Restarted => self.forget_cache(route),
            BackendChange::AdapterReady { version, adapter } => {
                let entry = &mut self.state.routes[index];
                if version > entry.adapter_version {
                    entry.adapter_next = Some((version, adapter));
                    self.state.boundary.get_or_insert(CloseTrigger::Operator);
                }
            }
        }
        Ok(())
    }

    fn breaker_changed(&mut self, route: u8) {
        let entry = &self.state.routes[usize::from(route)];
        let (breaker, lanes) = (entry.breaker.state, entry.lanes);
        self.record(Record::Breaker {
            route,
            breaker,
            lanes,
        });
    }

    /// Arms the timer of a breaker that has just opened, and looks at the outage as a whole.
    fn opened(&mut self, route: u8) {
        let now = self.state.now;
        let waiting = |state: &SwarmState| {
            let mut left = state
                .routes
                .iter()
                .filter(|route| !route.removed)
                .peekable();
            left.peek().is_some()
                && left.all(|route| {
                    route.breaker.state != BreakerState::Closed
                        && now - route.breaker.open_since >= OUTAGE_MS
                })
        };
        if waiting(self.state) {
            self.set_pause(pause::BACKEND, true);
        }
        let paused = self.state.pause & pause::BACKEND != 0;
        let breaker = &mut self.state.routes[usize::from(route)].breaker;
        if paused {
            breaker.until = breaker.until.min(now + PROBE_MS);
        }
        let (at, opening) = (breaker.until, breaker.opening);
        if now - breaker.open_since >= REROUTE_MS && self.state.routes.len() > 1 {
            self.state.boundary.get_or_insert(CloseTrigger::Operator);
        }
        self.arm(TimerKey::Breaker { route, opening }, at);
        self.breaker_changed(route);
    }

    fn halve(&mut self, route: u8) {
        let entry = &mut self.state.routes[usize::from(route)];
        entry.troubled = true;
        entry.lanes = (entry.lanes / 2).max(1);
        self.breaker_changed(route);
    }

    /// CP-27.
    pub(crate) fn forget_cache(&mut self, route: u8) {
        let entry = &mut self.state.routes[usize::from(route)];
        entry.kv.clear();
        entry.recent.clear();
        for slot in &mut self.state.slots {
            if slot.backend == route {
                slot.kv_stamp = 0;
            }
        }
    }

    fn remove_route(&mut self, route: u8) {
        self.state.routes[usize::from(route)].removed = true;
        self.breaker_changed(route);
        if self.state.routes.iter().all(|route| route.removed) {
            self.set_pause(pause::BACKEND, true);
        } else {
            // Its agents are routed again at the next close.
            self.state.boundary.get_or_insert(CloseTrigger::Operator);
        }
    }

    // ------------------------------------------------------------------------ host

    pub(crate) fn set_pause(&mut self, bit: u8, on: bool) {
        let before = self.state.pause;
        self.state.pause = if on { before | bit } else { before & !bit };
        if (before == 0) != (self.state.pause == 0) {
            let status = if self.state.pause == 0 {
                RunStatus::Running
            } else {
                RunStatus::Paused
            };
            self.record(Record::Run { status });
        }
    }

    /// Sections 7.3 and 8.4. A value that the platform cannot give leaves its rule off.
    fn host(&mut self, reading: &HostReading) {
        let now = self.state.now;
        self.state.stuck = false;
        self.state.host.last = *reading;
        if let Some(governed) = reading.governed_bytes {
            let before = self.state.governor.level;
            if let Some(level) = self.state.governor.sample(governed, now) {
                self.act(Action::Memory { level });
                if before == MemoryLevel::Emergency || level == MemoryLevel::Emergency {
                    // Islands are held and released at a close only.
                    self.state.boundary.get_or_insert(CloseTrigger::Memory);
                }
                self.set_pause(pause::MEMORY, false);
            }
            if self.state.governor.wants_report(now) {
                self.act(Action::Diagnostics);
            }
            let in_flight = self.state.in_flight();
            if self.state.governor.gives_up(now, in_flight) {
                self.set_pause(pause::MEMORY, true);
            }
        }
        let least = self.state.header.budget.min_free_disk_bytes;
        match reading.free_disk_bytes {
            Some(free) if free < least => self.set_pause(pause::DISK, true),
            Some(free) if free >= least.saturating_add(least / 4) => {
                self.set_pause(pause::DISK, false)
            }
            _ => {}
        }
        match reading.battery {
            Some(percent) if percent < 20 => self.set_pause(pause::BATTERY, true),
            None | Some(30..) => self.set_pause(pause::BATTERY, false),
            _ => {}
        }
        self.heat_and_swap(reading);
    }

    fn heat_and_swap(&mut self, reading: &HostReading) {
        let now = self.state.now;
        let lanes = self.state.lane_limit();
        let host = &mut self.state.host;
        let mut cap = host.lane_cap;
        let mut critical = None;
        match reading.thermal {
            Some(level @ (2 | 3)) => {
                if host.hot_since == 0 || (level == 3 && host.lane_cap != 1) {
                    host.hot_since = now;
                    cap = if level == 3 { 1 } else { (lanes / 2).max(1) };
                }
                host.calm_since = 0;
                if level == 3 && now - host.hot_since >= HOT_LIMIT_MS {
                    critical = Some(true);
                }
            }
            Some(_) => {
                if host.calm_since == 0 {
                    host.calm_since = now;
                }
                host.hot_since = 0;
                if now - host.calm_since >= HOT_LIMIT_MS {
                    critical = Some(false);
                }
            }
            None => {}
        }
        if let Some(used) = reading.swap_used_bytes {
            if now - host.swap_at > SWAP_WINDOW_MS || used < host.swap_base {
                (host.swap_base, host.swap_at) = (used, now);
            } else if used - host.swap_base > SWAP_LIMIT {
                cap = (lanes / 2).max(1);
                // The lanes come back 60 s after `calm_since`, here after five minutes.
                (host.swap_base, host.swap_at, host.calm_since) = (used, now, now + 240_000);
            }
        }
        host.lane_cap = cap;
        if let Some(on) = critical {
            self.set_pause(pause::THERMAL, on);
        }
    }

    // ------------------------------------------------------------------------ operator, phases

    fn operator(&mut self, command: &ControlCommand) -> Result<CommandAck, ReducerError> {
        let refused = |reason| Ok(CommandAck::Refused { reason });
        let state = &mut *self.state;
        let (lsn, epoch) = (state.lsn, state.epoch);
        let steers = !matches!(
            command,
            ControlCommand::Pause
                | ControlCommand::Resume
                | ControlCommand::DrainGracefully
                | ControlCommand::DumpDiagnostics
        );
        if steers && state.phase >= RunPhase::Freeze {
            return refused(CommandRefusal::Frozen);
        }
        if steers && !state.searching() {
            return refused(CommandRefusal::WrongPhase);
        }
        state.stuck = false;
        let applied = CommandAck::Applied { lsn };
        Ok(match command {
            ControlCommand::Pause => {
                self.set_pause(pause::OPERATOR, true);
                applied
            }
            ControlCommand::Resume => {
                for bit in [pause::OPERATOR, pause::FAULTS, pause::MEMORY] {
                    self.set_pause(bit, false);
                }
                for route in 0..self.state.routes.len() as u8 {
                    if !self.state.routes[usize::from(route)].breaker.admits() {
                        self.act(Action::Probe { route });
                    }
                }
                applied
            }
            ControlCommand::BoostIsland {
                island,
                factor_milli,
                epochs,
            } => {
                if state.phase != RunPhase::Scout {
                    return refused(CommandRefusal::WrongPhase);
                }
                let Some(island) = state.islands.get_mut(*island as usize) else {
                    return refused(CommandRefusal::UnknownIsland);
                };
                if !(1_000..=4_000).contains(factor_milli) || !(1..=64).contains(epochs) {
                    return refused(CommandRefusal::OutOfRange);
                }
                (island.boost_milli, island.boosted_until, island.muted_until) =
                    (*factor_milli, epoch + epochs, 0);
                state.boundary.get_or_insert(CloseTrigger::Operator);
                CommandAck::Scheduled { lsn, epoch }
            }
            ControlCommand::MuteIsland { island, epochs } => {
                if state.phase != RunPhase::Scout {
                    return refused(CommandRefusal::WrongPhase);
                }
                let index = *island as usize;
                if index >= state.islands.len() {
                    return refused(CommandRefusal::UnknownIsland);
                }
                if *epochs == Some(0) {
                    return refused(CommandRefusal::OutOfRange);
                }
                let others =
                    |other: &usize| *other != index && !state.islands[*other].is_muted(epoch);
                if !(0..state.islands.len()).any(|other| others(&other)) {
                    return refused(CommandRefusal::LastIsland);
                }
                let until = epochs.map_or(u32::MAX, |epochs| epoch.saturating_add(epochs));
                state.islands[index].muted_until = until;
                state.boundary.get_or_insert(CloseTrigger::Operator);
                CommandAck::Scheduled { lsn, epoch }
            }
            ControlCommand::SetLlmConcurrency { lanes } => {
                let most: u32 = state.header.routes.iter().map(|route| route.lanes).sum();
                if *lanes == 0 || *lanes > most {
                    return refused(CommandRefusal::OutOfRange);
                }
                state.operator_lanes = *lanes;
                applied
            }
            ControlCommand::TriggerEarlyFreeze => {
                state.early_freeze = true;
                self.stop(StopScope::Scouts, StopReason::Operator)?;
                applied
            }
            ControlCommand::DrainGracefully => {
                state.draining = true;
                applied
            }
            ControlCommand::DumpDiagnostics => {
                self.act(Action::Diagnostics);
                applied
            }
        })
    }

    /// CP-60 to CP-84: one phase at a time and never back.
    fn advance(&mut self, to: RunPhase) -> Result<(), ReducerError> {
        let state = &mut *self.state;
        let from = state.phase;
        let legal = match (from, to) {
            (RunPhase::Profile, RunPhase::Scout) => true,
            (RunPhase::Scout, RunPhase::Challenge) => state.scouts_live() == 0,
            (RunPhase::Challenge, RunPhase::Freeze) => {
                state.live() == 0 && state.applied.is_empty() && state.ended.is_empty()
            }
            _ => false,
        };
        if !legal {
            return Err(invalid("the phase is not over, or the order is wrong"));
        }
        state.phase = to;
        state.stuck = false;
        self.record(Record::Phase { from, to });
        match to {
            RunPhase::Challenge => self.state.boundary = Some(CloseTrigger::Phase),
            RunPhase::Freeze => {
                // Whatever never got a result stays in M without one (CP-39).
                let open: Vec<u32> = (0..self.state.hyps.rows.len() as u32)
                    .filter(|row| {
                        self.state.hyps.rows[*row as usize].status == HypothesisStatus::Registered
                    })
                    .collect();
                for row in open {
                    self.set_status(row, HypothesisStatus::Abandoned);
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn set_status(&mut self, row: u32, status: HypothesisStatus) {
        let Some(entry) = self.state.hyps.get_mut(row) else {
            return;
        };
        entry.status = status;
        let (hypothesis, island, author, parent) =
            (entry.id, entry.island, entry.author, entry.parent);
        let author = (author != NONE).then(|| self.agent_id(author));
        let parent = self.state.hyps.get(parent).map(|row| row.id);
        self.record(Record::Status {
            hypothesis,
            status,
            island,
            author,
            parent,
        });
    }

    pub(crate) fn refute(&mut self, row: u32, check: CheckId) {
        self.set_status(row, HypothesisStatus::Refuted);
        self.state.counters.refuted += 1;
        if let Some(hypothesis) = self.state.hyps.get(row).map(|row| row.id) {
            self.record(Record::Refuted { hypothesis, check });
        }
    }

    /// The ID of the agent with this ordinal. Scouts come first.
    pub(crate) fn agent_id(&self, ordinal: u32) -> AgentId {
        let scouts = self.state.header.trajectories;
        if ordinal < scouts {
            agent_id(self.state.header.run_id, AgentRole::Scout, ordinal)
        } else {
            agent_id(
                self.state.header.run_id,
                AgentRole::Skeptic,
                ordinal - scouts,
            )
        }
    }

    // ------------------------------------------------------------------------ recovery

    /// Section 8.2. Only what is in the log exists; everything outside it is gone.
    fn recovered(
        &mut self,
        run_epoch: u64,
        attempts: &[(StepId, u64)],
    ) -> Result<(), ReducerError> {
        if run_epoch <= self.state.run_epoch {
            return Err(invalid("a recovery needs a newer lease"));
        }
        let state = &mut *self.state;
        state.run_epoch = run_epoch;
        state.draining = false;
        state.host = super::state::HostState::default();
        for lane in &mut state.lanes.all {
            (lane.state, lane.slot, lane.stamp) = (LaneUse::Free, NONE, lane.stamp.wrapping_add(1));
        }
        for route in 0..self.state.routes.len() as u8 {
            self.forget_cache(route);
            // The operator may have repaired it. Five failures will show if not.
            let entry = &mut self.state.routes[usize::from(route)];
            entry.breaker = entry.breaker.reset();
            entry.removed = false;
        }
        for bit in 0..7 {
            self.set_pause(1 << bit, false);
        }
        let limit = self.state.header.limits.max_step_attempts.clamp(1, 255) as u8;
        for index in 0..self.state.slots.len() as u32 {
            let slot = &self.state.slots[index as usize];
            if slot.is_vacant() || fsm::is_terminal(slot.state) {
                continue;
            }
            match slot.state {
                SlotState::Backoff => {
                    let (key, at) = (slot.key(index), slot.tool_started_ms.max(self.state.now));
                    self.arm(TimerKey::Backoff { key }, at);
                }
                SlotState::Ready if slot.has(flag::WARM) => {
                    let key = slot.key(index);
                    self.timer(TimerKey::WarmExpired { key })?;
                }
                state if fsm::in_flight(state) => {
                    let lost = slot.lost(attempts);
                    self.orphan(index, state, limit, lost)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// `lost` is what the tries of the turn can have cost beyond the reservation of its step.
    fn orphan(
        &mut self,
        index: u32,
        state: SlotState,
        limit: u8,
        lost: u64,
    ) -> Result<(), ReducerError> {
        let model = matches!(state, SlotState::Leased | SlotState::Generating);
        let slot = &mut self.state.slots[index as usize];
        slot.turn = slot.turn.wrapping_add(1);
        if let Some(stopped) = slot.stopping() {
            slot.waste(lost, 0);
            self.close_open_steps(index, (ErrorClass::Cancelled, "swarm.interrupted"));
            return self.end_stopped(index, stopped);
        }
        slot.attempt = slot.attempt.saturating_add(1);
        slot.set(flag::DIED, true);
        let (attempt, step) = (slot.attempt, slot.step_id);
        let reserved = (slot.reserved_spend, u64::from(slot.reserved_tokens));
        let step = if model {
            step
        } else {
            self.tool_row(index, state).step
        };
        if model {
            // Whether the request was sent is unknown, so its reservation counts as spent.
            let slot = &mut self.state.slots[index as usize];
            let (mut lost, mut tokens) = (lost, 0);
            if attempt >= limit {
                // No later end of the step pays for the turns that failed before this one.
                lost = lost.saturating_add(std::mem::take(&mut slot.wasted_spend));
                tokens = u64::from(std::mem::take(&mut slot.wasted_tokens));
            }
            (slot.reserved_spend, slot.reserved_tokens) = (0, 0);
            let used = (reserved.0.saturating_add(lost), reserved.1 + tokens);
            slot.spend_used += used.0;
            slot.tokens_used += used.1;
            self.state.budget.settle(reserved, used);
            self.record(Record::ChargeStep { step, lost, tokens });
        }
        if attempt >= limit {
            self.record(Record::QuarantineStep { step });
            self.state.slots[index as usize].set(flag::STEP_OPEN, false);
            return self.quarantine(index);
        }
        let slot = &mut self.state.slots[index as usize];
        if !slot.has(flag::SUSPECT) {
            slot.set(flag::SUSPECT, true);
            self.state.suspects += 1;
        }
        if !model {
            self.state.slots[index as usize].set_origin(state);
        }
        // This process died and not the server, so there is nothing to wait for. Suspects run one
        // at a time anyway (CP-122).
        self.retry_after(index, 1)
    }
}

const ZERO: ContentHash = ContentHash([0; 32]);

/// What a complete turn hands to the epoch.
struct Done {
    result: AppliedResult,
    claim: u32,
    card: Option<CardFact>,
    receipt: ContentHash,
    /// A limit of the agent was reached (T-16).
    limit: bool,
}

impl Done {
    const fn of(result: AppliedResult) -> Self {
        Self {
            result,
            claim: NONE,
            card: None,
            receipt: ZERO,
            limit: false,
        }
    }
}

const fn tool_index(stage: SlotState) -> usize {
    match stage {
        SlotState::AwaitSql => 0,
        SlotState::AwaitTransform => 1,
        _ => 2,
    }
}

pub(crate) fn set_focus(slot: &mut super::arena::AgentSlot, focus: Focus) {
    slot.seed_entity = u32::from(focus.entity);
    slot.seed_measure = u32::from(focus.measure);
    slot.seed_family = focus.family;
}

/// Hash over the message list, one message at a time. Hydration checks it (section 2.3).
#[must_use]
pub(crate) fn chain(head: ContentHash, message: ContentHash) -> ContentHash {
    ContentHash::of_parts("localrsi.transcript.v1", &[&head.0, &message.0])
}

#[must_use]
pub(crate) fn agent_id(run: localrsi_types::id::RunId, role: AgentRole, ordinal: u32) -> AgentId {
    let role = match role {
        AgentRole::Scout => "scout",
        AgentRole::Skeptic => "skeptic",
    };
    AgentId::derive(&[&run.0, role.as_bytes(), &ordinal.to_le_bytes()])
}

impl SwarmState {
    /// Section 3.5, without the warm mark.
    pub(crate) fn base_class(&self, index: u32) -> u8 {
        let slot = &self.slots[index as usize];
        if slot.is_skeptic() {
            class::SKEPTIC
        } else if slot.rung > 0 || self.hot_islands & (1 << (slot.island % 16)) != 0 {
            class::HIGH_UCB
        } else if slot.parents[0] != NONE {
            class::SCOUT
        } else {
            class::BREADTH
        }
    }

    /// What the next grant would reserve, for the check against the budget (CP-128).
    pub(crate) fn reservation(&self, index: u32) -> (u64, u64) {
        let slot = &self.slots[index as usize];
        if slot.has(flag::STEP_OPEN) && !slot.has(flag::DIED) {
            return (0, 0);
        }
        let output = u64::from(self.max_output(slot.backend));
        let prompt = u64::from(slot.prompt_tokens);
        let price = self
            .header
            .routes
            .get(usize::from(slot.backend))
            .map_or(0, |route| route.price(prompt, output));
        (price, prompt + output)
    }
}
