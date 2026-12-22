//! Closing an epoch (spec `08`, section 2.6). The only place that steers the search (CP-17).
//!
//! Turns are folded in the order of their `StepId`, so the result does not depend on which agent
//! was faster.

use localrsi_types::{
    control::BreakerState,
    id::ContentHash,
    swarm::{HypothesisStatus, RunPhase, StopReason},
    verify::CheckId,
};

use super::{
    arena::{Archetype, NONE, SlotState, flag},
    event::{Action, CloseInputs, CloseTrigger, EpochSummary, Record, ReducerError},
    fsm::{self, Trigger as T},
    hash,
    hyps::mark,
    note::Note,
    reducer::{REROUTE_MS, Reduce, agent_id, invalid},
    state::{Applied, AppliedResult, Ended, MAX_SKEPTICS, Mutant, SwarmState},
};
use crate::{
    runtime::memory::MB,
    search::{
        allot,
        bandit::{self, CLAWBACK, reward},
        blackboard::{Card, CardFact, CardPartition, Inserted},
        migration,
        novelty::NEAR_TIGHT,
        route::Context,
        rung::{Entry, Fate, INVALID_LIMIT, Reach, Record as Merits, merit},
    },
};

/// An epoch lasts at most this long once a turn was applied.
const LONGEST_MS: i64 = 60_000;
/// CP-50.
const STALL_AFTER: u16 = 6;
/// Unsupported hypotheses of one area that make a card.
const NULLS: u16 = 5;
/// Replacements per candidate (CP-75).
const MAX_FAILED: u8 = 2;
/// Claims that must have been audited before their success rate means anything (CP-51).
const MIN_AUDITED: u32 = 10;
/// Epochs after which islands exchange elites even if one is still empty.
const FIRST_MIGRATION: u32 = 8;
/// Two falsifiers per Skeptic, as indexes into `FalsifierKind::ALL` (CP-72).
const FOCUS: [[u8; 2]; 3] = [[0, 2], [1, 4], [3, 1]];
const COOL_MS: i64 = 60_000;
/// Empty epochs that may close in a row while every waiting agent is on a muted island.
const LONGEST_MUTE: u32 = 64;

/// Whether the open epoch has to close now, and why.
#[must_use]
pub(crate) fn due(state: &SwarmState) -> Option<CloseTrigger> {
    if !state.searching() {
        return None;
    }
    if state.boundary.is_some() {
        return state.boundary;
    }
    let applied = state.applied.len() as u32;
    if applied >= (4 * state.lane_limit()).max(32) {
        return Some(CloseTrigger::Turns);
    }
    if applied > 0 && state.now - state.epoch_since >= LONGEST_MS {
        return Some(CloseTrigger::Time);
    }
    let waiting = applied > 0 || !state.ended.is_empty() || (state.live() > 0 && !state.stuck);
    (state.active() == 0 && waiting && !state.draining).then_some(CloseTrigger::Idle)
}

/// The machine's part of a close (CP-19a).
#[must_use]
pub(crate) fn inputs(state: &SwarmState) -> CloseInputs {
    let lanes = state.lane_limit();
    let active = state.active();
    let active_target = if state.governor.closes_admission() {
        active
    } else {
        let kept = state
            .slots
            .iter()
            .filter(|slot| !slot.is_vacant() && fsm::is_active(slot.state) && slot.kv_tokens > 0);
        let (count, tokens) = kept.fold((0u64, 0u64), |(n, sum), slot| {
            (n + 1, sum + u64::from(slot.kv_tokens))
        });
        let mean = tokens.checked_div(count).unwrap_or(0).max(1_024);
        let fits: u64 = state.routes.iter().map(|route| route.kv.c_hat / mean).sum();
        fits.clamp(u64::from(2 * lanes), u64::from(8 * lanes)) as u32
    };
    let mut routes_up = 0;
    for (index, route) in state.routes.iter().enumerate() {
        let down = route.breaker.state != BreakerState::Closed
            && state.now - route.breaker.open_since >= REROUTE_MS;
        if !route.removed && !down {
            routes_up |= 1 << index;
        }
    }
    let mut islands_held = 0;
    if state.governor.is_waiting_for_quiet() && state.governor.governed >= MB {
        let mut order: Vec<usize> = (0..state.islands.len()).collect();
        order.sort_by_key(|island| (std::cmp::Reverse(state.islands[*island].arm.share), *island));
        for island in order.into_iter().skip(2) {
            islands_held |= 1 << island;
        }
    }
    CloseInputs {
        active_target,
        routes_up,
        islands_held,
        slots_free: (state.free.len() + state.ended.len()) as u32,
        skeptic_places: 2 * lanes.div_ceil(2),
        ending: state.budget.is_ending(),
    }
}

#[derive(Default)]
struct Fold {
    /// Rows that entered the table with this epoch, in fold order.
    fresh: Vec<u32>,
    /// Turns and rewards per island.
    islands: Vec<(u32, i64)>,
    /// Turns, rewards and cost per `(route, context)`.
    routes: Vec<[(u32, i64, u64); 3]>,
    /// Elites refuted in this epoch.
    refuted: Vec<u32>,
    cards: Vec<(CardFact, ContentHash, u8, u32)>,
}

pub(crate) fn close(
    reduce: &mut Reduce<'_>,
    epoch: u32,
    trigger: CloseTrigger,
    inputs: &CloseInputs,
) -> Result<(), ReducerError> {
    if epoch != reduce.state.epoch || !reduce.state.searching() {
        return Err(invalid("only the open epoch of a running search can close"));
    }
    reduce.state.boundary = None;
    let mut turns = std::mem::take(&mut reduce.state.applied);
    if reduce.state.mutated(Mutant::ArrivalOrder) {
        turns.sort_by_key(|turn| turn.arrival);
    } else {
        turns.sort_by_key(|turn| turn.step);
    }
    let mut ended = std::mem::take(&mut reduce.state.ended);
    ended.sort_unstable();

    let mut fold = Fold {
        islands: vec![(0, 0); reduce.state.islands.len()],
        routes: vec![[(0, 0, 0); 3]; reduce.state.routes.len()],
        ..Fold::default()
    };
    claims(reduce, &mut fold, &turns, epoch);
    checks(reduce, &mut fold, &turns);
    skeptics_done(reduce, &mut fold, &ended);
    offers(reduce, &mut fold, &turns, epoch);
    rewards(reduce, &fold);
    invalidate(reduce, &fold.refuted)?;
    hard_stops(reduce)?;
    rungs(reduce, inputs.ending)?;
    blackboard(reduce, &fold, &turns, epoch)?;
    publish(reduce, &fold.fresh);
    migrate(reduce, turns.len() as u32, epoch);
    vacate(reduce, &ended);
    machine(reduce, inputs, epoch)?;
    if !inputs.ending || reduce.state.phase == RunPhase::Challenge || reduce.state.live_skeptics > 0
    {
        challenge(reduce, inputs.slots_free)?;
    }
    allot::allot(reduce, inputs)?;

    let state = &mut *reduce.state;
    // Empty epochs may pass quickly until an island is not muted any more.
    let unmutes = state.islands.iter().any(|island| {
        !island.parked.is_empty()
            && island.is_muted(epoch + 1)
            && island.muted_until - epoch <= LONGEST_MUTE
    });
    state.stuck =
        state.active() == 0 && state.applied.is_empty() && state.ended.is_empty() && !unmutes;
    state.epoch += 1;
    state.epoch_since = state.now;
    let search_hash = hash::search_hash(state);
    let summary = EpochSummary {
        epoch,
        lsn: state.lsn,
        trigger,
        turns: turns.len() as u32,
        inputs: *inputs,
        state_hash: hash::state_hash(state, search_hash),
        search_hash,
    };
    reduce.record(Record::Epoch(Box::new(summary)));
    reduce.act(Action::Checkpoint);
    Ok(())
}

// ---------------------------------------------------------------- steps 1 to 4

/// Steps 1 and 2: new rows and the verdict of their own battery.
fn claims(reduce: &mut Reduce<'_>, fold: &mut Fold, turns: &[Applied], epoch: u32) {
    for turn in turns.iter().filter(|turn| turn.claim != NONE) {
        let parent = reduce.state.slots[turn.slot as usize].parents[0];
        let state = &mut *reduce.state;
        let Some(row) = state.hyps.get_mut(turn.claim) else {
            continue;
        };
        let first = row.epoch == 0;
        // The first measurement failed, and another agent's has succeeded since.
        let late = row.status == HypothesisStatus::Abandoned && row.has(mark::TESTED);
        if first {
            // The smallest StepId is the author.
            (row.epoch, row.author, row.island, row.route) =
                (epoch, turn.stream, turn.island, turn.route);
            row.parent = parent;
        }
        let row = *row;
        let cluster = state.header.space.cluster(row.entity);
        state.guard.add(epoch, cluster, row.method.family());
        if first {
            let slot = &mut state.slots[turn.slot as usize];
            slot.hypotheses = slot.hypotheses.saturating_add(1);
            fold.fresh.push(turn.claim);
        } else if !late {
            continue;
        } else if !fold.fresh.contains(&turn.claim) {
            fold.fresh.push(turn.claim);
        }
        if !row.has(mark::TESTED) {
            reduce.set_status(turn.claim, HypothesisStatus::Abandoned);
        } else if !row.has(mark::SUPPORTED) {
            reduce.set_status(turn.claim, HypothesisStatus::Unsupported);
            let area = (row.entity, row.measure, row.method.family());
            let nulls = reduce.state.null_areas.entry(area).or_default();
            *nulls = nulls.saturating_add(1);
            if *nulls == NULLS {
                let (entity, measure, family) = area;
                let fact = CardFact::NullArea {
                    entity,
                    measure,
                    family,
                    tests: NULLS,
                };
                fold.cards
                    .push((fact, turn.receipt, turn.island, turn.stream));
            }
        } else if let Some(check) = rejection(turns, turn.claim) {
            reduce.refute(turn.claim, check);
        } else {
            reduce.state.counters.candidates += 1;
            reduce.set_status(turn.claim, HypothesisStatus::Candidate);
            if let Some(row) = reduce
                .state
                .hyps
                .get_mut(turn.claim)
                .filter(|row| !row.has(mark::PASSED))
            {
                row.marks |= mark::UNRESOLVED;
            }
        }
    }
}

fn rejection(turns: &[Applied], claim: u32) -> Option<CheckId> {
    turns
        .iter()
        .filter(|turn| turn.claim == claim)
        .find_map(|turn| match turn.result {
            AppliedResult::Tested { rejected } => rejected,
            _ => None,
        })
}

/// Step 2: checks that Skeptics proposed. Only a battery that confirms one refutes (CP-74).
fn checks(reduce: &mut Reduce<'_>, fold: &mut Fold, turns: &[Applied]) {
    for turn in turns {
        let AppliedResult::Checked {
            confirmed: Some(check),
        } = turn.result
        else {
            continue;
        };
        fold.routes[usize::from(turn.route)][Context::Falsify as usize].1 += crate::core::fx::ONE;
        let target = reduce.state.slots[turn.slot as usize].target;
        let Some(row) = reduce.state.hyps.find(target) else {
            continue;
        };
        let Some(entry) = reduce
            .state
            .hyps
            .get(row)
            .filter(|row| row.is_open())
            .copied()
        else {
            continue;
        };
        reduce.refute(row, check);
        if entry.status == HypothesisStatus::Survived {
            reduce.state.counters.survived -= 1;
        }
        fold.refuted.push(row);
        fold.islands[usize::from(entry.island)].1 -= CLAWBACK;
        let state = &mut *reduce.state;
        for (key, successor) in state.archive.vacate(&state.hyps, row) {
            reduce.record(Record::Vacate {
                key,
                elite: entry.id,
            });
            if let Some(next) = successor {
                record_elite(reduce, key, next);
            }
        }
    }
}

fn record_elite(reduce: &mut Reduce<'_>, key: u64, row: u32) {
    let score = reduce.state.archive.get(key).map_or(0, |cell| cell.score);
    if let Some(elite) = reduce.state.hyps.get(row).map(|row| row.id) {
        reduce.record(Record::Elite { key, elite, score });
    }
}

/// CP-73 and CP-75: what the Skeptics that ended say about their candidates.
fn skeptics_done(reduce: &mut Reduce<'_>, fold: &mut Fold, ended: &[Ended]) {
    let wanted = reduce.state.header.skeptics_per_candidate;
    for ended in ended {
        let slot = &reduce.state.slots[ended.slot as usize];
        if !slot.is_skeptic() {
            continue;
        }
        let (target, island, stream) = (slot.target, slot.island, slot.rng_stream);
        let done = match (slot.state, fsm::stop_reason(slot.stop)) {
            (SlotState::Finished, _) | (SlotState::BudgetExhausted, None) => true,
            (SlotState::Failed | SlotState::Quarantined, _)
            | (
                _,
                Some(StopReason::InvalidActions | StopReason::Security | StopReason::NoveltyStall),
            ) => false,
            // Stopped together with the run or with its candidate.
            _ => continue,
        };
        let Some(index) = reduce.state.hyps.find(target) else {
            continue;
        };
        let Some(row) = reduce.state.hyps.get_mut(index) else {
            continue;
        };
        if done {
            row.skeptics_done = row.skeptics_done.saturating_add(1);
        } else {
            row.skeptics_failed = row.skeptics_failed.saturating_add(1);
        }
        let row = *row;
        if row.status != HypothesisStatus::Candidate {
            continue;
        }
        if row.skeptics_done >= wanted {
            survive(reduce, fold, index, island, stream);
        } else if row.skeptics_failed > MAX_FAILED
            && let Some(row) = reduce.state.hyps.get_mut(index)
        {
            row.marks |= mark::UNRESOLVED;
        }
    }
}

fn survive(reduce: &mut Reduce<'_>, fold: &mut Fold, index: u32, island: u8, stream: u32) {
    let Some(row) = reduce.state.hyps.get(index).copied() else {
        return;
    };
    reduce.set_status(index, HypothesisStatus::Survived);
    reduce.state.counters.survived += 1;
    let fact = CardFact::Verified {
        hypothesis: row.id,
        entity: row.entity,
        measure: row.measure,
        effect_band: row.band,
        direction: row.direction(),
    };
    // The store finds the receipt of the test by the hypothesis.
    fold.cards
        .push((fact, ContentHash([0; 32]), island, stream));
}

/// Steps 3 and 4: the archive and what each turn earned.
fn offers(reduce: &mut Reduce<'_>, fold: &mut Fold, turns: &[Applied], epoch: u32) {
    let mut credited: Vec<u32> = Vec::new();
    for turn in turns {
        let state = &mut *reduce.state;
        let fresh = fold.fresh.contains(&turn.claim) && !credited.contains(&turn.claim);
        let row = state.hyps.get(turn.claim).copied();
        let row = row.filter(|row| {
            fresh && row.status == HypothesisStatus::Candidate && row.has(mark::PASSED)
        });
        let mut earned = 0;
        state.counters.audited += u32::from(turn.audited);
        if let Some(row) = row {
            credited.push(turn.claim);
            let offer =
                state
                    .archive
                    .offer(&state.hyps, &state.header.space, turn.island, turn.claim);
            earned = reward(true, offer.opened, offer.gain);
            state.counters.audited_admitted += u32::from(turn.audited && offer.won);
            let slot = &mut state.slots[turn.slot as usize];
            slot.cells_filled = slot.cells_filled.saturating_add(u8::from(offer.opened));
            if slot.best_hypothesis == NONE || i32::from(row.evidence) > slot.best_evidence {
                (slot.best_hypothesis, slot.best_evidence) = (turn.claim, i32::from(row.evidence));
            }
            if offer.won {
                if state.header.policy.eager_skeptics {
                    raise(state, turn.claim);
                }
                if let Some((key, elite)) = offer.evicted
                    && let Some(elite) = state.hyps.get(elite).map(|row| row.id)
                {
                    reduce.record(Record::Vacate { key, elite });
                }
                record_elite(
                    reduce,
                    crate::search::archive::cell_key(turn.island, &row),
                    turn.claim,
                );
            }
        }
        let context = usize::from(turn.context);
        if context != Context::Falsify as usize {
            fold.islands[usize::from(turn.island)].0 += 1;
            fold.islands[usize::from(turn.island)].1 += earned;
        }
        let route = &mut fold.routes[usize::from(turn.route)][context];
        *route = (
            route.0 + 1,
            route.1 + earned,
            route.2 + u64::from(turn.cost),
        );
    }
    let state = &mut *reduce.state;
    let counters = &state.counters;
    let useful =
        counters.audited >= MIN_AUDITED && counters.audited_admitted * 10 > counters.audited;
    if state.tight_since == u32::MAX && useful {
        const { assert!(NEAR_TIGHT < crate::search::novelty::NEAR) };
        state.tight_since = epoch;
    }
}

/// Puts a candidate on the list of those that get Skeptics.
fn raise(state: &mut SwarmState, row: u32) {
    if let Some(entry) = state
        .hyps
        .get_mut(row)
        .filter(|row| !row.has(mark::CHALLENGED))
    {
        entry.marks |= mark::CHALLENGED;
        state.challenges.push(row);
    }
}

fn rewards(reduce: &mut Reduce<'_>, fold: &Fold) {
    let state = &mut *reduce.state;
    for (island, (turns, reward)) in state.islands.iter_mut().zip(&fold.islands) {
        island.arm.arm.update(*turns, *reward);
    }
    for (route, contexts) in state.routes.iter_mut().zip(&fold.routes) {
        for (arm, (turns, reward, cost)) in route.arms.iter_mut().zip(contexts) {
            arm.update(*turns, *reward, *cost);
        }
    }
    let total: i64 = state
        .islands
        .iter()
        .map(|island| island.arm.arm.turns)
        .sum();
    let mut order: Vec<usize> = (0..state.islands.len()).collect();
    order.sort_by_key(|island| {
        (
            std::cmp::Reverse(state.islands[*island].arm.arm.index(total)),
            *island,
        )
    });
    state.hot_islands = order
        .into_iter()
        .take(2)
        .fold(0, |mask, island| mask | 1 << island);
}

// ---------------------------------------------------------------- stops, rungs

/// Section 3.7: the other Skeptics of a refuted candidate, and new Scouts that build on it alone.
fn invalidate(reduce: &mut Reduce<'_>, refuted: &[u32]) -> Result<(), ReducerError> {
    if refuted.is_empty() {
        return Ok(());
    }
    let targets: Vec<_> = refuted
        .iter()
        .filter_map(|row| reduce.state.hyps.get(*row))
        .map(|row| row.id)
        .collect();
    for index in 0..reduce.state.slots.len() as u32 {
        let slot = &reduce.state.slots[index as usize];
        let hit = if slot.is_skeptic() {
            targets.contains(&slot.target)
        } else {
            slot.rung == 0
                && slot.has(flag::STARTED)
                && refuted.contains(&slot.parents[0])
                && slot.parents[1] == NONE
        };
        if hit {
            reduce.stop_agent(index, StopReason::Invalidated)?;
        }
    }
    Ok(())
}

fn hard_stops(reduce: &mut Reduce<'_>) -> Result<(), ReducerError> {
    for index in 0..reduce.state.slots.len() as u32 {
        let slot = &reduce.state.slots[index as usize];
        let reason = if slot.has(flag::SECURITY) {
            StopReason::Security
        } else if slot.invalid_run >= INVALID_LIMIT {
            StopReason::InvalidActions
        } else if slot.novelty_rejects >= STALL_AFTER {
            StopReason::NoveltyStall
        } else {
            continue;
        };
        reduce.stop_agent(index, reason)?;
    }
    Ok(())
}

fn merits(state: &SwarmState, index: u32) -> i32 {
    let slot = &state.slots[index as usize];
    merit(Merits {
        best_evidence: slot.best_evidence.clamp(0, 64) as u8,
        cells: slot.cells_filled,
        hypotheses: slot.hypotheses,
        invalid: slot.invalid_total,
        repeats: slot.novelty_total,
    })
}

/// Step 5 (section 5.4).
fn rungs(reduce: &mut Reduce<'_>, ending: bool) -> Result<(), ReducerError> {
    if ending {
        // The last 15% of a budget belongs to Skeptics.
        for index in 0..reduce.state.slots.len() as u32 {
            let slot = &reduce.state.slots[index as usize];
            let waits = matches!(
                slot.state,
                SlotState::Parked | SlotState::AtRung | SlotState::Held
            );
            if waits && !slot.is_skeptic() {
                reduce.stop_agent(index, StopReason::RunBudget)?;
            }
        }
        return Ok(());
    }
    // Agents that can still arrive, `[rung][island]`, and those that have arrived.
    let mut coming = [[0usize; 16]; 2];
    for index in 0..reduce.state.slots.len() as u32 {
        let slot = &reduce.state.slots[index as usize];
        if slot.is_vacant() || slot.is_skeptic() || fsm::is_terminal(slot.state) || slot.rung > 1 {
            continue;
        }
        let (rung, island) = (usize::from(slot.rung), slot.island);
        if slot.state == SlotState::AtRung && !slot.has(flag::RANKED) {
            let entry = Entry {
                merit: merits(reduce.state, index),
                agent: slot.agent_id,
                slot: index,
                island,
                fate: Fate::Waiting,
            };
            reduce.state.slots[index as usize].set(flag::RANKED, true);
            reduce.state.rungs[rung].add(entry);
        } else if !slot.has(flag::RANKED) && !slot.has(flag::STOPPING) {
            coming[rung][usize::from(island)] += 1;
        }
    }
    let mut below = 0;
    for rung in 0..2usize {
        let mut reach = Reach::default();
        for entry in &reduce.state.rungs[rung].entries {
            reach.island[usize::from(entry.island)] += 1;
        }
        for (island, count) in coming[rung].iter().enumerate() {
            reach.island[island] += count;
        }
        reach.total = reach.island.iter().sum::<usize>() + below;
        if rung == 1 && below > 0 {
            // Whoever is still in rung 0 can be promoted on its own island.
            for (island, count) in coming[0].iter().enumerate() {
                reach.island[island] += (*count).min(below);
            }
        }
        let (up, out) = reduce.state.rungs[rung].decide(&reach);
        for index in up {
            promote(reduce, index)?;
        }
        for index in out {
            let slot = &mut reduce.state.slots[index as usize];
            slot.set(flag::RANKED, false);
            reduce.state.mark_stop(index, StopReason::RungPruned);
            let next = reduce.go(index, T::Prune)?;
            reduce.ended(index, next);
        }
        let open = coming[rung].iter().sum::<usize>() + reduce.state.rungs[rung].waiting();
        below = reduce.state.rungs[rung].promotable(&reach, open);
    }
    Ok(())
}

/// T-21. The agent parks until the allotment, which may be the one of this close.
fn promote(reduce: &mut Reduce<'_>, index: u32) -> Result<(), ReducerError> {
    reduce.go(index, T::Promote)?;
    let state = &mut *reduce.state;
    let slot = &mut state.slots[index as usize];
    state.live_scouts[usize::from(slot.rung)] -= 1;
    slot.rung += 1;
    state.live_scouts[usize::from(slot.rung)] += 1;
    slot.set(flag::RANKED, false);
    // CP-05: older results are shown as summaries from here on.
    slot.compacted_at = slot.transcript_len;
    let entry = (slot.rng_stream, index);
    state.islands[usize::from(slot.island)].parked.insert(entry);
    let rung = state.slots[index as usize].rung;
    let cards = allot::cards(reduce, index);
    reduce.note(index, Note::NextRung { rung, cards })?;
    allot::route(reduce, index, None);
    reduce.agent_row(index);
    Ok(())
}

// ---------------------------------------------------------------- steps 6 to 9

fn blackboard(
    reduce: &mut Reduce<'_>,
    fold: &Fold,
    turns: &[Applied],
    epoch: u32,
) -> Result<(), ReducerError> {
    if !reduce.state.header.policy.blackboard {
        return Ok(());
    }
    let mut cards = Vec::new();
    for turn in turns {
        if let Some(fact) = turn.card {
            cards.push((fact, turn.receipt, turn.island, turn.stream));
        }
        if let AppliedResult::Explored(Some((a, b, overlap_milli))) = turn.result {
            // One empty join can be a mistake in the query. Two agents saw it now.
            let pair = (a.min(b), a.max(b));
            let first = *reduce
                .state
                .dead_joins
                .entry(pair)
                .or_insert((turn.stream, overlap_milli));
            if first.0 != turn.stream {
                let fact = CardFact::DeadJoin {
                    from: pair.0,
                    to: pair.1,
                    overlap_milli: first.1,
                };
                cards.push((fact, turn.receipt, turn.island, turn.stream));
            }
        }
    }
    cards.extend(fold.cards.iter().copied());
    for (fact, receipt, island, agent) in cards {
        let card = Card::from_receipt(
            &reduce.state.witness(),
            fact,
            CardPartition::Discovery,
            receipt,
            island,
            epoch,
        )?;
        let (Inserted::New(card) | Inserted::Confirmed(card)) =
            reduce.state.board.insert(card, agent, epoch);
        reduce.record(Record::Card {
            card: Box::new(card),
        });
    }
    for card in reduce.state.board.evict(epoch) {
        reduce.record(Record::CardEvicted { card, epoch });
    }
    Ok(())
}

fn publish(reduce: &mut Reduce<'_>, fresh: &[u32]) {
    let state = &mut *reduce.state;
    for row in fresh {
        state.hyps.publish(*row);
        if let Some(row) = state.hyps.get(*row) {
            let count = state
                .area_counts
                .entry((row.entity, row.measure, row.method.family()))
                .or_default();
            *count = count.saturating_add(1);
        }
    }
}

/// Step 8 (section 4.5).
fn migrate(reduce: &mut Reduce<'_>, turns: u32, epoch: u32) {
    let state = &mut *reduce.state;
    let areas = state.header.space.areas();
    state.guard.close(epoch, areas);
    state.since_migration += turns;
    let islands = state.islands.len() as u8;
    let every_island = (0..islands).all(|island| !state.archive.island(island).is_empty());
    let due = state.since_migration
        >= state
            .header
            .migration_interval
            .saturating_mul(u32::from(islands));
    if !due || (!every_island && epoch <= FIRST_MIGRATION) {
        return;
    }
    let ordinal = state.counters.migrations;
    state.counters.migrations += 1;
    state.since_migration = 0;
    let links = migration::links(islands, state.header.seed, ordinal, &state.guard);
    let moves: Vec<_> = links
        .into_iter()
        .map(|(from, to)| {
            (
                from,
                to,
                migration::emigrants(&state.archive, &state.hyps, &state.guard, from, to),
            )
        })
        .filter(|(_, _, elites)| !elites.is_empty())
        .collect();
    for (from, to, elites) in moves {
        let mut moved = Vec::new();
        for row in elites {
            let state = &mut *reduce.state;
            let offer = state
                .archive
                .offer(&state.hyps, &state.header.space, to, row);
            let Some(entry) = state.hyps.get(row).copied().filter(|_| offer.won) else {
                continue;
            };
            if let Some((key, elite)) = offer.evicted
                && let Some(elite) = state.hyps.get(elite).map(|row| row.id)
            {
                reduce.record(Record::Vacate { key, elite });
            }
            record_elite(reduce, crate::search::archive::cell_key(to, &entry), row);
            moved.push(entry.id);
        }
        if !moved.is_empty() {
            reduce.record(Record::Migrated {
                from,
                to,
                elites: moved,
            });
        }
    }
}

/// Gives the slots of ended agents back. Their rows are on disk.
fn vacate(reduce: &mut Reduce<'_>, ended: &[Ended]) {
    for ended in ended {
        let slot = &mut reduce.state.slots[ended.slot as usize];
        let generation = slot.generation.wrapping_add(1);
        *slot = super::arena::AgentSlot::vacant();
        slot.generation = generation;
        reduce.state.free.push(ended.slot);
    }
}

/// Lanes that grow back, a new adapter, lost routes, muted and held islands.
fn machine(reduce: &mut Reduce<'_>, inputs: &CloseInputs, epoch: u32) -> Result<(), ReducerError> {
    let state = &mut *reduce.state;
    let now = state.now;
    for (index, route) in state.routes.iter_mut().enumerate() {
        if !route.troubled
            && route.lanes < route.ceiling
            && route.breaker.state == BreakerState::Closed
        {
            route.lanes += 1;
        }
        route.troubled = false;
        if let Some((version, adapter)) = route.adapter_next.take() {
            route.adapter_before = (route.adapter_version, route.adapter);
            (route.adapter_version, route.adapter) = (version, Some(adapter));
            route.drain_until = now + COOL_MS;
            tracing::debug!(route = index, version, "a new adapter is current");
        }
    }
    let host = &mut state.host;
    if host.lane_cap > 0 && host.calm_since > 0 && now - host.calm_since >= COOL_MS {
        host.lane_cap += 1;
        if host.lane_cap >= state.routes.iter().map(|route| route.lanes).sum() {
            (host.lane_cap, host.calm_since) = (0, 0);
        }
    }
    for island in &mut state.islands {
        if island.boosted_until <= epoch {
            island.boost_milli = 1_000;
        }
    }
    for index in 0..reduce.state.slots.len() as u32 {
        let slot = &reduce.state.slots[index as usize];
        if slot.is_vacant() || fsm::is_terminal(slot.state) {
            continue;
        }
        let (state, route) = (slot.state, slot.backend);
        let held = inputs.islands_held & (1 << slot.island) != 0;
        if inputs.routes_up & (1 << route) == 0
            && inputs.routes_up != 0
            && !fsm::in_flight(state)
            && slot.origin().is_none()
        {
            reroute(reduce, index);
        }
        match state {
            SlotState::Parked | SlotState::Ready => {
                if held {
                    hold(reduce, index)?;
                }
            }
            SlotState::Backoff if held && reduce.state.slots[index as usize].origin().is_none() => {
                hold(reduce, index)?
            }
            SlotState::Held if !held => {
                reduce.go(index, T::Release)?;
                let state = &mut *reduce.state;
                let slot = &state.slots[index as usize];
                if !slot.is_skeptic() {
                    state.islands[usize::from(slot.island)]
                        .parked
                        .insert((slot.rng_stream, index));
                }
            }
            _ if fsm::in_flight(state) => {
                let holding = held && !reduce.state.slots[index as usize].has(flag::STOPPING);
                if holding {
                    reduce.go(index, T::HoldInFlight)?;
                }
                reduce.state.slots[index as usize].set(flag::HOLDING, holding);
            }
            _ => {}
        }
    }
    Ok(())
}

fn hold(reduce: &mut Reduce<'_>, index: u32) -> Result<(), ReducerError> {
    reduce.leave_lists(index);
    reduce.go(index, T::Hold)?;
    // A timer that is still armed for it is stale now.
    let slot = &mut reduce.state.slots[index as usize];
    slot.turn = slot.turn.wrapping_add(1);
    slot.set(flag::WARM, false);
    reduce.clear_suspect(index);
    Ok(())
}

/// CP-126.
fn reroute(reduce: &mut Reduce<'_>, index: u32) {
    // The open step names the old route in its hash, so the turn starts over.
    reduce.close_open_steps(
        index,
        (
            localrsi_types::error::ErrorClass::Cancelled,
            "swarm.rerouted",
        ),
    );
    allot::route(reduce, index, None);
}

/// Step 9 (section 5.5).
fn challenge(reduce: &mut Reduce<'_>, slots_free: u32) -> Result<(), ReducerError> {
    let state = &mut *reduce.state;
    if state.phase == RunPhase::Challenge {
        for row in 0..state.hyps.rows.len() as u32 {
            let entry = &state.hyps.rows[row as usize];
            if entry.status == HypothesisStatus::Candidate && entry.has(mark::PASSED) {
                raise(state, row);
            }
        }
    }
    let hyps = &state.hyps;
    let open = |row: &u32| {
        hyps.get(*row).is_some_and(|row| {
            row.status == HypothesisStatus::Candidate && !row.has(mark::UNRESOLVED)
        })
    };
    state.challenges.retain(open);
    state.challenges.sort_by_key(|row| {
        hyps.get(*row)
            .map(|row| (std::cmp::Reverse(row.evidence), row.id))
    });
    let wanted = state.header.skeptics_per_candidate;
    let mut slots = slots_free.min(state.free.len() as u32);
    for row in state.challenges.clone() {
        let Some(entry) = reduce.state.hyps.get(row).copied() else {
            continue;
        };
        let needed = wanted
            .saturating_add(entry.skeptics_failed)
            .saturating_sub(entry.skeptics_made);
        for _ in 0..needed {
            if slots == 0 || reduce.state.live_skeptics >= MAX_SKEPTICS {
                return Ok(());
            }
            slots -= 1;
            create_skeptic(reduce, row)?;
        }
    }
    Ok(())
}

fn create_skeptic(reduce: &mut Reduce<'_>, row: u32) -> Result<(), ReducerError> {
    let state = &mut *reduce.state;
    let (Some(index), Some(entry)) = (state.free.pop(), state.hyps.get_mut(row)) else {
        return Err(invalid("a Skeptic needs a free slot and a candidate"));
    };
    let place = entry.skeptics_made;
    entry.skeptics_made = place.saturating_add(1);
    let entry = *entry;
    let ordinal = state.counters.skeptics;
    let agent = agent_id(
        state.header.run_id,
        localrsi_types::swarm::AgentRole::Skeptic,
        ordinal,
    );
    let stream = state.header.trajectories + ordinal;
    reduce.occupy(index, agent, Archetype::Skeptic, entry.island, stream);
    let slot = &mut reduce.state.slots[index as usize];
    slot.target = entry.id;
    slot.parents[0] = row;
    // CP-64: every other Skeptic avoids the model that made the claim.
    let avoid = (place % 2 == 0).then_some(entry.route);
    allot::profile(reduce, index, 0);
    allot::route(reduce, index, avoid);
    let focus = FOCUS[usize::from(place) % FOCUS.len()];
    reduce.agent_row(index);
    reduce.note(
        index,
        Note::Brief {
            hypothesis: entry.id,
            focus,
        },
    )?;
    reduce.state.slots[index as usize].set(flag::STARTED, true);
    Ok(())
}

/// Shares after boosts, for the lane scheduler.
pub(crate) fn effective_shares(state: &mut SwarmState, epoch: u32) {
    let mut arms: Vec<bandit::IslandArm> = state.islands.iter().map(|island| island.arm).collect();
    for (arm, island) in arms.iter_mut().zip(&state.islands) {
        if island.boosted_until > epoch {
            arm.share = arm.share / 1_000 * i64::from(island.boost_milli);
        }
    }
    bandit::normalize(&mut arms);
    for (island, arm) in state.islands.iter_mut().zip(&arms) {
        island.effective = arm.share;
    }
}

/// Merit of a promoted agent, for the order of the allotment.
pub(crate) fn merit_of(state: &SwarmState, index: u32) -> i32 {
    merits(state, index)
}
