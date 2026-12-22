//! Who takes turns in the next epoch (spec `08`, section 5.2), and what a new agent starts with.

use localrsi_types::swarm::BanditKind;

use super::{
    archetype::{TOP_P_MILLI, temperature},
    bandit::{self, Choice, IslandArm},
    blackboard::{BYTES_PER_AGENT, CARDS_PER_AGENT, CardFact, FIRST_CARDS, Selection},
    island::{Focus, UNNAMED},
    migration::Diversity,
    parents,
    route::{self as routes, Context, RouteArm},
};
use crate::core::{
    arena::{NONE, SlotState, flag},
    epoch::{effective_shares, merit_of},
    event::{CloseInputs, ReducerError},
    fsm::{self, Trigger},
    note::{Known, Note},
    reducer::{Reduce, set_focus},
};

/// CP-41.
const CROWDED: u16 = 8;
/// Tokens of the shared prompt levels, until the backend reports the real number.
const SHARED_TOKENS: u32 = 7_300;

/// Moves agents from `Parked` to `Ready`.
pub(crate) fn allot(reduce: &mut Reduce<'_>, inputs: &CloseInputs) -> Result<(), ReducerError> {
    let state = &*reduce.state;
    let mut places = inputs.active_target.saturating_sub(state.staying());
    let epoch = state.epoch;
    let open = |island: u8| {
        inputs.islands_held & (1 << island) == 0
            && !state.islands[usize::from(island)].is_muted(epoch + 1)
    };

    // 1. Skeptics, the strongest candidate first.
    let active = state.slots.iter().filter(|slot| {
        slot.is_skeptic()
            && !slot.is_vacant()
            && fsm::is_active(slot.state)
            && !slot.has(flag::STOPPING)
    });
    let room = inputs.skeptic_places.saturating_sub(active.count() as u32);
    let mut skeptics: Vec<_> = parked(state, |slot| {
        slot.is_skeptic() && inputs.islands_held & (1 << slot.island) == 0
    })
    .map(|index| {
        let slot = &state.slots[index as usize];
        let evidence = state
            .hyps
            .get(slot.parents[0])
            .map_or(0, |row| row.evidence);
        (
            std::cmp::Reverse(evidence),
            slot.target,
            slot.rng_stream,
            index,
        )
    })
    .collect();
    skeptics.sort_unstable();
    skeptics.truncate(room.min(places) as usize);

    // 2. Promoted agents, up to three quarters of the rest.
    let mut promoted: Vec<_> = parked(state, |slot| {
        !slot.is_skeptic() && slot.rung > 0 && open(slot.island)
    })
    .map(|index| {
        (
            std::cmp::Reverse(merit_of(state, index)),
            state.slots[index as usize].agent_id,
            index,
        )
    })
    .collect();
    promoted.sort_unstable();
    let mut waiting: Vec<u32> = (0..state.islands.len() as u8)
        .map(|island| {
            let entries = state.islands[usize::from(island)].parked.iter();
            let fresh = entries
                .filter(|(_, slot)| state.slots[*slot as usize].rung == 0)
                .count();
            if open(island) { fresh as u32 } else { 0 }
        })
        .collect();

    for (_, _, _, index) in &skeptics {
        start(reduce, *index)?;
    }
    places -= skeptics.len() as u32;
    let mut deep = promoted.into_iter().map(|entry| entry.2);
    for index in deep.by_ref().take((places * 3 / 4) as usize) {
        start(reduce, index)?;
        places -= 1;
    }

    // 3. New agents, chosen by the island bandit.
    let state = &mut *reduce.state;
    let mut arms: Vec<IslandArm> = state.islands.iter().map(|island| island.arm).collect();
    let mut choice = Choice {
        kind: state.header.policy.bandit,
        seed: state.header.seed,
        epoch,
        rung_turns: u32::from(state.rung_ends[0]),
        waiting: &mut waiting,
    };
    let given = bandit::choose(&mut arms, places, &mut choice);
    if state.header.policy.bandit != BanditKind::Equal {
        bandit::update_shares(&mut arms, &given);
    }
    for (island, arm) in state.islands.iter_mut().zip(arms) {
        island.arm = arm;
    }
    effective_shares(state, epoch + 1);
    for island in &given {
        let parked = &reduce.state.islands[usize::from(*island)].parked;
        // CP-61: by ordinal.
        let next = parked
            .iter()
            .find(|(_, slot)| reduce.state.slots[*slot as usize].rung == 0);
        let Some(index) = next.map(|entry| entry.1) else {
            continue;
        };
        if !reduce.state.slots[index as usize].has(flag::STARTED) {
            begin(reduce, index)?;
        }
        start(reduce, index)?;
        places -= 1;
    }

    // 4. Whatever is left goes to promoted agents again.
    for index in deep.take(places as usize) {
        start(reduce, index)?;
    }
    Ok(())
}

fn parked<'a>(
    state: &'a crate::core::state::SwarmState,
    wanted: impl Fn(&crate::core::arena::AgentSlot) -> bool + 'a,
) -> impl Iterator<Item = u32> + 'a {
    let slots = state.slots.iter().enumerate();
    slots
        .filter(move |(_, slot)| {
            !slot.is_vacant() && slot.state == SlotState::Parked && wanted(slot)
        })
        .map(|(index, _)| index as u32)
}

/// T-02.
fn start(reduce: &mut Reduce<'_>, index: u32) -> Result<(), ReducerError> {
    let state = &mut *reduce.state;
    let slot = &state.slots[index as usize];
    let entry = (slot.rng_stream, index);
    state.islands[usize::from(slot.island)]
        .parked
        .remove(&entry);
    reduce.go(index, Trigger::Allot)?;
    reduce.enqueue(index, true);
    Ok(())
}

/// First allotment of a Scout: focus, parents, cards, route and the opening message.
fn begin(reduce: &mut Reduce<'_>, index: u32) -> Result<(), ReducerError> {
    let state = &mut *reduce.state;
    let slot = &state.slots[index as usize];
    let (island, stream, archetype) = (slot.island, slot.rng_stream, slot.archetype);
    let focus = next_focus(state, island);
    let collapsing = state.guard.level == Diversity::Collapsing;
    let key = (state.header.seed, state.epoch, stream);
    let draw = parents::draw(
        &mut state.archive,
        &state.hyps,
        &state.header.space,
        island,
        collapsing,
        key,
    );
    let slot = &mut state.slots[index as usize];
    set_focus(slot, focus);
    let mut rows = draw
        .parent
        .into_iter()
        .chain(draw.inspirations.iter().copied());
    for parent in &mut slot.parents {
        *parent = rows.next().unwrap_or(NONE);
    }
    slot.set(flag::STARTED, true);
    // Ordinals are dealt out island by island, so this is the agent's place on its island.
    let place = stream / state.islands.len().max(1) as u32;
    profile(reduce, index, place);
    route(reduce, index, None);
    let cards = cards(reduce, index);
    let known = |row: &u32| reduce.state.hyps.get(*row).map(Known::of);
    let note = Note::Opening {
        archetype,
        focus,
        operator: draw.operator,
        parent: draw.parent.as_ref().and_then(known),
        inspirations: draw.inspirations.iter().filter_map(known).collect(),
        cards,
    };
    reduce.agent_row(index);
    reduce.note(index, note)
}

/// CP-40 and CP-41: the next focus of the island that is not crowded yet.
fn next_focus(state: &mut crate::core::state::SwarmState, island: u8) -> Focus {
    let foci = &state.header.space.islands[usize::from(island)].foci;
    let entry = &mut state.islands[usize::from(island)];
    if foci.is_empty() {
        return Focus {
            entity: UNNAMED,
            measure: UNNAMED,
            family: 0,
        };
    }
    let at = |cursor: u32| foci[cursor as usize % foci.len()];
    for step in 0..foci.len() as u32 {
        let focus = at(entry.cursor.wrapping_add(step));
        let known = state
            .area_counts
            .get(&(focus.entity, focus.measure, focus.family))
            .copied();
        if known.unwrap_or(0) < CROWDED {
            entry.cursor = entry.cursor.wrapping_add(step + 1);
            return focus;
        }
    }
    let focus = at(entry.cursor);
    entry.cursor = entry.cursor.wrapping_add(1);
    focus
}

/// CP-42.
pub(crate) fn profile(reduce: &mut Reduce<'_>, index: u32, place: u32) {
    let collapsing = reduce.state.guard.level == Diversity::Collapsing;
    let slot = &mut reduce.state.slots[index as usize];
    slot.temperature_milli = temperature(slot.archetype, place, collapsing);
    slot.top_p_milli = TOP_P_MILLI;
    if slot.prompt_tokens < SHARED_TOKENS {
        slot.prompt_tokens += SHARED_TOKENS;
    }
}

/// CP-62: chosen when an agent enters a rung.
pub(crate) fn route(reduce: &mut Reduce<'_>, index: u32, avoid: Option<u8>) {
    let state = &mut *reduce.state;
    let slot = &state.slots[index as usize];
    let context = match (slot.is_skeptic(), slot.rung) {
        (true, _) => Context::Falsify,
        (false, 0) => Context::Breadth,
        (false, _) => Context::Depth,
    };
    let mask = |allowed: &dyn Fn(usize) -> bool| {
        (0..state.routes.len())
            .filter(|route| allowed(*route))
            .fold(0u8, |mask, route| mask | 1 << route)
    };
    let falsify = |route: usize| context != Context::Falsify || state.header.routes[route].falsify;
    let closed =
        |route: usize| state.routes[route].breaker.admits() && !state.routes[route].removed;
    let candidates = [
        mask(&|route| falsify(route) && closed(route)),
        mask(&|route| closed(route)),
        mask(&|route| !state.routes[route].removed),
        1,
    ];
    let allowed = candidates.into_iter().find(|mask| *mask != 0).unwrap_or(1);
    let mut arms: Vec<RouteArm> = state
        .routes
        .iter()
        .map(|route| route.arms[context as usize])
        .collect();
    let chosen = routes::choose(&mut arms, allowed, avoid);
    for (route, arm) in state.routes.iter_mut().zip(arms) {
        route.arms[context as usize] = arm;
    }
    if chosen != state.slots[index as usize].backend || state.slots[index as usize].prefix == [0; 4]
    {
        reduce.bind_route(index, chosen);
    }
}

/// CP-52: cards that the agent has not seen, within what is left of its budget.
pub(crate) fn cards(reduce: &mut Reduce<'_>, index: u32) -> Vec<CardFact> {
    let state = &mut *reduce.state;
    let slot = &state.slots[index as usize];
    let seen = slot.cards.iter().filter(|card| **card != 0).count();
    let count = if seen == 0 && slot.rung == 0 {
        FIRST_CARDS
    } else {
        CARDS_PER_AGENT - seen
    };
    let focus = Focus {
        entity: slot.seed_entity.min(u32::from(UNNAMED)) as u16,
        measure: slot.seed_measure.min(u32::from(UNNAMED)) as u16,
        family: slot.seed_family,
    };
    let request = Selection {
        count,
        bytes: BYTES_PER_AGENT.saturating_sub(usize::from(slot.board_tokens)),
        seen: &slot.cards[..seen],
        withhold_verified: state.guard.level == Diversity::Collapsing,
    };
    let (chosen, bytes) = state
        .board
        .select(&state.header.space, focus, state.epoch, &request);
    let slot = &mut state.slots[index as usize];
    slot.board_tokens = slot.board_tokens.saturating_add(bytes as u16);
    for (place, (serial, _)) in chosen.iter().enumerate() {
        slot.cards[seen + place] = *serial;
    }
    chosen.into_iter().map(|(_, fact)| fact).collect()
}
