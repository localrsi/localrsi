//! Deficit round-robin over `(class, island)` flows, with aging (spec `08`, sections 3.5, 3.6).

use super::affinity;
use crate::{
    core::{
        arena::{AgentSlot, NONE, SlotState, flag},
        event::TurnKey,
        fx::ONE,
        state::{Mutant, OpenRoutes, SwarmState},
    },
    search::island::MAX_ISLANDS,
};

pub(crate) const CLASSES: usize = 5;
pub(crate) const FLOWS: usize = CLASSES * MAX_ISLANDS;

pub(crate) mod class {
    pub(crate) const WARM: u8 = 0;
    pub(crate) const SKEPTIC: u8 = 1;
    pub(crate) const HIGH_UCB: u8 = 2;
    pub(crate) const SCOUT: u8 = 3;
    pub(crate) const BREADTH: u8 = 4;
}

const WEIGHTS: [i64; CLASSES] = [8, 6, 4, 2, 1];
const QUANTUM: i64 = 1_024;
/// Largest cost of one turn that the scheduler reckons with, in decode-token equivalents.
pub(crate) const MAX_COST: i64 = 16_384;
/// CP-35.
pub(crate) const AGE_MS: i64 = 120_000;

#[must_use]
pub(crate) const fn flow_of(class: u8, island: u8) -> usize {
    (class as usize % CLASSES) * MAX_ISLANDS + island as usize % MAX_ISLANDS
}

/// The part of the scheduler that a grant changes. Copied while a grant is planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ring {
    pub(crate) deficit: [i64; FLOWS],
    cursor: u8,
    /// Flows that got their quantum in this round.
    visited: u128,
    /// Flows that cannot afford their head in this round.
    finished: u128,
}

pub(crate) struct Flows {
    head: [u32; FLOWS],
    tail: [u32; FLOWS],
    pub(crate) len: [u32; FLOWS],
    pub(crate) ring: Ring,
}

impl Flows {
    pub(crate) const fn new() -> Self {
        Self {
            head: [NONE; FLOWS],
            tail: [NONE; FLOWS],
            len: [0; FLOWS],
            ring: Ring {
                deficit: [0; FLOWS],
                cursor: 0,
                visited: 0,
                finished: 0,
            },
        }
    }

    pub(crate) fn head(&self, flow: usize) -> u32 {
        self.head[flow]
    }

    /// Places a slot by seniority, so a change of class loses none (CP-24).
    pub(crate) fn enqueue(&mut self, slots: &mut [AgentSlot], slot: u32) {
        let (class, island, lsn) = {
            let entry = &slots[slot as usize];
            (entry.class, entry.island, entry.ready_lsn)
        };
        let flow = flow_of(class, island);
        let mut before = self.tail[flow];
        while before != NONE && slots[before as usize].ready_lsn > lsn {
            before = slots[before as usize].queue_prev;
        }
        let after = if before == NONE {
            self.head[flow]
        } else {
            slots[before as usize].queue_next
        };
        slots[slot as usize].queue_prev = before;
        slots[slot as usize].queue_next = after;
        match before {
            NONE => self.head[flow] = slot,
            before => slots[before as usize].queue_next = slot,
        }
        match after {
            NONE => self.tail[flow] = slot,
            after => slots[after as usize].queue_prev = slot,
        }
        self.len[flow] += 1;
    }

    pub(crate) fn dequeue(&mut self, slots: &mut [AgentSlot], slot: u32) {
        let (flow, prev, next) = {
            let entry = &mut slots[slot as usize];
            let links = (
                flow_of(entry.class, entry.island),
                entry.queue_prev,
                entry.queue_next,
            );
            (entry.queue_prev, entry.queue_next) = (NONE, NONE);
            links
        };
        match prev {
            NONE => self.head[flow] = next,
            prev => slots[prev as usize].queue_next = next,
        }
        match next {
            NONE => self.tail[flow] = prev,
            next => slots[next as usize].queue_prev = prev,
        }
        self.len[flow] = self.len[flow].saturating_sub(1);
        if self.len[flow] == 0 {
            self.ring.deficit[flow] = 0;
        }
    }

    pub(crate) fn ready(&self) -> u32 {
        self.len.iter().sum()
    }

    pub(crate) fn words(&self) -> impl Iterator<Item = u64> {
        let ring = &self.ring;
        let masks = [ring.visited, ring.finished]
            .into_iter()
            .flat_map(|mask| [mask as u64, (mask >> 64) as u64]);
        ring.deficit
            .iter()
            .map(|deficit| *deficit as u64)
            .chain(masks)
            .chain([u64::from(ring.cursor)])
    }
}

/// Quantum of a flow: `1024 * weight * m`, with `m = I * share`.
#[must_use]
pub(crate) fn quantum(state: &SwarmState, flow: usize) -> i64 {
    let (class, island) = (flow / MAX_ISLANDS, flow % MAX_ISLANDS);
    let share = state
        .islands
        .get(island)
        .map_or(ONE, |island| island.effective);
    let m = i128::from(share) * state.islands.len().max(1) as i128;
    // m is in [0.25, I], so the quantum is at least 256.
    ((i128::from(QUANTUM * WEIGHTS[class]) * m) >> 32).max(256) as i64
}

/// `uncached prompt / rho + max_tokens` (section 3.2).
#[must_use]
pub(crate) fn cost(state: &SwarmState, slot: &AgentSlot) -> i64 {
    let Some(route) = state.routes.get(usize::from(slot.backend)) else {
        return MAX_COST;
    };
    let cached = affinity::expected_cached(route, slot);
    let prompt = slot.prompt_tokens.max(cached);
    let uncached = u64::from(prompt - cached) / route.kv.rho();
    (uncached as i64 + i64::from(state.max_output(slot.backend))).min(MAX_COST)
}

/// A planned grant. `ring` is the scheduler's state after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) key: TurnKey,
    pub(crate) lane: u16,
    pub(crate) ring: Ring,
}

/// The next grant, or `None` when no lane, builder or eligible turn is free.
#[must_use]
pub(crate) fn plan(state: &SwarmState) -> Option<Plan> {
    if !state.may_grant() {
        return None;
    }
    if state.suspects > 0 {
        return suspect(state);
    }
    serve(state, state.open_routes(), state.flows.ring, &[], |slot| {
        state.lanes.pick(slot.backend, slot.kv_lane)
    })
}

/// Whose turns come when the next lanes become free, if nothing else changes until then. The texts of
/// their prompts can be made ahead of time (CP-36a). A guess, and no grant depends on it.
#[must_use]
pub(crate) fn upcoming<const N: usize>(state: &SwarmState) -> [Option<u32>; N] {
    let mut found = [None; N];
    if !state.is_granting() || state.suspects > 0 {
        return found;
    }
    let open = state.running_routes();
    let (mut ring, mut taken) = (state.flows.ring, [NONE; N]);
    for n in 0..N {
        let Some(plan) = serve(state, open, ring, &taken[..n], |_| Some(0)) else {
            break;
        };
        ring = plan.ring;
        (found[n], taken[n]) = (Some(plan.key.slot), plan.key.slot);
    }
    found
}

/// The next turn on one of the routes in `open`, on the lane that `lane` has for it, if the slots in
/// `taken` had theirs.
fn serve(
    state: &SwarmState,
    open: OpenRoutes,
    mut ring: Ring,
    taken: &[u32],
    lane: impl Fn(&AgentSlot) -> Option<u16>,
) -> Option<Plan> {
    let limit = !state.mutated(Mutant::SkipAging);
    let mut fallback = None;
    // One pass per round. A head needs at most `MAX_COST / 256` rounds.
    for _ in 0..FLOWS * 66 {
        let flow = usize::from(ring.cursor);
        let bit = 1u128 << flow;
        let head = state.flows.head(flow);
        let served = (head != NONE && ring.finished & bit == 0)
            .then(|| affinity::choose(&state.slots, &state.routes, head, open, limit, taken))
            .flatten();
        if let Some(slot) = served {
            let entry = &state.slots[slot as usize];
            let lane = lane(entry)?;
            if ring.visited & bit == 0 {
                ring.visited |= bit;
                ring.deficit[flow] += quantum(state, flow);
            }
            let cost = cost(state, entry);
            let key = TurnKey {
                turn: entry.turn.wrapping_add(1),
                ..entry.key(slot)
            };
            if cost <= ring.deficit[flow] {
                ring.deficit[flow] -= cost;
                return Some(Plan { key, lane, ring });
            }
            fallback.get_or_insert((key, lane));
            ring.finished |= bit;
        }
        ring.cursor = ((flow + 1) % FLOWS) as u8;
        if ring.cursor == 0 {
            // Every flow had its turn: the next round begins.
            if fallback.is_none() && served.is_none() && !any_backlog(state, open, taken) {
                return None;
            }
            (ring.visited, ring.finished) = (0, 0);
        }
    }
    // Not reached with costs up to `MAX_COST`. A lane must not stay idle even so.
    fallback.map(|(key, lane)| Plan { key, lane, ring })
}

fn any_backlog(state: &SwarmState, open: OpenRoutes, taken: &[u32]) -> bool {
    (0..FLOWS).any(|flow| {
        let head = state.flows.head(flow);
        head != NONE
            && affinity::choose(&state.slots, &state.routes, head, open, false, taken).is_some()
    })
}

/// CP-122: steps that were interrupted by a crash run one at a time, before anything else.
fn suspect(state: &SwarmState) -> Option<Plan> {
    let slots = || {
        state
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.has(flag::SUSPECT))
    };
    if slots().any(|(_, slot)| crate::core::fsm::in_flight(slot.state)) {
        return None;
    }
    let open = state.open_routes();
    let (index, slot) = slots()
        .filter(|(_, slot)| slot.state == SlotState::Ready)
        .filter(|(_, slot)| open.routes & (1 << slot.backend) != 0)
        .min_by_key(|(_, slot)| slot.ready_lsn)?;
    let lane = state.lanes.pick(slot.backend, slot.kv_lane)?;
    let key = TurnKey {
        turn: slot.turn.wrapping_add(1),
        ..slot.key(index as u32)
    };
    Some(Plan {
        key,
        lane,
        ring: state.flows.ring,
    })
}

/// Books a grant that the log or a replay prescribes and the scheduler would not have made now.
pub(crate) fn forced(state: &SwarmState, slot: u32) -> Ring {
    let mut ring = state.flows.ring;
    let entry = &state.slots[slot as usize];
    let flow = flow_of(entry.class, entry.island);
    ring.deficit[flow] = (ring.deficit[flow] - cost(state, entry)).max(-MAX_COST);
    ring
}

/// CP-36: corrects the flow by the difference between the estimated and the real cost.
pub(crate) fn settle(state: &mut SwarmState, slot: u32, estimated: i64, actual: i64) {
    let entry = &state.slots[slot as usize];
    let flow = flow_of(entry.class, entry.island);
    if state.flows.len[flow] > 0 {
        let deficit = &mut state.flows.ring.deficit[flow];
        *deficit = (*deficit + estimated - actual).clamp(-MAX_COST, MAX_COST);
    }
}

/// CP-35: after 120 s in `P3` an entry moves to `P2`, and after 120 s more to `P1`. It keeps its
/// seniority and never reaches `P0`.
pub(crate) fn age(state: &mut SwarmState, now: i64) {
    for island in 0..state.islands.len() as u8 {
        for class in [class::SCOUT, class::BREADTH] {
            let mut at = state.flows.head(flow_of(class, island));
            while at != NONE {
                let slot = &state.slots[at as usize];
                let (next, periods) = (slot.queue_next, (now - slot.state_since_ms) / AGE_MS);
                // An entry that came from `P3` has used up its first period there.
                let from_breadth = class == class::BREADTH || slot.has(flag::AGED);
                let target = match (periods, from_breadth) {
                    (..=0, _) => class,
                    (1, true) => class::SCOUT,
                    _ => class::HIGH_UCB,
                };
                if target < class {
                    state.flows.dequeue(&mut state.slots, at);
                    let slot = &mut state.slots[at as usize];
                    slot.class = target;
                    slot.set(flag::AGED, true);
                    state.flows.enqueue(&mut state.slots, at);
                }
                at = next;
            }
        }
    }
}
