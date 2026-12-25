//! `state_hash` and `search_hash` (spec `08`, section 2.6).
//!
//! Fields go through a fast 128-bit mixer as words in a fixed order, and BLAKE3 finishes the
//! result. Collisions matter only for finding bugs and damaged files, so the mixer does not have
//! to withstand an attacker. Rows whose position depends on timing are added up instead of
//! chained, keyed by their ID.

use localrsi_types::id::ContentHash;

use super::{
    arena::{AgentSlot, NONE},
    fsm,
    state::{AppliedResult, SwarmState},
};

#[derive(Clone, Copy)]
pub(crate) struct Mixer {
    a: u64,
    b: u64,
}

const K1: u64 = 0x9E37_79B9_7F4A_7C15;
const K2: u64 = 0xC2B2_AE3D_27D4_EB4F;

impl Mixer {
    pub(crate) const fn new(tag: u64) -> Self {
        Self { a: K1 ^ tag, b: K2 }
    }

    #[inline]
    pub(crate) const fn word(&mut self, word: u64) {
        self.a = (self.a ^ word).wrapping_mul(K1).rotate_left(29);
        self.b = self
            .b
            .wrapping_add(self.a ^ word.rotate_left(32))
            .wrapping_mul(K2);
        self.b ^= self.b >> 31;
    }

    pub(crate) fn words(&mut self, words: impl IntoIterator<Item = u64>) {
        for word in words {
            self.word(word);
        }
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) {
        self.word(bytes.len() as u64);
        // Whole words without a copy: hashes are most of the state, and this crate is optimized
        // for size.
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.word(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            let mut word = [0; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(word));
        }
    }

    pub(crate) const fn finish(self) -> (u64, u64) {
        let a = (self.a ^ self.b >> 32).wrapping_mul(K2);
        (a ^ a >> 29, self.b.wrapping_mul(K1) ^ a)
    }
}

/// A sum of item hashes does not depend on the order of the items.
#[derive(Default)]
struct Sum(u64, u64, u64);

impl Sum {
    fn add(&mut self, item: Mixer) {
        let (a, b) = item.finish();
        self.0 = self.0.wrapping_add(a);
        self.1 = self.1.wrapping_add(b);
        self.2 += 1;
    }

    fn into(self, mixer: &mut Mixer) {
        mixer.words([self.0, self.1, self.2]);
    }
}

fn seal(domain: &str, mixer: Mixer) -> ContentHash {
    let (a, b) = mixer.finish();
    ContentHash::of_parts(domain, &[&a.to_le_bytes(), &b.to_le_bytes()])
}

/// What steering has produced, without any time, lane or load. Equal in every replay (CP-17).
#[must_use]
pub(crate) fn search_hash(state: &SwarmState) -> ContentHash {
    let mut mixer = Mixer::new(1);
    mixer.words([
        u64::from(state.epoch),
        u64::from(state.since_migration),
        u64::from(state.tight_since),
        u64::from(state.counters.audited) << 32 | u64::from(state.counters.audited_admitted),
        u64::from(state.counters.migrations),
        u64::from(state.counters.survived) << 32 | u64::from(state.counters.refuted),
        u64::from(state.counters.skeptics),
    ]);
    let mut rows = Sum::default();
    for row in state.hyps.rows.iter().filter(|row| row.epoch != 0) {
        let mut item = Mixer::new(2);
        item.bytes(&row.id.0);
        item.words([
            u64::from(row.epoch) << 32 | u64::from(row.author),
            row.status as u64
                | u64::from(row.marks) << 8
                | u64::from(row.evidence) << 16
                | u64::from(row.band) << 24,
            u64::from(row.log10p_milli) << 32 | u64::from(row.effect_q16 as u32),
            u64::from(row.island)
                | u64::from(row.route) << 8
                | u64::from(row.skeptics_done) << 16
                | u64::from(row.skeptics_failed) << 24
                | u64::from(row.skeptics_made) << 32,
        ]);
        if let Some(parent) = state.hyps.get(row.parent) {
            item.bytes(&parent.id.0);
        }
        rows.add(item);
    }
    rows.into(&mut mixer);
    for cell in &state.archive.cells {
        mixer.words([
            cell.key,
            u64::from(cell.score) << 32 | u64::from(cell.children),
            u64::from(cell.visits),
        ]);
        if let Some(elite) = state.hyps.get(cell.elite) {
            mixer.bytes(&elite.id.0);
        }
    }
    for island in &state.islands {
        let arm = &island.arm;
        mixer.words([
            arm.arm.turns as u64,
            arm.arm.reward as u64,
            arm.share as u64,
            arm.owed as u64,
            u64::from(island.cursor),
        ]);
    }
    for route in &state.routes {
        for arm in &route.arms {
            mixer.words([
                arm.arm.turns as u64,
                arm.arm.reward as u64,
                arm.cost as u64,
                arm.owed as u64,
            ]);
        }
    }
    for book in &state.rungs {
        for entry in &book.entries {
            mixer.word(
                (entry.merit as u32 as u64) << 16
                    | u64::from(entry.island) << 8
                    | entry.fate as u64,
            );
            mixer.bytes(&entry.agent.0);
        }
    }
    for card in &state.board.cards {
        mixer.bytes(&card.id);
        mixer.words([
            u64::from(card.created) << 32 | u64::from(card.confirmed),
            u64::from(card.support()) << 32 | u64::from(card.serial),
        ]);
    }
    for ((from, to), (agent, overlap)) in &state.dead_joins {
        mixer.words([
            u64::from(*from) << 16 | u64::from(*to),
            u64::from(*agent) << 16 | u64::from(*overlap),
        ]);
    }
    for (areas, tag) in [(&state.null_areas, 3), (&state.area_counts, 4)] {
        mixer.word(tag);
        for ((entity, measure, family), count) in areas {
            mixer.word(
                u64::from(*entity) << 48
                    | u64::from(*measure) << 32
                    | u64::from(*family) << 16
                    | u64::from(*count),
            );
        }
    }
    mixer.words(state.guard.words());
    seal("localrsi.search.v1", mixer)
}

/// The whole state. Equal after a replay of the log (INV-10), bit for bit.
#[must_use]
pub(crate) fn state_hash(state: &SwarmState, search: ContentHash) -> ContentHash {
    let mut mixer = Mixer::new(5);
    mixer.bytes(&search.0);
    let flags = u64::from(state.draining)
        | u64::from(state.early_freeze) << 1
        | u64::from(state.stuck) << 2
        | state.boundary.map_or(0, |trigger| trigger as u64 + 1) << 8;
    mixer.words([
        state.lsn,
        state.now as u64,
        state.run_epoch,
        state.phase as u64 | u64::from(state.pause) << 8 | flags << 16,
        state.epoch_since as u64,
        state.aged_at as u64,
        u64::from(state.operator_lanes) << 32 | u64::from(state.suspects),
        u64::from(state.hot_islands) << 32 | u64::from(state.live_skeptics),
    ]);
    mixer.words(
        state
            .counts
            .iter()
            .chain(&state.live_scouts)
            .map(|count| u64::from(*count)),
    );
    mixer.words(state.free.iter().map(|slot| u64::from(*slot)));
    for (index, slot) in state.slots.iter().enumerate() {
        if slot.is_vacant() {
            mixer.word(u64::from(slot.generation));
        } else {
            mixer.word(index as u64);
            slot_words(slot, &mut mixer);
        }
    }
    // Rows of the open epoch are not in `search_hash`, and here their position counts.
    for (index, row) in state
        .hyps
        .rows
        .iter()
        .enumerate()
        .filter(|(_, row)| row.epoch == 0)
    {
        mixer.word(index as u64);
        mixer.bytes(&row.id.0);
        mixer.word(u64::from(row.marks) << 32 | u64::from(row.log10p_milli));
    }
    mixer.words(state.challenges.iter().map(|row| u64::from(*row)));
    for island in &state.islands {
        mixer.words([
            u64::from(island.muted_until) << 32 | u64::from(island.boosted_until),
            u64::from(island.boost_milli),
            island.effective as u64,
        ]);
        mixer.words(
            island
                .parked
                .iter()
                .map(|(ordinal, slot)| u64::from(*ordinal) << 32 | u64::from(*slot)),
        );
    }
    for route in &state.routes {
        let flags = u64::from(route.troubled) | u64::from(route.removed) << 1;
        mixer.words([
            u64::from(route.lanes) << 32 | u64::from(route.ceiling),
            flags,
            route.adapter_version,
        ]);
        mixer.words(route.breaker.words());
        mixer.words(route.kv.words());
        mixer.words(route.recent.prefixes);
        mixer.words([
            u64::from(route.recent.next),
            route.drain_until as u64,
            route.adapter_next.map_or(0, |(version, _)| version),
        ]);
        for hash in [
            route.adapter,
            route.adapter_next.map(|next| next.1),
            route.adapter_before.1,
        ] {
            mixer.bytes(hash.as_ref().map_or(&[], |hash| &hash.0));
        }
    }
    for tenure in &state.tenure {
        mixer.words([
            u64::from(tenure.route) << 32 | u64::from(tenure.turns),
            tenure.since as u64,
        ]);
    }
    for lane in &state.lanes.all {
        mixer.words([
            lane.state as u64 | u64::from(lane.slot) << 8 | u64::from(lane.route) << 48,
            u64::from(lane.stamp),
            lane.since as u64,
            lane.clock,
        ]);
    }
    mixer.words(state.flows.words());
    for turn in &state.applied {
        mixer.bytes(&turn.step.0);
        mixer.words([
            u64::from(turn.slot) << 32 | u64::from(turn.claim),
            u64::from(turn.stream) << 32 | u64::from(turn.cost),
            result_word(turn.result),
        ]);
    }
    mixer.words(state.ended.iter().map(|ended| u64::from(ended.slot)));
    mixer.words(state.budget.words());
    mixer.words(state.governor.words());
    let host = &state.host;
    mixer.words([
        u64::from(host.lane_cap),
        host.hot_since as u64,
        host.calm_since as u64,
        host.swap_base,
        host.swap_at as u64,
    ]);
    let counters = &state.counters;
    mixer.words([
        counters.m_run,
        counters.stale,
        counters.illegal,
        counters.duplicates,
        counters.near_rejections,
        counters.turns,
        counters.wasted_tokens,
        u64::from(counters.candidates) << 32 | u64::from(counters.scouts),
        u64::from(counters.quarantined),
        counters.uncountable,
    ]);
    for known in &state.commands {
        mixer.words([known.id, known.actor as u64]);
        mixer.bytes(&known.digest.0);
    }
    seal("localrsi.state.v1", mixer)
}

fn result_word(result: AppliedResult) -> u64 {
    match result {
        AppliedResult::Explored(None) => 1,
        AppliedResult::Explored(Some((from, to, overlap))) => {
            2 | u64::from(from) << 8 | u64::from(to) << 24 | u64::from(overlap) << 40
        }
        AppliedResult::Tested { rejected } => 3 | rejected.map_or(0, |check| check as u64 + 1) << 8,
        AppliedResult::Abandoned => 4,
        AppliedResult::Repeated => 5,
        AppliedResult::Invalid => 6,
        AppliedResult::Checked { confirmed } => {
            7 | confirmed.map_or(0, |check| check as u64 + 1) << 8
        }
        AppliedResult::Answered => 8,
    }
}

/// Every field, in declaration order.
fn slot_words(slot: &AgentSlot, mixer: &mut Mixer) {
    for hash in [&slot.agent_id.0, &slot.step_id.0, &slot.target.0] {
        mixer.bytes(hash);
    }
    for hash in [&slot.input_hash.0, &slot.transcript_head.0]
        .into_iter()
        .chain(slot.tail.iter().map(|hash| &hash.0))
    {
        mixer.bytes(hash);
    }
    let [small, limits, queue] = [
        slot.state as u64
            | (slot.archetype as u64) << 8
            | u64::from(slot.island) << 16
            | u64::from(slot.class) << 24
            | u64::from(slot.rung) << 32
            | u64::from(slot.attempt) << 40
            | u64::from(slot.backend) << 48
            | u64::from(slot.stop) << 56,
        u64::from(slot.next_step)
            | u64::from(slot.tool_calls) << 16
            | u64::from(slot.bypassed) << 32
            | u64::from(slot.flags) << 48,
        u64::from(slot.queue_next) << 32 | u64::from(slot.queue_prev),
    ];
    mixer.words([
        u64::from(slot.generation) << 32 | u64::from(slot.turn),
        small,
        limits,
        queue,
        slot.ready_lsn,
        slot.state_since_ms as u64,
        u64::from(slot.visible_epoch) << 32 | u64::from(slot.reserved_tokens),
        slot.reserved_spend,
        u64::from(slot.transcript_len)
            | u64::from(slot.board_tokens) << 16
            | u64::from(slot.prompt_tokens) << 32,
        u64::from(slot.context_bytes)
            | u64::from(slot.compacted_at) << 32
            | u64::from(slot.retries) << 48,
        slot.tokens_used,
        slot.spend_used,
        slot.adapter_version,
        slot.kv_stamp,
        u64::from(slot.kv_tokens) << 32 | u64::from(slot.kv_lane),
        slot.tool_started_ms as u64,
        u64::from(slot.parents[0]) << 32 | u64::from(slot.parents[1]),
        u64::from(slot.parents[2]) << 32 | u64::from(slot.best_hypothesis),
        u64::from(slot.best_evidence as u32) << 32
            | u64::from(slot.hypotheses) << 16
            | u64::from(slot.novelty_rejects),
        u64::from(slot.temperature_milli)
            | u64::from(slot.top_p_milli) << 16
            | u64::from(slot.rng_stream) << 32,
        u64::from(slot.seed_entity) << 32 | u64::from(slot.seed_measure),
        u64::from(slot.seed_family)
            | u64::from(slot.invalid_total) << 8
            | u64::from(slot.invalid_run) << 16
            | u64::from(slot.novelty_total) << 24
            | u64::from(slot.cells_filled) << 32,
        u64::from(slot.wasted_spend) << 32 | u64::from(slot.wasted_tokens),
        u64::from(slot.turn_cost),
    ]);
    mixer.words(slot.prefix);
    mixer.words(slot.claims.iter().map(|claim| u64::from(*claim)));
    mixer.words(slot.cards.iter().map(|card| u64::from(*card)));
}

/// CP-84 and INV-11: what has to hold for the state as a whole. The first problem found.
pub(crate) fn audit(state: &SwarmState) -> Result<(), &'static str> {
    use super::arena::SlotState;
    use crate::scheduler::lanes::LaneUse;

    let mut counts = [0u32; fsm::STATES];
    let (mut tokens, mut spend, mut suspects) = (0u64, 0u64, 0u32);
    let mut queued = vec![0u8; state.slots.len()];
    for flow in 0..crate::scheduler::drr::FLOWS {
        let (mut at, mut length, mut last) = (state.flows.head(flow), 0u32, 0u64);
        while at != NONE {
            let slot = &state.slots[at as usize];
            queued[at as usize] += 1;
            length += 1;
            if slot.ready_lsn < last
                || crate::scheduler::drr::flow_of(slot.class, slot.island) != flow
            {
                return Err("a flow is out of order");
            }
            if length > state.slots.len() as u32 {
                return Err("a flow has a cycle");
            }
            (last, at) = (slot.ready_lsn, slot.queue_next);
        }
        if length != state.flows.len[flow] {
            return Err("a flow has a wrong length");
        }
    }
    for (index, slot) in state.slots.iter().enumerate() {
        if slot.is_vacant() {
            if queued[index] != 0 {
                return Err("a vacant slot is queued");
            }
            continue;
        }
        if !fsm::is_terminal(slot.state) {
            counts[slot.state as usize] += 1;
        }
        tokens += u64::from(slot.reserved_tokens);
        spend += slot.reserved_spend;
        suspects += u32::from(slot.has(super::arena::flag::SUSPECT));
        if u8::from(slot.state == SlotState::Ready) != queued[index] {
            return Err("an agent is Ready exactly when it is in one flow");
        }
        let holds = state
            .lanes
            .all
            .iter()
            .filter(|lane| lane.slot == index as u32 && lane.state == LaneUse::Busy);
        let right = match (slot.state, holds.count()) {
            (SlotState::Leased, held) => held == 1,
            // Without one while its answer is being read.
            (SlotState::Generating, held) => held <= 1,
            (_, held) => held == 0,
        };
        if !right {
            return Err("an agent holds a lane exactly while a model call is in flight");
        }
        if slot.state == SlotState::Parked && !slot.is_skeptic() {
            let island = &state.islands[usize::from(slot.island)];
            if !island.parked.contains(&(slot.rng_stream, index as u32)) {
                return Err("a parked agent is missing from its island");
            }
        }
        if fsm::is_terminal(slot.state) && (slot.reserved_tokens != 0 || slot.reserved_spend != 0) {
            return Err("an ended agent has a reservation");
        }
    }
    let live = SlotState::Finished as usize;
    if counts[..live] != state.counts[..live] {
        return Err("the state counts are wrong");
    }
    let parked: usize = state.islands.iter().map(|island| island.parked.len()).sum();
    if parked > counts[SlotState::Parked as usize] as usize {
        return Err("an island lists an agent that is not parked");
    }
    if (tokens, spend) != (state.budget.tokens_reserved, state.budget.spend_reserved) {
        return Err("the reservations do not add up");
    }
    if suspects != state.suspects {
        return Err("the number of suspects is wrong");
    }
    if state
        .lanes
        .all
        .iter()
        .any(|lane| lane.state == LaneUse::Free && lane.slot != NONE)
    {
        return Err("a free lane has an owner");
    }
    let skeptics = state
        .slots
        .iter()
        .filter(|slot| !slot.is_vacant() && slot.is_skeptic());
    let skeptics = skeptics
        .filter(|slot| !fsm::is_terminal(slot.state))
        .count();
    if skeptics as u32 != state.live_skeptics
        || state.live() != state.live_skeptics + state.scouts_live()
    {
        return Err("the numbers of live agents are wrong");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of a state must not depend on how its bytes are read.
    #[test]
    fn bytes_are_little_endian_words() {
        let all: Vec<u8> = (0..40u8)
            .map(|byte| byte.wrapping_mul(37).wrapping_add(1))
            .collect();
        for len in 0..=all.len() {
            let bytes = &all[..len];
            let (mut mixer, mut slow) = (Mixer::new(3), Mixer::new(3));
            mixer.bytes(bytes);
            slow.word(len as u64);
            for chunk in bytes.chunks(8) {
                slow.word(
                    chunk
                        .iter()
                        .rev()
                        .fold(0, |word, byte| word << 8 | u64::from(*byte)),
                );
            }
            assert_eq!(mixer.finish(), slow.finish(), "{len} bytes");
        }
    }
}
