//! The agent arena (spec `08`, sections 2.2 and 2.4).

use localrsi_types::{
    control::AgentActivity,
    id::{AgentId, ContentHash, HypothesisId, StepId},
};
use serde::{Deserialize, Serialize};

use super::event::TurnKey;

/// The TUI shows the same 16 states.
pub(crate) type SlotState = AgentActivity;

/// At most 1,000 Scouts are live, so at least 24 slots stay available to Skeptics (CP-03).
pub(crate) const SLOTS: usize = 1024;
/// End marker of the intrusive lists.
pub(crate) const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub(crate) enum Archetype {
    HypothesisScout,
    FeatureEngineer,
    AnomalyHunter,
    CausalProber,
    Skeptic,
}

/// One agent. 512 bytes, 8 cache lines. Contains no text and no heap pointer.
/// Line 0 holds everything the scheduler reads.
#[repr(C, align(64))]
#[derive(Clone)]
pub(crate) struct AgentSlot {
    // line 0: identity, state, queue links
    pub(crate) agent_id: AgentId,
    /// Raised when the slot is reused.
    pub(crate) generation: u32,
    /// Raised per dispatched effect.
    pub(crate) turn: u32,
    pub(crate) state: SlotState,
    pub(crate) archetype: Archetype,
    pub(crate) island: u8,
    pub(crate) class: u8,
    pub(crate) rung: u8,
    /// Process deaths in this step.
    pub(crate) attempt: u8,
    pub(crate) backend: u8,
    /// `StopReason`, 0 = none.
    pub(crate) stop: u8,
    pub(crate) next_step: u16,
    pub(crate) tool_calls: u16,
    pub(crate) bypassed: u16,
    pub(crate) flags: u16,
    pub(crate) queue_next: u32,
    pub(crate) queue_prev: u32,
    pub(crate) ready_lsn: u64,
    pub(crate) state_since_ms: i64,
    // line 1: the step in flight
    pub(crate) step_id: StepId,
    pub(crate) input_hash: ContentHash,
    pub(crate) visible_epoch: u32,
    pub(crate) reserved_tokens: u32,
    pub(crate) reserved_spend: u64,
    // line 2: transcript cursor
    pub(crate) transcript_head: ContentHash,
    pub(crate) transcript_len: u16,
    pub(crate) board_tokens: u16,
    pub(crate) prompt_tokens: u32,
    pub(crate) context_bytes: u32,
    pub(crate) compacted_at: u16,
    pub(crate) retries: u16,
    pub(crate) tokens_used: u64,
    pub(crate) spend_used: u64,
    // line 3: cache position
    pub(crate) prefix: [u64; 4],
    pub(crate) adapter_version: u64,
    pub(crate) kv_stamp: u64,
    pub(crate) kv_tokens: u32,
    pub(crate) kv_lane: u8,
    pub(crate) reserved1: [u8; 3],
    pub(crate) tool_started_ms: i64,
    // lines 4 and 5: search lineage
    pub(crate) target: HypothesisId,
    pub(crate) parents: [u32; 3],
    pub(crate) best_hypothesis: u32,
    /// Q16.16.
    pub(crate) best_evidence: i32,
    pub(crate) hypotheses: u16,
    pub(crate) novelty_rejects: u16,
    pub(crate) claims: [u32; 6],
    pub(crate) temperature_milli: u16,
    pub(crate) top_p_milli: u16,
    pub(crate) rng_stream: u32,
    pub(crate) seed_entity: u32,
    pub(crate) seed_measure: u32,
    pub(crate) seed_family: u8,
    /// Insertion numbers of the cards it was shown, 0 = none (CP-52). These and the counters
    /// below use the bytes that section 2.2 reserves here.
    pub(crate) cards: [u16; 12],
    pub(crate) invalid_total: u8,
    pub(crate) invalid_run: u8,
    pub(crate) novelty_total: u8,
    /// Archive cells it filled first.
    pub(crate) cells_filled: u8,
    /// Used by failed tries of the open step, settled together with the last one.
    pub(crate) wasted_spend: u64,
    pub(crate) wasted_tokens: u32,
    /// Weighted cost of the turn's model step, kept until the turn is complete.
    pub(crate) turn_cost: u32,
    // lines 6 and 7: newest message hashes, so a commit needs no read
    pub(crate) tail: [ContentHash; 4],
}

const _: () = assert!(size_of::<AgentSlot>() == 512 && align_of::<AgentSlot>() == 64);

impl AgentSlot {
    /// Adds a try that failed to what the open step pays when it ends.
    pub(crate) fn waste(&mut self, spend: u64, tokens: u64) {
        self.wasted_spend = self.wasted_spend.saturating_add(spend);
        let tokens = u32::try_from(tokens).unwrap_or(u32::MAX);
        self.wasted_tokens = self.wasted_tokens.saturating_add(tokens);
    }

    /// What the tries of a turn whose end nobody saw can have cost beyond the reservation of the
    /// step. `attempts` has their sums by step (`11f`, H-4).
    pub(crate) fn lost(&self, attempts: &[(StepId, u64)]) -> u64 {
        let mut of_step = attempts.iter().filter(|(step, _)| *step == self.step_id);
        let billable = of_step.next().map_or(0, |(_, sum)| *sum);
        billable.saturating_sub(self.reserved_spend)
    }

    pub(crate) fn vacant() -> Self {
        let zero = ContentHash([0; 32]);
        Self {
            agent_id: AgentId([0; 16]),
            generation: 0,
            turn: 0,
            state: SlotState::Parked,
            archetype: Archetype::HypothesisScout,
            island: 0,
            class: 0,
            rung: 0,
            attempt: 0,
            backend: 0,
            stop: 0,
            next_step: 0,
            tool_calls: 0,
            bypassed: 0,
            flags: 0,
            queue_next: NONE,
            queue_prev: NONE,
            ready_lsn: 0,
            state_since_ms: 0,
            step_id: StepId([0; 16]),
            input_hash: zero,
            visible_epoch: 0,
            reserved_tokens: 0,
            reserved_spend: 0,
            transcript_head: zero,
            transcript_len: 0,
            board_tokens: 0,
            prompt_tokens: 0,
            context_bytes: 0,
            compacted_at: 0,
            retries: 0,
            tokens_used: 0,
            spend_used: 0,
            prefix: [0; 4],
            adapter_version: 0,
            kv_stamp: 0,
            kv_tokens: 0,
            kv_lane: 0,
            reserved1: [0; 3],
            tool_started_ms: 0,
            target: HypothesisId([0; 16]),
            parents: [NONE; 3],
            best_hypothesis: NONE,
            best_evidence: 0,
            hypotheses: 0,
            novelty_rejects: 0,
            claims: [NONE; 6],
            temperature_milli: 0,
            top_p_milli: 0,
            rng_stream: 0,
            seed_entity: NONE,
            seed_measure: NONE,
            seed_family: 0,
            cards: [0; 12],
            invalid_total: 0,
            invalid_run: 0,
            novelty_total: 0,
            cells_filled: 0,
            wasted_spend: 0,
            wasted_tokens: 0,
            turn_cost: 0,
            tail: [zero; 4],
        }
    }
}

/// Bits of [`AgentSlot::flags`].
pub(crate) mod flag {
    /// A stop waits for the effect in flight (T-26).
    pub(crate) const STOPPING: u16 = 1 << 0;
    /// A hold waits for the turn in flight (T-29).
    pub(crate) const HOLDING: u16 = 1 << 1;
    /// The prefix is expected in cache (section 3.3).
    pub(crate) const WARM: u16 = 1 << 2;
    /// The model step is open, so a grant reuses it (CP-121).
    pub(crate) const STEP_OPEN: u16 = 1 << 3;
    /// The turn runs a claim. `claims[0]` is its row.
    pub(crate) const CLAIM: u16 = 1 << 4;
    /// The claim has a transform after its query.
    pub(crate) const TRANSFORM: u16 = 1 << 5;
    /// The claim was let through as an audit sample (CP-51).
    pub(crate) const AUDIT: u16 = 1 << 6;
    /// Interrupted by a crash. Such steps run one at a time (CP-122).
    pub(crate) const SUSPECT: u16 = 1 << 7;
    /// The first allotment has happened, so parents are bound.
    pub(crate) const STARTED: u16 = 1 << 8;
    /// Where a `Backoff` came from: 0 model, 1 sql, 2 transform, 3 verify.
    pub(crate) const ORIGIN_SHIFT: u16 = 9;
    pub(crate) const ORIGIN: u16 = 3 << ORIGIN_SHIFT;
    /// A security error happened. The agent stops at the next close.
    pub(crate) const SECURITY: u16 = 1 << 11;
    /// The rung is used up and its place in the ranking is taken.
    pub(crate) const RANKED: u16 = 1 << 12;
    /// Moved up from `P3` by aging (CP-35).
    pub(crate) const AGED: u16 = 1 << 13;
    /// Its lane waited for it.
    pub(crate) const LINGERED: u16 = 1 << 14;
    /// The process or a worker died during the open step, so its row needs the next attempt.
    pub(crate) const DIED: u16 = 1 << 15;
}

impl AgentSlot {
    pub(crate) const fn has(&self, bit: u16) -> bool {
        self.flags & bit != 0
    }

    pub(crate) const fn set(&mut self, bit: u16, on: bool) {
        if on {
            self.flags |= bit;
        } else {
            self.flags &= !bit;
        }
    }

    /// How the effect in flight ends if a stop waits for it (T-27).
    pub(crate) fn stopping(&self) -> Option<super::fsm::Trigger> {
        super::fsm::stopped(self.stop).filter(|_| self.has(flag::STOPPING))
    }

    pub(crate) const fn is_skeptic(&self) -> bool {
        matches!(self.archetype, Archetype::Skeptic)
    }

    /// Never used, or given back after its agent ended.
    pub(crate) const fn is_vacant(&self) -> bool {
        self.agent_id.0[0] == 0 && u128::from_ne_bytes(self.agent_id.0) == 0
    }

    pub(crate) const fn key(&self, slot: u32) -> TurnKey {
        TurnKey {
            slot,
            generation: self.generation,
            turn: self.turn,
        }
    }

    /// Where a `Backoff` continues. `None` is the model step.
    pub(crate) const fn origin(&self) -> Option<SlotState> {
        match (self.flags & flag::ORIGIN) >> flag::ORIGIN_SHIFT {
            1 => Some(SlotState::AwaitSql),
            2 => Some(SlotState::AwaitTransform),
            3 => Some(SlotState::AwaitVerify),
            _ => None,
        }
    }

    pub(crate) const fn set_origin(&mut self, state: SlotState) {
        let code = match state {
            SlotState::AwaitSql => 1,
            SlotState::AwaitTransform => 2,
            SlotState::AwaitVerify => 3,
            _ => 0,
        };
        self.flags = (self.flags & !flag::ORIGIN) | (code << flag::ORIGIN_SHIFT);
    }
}

/// The whole arena, allocated once.
pub(crate) fn arena() -> Box<[AgentSlot]> {
    vec![AgentSlot::vacant(); SLOTS].into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    /// Offsets of spec `08`, section 2.2: the first field of each cache-line group.
    #[test]
    fn fields_sit_on_the_specified_cache_lines() {
        assert_eq!(offset_of!(AgentSlot, state), 24);
        assert_eq!(offset_of!(AgentSlot, state_since_ms), 56);
        assert_eq!(offset_of!(AgentSlot, step_id), 64);
        assert_eq!(offset_of!(AgentSlot, transcript_head), 128);
        assert_eq!(offset_of!(AgentSlot, prefix), 192);
        assert_eq!(offset_of!(AgentSlot, target), 256);
        assert_eq!(offset_of!(AgentSlot, tail), 384);
        assert_eq!(size_of_val(&*arena()), 524_288);
    }
}
