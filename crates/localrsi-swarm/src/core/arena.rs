//! The agent arena (spec `08`, sections 2.2 and 2.4).

use localrsi_types::{
    control::AgentActivity,
    id::{AgentId, ContentHash, HypothesisId, StepId},
};

/// The TUI shows the same 16 states.
pub(crate) type SlotState = AgentActivity;

/// At most 1,000 Scouts are live, so at least 24 slots stay available to Skeptics (CP-03).
pub(crate) const SLOTS: usize = 1024;
/// End marker of the intrusive lists.
pub(crate) const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code, reason = "assigned by the island policy, which is Wave 1")]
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
#[allow(
    dead_code,
    reason = "the layout is fixed now; the scheduler that reads it is Wave 1"
)]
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
    pub(crate) reserved2: [u8; 47],
    // lines 6 and 7: newest message hashes, so a commit needs no read
    pub(crate) tail: [ContentHash; 4],
}

const _: () = assert!(size_of::<AgentSlot>() == 512 && align_of::<AgentSlot>() == 64);

impl AgentSlot {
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
            reserved2: [0; 47],
            tail: [zero; 4],
        }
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
