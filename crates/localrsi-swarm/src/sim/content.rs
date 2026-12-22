//! What simulated models, queries and tests answer.
//!
//! Every answer is a function of its input, never of time or of the order of events. So a replay
//! with other latencies gets the same answers, as it would from a stored transcript.

use localrsi_types::{
    id::{ContentHash, HypothesisId},
    verify::{CheckId, Direction},
};

use crate::{
    core::{
        arena::{AgentSlot, Archetype, NONE},
        event::{BatteryVerdict, ClaimFacts, Evidence, Method, ToolResult, TurnResult},
        state::SwarmState,
    },
    search::blackboard::CardFact,
};

/// `splitmix64`. Quick to seed, which matters for tens of thousands of short streams.
#[derive(Debug, Clone, Copy)]
pub(super) struct Dice(u64);

impl Dice {
    pub(super) fn new(parts: &[u64]) -> Self {
        let mut dice = Self(0x243F_6A88_85A3_08D3);
        for part in parts {
            dice.0 ^= part.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            dice.0 = dice.bits();
        }
        dice
    }

    pub(super) fn of(seed: u64, purpose: u64, bytes: &[u8]) -> Self {
        let mut parts = vec![seed, purpose];
        parts.extend(bytes.chunks(8).map(|chunk| {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            u64::from_le_bytes(word)
        }));
        Self::new(&parts)
    }

    pub(super) fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut word = self.0;
        word = (word ^ word >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        word = (word ^ word >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        word ^ word >> 31
    }

    pub(super) fn below(&mut self, bound: u32) -> u32 {
        (((self.bits() >> 32) * u64::from(bound)) >> 32) as u32
    }

    /// In units of 1/10_000.
    pub(super) fn chance(&mut self, part: u32) -> bool {
        part > 0 && self.below(10_000) < part
    }

    /// Log-uniform between both ends.
    pub(super) fn spread(&mut self, (low, high): (u32, u32)) -> i64 {
        let (low, high) = (f64::from(low.max(1)), f64::from(high.max(1)));
        let unit = self.bits() as f64 / u64::MAX as f64;
        (low * (high / low).powf(unit)) as i64
    }
}

/// The stored message of a model: all that a tool needs to know about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Text {
    Query {
        sealed: ContentHash,
        tables: (u16, u16),
    },
    Transform,
    Claim(ClaimFacts),
    Check {
        falsifier: u8,
    },
    Other,
}

pub(super) struct Answer {
    pub(super) result: TurnResult,
    pub(super) text: Text,
    pub(super) completion: u32,
}

const EXPLORE: u64 = 1;
const TRUTH: u64 = 2;
const RESULT: u64 = 3;
const CHECK: u64 = 4;
const ANSWER: u64 = 5;

/// What a model says when it reads the prompt of this agent.
pub(super) fn answer(state: &SwarmState, slot: &AgentSlot) -> Answer {
    let seed = state.header.seed;
    let mut dice = Dice::of(seed, ANSWER, &slot.step_id.0);
    let completion = 60 + dice.below(state.max_output(slot.backend).saturating_sub(60).max(1));
    let roll = dice.below(100);
    let query = |dice: &mut Dice| {
        // Half of all first looks go to a few popular tables.
        let popular = dice.below(2) == 0;
        let from = if popular {
            dice.below(2) as u16
        } else {
            slot.seed_entity as u16
        };
        let (to, variant) = if popular {
            (dice.below(2) as u16, 0)
        } else {
            (dice.below(4) as u16, dice.below(3))
        };
        let key = [u64::from(from), u64::from(to), u64::from(variant), seed];
        let words = Dice::new(&key).bits();
        let sealed = ContentHash::of_parts("sim.sealed", &[&words.to_le_bytes()]);
        let to = state
            .header
            .space
            .tables
            .get(usize::from(to))
            .map_or(from, |table| table.name);
        (
            TurnResult::Query,
            Text::Query {
                sealed,
                tables: (from, to),
            },
        )
    };
    let (result, text) = if slot.is_skeptic() {
        match roll {
            0..=2 => (
                TurnResult::Invalid {
                    security: false,
                    cause: None,
                },
                Text::Other,
            ),
            3..=22 => query(&mut dice),
            _ if roll >= 85 && slot.next_step >= 2 => (TurnResult::Answer, Text::Other),
            _ => {
                let falsifier = dice.below(5) as u8;
                (TurnResult::Check { falsifier }, Text::Check { falsifier })
            }
        }
    } else {
        match roll {
            0..=3 => (
                TurnResult::Invalid {
                    security: dice.chance(50),
                    cause: None,
                },
                Text::Other,
            ),
            4..=38 => query(&mut dice),
            39..=48 if slot.archetype == Archetype::FeatureEngineer => {
                (TurnResult::Transform, Text::Transform)
            }
            99 => (TurnResult::Answer, Text::Other),
            _ => {
                let facts = claim(state, slot, &mut dice);
                (TurnResult::Claim(facts), Text::Claim(facts))
            }
        }
    };
    Answer {
        result,
        text,
        completion,
    }
}

fn claim(state: &SwarmState, slot: &AgentSlot, dice: &mut Dice) -> ClaimFacts {
    let space = &state.header.space;
    let foci = &space.islands[usize::from(slot.island)].foci;
    let parent = (slot.parents[0] != NONE)
        .then(|| state.hyps.get(slot.parents[0]))
        .flatten();
    let (entity, measure, family) = match (dice.below(10), parent) {
        (0..=3, Some(parent)) => (parent.entity, parent.measure, dice.below(5) as u8),
        (0..=6, _) => (
            slot.seed_entity as u16,
            slot.seed_measure as u16,
            slot.seed_family,
        ),
        _ => {
            let focus = foci[dice.below(foci.len() as u32) as usize];
            (focus.entity, focus.measure, focus.family)
        }
    };
    let methods: Vec<Method> = Method::ALL
        .into_iter()
        .filter(|method| method.family() == family)
        .collect();
    let method = methods[dice.below(methods.len() as u32) as usize];
    let filters = dice.below(6) as u16;
    let direction = if dice.below(4) == 0 {
        Direction::Less
    } else {
        Direction::Greater
    };
    let transform = slot.archetype == Archetype::FeatureEngineer && dice.below(3) == 0;
    facts(
        state.header.seed,
        entity,
        measure,
        method,
        filters,
        direction,
        transform,
    )
}

fn facts(
    seed: u64,
    entity: u16,
    measure: u16,
    method: Method,
    filters: u16,
    direction: Direction,
    transform: bool,
) -> ClaimFacts {
    let area = u64::from(entity) << 32 | u64::from(measure) << 16 | u64::from(method.family());
    let base = Dice::new(&[seed, area]).bits();
    // Two filters differ in few bits, so some claims are near duplicates.
    let sketch = base ^ (u64::from(filters) * 0b1001) ^ (u64::from(filters / 3) * 0xFFF0_0000);
    let key = [
        seed.to_le_bytes(),
        area.to_le_bytes(),
        (method as u64
            | u64::from(filters) << 8
            | (direction as u64) << 24
            | u64::from(transform) << 32)
            .to_le_bytes(),
    ];
    let hypothesis = HypothesisId::derive(&[&key[0], &key[1], &key[2]]);
    ClaimFacts {
        hypothesis,
        claim_hash: ContentHash::of_parts("sim.claim", &[&hypothesis.0]),
        sketch,
        coarse: (base >> 40) as u32,
        entity,
        measure,
        method,
        direction,
        complexity: 1 + filters + 2 * u16::from(transform),
        transform,
    }
}

/// The planted truth: one area in eight holds a real effect.
pub(super) fn is_real(seed: u64, facts: &ClaimFacts) -> bool {
    let area = [
        seed,
        TRUTH,
        u64::from(facts.entity),
        u64::from(facts.measure),
        u64::from(facts.method.family()),
    ];
    Dice::new(&area).below(8) == 0 && facts.direction == Direction::Greater
}

/// Test and standard battery of a claim.
pub(super) fn evidence(seed: u64, facts: &ClaimFacts) -> Evidence {
    let mut dice = Dice::of(seed, RESULT, &facts.hypothesis.0);
    let real = is_real(seed, facts);
    let (log10p_milli, supported) = match (real, dice.below(100)) {
        (true, 0..=84) => (1_400 + dice.below(30_000), true),
        (false, 0..=4) => (1_301 + dice.below(1_500), true),
        _ => (dice.below(1_300), false),
    };
    let mut battery = [BatteryVerdict::Pass; 5];
    let mut card = None;
    if supported && dice.below(100) < if real { 5 } else { 50 } {
        let (check, fact) = match dice.below(3) {
            0 => (
                CheckId::RowCountCliff,
                CardFact::EtlOutage {
                    table: facts.entity,
                    check: CheckId::RowCountCliff,
                    window: None,
                    ratio_milli: Some(120),
                },
            ),
            1 => (
                CheckId::SignReversal,
                CardFact::Confounder {
                    table: facts.entity,
                    measure: facts.measure,
                    stratum: None,
                    reversed: true,
                },
            ),
            _ => (
                CheckId::AvailabilityTime,
                CardFact::LeakyColumn {
                    table: facts.entity,
                    column: facts.measure,
                    check: CheckId::AvailabilityTime,
                },
            ),
        };
        battery[dice.below(5) as usize] = BatteryVerdict::Reject(check);
        card = Some(fact);
    } else if dice.below(100) < 3 {
        battery[4] = BatteryVerdict::Unresolved;
    }
    Evidence {
        log10p_milli,
        effect_q16: 1_000 + dice.below(200_000) as i32,
        band_milli: dice.below(9_000),
        supported,
        battery,
        card,
        receipt: ContentHash::of_parts("sim.receipt", &[&facts.hypothesis.0]),
    }
}

pub(super) fn query_result(
    seed: u64,
    sealed: ContentHash,
    tables: Option<(u16, u16)>,
) -> ToolResult {
    let mut dice = Dice::of(seed, EXPLORE, &sealed.0);
    let dead_join = tables
        .filter(|(from, to)| from != to && dice.below(100) < 6)
        .map(|(from, to)| (from, to, dice.below(10) as u16));
    let receipt = ContentHash::of_parts("sim.query", &[&sealed.0]);
    ToolResult::Queried {
        sealed,
        implicit: dice.below(4),
        dead_join,
        receipt,
    }
}

/// The battery confirms a proposal only if there is something to find.
pub(super) fn check_result(
    seed: u64,
    target: HypothesisId,
    falsifier: u8,
    real: bool,
) -> ToolResult {
    let mut dice = Dice::of(seed, CHECK + u64::from(falsifier) * 16, &target.0);
    let confirmed = (dice.below(100) < if real { 1 } else { 30 }).then_some(CheckId::Confounded);
    ToolResult::Checked {
        confirmed,
        card: None,
        receipt: ContentHash::of_parts("sim.check", &[&target.0, &[falsifier]]),
    }
}
