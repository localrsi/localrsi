//! The state of the swarm: plain data with one owner (CP-10).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use localrsi_types::{
    control::{CommandAck, CommandActor, CommandRefusal, ControlCommand},
    id::{AgentId, ContentHash, RunId, StepId},
    swarm::{AgentLimits, BudgetSpec, ControlPolicy, RunPhase, StopReason},
    verify::CheckId,
};
use serde::{Deserialize, Serialize};

use super::{
    arena::{self, AgentSlot, Archetype, SLOTS, SlotState, flag},
    event::{CloseTrigger, HostReading, TimerKey, TurnKey},
    fsm,
    fx::ONE,
    hyps::Hypotheses,
};
use crate::{
    runtime::{breaker::Breaker, budget::Budget, memory::Governor},
    scheduler::{
        affinity::Recent,
        drr::Flows,
        lanes::{LaneUse, Lanes, MAX_ROUTES},
        warm::KvClock,
    },
    search::{
        archive::Archive,
        bandit::{Arm, IslandArm},
        blackboard::{Board, CardFact, DiscoveryWitness},
        island::{MAX_ISLANDS, SearchSpace},
        migration::Guard,
        route::RouteArm,
        rung::{RungBook, rung_ends},
    },
};

/// Raised whenever the reducer gives another state for the same log. A resume needs an equal one.
///
/// 2: a wait after a refused call is the server's wait plus jitter, a query whose groups cannot be
/// counted ends its agent, and commands are told apart by their sender too.
///
/// 3: a step that ends without its turn pays for every try of it and for the turns before (`11f`,
/// H-4), and an illegal event waits for the turn that is in flight if somebody may bill it.
pub(crate) const REDUCER_VERSION: u32 = 3;
/// Skeptics that may be live at once, whatever the number of candidates.
pub(crate) const MAX_SKEPTICS: u32 = 128;
/// CP-73.
pub(crate) const SKEPTIC_TURNS: u16 = 6;
pub(crate) const SKEPTIC_TOOL_CALLS: u16 = 10;
/// Newest answers to commands in memory. All of them are in `control_commands` (CP-161).
pub(crate) const COMMANDS: usize = 64;

/// The answer to an operator command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Answered {
    pub(crate) id: u64,
    pub(crate) actor: CommandActor,
    /// [`payload_digest`] of the command.
    pub(crate) digest: ContentHash,
    pub(crate) ack: CommandAck,
}

impl Answered {
    /// What a command with the same sender and ID gets.
    pub(crate) fn repeat(&self, digest: ContentHash) -> CommandAck {
        if self.digest == digest {
            self.ack
        } else {
            CommandAck::Refused {
                reason: CommandRefusal::Conflict,
            }
        }
    }
}

/// Tells two commands with the same ID apart.
pub(crate) fn payload_digest(command: &ControlCommand) -> ContentHash {
    // `u64::MAX` is no value of any field.
    const NONE: u64 = u64::MAX;
    let (name, values) = match *command {
        ControlCommand::Pause => ("pause", [NONE; 3]),
        ControlCommand::Resume => ("resume", [NONE; 3]),
        ControlCommand::BoostIsland {
            island,
            factor_milli,
            epochs,
        } => (
            "boost_island",
            [island.into(), factor_milli.into(), epochs.into()],
        ),
        ControlCommand::MuteIsland { island, epochs } => (
            "mute_island",
            [island.into(), epochs.map_or(NONE, u64::from), NONE],
        ),
        ControlCommand::SetLlmConcurrency { lanes } => {
            ("set_llm_concurrency", [lanes.into(), NONE, NONE])
        }
        ControlCommand::TriggerEarlyFreeze => ("trigger_early_freeze", [NONE; 3]),
        ControlCommand::DrainGracefully => ("drain_gracefully", [NONE; 3]),
        ControlCommand::DumpDiagnostics => ("dump_diagnostics", [NONE; 3]),
    };
    let [a, b, c] = values.map(u64::to_le_bytes);
    ContentHash::of_parts("localrsi.command.v1", &[name.as_bytes(), &a, &b, &c])
}

/// Everything that determines the run, apart from the events. First row of the log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RunHeader {
    pub(crate) reducer_version: u32,
    pub(crate) run_id: RunId,
    pub(crate) seed: u64,
    pub(crate) config_hash: ContentHash,
    /// Keys the INJ-01 markers (CP-21).
    pub(crate) nonce_key: ContentHash,
    pub(crate) trajectories: u32,
    pub(crate) skeptics_per_candidate: u8,
    pub(crate) migration_interval: u32,
    pub(crate) archive_max_cells: u32,
    pub(crate) limits: AgentLimits,
    pub(crate) policy: ControlPolicy,
    pub(crate) budget: BudgetSpec,
    /// 1 to 8, in a fixed order.
    pub(crate) routes: Vec<RouteHeader>,
    pub(crate) space: SearchSpace,
    pub(crate) levels: PromptLevels,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RouteHeader {
    pub(crate) model: String,
    /// Model ID and weights, part of every `input_hash` (CP-20).
    pub(crate) model_hash: ContentHash,
    pub(crate) base_weights: Option<ContentHash>,
    pub(crate) adapter: Option<ContentHash>,
    pub(crate) adapter_version: u64,
    pub(crate) lanes: u32,
    pub(crate) cost_milli: u32,
    pub(crate) falsify: bool,
    pub(crate) context_tokens: u32,
    pub(crate) max_output: u32,
    pub(crate) prefix_cache: bool,
    /// The server keeps the cache in the lane, so lanes may linger.
    pub(crate) lane_cache: bool,
    /// Several adapters can be served at once (CP-33).
    pub(crate) hot_swap: bool,
    /// Routes with the same number share one server.
    pub(crate) server: u8,
    /// `localrsi` started the server and may restart it (CP-124).
    pub(crate) owned: bool,
    /// Micro-dollars per million tokens.
    pub(crate) price_prompt: u64,
    pub(crate) price_completion: u64,
}

impl RouteHeader {
    pub(crate) const fn price(&self, prompt: u64, completion: u64) -> u64 {
        (prompt * self.price_prompt + completion * self.price_completion).div_ceil(1_000_000)
    }
}

/// Hashes of the shared prompt levels 1 to 3 (section 3.4). The texts are blobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PromptLevels {
    /// Scout and Skeptic.
    pub(crate) system: [ContentHash; 2],
    /// Schema pack per island.
    pub(crate) islands: Vec<ContentHash>,
    /// By [`Archetype`].
    pub(crate) archetypes: [ContentHash; 5],
}

pub(crate) struct IslandState {
    pub(crate) arm: IslandArm,
    /// The share after boosts. Drives the scheduler, not the bandit, so a boost cannot compound.
    pub(crate) effective: i64,
    /// Next unused focus.
    pub(crate) cursor: u32,
    /// Agents in `Parked`, by ordinal (CP-61).
    pub(crate) parked: BTreeSet<(u32, u32)>,
    /// First epoch in which it is not muted any more. `u32::MAX` is "until boosted".
    pub(crate) muted_until: u32,
    pub(crate) boost_milli: u32,
    pub(crate) boosted_until: u32,
}

impl IslandState {
    pub(crate) const fn is_muted(&self, epoch: u32) -> bool {
        epoch < self.muted_until
    }
}

pub(crate) struct RouteState {
    /// Lanes that may be granted now.
    pub(crate) lanes: u32,
    /// What the backend reports, at most the configured maximum.
    pub(crate) ceiling: u32,
    /// A failure happened in this epoch, so the lanes do not grow at its close.
    pub(crate) troubled: bool,
    /// Taken out after a refusal that cannot heal.
    pub(crate) removed: bool,
    pub(crate) breaker: Breaker,
    pub(crate) kv: KvClock,
    pub(crate) recent: Recent,
    pub(crate) arms: [RouteArm; 3],
    pub(crate) adapter: Option<ContentHash>,
    pub(crate) adapter_version: u64,
    /// Loaded, becomes current at the next close.
    pub(crate) adapter_next: Option<(u64, ContentHash)>,
    /// Until then agents with a warm mark may finish on the version before (CQ-20).
    pub(crate) drain_until: i64,
    pub(crate) adapter_before: (u64, Option<ContentHash>),
}

/// Which adapter a server without hot swap is on (CP-33).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Tenure {
    pub(crate) route: u8,
    pub(crate) turns: u32,
    pub(crate) since: i64,
}

/// A finished turn that waits for the close of its epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Applied {
    pub(crate) step: StepId,
    pub(crate) slot: u32,
    pub(crate) agent: AgentId,
    pub(crate) stream: u32,
    pub(crate) island: u8,
    pub(crate) route: u8,
    /// 0 breadth, 1 depth, 2 falsify.
    pub(crate) context: u8,
    pub(crate) cost: u32,
    /// Row of the hypothesis table.
    pub(crate) claim: u32,
    pub(crate) result: AppliedResult,
    pub(crate) card: Option<CardFact>,
    pub(crate) receipt: ContentHash,
    /// The claim was an audit sample of the novelty gate (CP-51).
    pub(crate) audited: bool,
    /// Insertion order, used only by a mutant of section 11.3.
    pub(crate) arrival: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AppliedResult {
    /// A query or transform that tested nothing. `(from, to, overlap)` of a dead join.
    Explored(Option<(u16, u16, u16)>),
    Tested {
        rejected: Option<CheckId>,
    },
    /// The measurement failed. The claim stays in M.
    Abandoned,
    /// The novelty gate knew it.
    Repeated,
    Invalid,
    Checked {
        confirmed: Option<CheckId>,
    },
    Answered,
}

/// An agent that ended in this epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Ended {
    pub(crate) agent: AgentId,
    pub(crate) slot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Counters {
    /// Distinct hypotheses, implicit ones included.
    pub(crate) m_run: u64,
    pub(crate) stale: u64,
    pub(crate) illegal: u64,
    pub(crate) duplicates: u64,
    pub(crate) near_rejections: u64,
    pub(crate) audited: u32,
    pub(crate) audited_admitted: u32,
    pub(crate) candidates: u32,
    pub(crate) survived: u32,
    pub(crate) refuted: u32,
    pub(crate) turns: u64,
    pub(crate) scouts: u32,
    pub(crate) skeptics: u32,
    pub(crate) quarantined: u32,
    pub(crate) wasted_tokens: u64,
    pub(crate) migrations: u32,
    /// Answers that were withheld because their groups could not be added to `M`.
    pub(crate) uncountable: u64,
}

/// Why no turn is granted. The run is paused while any bit is set.
pub(crate) mod pause {
    pub(crate) const OPERATOR: u8 = 1 << 0;
    pub(crate) const DISK: u8 = 1 << 1;
    pub(crate) const THERMAL: u8 = 1 << 2;
    pub(crate) const BATTERY: u8 = 1 << 3;
    pub(crate) const BACKEND: u8 = 1 << 4;
    pub(crate) const MEMORY: u8 = 1 << 5;
    /// Too many agents were quarantined, so the fault is not in the agents (CP-123).
    pub(crate) const FAULTS: u8 = 1 << 6;
}

/// Slow host conditions of section 8.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct HostState {
    pub(crate) last: HostReading,
    /// Upper bound on lanes from heat and memory pressure. 0 is "none".
    pub(crate) lane_cap: u32,
    pub(crate) hot_since: i64,
    pub(crate) calm_since: i64,
    pub(crate) swap_base: u64,
    pub(crate) swap_at: i64,
}

/// One planted bug of section 11.3 at a time, only in tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "the simulation shell plants the others")]
pub(crate) enum Mutant {
    FreeLaneOnCancel,
    EffectsBeforeCommit,
    RegisterAfterResult,
    ArrivalOrder,
    JoinCancelled,
    SkipAging,
    AnyToken,
    LeakStatement,
    OpenBeforeCharge,
    ForgetBackoff,
}

pub(crate) struct SwarmState {
    pub(crate) header: RunHeader,
    /// Turns after which each rung ends.
    pub(crate) rung_ends: [u16; 3],
    pub(crate) lsn: u64,
    pub(crate) now: i64,
    pub(crate) run_epoch: u64,
    pub(crate) phase: RunPhase,
    pub(crate) pause: u8,
    pub(crate) draining: bool,
    /// The open epoch, from 1.
    pub(crate) epoch: u32,
    pub(crate) epoch_since: i64,
    pub(crate) slots: Box<[AgentSlot]>,
    /// Free slots, lowest last.
    pub(crate) free: Vec<u32>,
    pub(crate) counts: [u32; fsm::STATES],
    /// Live Scouts per rung, and live Skeptics.
    pub(crate) live_scouts: [u32; 3],
    pub(crate) live_skeptics: u32,
    pub(crate) hyps: Hypotheses,
    /// Rows with Skeptics that are not decided yet.
    pub(crate) challenges: Vec<u32>,
    pub(crate) archive: Archive,
    pub(crate) board: Board,
    /// `(table, table)` of a join that came back almost empty, and who saw it first.
    pub(crate) dead_joins: BTreeMap<(u16, u16), (u32, u16)>,
    /// Unsupported hypotheses per `(entity, measure, family)`.
    pub(crate) null_areas: BTreeMap<(u16, u16, u8), u16>,
    /// Published hypotheses per `(entity, measure, family)` (CP-41).
    pub(crate) area_counts: BTreeMap<(u16, u16, u8), u16>,
    pub(crate) islands: Vec<IslandState>,
    pub(crate) routes: Vec<RouteState>,
    pub(crate) tenure: [Tenure; MAX_ROUTES],
    pub(crate) rungs: [RungBook; 2],
    pub(crate) guard: Guard,
    /// The two islands with the highest index, one bit each (class `P1`).
    pub(crate) hot_islands: u16,
    /// Turns applied since the last migration.
    pub(crate) since_migration: u32,
    /// Close from which near duplicates need a distance of 1 (CP-51).
    pub(crate) tight_since: u32,
    pub(crate) lanes: Lanes,
    pub(crate) flows: Flows,
    /// When waiting agents were last looked at for ageing (CP-35).
    pub(crate) aged_at: i64,
    pub(crate) applied: Vec<Applied>,
    pub(crate) ended: Vec<Ended>,
    pub(crate) suspects: u32,
    pub(crate) budget: Budget,
    pub(crate) governor: Governor,
    pub(crate) host: HostState,
    pub(crate) commands: VecDeque<Answered>,
    pub(crate) early_freeze: bool,
    /// Something waits for the next close: a steering command, a phase, or a lost route.
    pub(crate) boundary: Option<CloseTrigger>,
    /// The last close moved nobody, so another one would not either.
    pub(crate) stuck: bool,
    /// Set by `SetLlmConcurrency`. 0 is "no limit".
    pub(crate) operator_lanes: u32,
    pub(crate) counters: Counters,
    #[cfg(test)]
    pub(crate) mutant: Option<Mutant>,
}

/// Routes that can take a turn now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct OpenRoutes {
    /// Bit per route.
    pub(crate) routes: u8,
    /// CP-34: Skeptics hold their half of the lanes and a Scout waits.
    pub(crate) skeptics_full: bool,
}

impl OpenRoutes {
    pub(crate) const fn allows(self, slot: &AgentSlot) -> bool {
        self.routes & (1 << slot.backend) != 0 && !(self.skeptics_full && slot.is_skeptic())
    }
}

impl SwarmState {
    pub(crate) fn new(header: RunHeader, now: i64) -> Self {
        let islands = header.space.islands.len().clamp(1, MAX_ISLANDS);
        let equal = IslandArm {
            arm: Arm::default(),
            share: ONE / islands as i64,
            owed: 0,
        };
        let routes: Vec<RouteState> = header
            .routes
            .iter()
            .take(MAX_ROUTES)
            .map(|route| RouteState {
                lanes: route.lanes,
                ceiling: route.lanes,
                troubled: false,
                removed: false,
                breaker: Breaker::default(),
                kv: KvClock::new(route.lanes, route.context_tokens, route.prefix_cache),
                recent: Recent::default(),
                arms: [RouteArm::default(); 3],
                adapter: route.adapter,
                adapter_version: route.adapter_version,
                adapter_next: None,
                drain_until: i64::MIN,
                adapter_before: (0, None),
            })
            .collect();
        Self {
            rung_ends: rung_ends(header.limits.max_steps),
            lsn: 0,
            now,
            run_epoch: 0,
            phase: RunPhase::Profile,
            pause: 0,
            draining: false,
            epoch: 1,
            epoch_since: now,
            slots: arena::arena(),
            free: (0..SLOTS as u32).rev().collect(),
            counts: [0; fsm::STATES],
            live_scouts: [0; 3],
            live_skeptics: 0,
            hyps: Hypotheses::new(),
            challenges: Vec::new(),
            archive: Archive::new(header.archive_max_cells),
            board: Board::new(),
            dead_joins: BTreeMap::new(),
            null_areas: BTreeMap::new(),
            area_counts: BTreeMap::new(),
            islands: (0..islands)
                .map(|_| IslandState {
                    arm: equal,
                    effective: equal.share,
                    cursor: 0,
                    parked: BTreeSet::new(),
                    muted_until: 0,
                    boost_milli: 1_000,
                    boosted_until: 0,
                })
                .collect(),
            lanes: Lanes::new(header.routes.iter().map(|route| route.lanes)),
            routes,
            tenure: [Tenure::default(); MAX_ROUTES],
            rungs: [RungBook::default(), RungBook::default()],
            guard: Guard::new(),
            hot_islands: 0,
            since_migration: 0,
            tight_since: u32::MAX,
            flows: Flows::new(),
            aged_at: now,
            applied: Vec::new(),
            ended: Vec::new(),
            suspects: 0,
            budget: Budget::new(&header.budget, now),
            governor: Governor::default(),
            host: HostState::default(),
            commands: VecDeque::with_capacity(COMMANDS),
            early_freeze: false,
            boundary: None,
            stuck: false,
            operator_lanes: 0,
            counters: Counters::default(),
            header,
            #[cfg(test)]
            mutant: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn mutated(&self, mutant: Mutant) -> bool {
        self.mutant == Some(mutant)
    }

    #[cfg(not(test))]
    pub(crate) const fn mutated(&self, _: Mutant) -> bool {
        false
    }

    /// Proof for the blackboard that the run has not been frozen (section 4.4).
    pub(crate) const fn witness(&self) -> DiscoveryWitness<'_> {
        DiscoveryWitness::lent_by(self)
    }

    pub(crate) fn slot(&self, index: u32) -> Option<&AgentSlot> {
        self.slots.get(index as usize)
    }

    /// The answer to a command, if it is one of the newest.
    pub(crate) fn answered(&self, actor: CommandActor, id: u64) -> Option<&Answered> {
        let same = |known: &&Answered| (known.actor, known.id) == (actor, id);
        self.commands.iter().find(same)
    }

    /// The slot that a completion names, unless the completion is stale (CP-07).
    pub(crate) fn fresh(&self, key: TurnKey) -> Option<&AgentSlot> {
        self.slot(key.slot).filter(|slot| {
            slot.generation == key.generation && slot.turn == key.turn && !slot.is_vacant()
        })
    }

    pub(crate) const fn count(&self, state: SlotState) -> u32 {
        self.counts[state as usize]
    }

    pub(crate) fn live(&self) -> u32 {
        (0..fsm::STATES)
            .take(SlotState::Finished as usize)
            .map(|state| self.counts[state])
            .sum()
    }

    pub(crate) fn in_flight(&self) -> u32 {
        [
            SlotState::Leased,
            SlotState::Generating,
            SlotState::AwaitSql,
            SlotState::AwaitTransform,
            SlotState::AwaitVerify,
        ]
        .into_iter()
        .map(|state| self.count(state))
        .sum()
    }

    pub(crate) fn active(&self) -> u32 {
        self.in_flight() + self.count(SlotState::Ready) + self.count(SlotState::Backoff)
    }

    /// Active agents that no stop is waiting for. The same in every replay, whoever is in flight.
    pub(crate) fn staying(&self) -> u32 {
        let stays = |slot: &&AgentSlot| {
            !slot.is_vacant() && fsm::is_active(slot.state) && !slot.has(flag::STOPPING)
        };
        self.slots.iter().filter(stays).count() as u32
    }

    pub(crate) fn scouts_live(&self) -> u32 {
        self.live_scouts.iter().sum()
    }

    pub(crate) const fn searching(&self) -> bool {
        matches!(self.phase, RunPhase::Scout | RunPhase::Challenge)
    }

    pub(crate) fn max_output(&self, route: u8) -> u32 {
        self.header
            .routes
            .get(usize::from(route))
            .map_or(0, |route| route.max_output)
    }

    /// Lanes that may be granted at this moment, over all routes.
    pub(crate) fn lane_limit(&self) -> u32 {
        let routes: u32 = self
            .routes
            .iter()
            .filter(|route| !route.removed)
            .map(|route| route.lanes)
            .sum();
        let mut limit = routes.min(self.governor.lane_limit());
        for cap in [self.host.lane_cap, self.operator_lanes] {
            if cap > 0 {
                limit = limit.min(cap);
            }
        }
        limit.max(1)
    }

    /// Everything that has to be true before any turn can be granted.
    pub(crate) fn may_grant(&self) -> bool {
        self.is_granting()
            && self.count(SlotState::Leased) < self.governor.builders()
            && self.lanes.busy() < self.lane_limit()
    }

    /// Whether a lane that becomes free gets another turn.
    pub(crate) fn is_granting(&self) -> bool {
        self.searching()
            && self.pause == 0
            && !self.draining
            && self.flows.ready() > 0
            && !self.governor.is_waiting_for_quiet()
    }

    /// Routes with a free lane, a breaker that lets a turn pass, and the right adapter.
    pub(crate) fn open_routes(&self) -> OpenRoutes {
        self.routes_beyond(|route| self.lanes.used(route))
    }

    /// As [`Self::open_routes`], as if no lane was in use.
    pub(crate) fn running_routes(&self) -> OpenRoutes {
        self.routes_beyond(|_| 0)
    }

    fn routes_beyond(&self, used: impl Fn(u8) -> u32) -> OpenRoutes {
        let mut routes = 0;
        for (index, route) in self.routes.iter().enumerate() {
            let used = used(index as u8);
            let lanes = route.lanes.min(route.breaker.lane_limit());
            if !route.removed && used < lanes && route.breaker.admits() && self.holds_adapter(index)
            {
                routes |= 1 << index;
            }
        }
        OpenRoutes {
            routes,
            skeptics_full: self.skeptics_full(),
        }
    }

    fn skeptics_full(&self) -> bool {
        if self.live_skeptics == 0 || self.scouts_live() == 0 {
            return false;
        }
        let limit = self.lane_limit();
        if limit < 2 {
            return false;
        }
        let holding = self.lanes.all.iter().filter(|lane| {
            lane.state == LaneUse::Busy && self.slot(lane.slot).is_some_and(AgentSlot::is_skeptic)
        });
        holding.count() as u32 >= limit.div_ceil(2) && self.scout_waits()
    }

    fn scout_waits(&self) -> bool {
        self.flows
            .len
            .iter()
            .skip(2 * MAX_ISLANDS)
            .any(|len| *len > 0)
            || self.slots.iter().any(|slot| {
                slot.state == SlotState::Ready && !slot.is_skeptic() && !slot.is_vacant()
            })
    }

    /// CP-33: a server that swaps adapters slowly stays on one while it has work, for at most
    /// `8 L` turns or 30 s, and changes only when its lanes are empty.
    fn holds_adapter(&self, route: usize) -> bool {
        let Some(header) = self.header.routes.get(route) else {
            return false;
        };
        let same = |other: &usize| {
            *other != route
                && self.header.routes[*other].server == header.server
                && !self.routes[*other].removed
        };
        if header.hot_swap || !(0..self.routes.len()).any(|other| same(&other)) {
            return true;
        }
        let tenure = self.tenure[usize::from(header.server) % MAX_ROUTES];
        let waiting = |route: usize| {
            self.slots.iter().any(|slot| {
                slot.state == SlotState::Ready
                    && usize::from(slot.backend) == route
                    && !slot.is_vacant()
            })
        };
        let over = tenure.turns >= 8 * self.routes[route].lanes.max(1)
            || self.now - tenure.since >= 30_000;
        if usize::from(tenure.route) == route {
            return !(over && (0..self.routes.len()).filter(same).any(waiting));
        }
        let current = usize::from(tenure.route);
        self.lanes.used(tenure.route) == 0 && (over || !waiting(current))
    }

    /// Turns the agent may take in total.
    pub(crate) fn turn_limit(&self, slot: &AgentSlot) -> u16 {
        if slot.is_skeptic() {
            SKEPTIC_TURNS
        } else if self.header.policy.pruning {
            self.rung_ends[usize::from(slot.rung).min(2)]
        } else {
            self.rung_ends[2]
        }
    }

    pub(crate) fn last_turn(&self, slot: &AgentSlot) -> u16 {
        if slot.is_skeptic() {
            SKEPTIC_TURNS
        } else {
            self.rung_ends[2]
        }
    }

    pub(crate) fn tool_limit(&self, slot: &AgentSlot) -> u16 {
        if slot.is_skeptic() {
            SKEPTIC_TOOL_CALLS
        } else {
            self.header.limits.max_tool_calls.min(u32::from(u16::MAX)) as u16
        }
    }

    /// Bound of section 2.3: every collection at its current capacity.
    pub(crate) fn heap_bytes(&self) -> usize {
        let maps = (self.dead_joins.len() + self.null_areas.len() + self.area_counts.len()) * 32;
        size_of_val(&*self.slots)
            + self.free.capacity() * size_of::<u32>()
            + self.hyps.bytes()
            + self.challenges.capacity() * size_of::<u32>()
            + self.archive.bytes()
            + self.board.bytes()
            + maps
            + self
                .header
                .space
                .names
                .iter()
                .map(|name| name.len() + size_of::<String>())
                .sum::<usize>()
            + self
                .header
                .space
                .islands
                .iter()
                .map(|island| island.foci.len() * 6)
                .sum::<usize>()
            + self
                .islands
                .iter()
                .map(|island| island.parked.len() * 16)
                .sum::<usize>()
            + self.rungs.iter().map(RungBook::bytes).sum::<usize>()
            + self.applied.capacity() * size_of::<Applied>()
            + self.ended.capacity() * size_of::<Ended>()
            + size_of::<Self>()
    }

    /// Whether a timer that fires now would change anything. The shell drops the others, so they
    /// do not fill the log.
    pub(crate) fn is_due(&self, timer: TimerKey) -> bool {
        match timer {
            TimerKey::Backoff { key } => self
                .fresh(key)
                .is_some_and(|slot| slot.state == SlotState::Backoff),
            TimerKey::WarmExpired { key } => self
                .fresh(key)
                .is_some_and(|slot| slot.state == SlotState::Ready && slot.has(flag::WARM)),
            TimerKey::Reaper { key } => {
                self.fresh(key).is_some_and(|slot| slot.has(flag::STOPPING))
            }
            TimerKey::Linger { lane, stamp } => self
                .lanes
                .get(lane)
                .is_some_and(|lane| lane.state == LaneUse::Linger && lane.stamp == stamp),
            TimerKey::Breaker { route, opening } => {
                let route = self.routes.get(usize::from(route));
                route.is_some_and(|route| {
                    !route.breaker.admits() && route.breaker.opening == opening
                })
            }
        }
    }

    /// Lifts the state change into the counters. Every change of `AgentSlot::state` goes through
    /// here.
    pub(crate) fn set_state(&mut self, index: u32, next: SlotState) {
        let slot = &mut self.slots[index as usize];
        let before = slot.state;
        if before == next {
            return;
        }
        let (rung, skeptic) = (usize::from(slot.rung).min(2), slot.is_skeptic());
        slot.state = next;
        slot.state_since_ms = self.now;
        self.counts[before as usize] -= 1;
        self.counts[next as usize] += 1;
        if fsm::is_terminal(next) && !fsm::is_terminal(before) {
            if skeptic {
                self.live_skeptics -= 1;
            } else {
                self.live_scouts[rung] -= 1;
            }
        }
    }

    /// Reasons are recorded once: a later stop does not replace the first.
    pub(crate) fn mark_stop(&mut self, index: u32, reason: StopReason) {
        let slot = &mut self.slots[index as usize];
        if slot.stop == 0 {
            slot.stop = fsm::stop_code(reason);
        }
    }

    /// The adapter that a step of this version runs with.
    pub(crate) fn adapter_of(&self, route: u8, version: u64) -> Option<ContentHash> {
        let route = self.routes.get(usize::from(route))?;
        if version == route.adapter_version {
            route.adapter
        } else {
            route.adapter_before.1
        }
    }

    /// Cumulative prefix hashes of a new agent (CP-30).
    pub(crate) fn prefixes(&self, route: u8, island: u8, archetype: Archetype) -> [u64; 4] {
        let zero = ContentHash([0; 32]);
        let levels = &self.header.levels;
        let route = usize::from(route);
        let adapter = self
            .routes
            .get(route)
            .and_then(|route| route.adapter)
            .unwrap_or(zero);
        let model = self
            .header
            .routes
            .get(route)
            .map_or(zero, |route| route.model_hash);
        let system = levels.system[usize::from(matches!(archetype, Archetype::Skeptic))];
        let island = levels
            .islands
            .get(usize::from(island))
            .copied()
            .unwrap_or(zero);
        let mut prefix = [0u64; 4];
        let mut before = 0u64;
        let parts: [&[&[u8]]; 3] = [
            &[&model.0, &adapter.0, &system.0],
            &[&island.0],
            &[&levels.archetypes[archetype as usize].0],
        ];
        for (level, parts) in parts.into_iter().enumerate() {
            before = extend_prefix(before, parts);
            prefix[level] = before;
        }
        prefix[3] = before;
        prefix
    }
}

/// First 8 bytes of `of_parts("localrsi.prefix.v1", [previous, bytes of the level])`.
pub(crate) fn extend_prefix(before: u64, parts: &[&[u8]]) -> u64 {
    let start = before.to_le_bytes();
    let mut all: Vec<&[u8]> = vec![&start];
    all.extend(parts);
    let hash = ContentHash::of_parts("localrsi.prefix.v1", &all);
    let mut first = [0; 8];
    first.copy_from_slice(&hash.0[..8]);
    u64::from_le_bytes(first)
}

#[cfg(test)]
pub(crate) mod tests {
    use localrsi_types::num::MicroUsd;

    use super::*;
    use crate::search::island::{partition, tests::source};

    const ZERO: ContentHash = ContentHash([0; 32]);

    pub(crate) fn route(lanes: u32) -> RouteHeader {
        RouteHeader {
            model: "test-model".to_owned(),
            model_hash: ContentHash([9; 32]),
            base_weights: None,
            adapter: None,
            adapter_version: 0,
            lanes,
            cost_milli: 1_000,
            falsify: true,
            context_tokens: 32_768,
            max_output: 384,
            prefix_cache: true,
            lane_cache: true,
            hot_swap: true,
            server: 0,
            owned: false,
            price_prompt: 0,
            price_completion: 0,
        }
    }

    /// A chain of `tables` tables with three measures each.
    pub(crate) fn header(
        seed: u64,
        trajectories: u32,
        islands: u8,
        tables: usize,
        lanes: u32,
    ) -> RunHeader {
        let chain: Vec<_> = (1..tables).map(|table| (table, table / 2, 0.9)).collect();
        let (schema, graph) = source(tables, 3, &chain);
        RunHeader {
            reducer_version: REDUCER_VERSION,
            run_id: RunId::derive(&[&seed.to_le_bytes()]),
            seed,
            config_hash: ZERO,
            nonce_key: ZERO,
            trajectories,
            skeptics_per_candidate: 2,
            migration_interval: 64,
            archive_max_cells: 10_000,
            limits: AgentLimits::default(),
            policy: ControlPolicy::default(),
            budget: BudgetSpec {
                max_wall_ms: None,
                max_tokens: None,
                max_spend: Some(MicroUsd(0)),
                min_free_disk_bytes: 0,
            },
            routes: vec![route(lanes)],
            space: partition(&schema, &graph, islands, seed),
            levels: PromptLevels {
                system: [ContentHash([1; 32]), ContentHash([2; 32])],
                islands: (0..islands)
                    .map(|island| ContentHash([10 + island; 32]))
                    .collect(),
                archetypes: [3, 4, 5, 6, 7].map(|byte| ContentHash([byte; 32])),
            },
        }
    }

    pub(crate) fn small_state() -> SwarmState {
        SwarmState::new(header(1, 16, 2, 4, 2), 0)
    }

    #[test]
    fn cp_30_prefixes_are_shared_level_by_level() {
        let state = SwarmState::new(header(1, 64, 4, 8, 2), 0);
        let of = |island, archetype| state.prefixes(0, island, archetype);
        let base = of(0, Archetype::HypothesisScout);
        let other_role = of(0, Archetype::CausalProber);
        assert_eq!(base[..2], other_role[..2]);
        assert_ne!(base[2], other_role[2]);
        let other_island = of(1, Archetype::HypothesisScout);
        assert_eq!(base[0], other_island[0]);
        assert_ne!(base[1], other_island[1]);
        // CP-81: a Skeptic shares no level with a Scout.
        let skeptic = of(0, Archetype::Skeptic);
        assert!(skeptic.iter().zip(base).all(|(a, b)| *a != b));
    }

    /// Section 2.3: arena, tables, archive, names and blackboard stay within their lines.
    #[test]
    fn the_state_is_bounded() {
        let state = SwarmState::new(header(1, 1_000, 8, 300, 16), 0);
        let bytes = state.heap_bytes();
        assert!(bytes < 5_000_000, "{bytes}");
    }
}
