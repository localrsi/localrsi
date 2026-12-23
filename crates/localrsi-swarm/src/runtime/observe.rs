//! What people see of a run: snapshots (spec `08`, section 7.4) and diagnostics (section 10).
//!
//! Both hold IDs, numbers and names of the schema. No prompt, no row and no split boundary.

use std::collections::VecDeque;

use localrsi_types::{
    control::{AgentCell, IslandView, PoolView, RouteView, SwarmSnapshot},
    num::MicroUsd,
    schema,
    swarm::RunStatus,
    time::UnixMillis,
};
use serde_json::{Value, json};

use crate::{
    core::{
        event::{Stamped, Usage},
        fsm,
        fx::ONE,
        state::SwarmState,
    },
    runtime::memory::LedgerInputs,
    scheduler::lanes::LaneUse,
};

const TURNS: usize = 64;
const RATE_MS: i64 = 60_000;

/// The last turns of one route.
#[derive(Default)]
pub(crate) struct Meter(VecDeque<(i64, Usage)>);

impl Meter {
    pub(crate) fn count(&mut self, now: i64, usage: Usage) {
        if self.0.len() == TURNS {
            self.0.pop_front();
        }
        self.0.push_back((now, usage));
    }

    /// Decoded tokens per second over at most a minute.
    fn rate(&self, now: i64) -> u32 {
        let recent = || self.0.iter().filter(|(at, _)| now - at < RATE_MS);
        let Some((first, _)) = recent().next() else {
            return 0;
        };
        let tokens: u64 = recent().map(|(_, usage)| u64::from(usage.completion)).sum();
        (tokens * 1_000 / (now - first).max(1_000) as u64).min(u64::from(u32::MAX)) as u32
    }

    fn hit_milli(&self) -> u32 {
        let sum = |part: fn(&Usage) -> u32| {
            self.0
                .iter()
                .map(|(_, usage)| u64::from(part(usage)))
                .sum::<u64>()
        };
        (sum(|usage| usage.cached) * 1_000 / sum(|usage| usage.prompt).max(1)) as u32
    }
}

pub(crate) fn snapshot(state: &SwarmState, meters: &[Meter], pools: PoolView) -> SwarmSnapshot {
    let used = state
        .slots
        .iter()
        .rposition(|slot| !slot.is_vacant())
        .map_or(0, |last| last + 1);
    let mut islands: Vec<IslandView> = state
        .islands
        .iter()
        .enumerate()
        .map(|(index, island)| IslandView {
            island: index as u32,
            share_milli: (island.effective.max(0) * 1_000 / ONE) as u32,
            mean_reward_milli: (island.arm.arm.mean().max(0) * 1_000 / ONE) as u32,
            muted: island.is_muted(state.epoch),
            ..IslandView::default()
        })
        .collect();
    for slot in state
        .slots
        .iter()
        .filter(|slot| !slot.is_vacant() && !fsm::is_terminal(slot.state))
    {
        if let Some(island) = islands.get_mut(usize::from(slot.island)) {
            island.live += 1;
            island.active += u32::from(fsm::is_active(slot.state));
        }
    }
    for (index, cells) in state
        .archive
        .coverage(&state.header.space)
        .iter()
        .enumerate()
    {
        if let Some(island) = islands.get_mut(index) {
            island.cells = *cells;
        }
    }
    let routes = state
        .routes
        .iter()
        .zip(&state.header.routes)
        .enumerate()
        .map(|(index, (route, header))| {
            let meter = meters.get(index);
            let busy = state
                .lanes
                .all
                .iter()
                .filter(|lane| usize::from(lane.route) == index && lane.state == LaneUse::Busy);
            RouteView {
                route: index as u32,
                model: header.model.clone(),
                breaker: route.breaker.state,
                lanes: if route.removed { 0 } else { route.lanes },
                lanes_busy: busy.count() as u32,
                tokens_per_second: meter.map_or(0, |meter| meter.rate(state.now)),
                cache_hit_milli: meter.map_or(0, Meter::hit_milli),
            }
        });
    let counters = &state.counters;
    SwarmSnapshot {
        schema_version: schema::SWARM_SNAPSHOT,
        run_id: state.header.run_id,
        // Known once the batch is written.
        seq: 0,
        at: UnixMillis(state.now),
        phase: state.phase,
        status: if state.pause == 0 && !state.draining {
            RunStatus::Running
        } else {
            RunStatus::Paused
        },
        epoch: state.epoch,
        m_run: counters.m_run,
        candidates: counters.candidates,
        survived: counters.survived,
        refuted: counters.refuted,
        near_rejections: counters.near_rejections,
        tokens: state.budget.tokens_settled,
        spend: MicroUsd(state.budget.spend_settled),
        diversity_milli: state.guard.milli,
        governed_bytes: state.governor.governed,
        memory: state.governor.level,
        routes: routes.collect(),
        islands,
        pools,
        agents: state.slots[..used]
            .iter()
            .map(|slot| AgentCell {
                activity: slot.state,
                skeptic: slot.is_skeptic(),
                island: slot.island,
                rung: slot.rung,
                step: slot.next_step,
                route: slot.backend,
                class: slot.class,
            })
            .collect(),
    }
}

/// `diagnostics-<lsn>.json`.
pub(crate) fn diagnostics(
    state: &SwarmState,
    recent: &VecDeque<Stamped>,
    ledger: &LedgerInputs,
    durable: u64,
) -> Value {
    let flows: Vec<Value> = state
        .flows
        .len
        .iter()
        .zip(&state.flows.ring.deficit)
        .enumerate()
        .filter(|(_, (len, _))| **len > 0)
        .map(|(flow, (len, deficit))| json!({ "flow": flow, "waiting": len, "deficit": deficit }))
        .collect();
    let lanes: Vec<Value> = state
        .lanes
        .all
        .iter()
        .enumerate()
        .filter(|(_, lane)| lane.state != LaneUse::Free)
        .map(|(index, lane)| {
            json!({ "lane": index, "route": lane.route, "use": format!("{:?}", lane.state), "slot": lane.slot, "since": lane.since })
        })
        .collect();
    let routes: Vec<Value> = state
        .routes
        .iter()
        .map(|route| {
            json!({ "lanes": route.lanes, "ceiling": route.ceiling, "removed": route.removed, "breaker": route.breaker.state, "until": route.breaker.until })
        })
        .collect();
    let counters = &state.counters;
    json!({
        "schema_version": 1,
        "run_id": state.header.run_id,
        "lsn": state.lsn,
        "durable_lsn": durable,
        "at": state.now,
        "phase": state.phase,
        "epoch": state.epoch,
        "pause_bits": state.pause,
        "agents_by_state": state.counts,
        "counters": {
            "m_run": counters.m_run, "turns": counters.turns, "scouts": counters.scouts, "skeptics": counters.skeptics,
            "candidates": counters.candidates, "survived": counters.survived, "refuted": counters.refuted,
            "quarantined": counters.quarantined, "stale": counters.stale, "illegal": counters.illegal,
            "uncountable": counters.uncountable,
        },
        "flows": flows,
        "lanes": lanes,
        "routes": routes,
        "memory": {
            "level": state.governor.level, "governed_bytes": state.governor.governed, "state": ledger.state,
            "lanes": ledger.lanes, "builders": ledger.builders, "islands": ledger.islands,
            "warm_cache": ledger.warm_cache, "batches": ledger.batches,
        },
        "recent_events": recent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::state::tests::header;

    #[test]
    fn meters_use_the_last_turns_only() {
        let mut meter = Meter::default();
        assert_eq!((meter.rate(0), meter.hit_milli()), (0, 0));
        for turn in 0..100 {
            meter.count(
                turn * 100,
                Usage {
                    prompt: 1_000,
                    cached: 750,
                    completion: 50,
                },
            );
        }
        assert_eq!(meter.hit_milli(), 750);
        // 64 turns of 50 tokens in 6.3 s.
        assert_eq!(meter.rate(9_900), 507);
        assert_eq!(meter.rate(900_000), 0, "old turns say nothing about now");
    }

    /// NFR-010 and section 7.4: under 40 KB, and CP-118: no text.
    #[test]
    fn a_full_snapshot_is_small() {
        let mut state = SwarmState::new(header(7, 1_000, 16, 40, 16), 0);
        for slot in state.slots.iter_mut() {
            slot.generation = 1;
            slot.agent_id.0[0] = 1;
        }
        let view = snapshot(&state, &[], PoolView::default());
        let bytes = size_of_val(&view)
            + size_of_val(&view.agents[..])
            + size_of_val(&view.islands[..])
            + view
                .routes
                .iter()
                .map(|route| size_of_val(route) + route.model.len())
                .sum::<usize>();
        assert!(bytes < 40_000, "{bytes}");
    }
}
