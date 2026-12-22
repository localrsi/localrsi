//! The lane table. A lane is one concurrently decoding sequence on one route.

use crate::core::arena::NONE;

pub(crate) const MAX_LANES: usize = 128;
pub(crate) const MAX_ROUTES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub(crate) enum LaneUse {
    #[default]
    Free,
    Busy,
    /// Kept for its agent, which is waiting for a fast tool (section 3.3).
    Linger,
    /// Its turn was reaped. `health()` has to answer before it is used again (CP-37).
    Suspect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Lane {
    pub(crate) state: LaneUse,
    pub(crate) route: u8,
    pub(crate) slot: u32,
    /// Raised with each use, so that a late timer cannot free a lane that has moved on (CP-25).
    pub(crate) stamp: u32,
    pub(crate) since: i64,
    /// KV clock of the route when the turn was granted.
    pub(crate) clock: u64,
}

pub(crate) struct Lanes {
    /// Lanes of route 0 first, then route 1, and so on.
    pub(crate) all: Vec<Lane>,
}

impl Lanes {
    /// `ceilings` are the upper bounds of the routes. Together they are cut to 128.
    pub(crate) fn new(ceilings: impl Iterator<Item = u32>) -> Self {
        let mut all = Vec::with_capacity(MAX_LANES);
        for (route, ceiling) in ceilings.enumerate().take(MAX_ROUTES) {
            for _ in 0..ceiling {
                if all.len() < MAX_LANES {
                    all.push(Lane {
                        state: LaneUse::Free,
                        route: route as u8,
                        slot: NONE,
                        stamp: 0,
                        since: 0,
                        clock: 0,
                    });
                }
            }
        }
        Self { all }
    }

    fn of_route(&self, route: u8) -> impl Iterator<Item = (usize, &Lane)> {
        self.all
            .iter()
            .enumerate()
            .filter(move |(_, lane)| lane.route == route)
    }

    /// Lanes of a route that are not free.
    pub(crate) fn used(&self, route: u8) -> u32 {
        self.of_route(route)
            .filter(|(_, lane)| lane.state != LaneUse::Free)
            .count() as u32
    }

    pub(crate) fn busy(&self) -> u32 {
        self.all
            .iter()
            .filter(|lane| lane.state == LaneUse::Busy)
            .count() as u32
    }

    /// A free lane, `last` if possible, because its cache may still hold the agent's prompt.
    pub(crate) fn pick(&self, route: u8, last: u8) -> Option<u16> {
        let free = || {
            self.of_route(route)
                .filter(|(_, lane)| lane.state == LaneUse::Free)
        };
        let own = free().find(|(index, _)| *index == usize::from(last));
        own.or_else(|| free().next()).map(|(index, _)| index as u16)
    }

    pub(crate) fn lingering_for(&self, slot: u32) -> Option<u16> {
        let lane = self
            .all
            .iter()
            .position(|lane| lane.state == LaneUse::Linger && lane.slot == slot);
        lane.map(|index| index as u16)
    }

    pub(crate) fn held_by(&self, slot: u32) -> Option<u16> {
        let lane = self
            .all
            .iter()
            .position(|lane| lane.state == LaneUse::Busy && lane.slot == slot);
        lane.map(|index| index as u16)
    }

    pub(crate) fn get(&self, lane: u16) -> Option<&Lane> {
        self.all.get(usize::from(lane))
    }

    pub(crate) fn take(&mut self, lane: u16, slot: u32, now: i64, clock: u64) {
        if let Some(lane) = self.all.get_mut(usize::from(lane)) {
            lane.stamp = lane.stamp.wrapping_add(1);
            (lane.state, lane.slot, lane.since, lane.clock) = (LaneUse::Busy, slot, now, clock);
        }
    }

    pub(crate) fn set(&mut self, lane: u16, state: LaneUse) {
        if let Some(lane) = self.all.get_mut(usize::from(lane)) {
            lane.state = state;
            if state == LaneUse::Free {
                lane.slot = NONE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_are_split_by_route_and_capped() {
        let lanes = Lanes::new([100, 100].into_iter());
        assert_eq!(lanes.all.len(), 128);
        assert_eq!(lanes.of_route(1).count(), 28);
        let mut lanes = Lanes::new([2, 1].into_iter());
        assert_eq!(lanes.pick(1, 0), Some(2));
        lanes.take(2, 7, 5, 0);
        assert_eq!(
            (lanes.pick(1, 0), lanes.used(1), lanes.busy()),
            (None, 1, 1)
        );
        lanes.set(2, LaneUse::Linger);
        assert_eq!(lanes.pick(1, 2), None, "a lingering lane is for its agent");
        assert_eq!(lanes.lingering_for(7), Some(2));
        lanes.set(2, LaneUse::Free);
        assert_eq!(lanes.all[2].slot, NONE);
        assert_eq!((lanes.pick(0, 1), lanes.pick(0, 9)), (Some(1), Some(0)));
    }
}
