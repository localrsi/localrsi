//! Route bandit (spec `08`, section 5.3). With one route it does nothing.

use super::bandit::Arm;
use crate::core::fx::{self, ONE, Q32};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Context {
    /// Rung 0.
    Breadth,
    /// Rungs 1 and 2.
    Depth,
    /// Skeptics.
    Falsify,
}

/// Prompt tokens per decode token in the cost. A constant, because a measured ratio could not be
/// reproduced by a replay (CP-63).
const RHO: u64 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct RouteArm {
    pub(crate) arm: Arm,
    /// Weighted decode-token equivalents of the same turns.
    pub(crate) cost: Q32,
    pub(crate) owed: Q32,
}

impl RouteArm {
    pub(crate) fn update(&mut self, turns: u32, reward: Q32, cost: u64) {
        self.arm.update(turns, reward);
        self.cost += -(self.cost >> 5) + ((cost.min(1 << 24) as i64) << 20);
    }

    /// Mean cost of a turn, at least one unit.
    fn mean_cost(&self) -> Q32 {
        fx::div(self.cost, self.arm.turns).max(1)
    }
}

/// `(uncached prompt / rho + completion) * weight`, from the recorded usage.
#[must_use]
pub(crate) fn cost(uncached: u32, completion: u32, weight_milli: u32) -> u64 {
    (u64::from(uncached) / RHO + u64::from(completion)) * u64::from(weight_milli) / 1_000
}

/// 5% of the choices of each context go to every allowed route (CP-65).
const FLOOR: Q32 = ONE / 20;

/// Picks a route among `allowed` (one bit each). `avoid` is honored when another one is allowed
/// (CP-64).
pub(crate) fn choose(arms: &mut [RouteArm], allowed: u8, avoid: Option<u8>) -> u8 {
    let bit = |route: usize| 1u8 << route;
    let mut mask = allowed;
    if let Some(avoid) = avoid
        && mask & !bit(usize::from(avoid)) != 0
    {
        mask &= !bit(usize::from(avoid));
    }
    let open = |route: &usize| mask & bit(*route) != 0;
    if mask.count_ones() <= 1 {
        return mask.trailing_zeros().min(7) as u8;
    }
    for (_, arm) in arms.iter_mut().enumerate().filter(|(route, _)| open(route)) {
        arm.owed += FLOOR;
    }
    let owed = (0..arms.len())
        .filter(open)
        .filter(|route| arms[*route].owed >= ONE)
        .max_by_key(|route| (arms[*route].owed, usize::MAX - route));
    if let Some(route) = owed {
        arms[route].owed -= ONE;
        return route as u8;
    }
    let tried = |route: &usize| arms[*route].arm.turns > 0;
    let total: Q32 = (0..arms.len())
        .filter(open)
        .map(|route| arms[route].arm.turns)
        .sum();
    let cheapest = (0..arms.len())
        .filter(open)
        .filter(tried)
        .map(|route| arms[route].mean_cost())
        .min()
        .unwrap_or(1);
    let index = |route: usize| {
        if !tried(&route) {
            return Q32::MAX;
        }
        let relative = fx::div(cheapest, arms[route].mean_cost());
        fx::mul(arms[route].arm.index(total), relative)
    };
    let best = (0..arms.len())
        .filter(open)
        .max_by_key(|route| (index(*route), usize::MAX - route));
    best.unwrap_or(0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cheap_route_wins_at_equal_quality_and_all_keep_a_floor() {
        let mut arms = [RouteArm::default(); 3];
        let mut picks = [0u32; 3];
        for _ in 0..2_000 {
            let route = usize::from(choose(&mut arms, 0b111, None));
            picks[route] += 1;
            arms[route].update(1, ONE / 4, [400, 100, 400][route]);
        }
        assert!(picks[1] > picks[0] + picks[2], "{picks:?}");
        assert!(
            picks.iter().all(|count| *count >= 2_000 / 20 - 2),
            "{picks:?}"
        );
    }

    #[test]
    fn restrictions_are_honored() {
        let mut arms = [RouteArm::default(); 2];
        assert_eq!(choose(&mut arms, 0b01, None), 0);
        for _ in 0..50 {
            assert_eq!(
                choose(&mut arms, 0b11, Some(0)),
                1,
                "CP-64: another model if there is one"
            );
            assert_eq!(
                choose(&mut arms, 0b01, Some(0)),
                0,
                "the only one is used anyway"
            );
        }
        assert_eq!(cost(2_000, 300, 1_000), 400);
        assert_eq!(cost(2_000, 300, 2_500), 1_000);
    }
}
