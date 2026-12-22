//! Island bandit (spec `08`, section 5.1). Q32.32 throughout.

use localrsi_types::swarm::BanditKind;

use crate::core::{
    fx::{self, ONE, Q32},
    rng::Stream,
};

/// 31/32: a memory of 32 epochs. Without it an island that ran dry would be paid for old finds.
const DISCOUNT_SHIFT: u32 = 5;
const TENTHS: Q32 = ONE / 10;

/// `0.6 V + 0.4 G` of one applied turn.
#[must_use]
pub(crate) fn reward(admitted: bool, opened: bool, gain: u32) -> Q32 {
    let value = if admitted { 6 * TENTHS } else { 0 };
    let growth = if opened {
        4 * TENTHS
    } else {
        4 * TENTHS / 64 * i64::from(gain.min(64))
    };
    value + growth
}

/// Taken back when a Skeptic refutes an admitted hypothesis.
pub(crate) const CLAWBACK: Q32 = 6 * TENTHS;

/// Discounted UCB1 statistics of one arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Arm {
    pub(crate) turns: Q32,
    pub(crate) reward: Q32,
}

impl Arm {
    pub(crate) fn update(&mut self, turns: u32, reward: Q32) {
        self.turns += -(self.turns >> DISCOUNT_SHIFT) + (i64::from(turns) << 32);
        self.reward = (self.reward - (self.reward >> DISCOUNT_SHIFT) + reward).max(0);
    }

    /// `S / N + sqrt(ln(total) / 2N)`. An arm that was never tried is infinitely attractive.
    pub(crate) fn index(&self, total: Q32) -> Q32 {
        if self.turns <= 0 {
            return Q32::MAX;
        }
        self.mean()
            .saturating_add(fx::ucb_radius(total, self.turns))
    }

    pub(crate) fn mean(&self) -> Q32 {
        fx::div(self.reward, self.turns)
    }

    /// The `a`-th smallest of `a + b - 1` uniform draws is Beta(a, b), without floats (CP-59).
    pub(crate) fn sample(&self, stream: &mut Stream) -> u64 {
        let count = |value: Q32| ((value >> 32).max(0) + 1).min(128) as usize;
        let a = count(self.reward);
        let b = count(self.turns.saturating_sub(self.reward));
        let mut draws: Vec<u64> = (0..a + b - 1).map(|_| stream.bits()).collect();
        draws.sort_unstable();
        draws[a - 1]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IslandArm {
    pub(crate) arm: Arm,
    /// Share of all lane time. Drives the scheduler.
    pub(crate) share: Q32,
    /// Places the floor owes to this island.
    pub(crate) owed: Q32,
}

/// `1 / 4I`: a quarter of all places is given out by the floor.
#[must_use]
pub(crate) const fn floor_share(islands: usize) -> Q32 {
    ONE / (4 * islands as i64)
}

pub(crate) struct Choice<'a> {
    pub(crate) kind: BanditKind,
    pub(crate) seed: u64,
    pub(crate) epoch: u32,
    /// Turns of an agent's first rung.
    pub(crate) rung_turns: u32,
    /// Agents that could start now, per island. 0 for a muted island.
    pub(crate) waiting: &'a mut [u32],
}

/// Fills `places` one by one and returns the island of each. The choice lowers that island's own
/// index, so one island cannot take them all.
pub(crate) fn choose(arms: &mut [IslandArm], places: u32, choice: &mut Choice<'_>) -> Vec<u8> {
    let floor = floor_share(arms.len());
    let mut given = Vec::new();
    let mut pending: Vec<Q32> = arms.iter().map(|arm| arm.arm.turns).collect();
    let mut stream = Stream::new(choice.seed, "thompson", u64::from(choice.epoch), 0);
    for _ in 0..places {
        let open = |island: &usize| choice.waiting[*island] > 0;
        if !(0..arms.len()).any(|island| open(&island)) {
            break;
        }
        for (island, arm) in arms.iter_mut().enumerate() {
            // An island without agents earns no claim on later places.
            if choice.waiting[island] > 0 {
                arm.owed += floor;
            }
        }
        let owed = (0..arms.len())
            .filter(open)
            .filter(|island| arms[*island].owed >= ONE)
            .max_by_key(|island| (arms[*island].owed, usize::MAX - island));
        let island = owed.or_else(|| {
            let candidates = (0..arms.len()).filter(open);
            let total: Q32 = pending.iter().sum();
            match choice.kind {
                BanditKind::DiscountedUcb => candidates.max_by_key(|island| {
                    let index = if pending[*island] <= 0 {
                        Q32::MAX
                    } else {
                        let mean = arms[*island].arm.mean();
                        mean.saturating_add(fx::ucb_radius(total, pending[*island]))
                    };
                    (index, usize::MAX - island)
                }),
                BanditKind::Thompson => candidates
                    .map(|island| (arms[island].arm.sample(&mut stream), island))
                    .max_by_key(|(draw, island)| (*draw, usize::MAX - island))
                    .map(|(_, island)| island),
                BanditKind::Equal => candidates.min_by_key(|island| (pending[*island], *island)),
            }
        });
        let Some(island) = island else { break };
        if owed.is_some() {
            arms[island].owed -= ONE;
        }
        pending[island] += i64::from(choice.rung_turns) << 32;
        choice.waiting[island] -= 1;
        given.push(island as u8);
    }
    given
}

/// `share = (3 share + floor + (1 - I floor) places_i / places) / 4`. The shares add up to 1.
pub(crate) fn update_shares(arms: &mut [IslandArm], given: &[u8]) {
    if given.is_empty() {
        return;
    }
    let floor = floor_share(arms.len());
    let rest = ONE - floor * arms.len() as i64;
    for (island, arm) in arms.iter_mut().enumerate() {
        let count = given
            .iter()
            .filter(|other| usize::from(**other) == island)
            .count() as i64;
        arm.share = (3 * arm.share + floor + rest * count / given.len() as i64) / 4;
    }
    normalize(arms);
}

/// Shares sum to exactly 1 and none is below the floor.
pub(crate) fn normalize(arms: &mut [IslandArm]) {
    let floor = floor_share(arms.len());
    for arm in arms.iter_mut() {
        arm.share = arm.share.max(floor);
    }
    let sum: Q32 = arms.iter().map(|arm| arm.share).sum();
    let spare = sum - floor * arms.len() as i64;
    let rest = ONE - floor * arms.len() as i64;
    let equal = ONE / arms.len().max(1) as i64;
    for arm in arms.iter_mut() {
        arm.share = if spare > 0 {
            floor + fx::mul(rest, fx::div(arm.share - floor, spare))
        } else {
            equal
        };
    }
    // Rounding down loses a few units of 2^-32. The first island gets them.
    let lost = ONE - arms.iter().map(|arm| arm.share).sum::<Q32>();
    if let Some(first) = arms.first_mut() {
        first.share += lost;
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn arms(count: usize) -> Vec<IslandArm> {
        vec![
            IslandArm {
                arm: Arm::default(),
                share: ONE / count as i64,
                owed: 0
            };
            count
        ]
    }

    fn choice<'a>(kind: BanditKind, epoch: u32, waiting: &'a mut [u32]) -> Choice<'a> {
        Choice {
            kind,
            seed: 1,
            epoch,
            rung_turns: 4,
            waiting,
        }
    }

    #[test]
    fn rewards_match_the_weights() {
        assert_eq!(reward(true, true, 0), 10 * TENTHS);
        assert_eq!(reward(false, false, 0), 0);
        assert!(reward(true, false, 64) <= 10 * TENTHS);
        assert!(reward(true, false, 8) > reward(true, false, 7));
    }

    #[test]
    fn a_dry_island_loses_its_lead() {
        let mut arm = Arm::default();
        for _ in 0..64 {
            arm.update(4, 4 * TENTHS);
        }
        let rich = arm.mean();
        for _ in 0..64 {
            arm.update(4, 0);
        }
        assert!(arm.mean() < rich / 4, "{} against {rich}", arm.mean());
        arm.update(0, -100 * ONE);
        assert_eq!(arm.reward, 0, "a claw-back never goes below zero");
    }

    #[test]
    fn better_islands_get_more_places_in_every_mode() {
        for kind in [BanditKind::DiscountedUcb, BanditKind::Thompson] {
            let mut arms = arms(4);
            for (island, arm) in arms.iter_mut().enumerate() {
                for _ in 0..100 {
                    arm.arm.update(32, if island == 2 { 20 * ONE } else { ONE });
                }
            }
            let mut waiting = [1_000; 4];
            let given = choose(&mut arms, 400, &mut choice(kind, 1, &mut waiting));
            let count = |island: u8| given.iter().filter(|other| **other == island).count();
            assert!(
                count(2) > 2 * count(0),
                "{kind:?}: {:?}",
                [count(0), count(1), count(2), count(3)]
            );
        }
        let mut arms = arms(4);
        let mut waiting = [1_000; 4];
        let given = choose(
            &mut arms,
            40,
            &mut choice(BanditKind::Equal, 1, &mut waiting),
        );
        for island in 0..4 {
            assert_eq!(given.iter().filter(|other| **other == island).count(), 10);
        }
    }

    proptest! {
        /// CP-58: every island gets `floor(T / 4I) - 2` of any `T` consecutive places, whatever
        /// the rewards are.
        #[test]
        fn cp_58_floor_holds(
            islands in 1usize..=16,
            rich in 0usize..16,
            batches in proptest::collection::vec(1u32..40, 1..60),
        ) {
            let mut arms = arms(islands);
            for (island, arm) in arms.iter_mut().enumerate() {
                arm.arm.update(100, if island == rich % islands { 100 * ONE } else { 0 });
            }
            let mut order = Vec::new();
            for (epoch, places) in batches.iter().enumerate() {
                let mut waiting = vec![1_000; islands];
                let given = choose(&mut arms, *places, &mut choice(BanditKind::DiscountedUcb, epoch as u32, &mut waiting));
                prop_assert_eq!(given.len(), *places as usize);
                update_shares(&mut arms, &given);
                let sum: Q32 = arms.iter().map(|arm| arm.share).sum();
                prop_assert_eq!(sum, ONE);
                prop_assert!(arms.iter().all(|arm| arm.share >= floor_share(islands)));
                order.extend(given);
            }
            for window in [order.len(), order.len() / 2 + 1] {
                let least = (window / (4 * islands)) as i64 - 2;
                for places in order.windows(window) {
                    for island in 0..islands {
                        let count = places.iter().filter(|other| usize::from(**other) == island).count();
                        prop_assert!(count as i64 >= least);
                    }
                }
            }
        }
    }
}
