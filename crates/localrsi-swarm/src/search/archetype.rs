//! Archetype mixes and sampling profiles (spec `08`, section 4.1).

use crate::core::arena::Archetype;

/// Shares in percent: hypothesis, feature, anomaly, causal. Chosen by `island mod 4`.
const MIXES: [[u32; 4]; 4] = [
    [40, 20, 20, 20],
    [55, 15, 20, 10],
    [25, 45, 15, 15],
    [25, 15, 20, 40],
];

const SCOUTS: [Archetype; 4] = [
    Archetype::HypothesisScout,
    Archetype::FeatureEngineer,
    Archetype::AnomalyHunter,
    Archetype::CausalProber,
];

/// The archetypes of an island's Scouts in the order of their ordinals. Counts are rounded by
/// largest remainder, and every prefix of the list is close to the mix, because Scouts start in
/// this order.
#[must_use]
pub(crate) fn mix(island: u8, scouts: u32) -> Vec<Archetype> {
    let shares = MIXES[usize::from(island) % MIXES.len()];
    let mut target = shares.map(|share| share * scouts / 100);
    let mut by_remainder = [0, 1, 2, 3];
    by_remainder.sort_by_key(|kind| (100 - shares[*kind] * scouts % 100, *kind));
    let missing = scouts - target.iter().sum::<u32>();
    for kind in by_remainder.into_iter().take(missing as usize) {
        target[kind] += 1;
    }
    let mut given = [0u32; 4];
    (1..=scouts)
        .map(|position| {
            // The kind that is furthest behind its share of this prefix.
            let lag = |kind: usize| {
                i64::from(target[kind]) * i64::from(position)
                    - i64::from(given[kind]) * i64::from(scouts)
            };
            let open = (0..4).filter(|kind| given[*kind] < target[*kind]);
            let kind = open.max_by_key(|kind| (lag(*kind), 4 - kind)).unwrap_or(0);
            given[kind] += 1;
            SCOUTS[kind]
        })
        .collect()
}

pub(crate) const TOP_P_MILLI: u16 = 950;
const SKEPTIC_TEMPERATURE: u16 = 300;
/// Added while the entropy guard reports a collapse.
const COLLAPSE_HEAT: u16 = 150;

/// Temperature in thousandths of the `k`-th Scout of an island (CP-42).
#[must_use]
pub(crate) const fn temperature(archetype: Archetype, k: u32, collapsing: bool) -> u16 {
    if matches!(archetype, Archetype::Skeptic) {
        return SKEPTIC_TEMPERATURE;
    }
    let base = [600, 800, 1_000, 1_150][(k % 4) as usize];
    if collapsing {
        base + COLLAPSE_HEAT
    } else {
        base
    }
}

/// Only a feature engineer may write a transform (CP-43).
#[must_use]
pub(crate) const fn may_transform(archetype: Archetype) -> bool {
    matches!(archetype, Archetype::FeatureEngineer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(mix: &[Archetype]) -> [usize; 4] {
        SCOUTS.map(|kind| mix.iter().filter(|other| **other == kind).count())
    }

    #[test]
    fn mixes_add_up_and_prefixes_are_balanced() {
        for island in 0..8 {
            for scouts in 0..200 {
                let mix = mix(island, scouts);
                assert_eq!(mix.len(), scouts as usize);
                let shares = MIXES[usize::from(island) % 4];
                for (kind, count) in count(&mix).into_iter().enumerate() {
                    let exact = shares[kind] * scouts;
                    assert!((count as u32 * 100).abs_diff(exact) < 100);
                }
            }
        }
        assert_eq!(count(&mix(0, 125)), [50, 25, 25, 25]);
        let start = count(&mix(0, 125)[..10]);
        assert_eq!(
            start,
            [4, 2, 2, 2],
            "the first ten Scouts already show the mix"
        );
    }

    #[test]
    fn skeptics_are_cool_and_scouts_vary() {
        assert_eq!(temperature(Archetype::Skeptic, 3, true), 300);
        assert_eq!(temperature(Archetype::HypothesisScout, 5, false), 800);
        assert_eq!(temperature(Archetype::CausalProber, 3, true), 1_300);
    }
}
