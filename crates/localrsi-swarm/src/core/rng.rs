//! Keyed random streams (CP-23). No stream is shared between purposes, so a new draw in one place
//! does not shift another.

use localrsi_types::id::ContentHash;
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

/// `(seed, purpose, a, b)` names one stream. By convention `a` is an epoch and `b` an island or
/// an agent.
pub(crate) struct Stream(ChaCha8Rng);

impl Stream {
    pub(crate) fn new(seed: u64, purpose: &str, a: u64, b: u64) -> Self {
        let key = ContentHash::of_parts(
            "localrsi.rng.v1",
            &[
                &seed.to_le_bytes(),
                purpose.as_bytes(),
                &a.to_le_bytes(),
                &b.to_le_bytes(),
            ],
        );
        Self(ChaCha8Rng::from_seed(key.0))
    }

    pub(crate) fn bits(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Uniform in `0..bound`, without modulo bias. 0 when `bound` is 0.
    pub(crate) fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        loop {
            let product = u128::from(self.bits()) * u128::from(bound);
            // Lemire: the low half is biased only below `2^64 mod bound`.
            let low = product as u64;
            if low >= bound || low >= bound.wrapping_neg() % bound {
                return (product >> 64) as u64;
            }
        }
    }

    /// True with probability `part / whole`.
    pub(crate) fn chance(&mut self, part: u64, whole: u64) -> bool {
        self.below(whole) < part
    }

    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            let other = self.below(last as u64 + 1) as usize;
            items.swap(last, other);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_depends_on_every_part_of_its_key() {
        let first = |seed, purpose, a, b| Stream::new(seed, purpose, a, b).bits();
        let base = first(7, "parents", 1, 2);
        assert_eq!(base, first(7, "parents", 1, 2));
        for other in [
            first(8, "parents", 1, 2),
            first(7, "backoff", 1, 2),
            first(7, "parents", 2, 2),
            first(7, "parents", 1, 3),
        ] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn draws_are_uniform_and_in_range() {
        let mut stream = Stream::new(1, "test", 0, 0);
        let mut counts = [0u32; 6];
        for _ in 0..60_000 {
            counts[stream.below(6) as usize] += 1;
        }
        assert!(
            counts.iter().all(|count| (9_500..10_500).contains(count)),
            "{counts:?}"
        );
        assert_eq!(stream.below(0), 0);
        assert_eq!(stream.below(1), 0);
        let mut items: Vec<u32> = (0..50).collect();
        stream.shuffle(&mut items);
        assert_ne!(items, (0..50).collect::<Vec<_>>());
        items.sort_unstable();
        assert_eq!(items, (0..50).collect::<Vec<_>>());
    }
}
