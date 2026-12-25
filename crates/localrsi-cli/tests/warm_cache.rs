//! What the warm cache of the swarm allocates, counted by the allocator of the binary (NFR-003, `11f`
//! round 3). The only test of its process, so nobody else allocates meanwhile.

use localrsi_swarm::soak::WarmCache;

#[global_allocator]
static ALLOCATOR: monty_alloc::LimitedAllocator = monty_alloc::LimitedAllocator;

const LIMIT: usize = 2 * 1_024 * 1_024;

fn live() -> usize {
    localrsi_sandbox::live_heap_bytes().unwrap() as usize
}

/// The same numbers on every machine: `draw(n)` is below `n`.
fn draws(mut state: u64) -> impl FnMut(usize) -> usize {
    move |n| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    }
}

/// Lengths as the blobs of a nightly soak have them: 222 bytes in the middle, 255 on average.
fn nightly(draw: &mut impl FnMut(usize) -> usize) -> usize {
    match draw(100) {
        0 => 31 + draw(1_400),
        1..=15 => 440 + draw(45),
        _ => 205 + draw(30),
    }
}

/// Puts `texts` into a cache and uses some of them again. Returns how many bytes it had allocated
/// at most and how many entries came in.
fn replay(
    texts: usize,
    reused: usize,
    mut length: impl FnMut(&mut dyn FnMut(usize) -> usize) -> usize,
) -> usize {
    let mut draw = draws(texts as u64 + reused as u64);
    // Before the measurement, so that only the cache changes the count.
    let mut keys = Vec::with_capacity(texts);
    let before = live();
    let mut cache = WarmCache::default();
    let mut most = 0;
    for _ in 0..texts {
        let bytes = length(&mut draw);
        // No text is shorter when it is compressed, and no two are the same.
        let text = (0..bytes).map(|_| draw(256) as u8).collect();
        keys.push(cache.put(text));
        for _ in 0..draw(reused + 1) {
            // Mostly old ones, so that the order of use is not that of arrival.
            cache.get(keys[draw(keys.len())]);
        }
        let allocated = live() - before;
        assert!(
            allocated <= cache.bytes(),
            "{allocated} of {}",
            cache.bytes()
        );
        assert!(cache.bytes() <= LIMIT);
        most = most.max(allocated);
    }
    cache.clear();
    assert_eq!((live() - before, cache.bytes()), (0, 0));
    most
}

#[test]
fn nfr_003_the_warm_cache_allocates_no_more_than_it_says() {
    assert_eq!(WarmCache::LIMIT, LIMIT);
    // 6,252 blobs of a nightly run took 2,140,796 bytes, and the cache said 2,097,144.
    for reused in [0, 1, 4] {
        let most = replay(6_252, reused, |mut draw| nightly(&mut draw));
        // Full, and not by leaving half of it empty.
        assert!(most > LIMIT / 10 * 8, "{most}");
    }
    // As small as they get, where the trees are nearly all of it.
    replay(20_000, 0, |_| 9);
    replay(20_000, 2, |draw| 9 + draw(30));
    // Few and large, and everything in between.
    replay(300, 1, |draw| 1 + draw(120_000));
    replay(4_000, 2, |draw| 1 << draw(16));
    // One that does not fit at all.
    replay(20, 1, |draw| LIMIT - 2_000 + draw(4_000));
}
