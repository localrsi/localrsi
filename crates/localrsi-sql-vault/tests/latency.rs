//! NFR-006 on the protocol of benchmark row SYS-3 (spec `06`, section 5): distinct queries, each
//! parsed, validated and rewritten once after a warm-up, with no lookup in front.
//!
//! The limits hold for optimized builds. A debug build runs a small sample and only prints.
//! This is the only test in its binary, so no other test competes with it.

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use localrsi_types::data::Partition;

mod common;

const WARM_UP: usize = 1_000;
const QUERIES: usize = if cfg!(debug_assertions) { 500 } else { 10_000 };
/// The work is deterministic, so other processes can only add time. The limit applies to the p95
/// of each query's fastest round. On a busy machine the p95 of a single round, printed as well,
/// says how often the thread was preempted. `B4` gates single runs on a quiet machine.
const ROUNDS: usize = 3;

struct Band {
    name: &'static str,
    bytes: std::ops::RangeInclusive<usize>,
    p95_limit: Duration,
}

/// Sorted times.
struct Times(Vec<Duration>);

impl Times {
    fn sorted(mut times: Vec<Duration>) -> Self {
        times.sort_unstable();
        Self(times)
    }

    fn at(&self, percent: usize) -> Duration {
        self.0[(self.0.len() * percent).div_ceil(100) - 1]
    }

    fn row(&self) -> String {
        let us = |percent| self.at(percent).as_nanos() as f64 / 1_000.0;
        format!(
            "p50 {:7.2}  p95 {:7.2}  p99 {:7.2} us",
            us(50),
            us(95),
            us(99)
        )
    }
}

/// Distinct queries whose lengths cover the whole band.
fn corpus(bytes: &std::ops::RangeInclusive<usize>) -> Vec<String> {
    let seeds = (0..).map(common::generator::valid);
    let mut seen = std::collections::HashSet::new();
    seeds
        .filter(|sql| bytes.contains(&sql.len()) && seen.insert(sql.clone()))
        .take(WARM_UP + QUERIES)
        .collect()
}

#[test]
fn guard_and_rewrite_meet_nfr_006() {
    let policy = common::policy();
    let bands = [
        Band {
            name: "up to 512 B",
            bytes: 1..=512,
            p95_limit: Duration::from_micros(100),
        },
        Band {
            name: "513 B to 2 KB",
            bytes: 513..=2_048,
            p95_limit: Duration::from_micros(400),
        },
    ];
    for Band {
        name,
        bytes,
        p95_limit,
    } in bands
    {
        let corpus = corpus(&bytes);
        let mut lengths = corpus.iter().map(String::len).collect::<Vec<_>>();
        lengths.sort_unstable();
        println!(
            "{name}: {QUERIES} distinct queries, median {} B, p95 {} B",
            lengths[lengths.len() / 2],
            lengths[lengths.len() * 95 / 100]
        );
        let (warm_up, measured) = corpus.split_at(WARM_UP);
        let mut fastest = vec![Duration::MAX; measured.len()];
        for round in 1..=ROUNDS {
            for sql in warm_up {
                black_box(policy.seal_uncached(sql, Partition::Discovery, 10_000)).unwrap();
            }
            let [mut rewrite, mut verify, mut total] =
                [(); 3].map(|()| Vec::with_capacity(measured.len()));
            for sql in measured {
                let start = Instant::now();
                let draft = policy.rewrite(black_box(sql), Partition::Discovery, 10_000);
                rewrite.push(start.elapsed());
                let draft = black_box(draft).unwrap();
                let start = Instant::now();
                black_box(draft.verify()).unwrap();
                verify.push(start.elapsed());
            }
            for (fastest, time) in fastest.iter_mut().zip(&rewrite) {
                *fastest = (*fastest).min(*time);
            }
            // Everything `seal` does on a miss, with hashes and fingerprint.
            for sql in measured {
                let start = Instant::now();
                let sealed = policy.seal_uncached(black_box(sql), Partition::Discovery, 10_000);
                total.push(start.elapsed());
                black_box(sealed).unwrap();
            }
            let [rewrite, verify, total] = [rewrite, verify, total].map(Times::sorted);
            println!("  round {round}  parse+validate+rewrite  {}", rewrite.row());
            println!("           seal_verify             {}", verify.row());
            println!("           whole seal              {}", total.row());
        }
        let fastest = Times::sorted(fastest);
        println!("  fastest  parse+validate+rewrite  {}", fastest.row());
        let p95 = fastest.at(95);
        if !cfg!(debug_assertions) {
            assert!(p95 < p95_limit, "{name}: p95 {p95:?}, limit {p95_limit:?}");
        }
    }
}
