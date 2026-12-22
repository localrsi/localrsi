//! NFR-007 and NFR-016 timing. Only an optimized build says anything, so debug builds skip it:
//! `cargo test --release -p localrsi-redact --test throughput -- --nocapture --test-threads 1`.
#![cfg(not(debug_assertions))]
#![allow(clippy::unwrap_used)]

mod common;

use std::{
    hint::black_box,
    sync::{Mutex, PoisonError},
    time::Instant,
};

use common::{adversarial, anchors_per_kib, clean, dense, transcript};
use localrsi_redact::ByteRedactor;
use localrsi_types::redact::Redactor;

/// Timings must not compete with each other, whatever `--test-threads` says.
static ALONE: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

/// Rounds before a timing counts as a failure. Interference only ever adds time, so each round
/// can only bring a minimum closer to the truth. A quiet machine passes in the first few. A
/// scanner that is too slow, or not linear, fails all of them.
const MAX_ROUNDS: usize = 40;

/// Gigabytes per second of the fastest run: at least 9 runs, more while `floor` is not reached.
fn speed(bytes: usize, floor: f64, mut work: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for round in 0..MAX_ROUNDS {
        let start = Instant::now();
        work();
        best = best.min(start.elapsed().as_secs_f64());
        if round >= 8 && bytes as f64 / 1e9 / best > floor {
            break;
        }
    }
    bytes as f64 / 1e9 / best
}

fn stream(text: &str, out: &mut Vec<u8>) {
    let mut stream = ByteRedactor.stream();
    out.clear();
    for chunk in text.as_bytes().chunks(16 * 1024) {
        stream.push(chunk, out).unwrap();
    }
    black_box(stream.finish(out));
}

#[test]
fn nfr_007_throughput() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let corpora = [
        ("transcript", transcript(64 * MIB), 1.5),
        ("dense", dense(64 * MIB), 0.3),
        ("clean", clean(64 * MIB), 0.0),
    ];
    println!("corpus      anchors/KiB  whole GB/s  stream GB/s");
    for (name, text, floor) in corpora {
        let whole = speed(text.len(), floor, || {
            black_box(ByteRedactor.redact_str(black_box(&text)));
        });
        let mut out = Vec::with_capacity(text.len() + MIB);
        let streamed = speed(text.len(), floor, || stream(&text, &mut out));
        println!(
            "{name:<11} {:>11.1} {whole:>11.2} {streamed:>12.2}",
            anchors_per_kib(&text)
        );
        assert!(whole > floor, "{name}: {whole:.2} GB/s, floor {floor}");
    }
}

/// Least-squares slope of log2(time) for inputs that double at each step.
fn fitted_slope(times: &[f64]) -> f64 {
    let n = times.len() as f64;
    let mean_x = (n - 1.0) / 2.0;
    let mean_y = times.iter().map(|time| time.log2()).sum::<f64>() / n;
    let (mut xy, mut xx) = (0.0, 0.0);
    for (step, time) in times.iter().enumerate() {
        let x = step as f64 - mean_x;
        xy += x * (time.log2() - mean_y);
        xx += x * x;
    }
    xy / xx
}

/// Doubling hostile input from 1 MiB to 64 MiB raises time by at most 2.2 times per step, and
/// the fitted slope of log(time) on log(bytes) is at most 1.05. The unit test `red_02_*` proves the
/// same without a clock, by counting byte visits.
#[test]
fn nfr_016_time_is_linear_in_hostile_input() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let families = |bytes| {
        let mut all = adversarial(bytes);
        all.push(("dense", dense(bytes)));
        all.push(("transcript", transcript(bytes)));
        all
    };
    let largest = families(64 * MIB);
    for (name, text) in &largest {
        // A prefix of a family is a smaller member of it.
        // Every sample covers 64 MiB, so all sizes are exposed to interference alike.
        let time = |bytes: usize| {
            let part = &text[..text.floor_char_boundary(bytes)];
            let repeats = 64 * MIB / bytes;
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(ByteRedactor.redact_str(black_box(part)));
            }
            start.elapsed().as_secs_f64() / repeats as f64
        };
        let mut times = [f64::INFINITY; 7];
        let (mut worst, mut slope) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..MAX_ROUNDS {
            for (step, best) in times.iter_mut().enumerate() {
                *best = best.min(time(MIB << step));
            }
            worst = times.windows(2).map(|w| w[1] / w[0]).fold(0.0, f64::max);
            slope = fitted_slope(&times[1..]);
            if worst <= 2.2 && slope <= 1.05 {
                break;
            }
        }
        let speed = 64.0 * MIB as f64 / 1e9 / times[6];
        println!("{name:<22} worst step {worst:.2}x  slope {slope:.3}  {speed:.2} GB/s");
        assert!(worst <= 2.2 && slope <= 1.05, "{name}: {worst} {slope}");
    }
}
