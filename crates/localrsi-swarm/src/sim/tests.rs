//! `dst_*`: the named tests of spec `08`, section 13.1.

use super::{
    oracle::{Inv, Violation},
    profile::{CALM, CLUSTER, CONTENDED, CrashPlan, DEFAULT, FAULTS, FaultProfile, HOSTILE},
    world::{Report, Setup, World},
};
use crate::core::state::Mutant;

fn setup(seed: u64, agents: u32, profile: FaultProfile) -> Setup {
    Setup {
        seed,
        agents,
        islands: 8.min((agents / 8).max(1)) as u8,
        tables: 24,
        lanes: 8,
        profile,
        mutant: None,
        observer: Some(profile.observer_lag_ms),
        sqlite: false,
        deep: true,
        second: true,
    }
}

fn attempt(setup: &Setup) -> Result<World, Violation> {
    let mut world = World::new(setup.clone());
    world.run()?;
    if is_paired(setup) {
        let log = world.log_hash();
        // INV-12: a reader that is absent, quick or stalled for 10 minutes changes nothing.
        for observer in [None, Some((0, 0)), Some((600_000, 600_000))] {
            let mut other = World::new(Setup {
                observer,
                second: false,
                ..setup.clone()
            });
            other.run()?;
            if other.log_hash() != log {
                let what = format!("the log is another one with the observer {observer:?}");
                return Err(Violation {
                    invariant: Inv::Independence,
                    lsn: 0,
                    at: 0,
                    what,
                });
            }
        }
    }
    Ok(world)
}

/// One seed in 8 has the three further runs.
fn is_paired(setup: &Setup) -> bool {
    setup.second && setup.seed.is_multiple_of(8)
}

fn check(setup: Setup) -> World {
    attempt(&setup).unwrap_or_else(|violation| panic!("{}", describe(&setup, &violation)))
}

fn describe(setup: &Setup, violation: &Violation) -> String {
    let (short, removed) = shorten(setup, violation.invariant);
    format!(
        "{}, seed {}: {} at lsn {} after {} ms: {}\nrepeat: DST_SEED={} DST_PROFILE={} cargo test -p localrsi-swarm dst_repeat\n\
         shortest: the same with DST_AGENTS={} DST_WITHOUT={}",
        setup.profile.name,
        setup.seed,
        violation.invariant,
        violation.lsn,
        violation.at,
        violation.what,
        setup.seed,
        setup.profile.name,
        short.agents,
        removed.join(","),
    )
}

/// Fewer agents, then fewer kinds of faults, as long as the same invariant fails.
fn shorten(setup: &Setup, invariant: Inv) -> (Setup, Vec<&'static str>) {
    let fails =
        |setup: &Setup| attempt(setup).is_err_and(|violation| violation.invariant == invariant);
    let mut short = setup.clone();
    while short.agents > 8 {
        let fewer = resized(&short, short.agents / 2);
        if !fails(&fewer) {
            break;
        }
        short = fewer;
    }
    let mut removed = Vec::new();
    for (name, remove) in FAULTS {
        let mut without = short.clone();
        remove(&mut without.profile);
        if without.profile != short.profile && fails(&without) {
            short = without;
            removed.push(name);
        }
    }
    (short, removed)
}

fn resized(setup: &Setup, agents: u32) -> Setup {
    Setup {
        agents,
        islands: 8.min((agents / 8).max(1)) as u8,
        ..setup.clone()
    }
}

/// Many seeds of one profile, spread over a few threads.
fn sweep(profile: FaultProfile, seeds: u64) -> Vec<Report> {
    let threads = std::thread::available_parallelism()
        .map_or(2, usize::from)
        .min(3) as u64;
    let reports = std::thread::scope(|scope| {
        let work = |thread: u64| {
            move || {
                (thread..seeds)
                    .step_by(threads as usize)
                    .map(|seed| check(setup(seed, 96, profile)).report)
                    .collect::<Vec<_>>()
            }
        };
        let workers: Vec<_> = (0..threads)
            .map(|thread| scope.spawn(work(thread)))
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });
    let sum = |part: fn(&Report) -> u64| reports.iter().map(part).sum::<u64>();
    println!(
        "{}: {} seeds, {} events, {} crashes ({} power losses), {} turns, {} coalesced, {} memo hits, {} fenced, {} cancelled queries, {} reaped, {} quarantined, {} replayed with another timing, {} compared without an observer, {} finalists ({} true), {} openings, at most {}% of the ideal time",
        profile.name,
        reports.len(),
        sum(|report| report.events),
        sum(|report| u64::from(report.crashes)),
        sum(|report| u64::from(report.power_losses)),
        sum(|report| report.turns),
        sum(|report| report.coalesced),
        sum(|report| report.memo_hits),
        sum(|report| report.fenced),
        sum(|report| report.cancelled_queries),
        sum(|report| report.reaped),
        sum(|report| u64::from(report.quarantined)),
        sum(|report| u64::from(report.second)),
        seeds.div_ceil(8),
        sum(|report| u64::from(report.finalists)),
        sum(|report| u64::from(report.true_finalists)),
        sum(|report| u64::from(report.openings)),
        reports
            .iter()
            .map(|report| report.stretch)
            .max()
            .unwrap_or(0),
    );
    reports
}

/// Repeats one seed: `DST_SEED=7 DST_PROFILE=hostile cargo test -p localrsi-swarm dst_repeat`.
/// `DST_EVENTS=50` shows more of the log. `DST_AGENTS=12` and `DST_WITHOUT=crashes,llm_stall`
/// repeat a shortened case.
#[test]
fn dst_repeat() {
    let text = |name: &str| std::env::var(name).ok();
    let Some(seed) = text("DST_SEED").and_then(|seed| seed.parse().ok()) else {
        return;
    };
    let mut profile = named(&text("DST_PROFILE").unwrap_or_else(|| "default".to_owned()));
    for fault in text("DST_WITHOUT")
        .unwrap_or_default()
        .split(',')
        .filter(|name| !name.is_empty())
    {
        let (_, remove) = FAULTS
            .into_iter()
            .find(|(name, _)| *name == fault)
            .expect("a kind of fault");
        remove(&mut profile);
    }
    let agents = text("DST_AGENTS")
        .and_then(|agents| agents.parse().ok())
        .unwrap_or(96);
    println!("{:?}", check(setup(seed, agents, profile)).report);
}

fn named(name: &str) -> FaultProfile {
    *super::profile::ALL
        .iter()
        .find(|profile| profile.name == name)
        .expect("a profile")
}

/// Seeds that once found a bug.
#[test]
fn dst_regressions() {
    let lines = include_str!("regressions.txt")
        .lines()
        .map(|line| line.split('#').next().unwrap_or_default().trim());
    let cases: Vec<(FaultProfile, u64)> = lines
        .filter(|line| !line.is_empty())
        .map(|line| {
            line.split_once(' ')
                .map(|(profile, seed)| (named(profile), seed.trim().parse().unwrap()))
                .unwrap()
        })
        .collect();
    assert!(!cases.is_empty());
    std::thread::scope(|scope| {
        for part in cases.chunks(cases.len().div_ceil(3)) {
            scope.spawn(|| {
                part.iter()
                    .for_each(|(profile, seed)| drop(check(setup(*seed, 96, *profile))))
            });
        }
    });
}

/// A report is only useful if its short case fails in the same way and leaves out what does not
/// matter. The planted bug needs failed model calls and nothing else.
#[test]
fn dst_failures_are_shortened() {
    let broken = Setup {
        mutant: Some(Mutant::ForgetBackoff),
        ..setup(1, 96, DEFAULT)
    };
    let violation = attempt(&broken).err().expect("the planted bug is found");
    let (short, removed) = shorten(&broken, violation.invariant);
    assert!(short.agents < 96, "{}", short.agents);
    assert!(
        removed.contains(&"crashes") && removed.contains(&"sandbox_kill"),
        "{removed:?}"
    );
    assert_eq!(
        attempt(&short).err().map(|violation| violation.invariant),
        Some(violation.invariant)
    );
    let text = describe(&broken, &violation);
    assert!(
        text.contains("DST_SEED=1 DST_PROFILE=default")
            && text.contains(&format!("DST_AGENTS={}", short.agents)),
        "{text}"
    );
    // The comparison of INV-12 can fail.
    let log = |seed| {
        check(Setup {
            second: false,
            ..setup(seed, 16, CALM)
        })
        .log_hash()
    };
    assert!(log(1) == log(1) && log(1) != log(2));
}

#[test]
fn dst_calm() {
    sweep(CALM, 32);
}

#[test]
fn dst_default() {
    let reports = sweep(DEFAULT, 128);
    assert!(
        reports.iter().any(|report| report.crashes > 0)
            && reports.iter().any(|report| report.quarantined > 0)
    );
    // CP-36a: a guess is worth its work.
    let sum = |part: fn(&Report) -> u64| reports.iter().map(part).sum::<u64>();
    let (right, all) = (
        sum(|report| report.foreseen.0),
        sum(|report| report.foreseen.1),
    );
    println!("{right} of {all} grants were foreseen");
    assert!(all > 10_000 && right * 10 > all * 8, "{right} of {all}");
}

#[test]
fn dst_hostile() {
    let reports = sweep(HOSTILE, 64);
    assert!(
        reports.iter().any(|report| report.reaped > 0)
            && reports.iter().any(|report| report.power_losses > 0)
    );
}

#[test]
fn dst_cluster() {
    let reports = sweep(CLUSTER, 32);
    assert!(reports.iter().all(|report| report.fenced > 0));
}

#[test]
fn dst_contended() {
    let reports = sweep(CONTENDED, 16);
    assert!(
        reports
            .iter()
            .map(|report| report.cancelled_queries)
            .sum::<u64>()
            > 100
    );
}

/// Section 8.1 on real files: the production commit writes every batch, `kill -9` drops the
/// connections, and the production recovery reads the log back (NFR-026).
#[test]
fn recovery_kill9() {
    let crashes = CrashPlan::Random {
        per_million_events: 1_500,
        power_loss: 0,
    };
    let died = std::thread::scope(|scope| {
        let run = |(seed, profile)| {
            let profile = FaultProfile { crashes, ..profile };
            let world = check(Setup {
                sqlite: true,
                deep: false,
                second: false,
                ..setup(seed, 48, profile)
            });
            println!("{}: {:?}", profile.name, world.report);
            world.report.crashes
        };
        let workers =
            [(1, DEFAULT), (2, HOSTILE), (3, CLUSTER)].map(|setup| scope.spawn(move || run(setup)));
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .sum::<u32>()
    });
    assert!(died >= 5, "{died}");
}

/// Section 11.3: a harness that never fails proves nothing. Each planted bug has to be reported
/// by the invariant that is there for it.
#[test]
fn dst_mutants() {
    let planted = [
        (Mutant::FreeLaneOnCancel, HOSTILE, Inv::Conservation),
        (Mutant::EffectsBeforeCommit, HOSTILE, Inv::Recovery),
        (Mutant::RegisterAfterResult, DEFAULT, Inv::ExactM),
        (Mutant::ArrivalOrder, DEFAULT, Inv::Replay),
        (Mutant::JoinCancelled, CONTENDED, Inv::Singleflight),
        (Mutant::SkipAging, DEFAULT, Inv::NoStarvation),
        (Mutant::AnyToken, CLUSTER, Inv::Independence),
        (Mutant::LeakStatement, DEFAULT, Inv::Isolation),
        (Mutant::OpenBeforeCharge, DEFAULT, Inv::ClosedVault),
        (Mutant::ForgetBackoff, DEFAULT, Inv::NoDeadlock),
    ];
    let hunt = |(mutant, profile, expected): (Mutant, FaultProfile, Inv)| {
        let mut others = Vec::new();
        for seed in 0..64 {
            let setup = Setup {
                mutant: Some(mutant),
                ..setup(seed, 96, profile)
            };
            match World::new(setup).run() {
                Err(violation) if violation.invariant == expected => {
                    return Ok(format!(
                        "{mutant:?}: {expected} with seed {seed}, other reports before: {others:?}"
                    ));
                }
                Err(violation) => others.push(violation.invariant as u8),
                Ok(()) => {}
            }
        }
        Err(format!(
            "{mutant:?} was not reported by {expected}, only by {others:?}"
        ))
    };
    let (first, second) = planted.split_at(5);
    let found: Vec<Result<String, String>> = std::thread::scope(|scope| {
        let workers = [first, second]
            .map(|part| scope.spawn(|| part.iter().copied().map(hunt).collect::<Vec<_>>()));
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect()
    });
    for line in &found {
        println!("mutant {line:?}");
    }
    assert_eq!(
        found.iter().filter(|line| line.is_ok()).count(),
        planted.len()
    );
}

/// 1,000 agents with the default faults. A release build has to finish within 2 s (section 11.1).
/// Other builds only report their time, because it says nothing about the code that ships.
#[test]
fn dst_1000_agents_under_2s() {
    let setup = Setup {
        tables: 300,
        lanes: 16,
        deep: false,
        second: false,
        ..setup(1, 1_000, DEFAULT)
    };
    let begun = std::time::Instant::now();
    let report = check(setup).report;
    let took = begun.elapsed();
    println!("dst_1000: {} ms real time, {report:?}", took.as_millis());
    assert!(report.turns > 5_000 && report.crashes > 0);
    if !cfg!(debug_assertions) {
        assert!(took.as_millis() < 2_000, "{took:?}");
    }
}
