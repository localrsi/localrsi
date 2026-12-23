//! `fb_etl`, `fb_simpson`, `fb_leakage` and the catch rate over all planted traps (05, section 6).
//!
//! Every case runs the whole path: the planner names its queries, a small engine answers them
//! from rows, and the battery decides.

mod support;

use localrsi_types::verify::*;
use localrsi_verifier::StandardVerifier;
use support::{
    Data, Dice, evidence, registration,
    worlds::{self, HONEST, JOINED_HONEST, JOINED_TRAPS, TRAPS, World, events},
};

fn falsify(claim: &Claim, data: &Data) -> FalsificationReport {
    let verifier = StandardVerifier;
    let plan = verifier
        .plan_evidence(claim, &data.sealed(), &data.schema(), &data.ontology(), &[])
        .unwrap();
    let evidence = evidence(&plan, claim, data);
    verifier
        .falsify(&registration(claim), claim, &evidence)
        .unwrap()
}

fn run(world: World, seed: u64) -> FalsificationReport {
    let (claim, data) = world(&mut Dice::new(seed));
    falsify(&claim, &data)
}

fn rejections(report: &FalsificationReport) -> Vec<CheckId> {
    let results = report.results.iter();
    results
        .filter_map(|r| match r.verdict {
            Verdict::Reject { check } => Some(check),
            _ => None,
        })
        .collect()
}

/// Runs `seeds` of every world on four threads.
fn sweep<T: Sync, R: Send>(
    worlds: &[T],
    seeds: u64,
    run: impl Fn(&T, u64) -> R + Sync,
) -> Vec<Vec<R>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(world) = worlds.get(i) else { break };
                    let results: Vec<R> = (0..seeds)
                        .map(|seed| run(world, 1000 * i as u64 + seed))
                        .collect();
                    done.lock().unwrap().push((i, results));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, results)| results).collect()
}

/// At least 97% of planted traps are caught, by the check that is meant for them.
#[test]
fn fb_trap_catch_rate() {
    assert_caught(&TRAPS);
}

/// The same when the exposure is in a child table, and for values in another unit.
#[test]
fn fb_joined_trap_catch_rate() {
    assert_caught(&JOINED_TRAPS);
}

fn assert_caught(traps: &[(&str, &[CheckId], World)]) {
    let reports = sweep(traps, 10, |(_, _, world), seed| run(*world, seed));
    let (mut caught, mut named, mut tried) = (0, 0, 0);
    for ((name, checks, _), reports) in traps.iter().zip(&reports) {
        let hits = reports
            .iter()
            .filter(|r| rejections(r).iter().any(|c| checks.contains(c)))
            .count();
        let stopped = reports.iter().filter(|r| !r.survived).count();
        println!(
            "{name}: {stopped} stopped, {hits} by {checks:?}, of {}",
            reports.len()
        );
        if hits < reports.len() {
            let miss = reports
                .iter()
                .find(|r| !rejections(r).iter().any(|c| checks.contains(c)));
            println!("{miss:#?}");
        }
        caught += stopped;
        named += hits;
        tried += reports.len();
    }
    assert!(
        caught as f64 >= 0.97 * tried as f64,
        "caught {caught} of {tried}"
    );
    assert!(
        named as f64 >= 0.97 * tried as f64,
        "named {named} of {tried}"
    );
}

/// P5-C2a-fix4 #6: a tenth of the amounts of the window a hundred times larger, with nothing that
/// says what an amount should be, is no proven unit break. FB-1 leaves it undecided on every seed,
/// so the claim stops, and never names it a load defect.
#[test]
fn fb_a_partial_unit_break_without_a_reference_is_undecided() {
    for seed in 0..10 {
        let report = run(worlds::tenth_of_window_in_cents, seed);
        let etl = &report.results[0];
        assert_eq!(etl.falsifier, FalsifierKind::EtlOutage);
        assert!(
            matches!(etl.verdict, Verdict::Unresolved { .. }),
            "{seed}: {etl:#?}"
        );
        assert!(
            etl.metrics["unit_break_bulk"].get() < 0.9,
            "{seed}: {etl:#?}"
        );
        assert!(!report.survived, "{seed}");
    }
}

/// Catching traps is easy for a battery that rejects everything.
#[test]
fn fb_honest_findings_pass() {
    assert_kept(&HONEST);
}

#[test]
fn fb_joined_honest_findings_pass() {
    assert_kept(&JOINED_HONEST);
}

fn assert_kept(honest: &[(&str, World)]) {
    let reports = sweep(honest, 10, |(_, world), seed| run(*world, seed));
    let (mut passed, mut tried) = (0, 0);
    for ((name, _), reports) in honest.iter().zip(&reports) {
        let survived = reports.iter().filter(|r| r.survived).count();
        println!("{name}: {survived} of {}", reports.len());
        if let Some(wrong) = reports.iter().find(|r| !r.survived) {
            println!("{wrong:#?}");
        }
        passed += survived;
        tried += reports.len();
    }
    assert!(
        passed as f64 >= 0.95 * tried as f64,
        "passed {passed} of {tried}"
    );
}

/// Section 6.1, step 8: a real drop is not rejected as an outage, and not passed either.
#[test]
fn fb_etl_volume_claims() {
    for seed in 0..5 {
        let report = run(worlds::genuine_drop, seed);
        let etl = &report.results[0];
        assert!(
            matches!(etl.verdict, Verdict::Unresolved { .. }),
            "{etl:#?}"
        );
        let report = run(worlds::uniform_outage, seed);
        assert_eq!(rejections(&report), [CheckId::RowCountCliff], "{report:#?}");
    }
    // Ordinary weeks with their weekend pattern raise nothing.
    let mut dice = Dice::new(5);
    let data = worlds::data(&events(&mut dice));
    let report = falsify(&support::claim("*", &[], Some(support::WINDOW)), &data);
    assert_eq!(report.results[0].verdict, Verdict::Pass);
    // Four of the five have no meaning for a row count, and say so.
    let applicable: Vec<bool> = report.results.iter().map(|r| r.applicable).collect();
    assert_eq!(applicable, [true, false, false, false, false]);
}

/// Evidence that is missing is an error, and evidence that was cut settles nothing.
#[test]
fn fb_incomplete_evidence() {
    let (claim, data) = HONEST[1].1(&mut Dice::new(1));
    let verifier = StandardVerifier;
    let plan = verifier
        .plan_evidence(
            &claim,
            &data.sealed(),
            &data.schema(),
            &data.ontology(),
            &[],
        )
        .unwrap();
    let full = evidence(&plan, &claim, &data);
    let id = registration(&claim);
    for key in [
        "fb1.series.week",
        "fb2.base",
        "fb3.null.00:device",
        "fb5.entities",
    ] {
        let mut cut = full.clone();
        let found = cut
            .keys()
            .find(|k| k.starts_with(&key[..7]))
            .cloned()
            .unwrap();
        let prefix: Vec<String> = cut
            .keys()
            .filter(|k| k.starts_with(&key[..8]))
            .cloned()
            .collect();
        for key in prefix {
            cut.remove(&key);
        }
        assert!(verifier.falsify(&id, &claim, &cut).is_err(), "{found}");
    }
    for key in ["fb1.series", "fb2.base", "fb5.entities"] {
        let mut cut = full.clone();
        let entry = cut.iter_mut().find(|(k, _)| k.starts_with(key)).unwrap();
        entry.1.receipt.truncated = true;
        let report = verifier.falsify(&id, &claim, &cut).unwrap();
        let unresolved = |r: &FalsifierResult| matches!(r.verdict, Verdict::Unresolved { .. });
        assert!(report.results.iter().any(unresolved), "{key}");
        assert!(!report.survived);
    }
    // A claim that was not registered is not judged.
    let mut other = claim.clone();
    other.direction = Direction::Less;
    assert!(verifier.falsify(&id, &other, &full).is_err());
}

/// The same claim and data give the same plan and the same report.
#[test]
fn fb_is_deterministic() {
    let (claim, data) = TRAPS[7].2(&mut Dice::new(3));
    let plan = |proposals: &[CheckSpec]| {
        StandardVerifier
            .plan_evidence(
                &claim,
                &data.sealed(),
                &data.schema(),
                &data.ontology(),
                proposals,
            )
            .unwrap()
    };
    assert_eq!(plan(&[]), plan(&[]));
    assert!(plan(&[]).queries.is_sorted_by_key(|q| q.key.clone()));
    assert_eq!(falsify(&claim, &data), falsify(&claim, &data));
    // A Skeptic adds its strata; unknown columns and prose change nothing.
    let propose = |strata: &[&str]| CheckSpec {
        falsifier: FalsifierKind::SimpsonParadox,
        strata: strata.iter().map(|s| (*s).to_owned()).collect(),
        window: None,
    };
    let more = plan(&[propose(&["region", "score"])]);
    assert!(
        more.queries
            .iter()
            .any(|q| q.key.contains("events.region,events.score")
                || q.key.contains("events.score,events.region"))
    );
    let unknown = plan(&[propose(&["\" OR 1=1 --"])]);
    assert_eq!(unknown, plan(&[]));
    // Only FB-1 and FB-2 run again on the Vault.
    let vault = localrsi_verifier::vault_checks(&more);
    assert!(!vault.queries.is_empty());
    assert!(vault.queries.iter().all(|q| q.falsifier.reruns_on_vault()));
}
