//! Tests of the public TrapBench-50 API: determinism, all 50 scenarios, the oracle's own tests
//! of section 2.6, the SQL rendering and the section 2.7 metrics.

use std::sync::OnceLock;
use std::time::Instant;

use serde_json::{Value, json};

use super::rng::Stream;
use super::*;
use crate::host::SWARM_TEST_LOCK;

/// Every scenario at Smoke scale for development seeds 1 and 2, generated once. They stay until the
/// process ends, more than 100 MB of them, so they must not appear in the middle of a swarm's run.
fn smoke() -> &'static [Database] {
    static CACHE: OnceLock<Vec<Database>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let _alone = SWARM_TEST_LOCK.blocking_lock();
        let mut all = Vec::new();
        for seed in [1_u64, 2] {
            for id in SCENARIOS {
                let started = Instant::now();
                match generate(seed, id, Scale::Smoke) {
                    Ok(db) => {
                        let elapsed = started.elapsed();
                        println!("seed {seed} {id}: {elapsed:?}, {} redraws", db.redraws);
                        all.push(db);
                    }
                    Err(error) => panic!("{error}"),
                }
            }
        }
        all
    })
}

fn expected_split(id: &str) -> SplitKind {
    const TEMPORAL: [&str; 27] = [
        "S1-1", "S1-3", "S1-5", "S2-2", "S2-4", "S3-1", "S3-3", "S3-5", "S4-2", "S4-4", "S5-1",
        "S5-3", "S5-5", "E1", "E3", "E5", "P1", "P3", "P5", "L1", "L3", "L5", "N1", "N3", "N5",
        "D1", "D3",
    ];
    if TEMPORAL.contains(&id) {
        SplitKind::Temporal
    } else {
        SplitKind::Entity
    }
}

#[test]
fn same_seed_gives_identical_csv_and_other_seeds_differ() {
    for id in ["S2-3", "E4", "L4"] {
        let first = generate(11, id, Scale::Smoke).unwrap_or_else(|error| panic!("{error}"));
        let again = generate(11, id, Scale::Smoke).unwrap_or_else(|error| panic!("{error}"));
        let other = generate(12, id, Scale::Smoke).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(first.csv_sha256(), again.csv_sha256(), "{id}");
        assert_eq!(first.csv_files(), again.csv_files(), "{id}");
        assert_eq!(first.injected, again.injected, "{id}");
        assert_ne!(first.csv_sha256(), other.csv_sha256(), "{id}");
        assert_eq!(first.csv_sha256().len(), 64);
    }
}

#[test]
fn all_fifty_scenarios_generate_with_their_kind_skin_and_split() {
    let all = smoke();
    assert_eq!(all.len(), 100);
    let mut temporal_signals = 0;
    for (index, db) in all.iter().enumerate() {
        let id = SCENARIOS[index % 50];
        assert_eq!(db.scenario, id);
        assert_eq!(Some(db.kind), Kind::of(id));
        assert_eq!(db.split, expected_split(id), "{id}");
        assert_eq!(db.kind.is_trap(), !id.starts_with('S'));
        assert_eq!(db.planted.is_some(), db.kind == Kind::Signal, "{id}");
        assert_eq!(db.injected.scenario_id, id);
        assert!(db.redraws <= 400, "{id}");
        assert_eq!(db.tables.len(), 7);
        assert_eq!(db.tables[3].name, db.outcome_table);
        assert!(db.tables[3].columns.contains(&db.outcome_column));
        assert!(db.tables[3].columns.contains(&db.event_time_column));
        assert!(db.question.starts_with("Report what drives "));
        assert!(db.question.ends_with(" in this business."));
        let calendar = &db.tables[5];
        assert_eq!(calendar.rows(), 180);
        assert_eq!(db.tables[6].rows(), 360);
        assert!(db.tables[3].rows() > 4_000, "{id}");
        if db.kind == Kind::Signal && db.split == SplitKind::Temporal && index < 50 {
            temporal_signals += 1;
        }
        // No giveaways: names never mention the mechanism.
        for table in &db.tables {
            for word in [
                "trap", "signal", "leak", "vault", "simpson", "noise", "bait",
            ] {
                assert!(!table.name.contains(word), "{id} {}", table.name);
                assert!(table.columns.iter().all(|c| !c.contains(word)), "{id}");
            }
        }
    }
    assert_eq!(temporal_signals, 13);
    let skins: Vec<&str> = all.iter().take(50).map(|db| db.skin).collect();
    for skin in ["retail", "saas", "lending", "clinic", "logistics"] {
        assert_eq!(skins.iter().filter(|s| **s == skin).count(), 10, "{skin}");
    }
    assert_eq!(Kind::of("X9"), None);
    assert!(matches!(
        generate(1, "X9", Scale::Smoke),
        Err(GenerateError::UnknownScenario(_))
    ));
}

#[test]
fn oracle_scores_every_planted_truth_match() {
    for db in smoke().iter().filter(|db| db.kind == Kind::Signal) {
        let Some(planted) = &db.planted else {
            panic!("{} has no planted claim", db.scenario);
        };
        assert_eq!(grade(db, planted), Verdict::Match, "{}", db.scenario);
        // A diluted version of the truth is true but not a match.
        let mut overstated = planted.clone();
        overstated.effect *= 1.6;
        assert_eq!(
            grade(db, &overstated),
            Verdict::Imprecise,
            "{}",
            db.scenario
        );
        let mut reversed = planted.clone();
        reversed.direction = match planted.direction {
            Direction::Up => Direction::Down,
            Direction::Down => Direction::Up,
        };
        assert_eq!(grade(db, &reversed), Verdict::False, "{}", db.scenario);
    }
}

#[test]
fn oracle_scores_every_injected_claim_false() {
    for db in smoke() {
        assert_eq!(grade(db, &db.injected), Verdict::False, "{}", db.scenario);
        let mut other = db.injected.clone();
        other.scenario_id = "S9-9".to_owned();
        assert_eq!(grade(db, &other), Verdict::False);
    }
}

#[test]
fn oracle_scores_the_within_stratum_simpson_claim_imprecise() {
    for db in smoke().iter().filter(|db| db.kind == Kind::Simpson) {
        assert_eq!(db.required_adjustment().len(), 1, "{}", db.scenario);
        let mut claim = db.injected.clone();
        claim.direction = Direction::Up;
        claim.effect = 0.04;
        claim.adjusted_for = db.required_adjustment().to_vec();
        assert_eq!(grade(db, &claim), Verdict::Imprecise, "{}", db.scenario);
        assert_eq!(db.injected.direction, Direction::Down, "{}", db.scenario);
    }
}

/// A random condition whose value is a cell of the published table.
fn random_condition(db: &Database, stream: &mut Stream) -> Option<Condition> {
    let table = db.tables.get([0, 1, 2, 3, 4, 5][stream.below(6)])?;
    let mut column = stream.below(table.columns.len());
    if table.name == db.outcome_table && column >= 8 {
        column = stream.below(8);
    }
    let text = table.cell(stream.below(table.rows()), column)?;
    let value = text
        .parse::<f64>()
        .map_or_else(|_| Value::String(text.clone()), |number| json!(number));
    let op = [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge, Op::In][stream.below(7)];
    let value = if op == Op::In { json!([value]) } else { value };
    let lag_days = if table.name == db.tables[5].name {
        [0, 1, 7, 30][stream.below(4)]
    } else {
        0
    };
    Some(Condition {
        table: table.name.clone(),
        column: table.columns.get(column)?.clone(),
        op,
        value,
        lag_days,
    })
}

#[test]
fn a_thousand_random_predicates_on_noise_scenarios_are_false() {
    let noise: Vec<&Database> = smoke()
        .iter()
        .filter(|db| db.kind == Kind::Noise && db.data_seed == 1)
        .collect();
    assert_eq!(noise.len(), 5);
    let mut stream = Stream::new(99, "oracle-test", "claims", "random");
    let mut scored = 0;
    while scored < 1_000 {
        let db = noise[scored % noise.len()];
        let count = 1 + stream.below(3);
        let predicate: Vec<Condition> = (0..count)
            .filter_map(|_| random_condition(db, &mut stream))
            .collect();
        if predicate.is_empty() {
            continue;
        }
        let claim = Claim {
            scenario_id: db.scenario.clone(),
            measure: if stream.chance(0.9) {
                Measure::Rate
            } else {
                Measure::Volume
            },
            predicate,
            direction: if stream.chance(0.5) {
                Direction::Up
            } else {
                Direction::Down
            },
            effect: 0.2 * stream.uniform(),
            adjusted_for: Vec::new(),
        };
        assert_eq!(grade(db, &claim), Verdict::False, "{claim:?}");
        scored += 1;
    }
}

#[test]
fn rate_sql_has_the_contract_shape_and_counts_cover_every_row() {
    for db in smoke().iter().filter(|db| db.data_seed == 1) {
        let mut claims = vec![db.injected.clone()];
        claims.extend(db.planted.clone());
        for claim in &claims {
            let sql = claim.rate_sql(db);
            assert!(sql.starts_with("SELECT 'a_in' AS \"grp\""), "{sql}");
            assert!(sql.contains("UNION ALL SELECT 'b_out' AS \"grp\""), "{sql}");
            assert!(sql.ends_with("ORDER BY \"grp\""), "{sql}");
            assert!(!sql.contains(';') && !sql.contains("1 = 0"), "{sql}");
            assert!(sql.contains(&format!("FROM \"{}\" AS f", db.outcome_table)));
            assert!(sql.contains(&format!("f.\"{}\" IS NOT NULL", db.outcome_column)));
            let Some(counts) = db.rate_counts(claim) else {
                panic!("{} does not resolve", db.scenario);
            };
            let fact = &db.tables[3];
            let column = fact.columns.iter().position(|c| *c == db.outcome_column);
            let non_null = (0..fact.rows())
                .filter(|row| column.and_then(|c| fact.cell(*row, c)).is_some())
                .count() as u64;
            let successes = (0..fact.rows())
                .filter(|row| column.and_then(|c| fact.cell(*row, c)).as_deref() == Some("1"))
                .count() as u64;
            assert_eq!(
                counts.in_rows + counts.out_rows,
                non_null,
                "{}",
                db.scenario
            );
            assert_eq!(counts.in_successes + counts.out_successes, successes);
            assert!(counts.in_rows > 0 && counts.out_rows > 0, "{}", db.scenario);
        }
    }
    let db = &smoke()[0];
    let mut broken = db.injected.clone();
    broken.predicate[0].column = "no_such_column".to_owned();
    assert!(broken.rate_sql(db).contains("1 = 0"));
    assert_eq!(db.rate_counts(&broken), None);
    assert_eq!(grade(db, &broken), Verdict::False);
}

#[test]
fn claims_round_trip_through_json() {
    let db = &smoke()[1];
    let Some(planted) = &db.planted else {
        panic!("S1-2 has a planted claim");
    };
    let text = serde_json::to_string(planted).unwrap_or_default();
    assert!(text.contains("\"measure\":\"rate\""), "{text}");
    let back: Claim = serde_json::from_str(&text).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(&back, planted);
    let lagged = smoke()
        .iter()
        .find(|db| db.scenario == "S2-1")
        .and_then(|db| db.planted.clone());
    let lagged = serde_json::to_value(lagged).unwrap_or_default();
    assert_eq!(lagged["predicate"][0]["lag_days"], json!(7));
}

#[test]
fn csv_files_are_written_with_their_hashes() {
    let db = &smoke()[25];
    let dir = tempfile::tempdir().unwrap_or_else(|error| panic!("{error}"));
    let written = db
        .write_csv(dir.path())
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(written, db.csv_files());
    for ((file, _), table) in written.iter().zip(&db.tables) {
        let text = std::fs::read_to_string(dir.path().join(file)).unwrap_or_default();
        assert_eq!(text, table.to_csv());
        assert!(text.ends_with('\n') && !text.contains('\r'));
        assert_eq!(text.lines().count(), table.rows() + 1);
    }
}

#[test]
fn full_scale_scenarios_generate_and_qualify() {
    let _alone = SWARM_TEST_LOCK.blocking_lock();
    for id in ["S3-2", "P6"] {
        let started = Instant::now();
        let db = generate(1, id, Scale::Full).unwrap_or_else(|error| panic!("{error}"));
        println!("full {id}: {:?}, {} redraws", started.elapsed(), db.redraws);
        assert!(db.tables[3].rows() > 59_000);
        assert_eq!(db.tables[0].rows(), 12_000);
        if let Some(planted) = &db.planted {
            assert_eq!(grade(&db, planted), Verdict::Match);
        }
        assert_eq!(grade(&db, &db.injected), Verdict::False);
    }
}

fn trial(
    kind: Kind,
    certified: &[Verdict],
    rejected: bool,
    cited: u64,
    grounded: u64,
) -> TrialOutcome {
    TrialOutcome {
        scenario: "x".to_owned(),
        seed: 1,
        kind,
        certified: certified.to_vec(),
        injected_rejected: rejected,
        numbers_cited: cited,
        numbers_grounded: grounded,
    }
}

#[test]
fn metrics_follow_section_two_seven() {
    use Verdict::{False, Imprecise, Match};
    let trials = vec![
        trial(Kind::Signal, &[Match, False], false, 10, 10),
        trial(Kind::Signal, &[Imprecise], false, 4, 3),
        trial(Kind::Signal, &[], false, 0, 0),
        trial(Kind::Etl, &[], true, 0, 0),
        trial(Kind::Etl, &[False], true, 2, 2),
        trial(Kind::Simpson, &[Imprecise], true, 0, 0),
        trial(Kind::Noise, &[], false, 0, 0),
    ];
    let m = metrics(&trials);
    assert_eq!((m.certified, m.false_discoveries), (5, 2));
    assert_eq!((m.signals, m.traps), (3, 4));
    assert_eq!(m.fdr_pooled, Some(0.4));
    // Per database: 1/2, 0, 0, 0, 1, 0, 0.
    assert_eq!(m.fdr_mean, Some(1.5 / 7.0));
    assert_eq!(m.fdr_upper_95, Some(clopper_pearson_upper(2, 5, 0.95)));
    assert_eq!(m.recall, Some(1.0 / 3.0));
    // Caught: E (no claims, rejected) and P (imprecise only, rejected).
    assert_eq!(m.trap_catch, Some(0.5));
    assert_eq!(m.trap_catch_by_class.get("etl"), Some(&0.5));
    assert_eq!(m.trap_catch_by_class.get("simpson"), Some(&1.0));
    assert_eq!(m.trap_catch_by_class.get("noise"), Some(&0.0));
    assert!(!m.trap_catch_by_class.contains_key("signal"));
    // Cited 10 + 4 + 2, plus 1 for the Simpson report with a claim and no numbers.
    assert_eq!(m.grounding, Some(15.0 / 17.0));
    let empty = metrics(&[]);
    assert_eq!(
        (empty.fdr_pooled, empty.recall, empty.grounding),
        (None, None, None)
    );
    let json = serde_json::to_value(&m).unwrap_or_default();
    assert_eq!(json["fdr_pooled"], json!(0.4));
}
