//! The claims of the harness on the real engine: every query that the falsifiers plan for them runs
//! on DataFusion behind the SQL guard, reads each fact once, and leads to the check that the
//! scenario was built for. No crate below this one may depend on both sides.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use arrow_array::{Array, Float64Array, Int64Array, StringArray};
use clap::Parser as _;
use futures_util::StreamExt as _;
use localrsi_data_fabric as fabric;
use localrsi_sandbox::WorkerSandbox;
use localrsi_types::{
    data::{DiscoveryHandle, QueryLimits, QueryResult, SqlRequest, TableRef},
    id::HypothesisId,
    num::FiniteF64,
    swarm::SplitPreference,
    time::UnixMillis,
    verify::{
        CheckId, Claim as Registered, ClaimLineage, Direction as Side, EvidenceSet,
        FalsificationReport, Measurement, MinEffect, Registration, SampleShape, StatTest,
        Verdict as Finding, Verifier,
    },
};
use localrsi_verifier::StandardVerifier;
use tokio_util::sync::CancellationToken;

use super::*;
use crate::{app::executable, cli::GlobalArgs, host::SWARM_TEST_LOCK};

#[derive(clap::Parser)]
struct Global {
    #[command(flatten)]
    args: GlobalArgs,
}

pub(crate) fn app(project: &Path) -> App {
    let project = project.to_str().expect("a plain path");
    let global = Global::try_parse_from(["localrsi", "--json", "--project", project]);
    App::new(global.expect("valid").args, CancellationToken::new())
}

fn database(scenario: &str) -> Database {
    trapbench::generate(0, scenario, Scale::Smoke).expect("the scenario qualifies")
}

/// The files of a database, opened as `run_unit` does.
fn source(db: &Database, app: &App, scratch: &Path) -> (fabric::SourceConfig, fabric::FabricDeps) {
    let data = scratch.join("data");
    std::fs::create_dir_all(&data).expect("a directory");
    db.write_csv(&data).expect("files");
    let config = fabric::SourceConfig {
        name: db.scenario.clone(),
        location: fabric::SourceLocation::Files(vec![data]),
        snapshot: false,
        withheld: Vec::new(),
        ontology_yaml: Some(ontology(db)),
        run_dir: scratch.join("run"),
    };
    let deps = fabric::FabricDeps {
        redactor: app.redactor.clone(),
        sandbox: Arc::new(WorkerSandbox::for_gate(executable().expect("a path"))),
        clock: app.clock.clone(),
        memo: None,
        memo_memory_bytes: 0,
    };
    (config, deps)
}

/// The Discovery side of a database.
async fn sealed(db: &Database, scratch: &Path) -> DiscoveryHandle {
    let (config, deps) = source(db, &app(scratch), scratch);
    let open = fabric::open(config, deps).await.expect("the source opens");
    let preference = match db.split {
        SplitKind::Temporal => SplitPreference::Temporal,
        SplitKind::Entity => SplitPreference::Entity,
    };
    let split = open.propose_split(0, preference).expect("a split");
    open.seal(split, false).await.expect("sealed").discovery
}

fn millis(date: &Value) -> UnixMillis {
    let day = date.as_str().and_then(trapbench::day_number);
    UnixMillis(day.expect("a date") * 86_400_000)
}

/// What the swarm registers for the action of a scripted Scout.
fn registered(app: &App, db: &Database, claim: &Claim) -> Registered {
    let action: Value = serde_json::from_str(&claim_action(TAGS[0], db, claim)).expect("JSON");
    let raw = &action["claim"];
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    let names = |value: &Value| {
        let names = value.as_array().into_iter().flatten();
        names.map(text).collect::<Vec<_>>()
    };
    let (test, shape) = match raw["test"].as_str() {
        Some("welch_t") => (StatTest::WelchT, SampleShape::GroupedMoments),
        _ => (StatTest::TwoProportionZ, SampleShape::GroupedCounts),
    };
    Registered {
        statement: Redacted::text(&*app.redactor, &text(&raw["statement"])),
        lineage: ClaimLineage {
            entity: TableRef {
                schema: None,
                name: text(&raw["table"]),
            },
            entity_key: names(&raw["key"]),
            measure: text(&raw["measure"]),
            features: names(&raw["features"]),
            event_time: raw["event_time"].as_str().map(str::to_owned),
            window: raw["window"]
                .as_array()
                .map(|days| (millis(&days[0]), millis(&days[1]))),
        },
        measurement: Measurement {
            sql: Redacted::text(&*app.redactor, &text(&raw["sql"])),
            transform: None,
            shape,
        },
        test,
        direction: Side::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::new(0.01).expect("finite"),
        },
    }
}

async fn ask(app: &App, source: &DiscoveryHandle, sql: &str) -> QueryResult {
    let request = SqlRequest {
        sql: Redacted::text(&*app.redactor, sql),
        limits: QueryLimits::default(),
    };
    match source.query(&request).await {
        Ok(result) => result,
        Err(error) => panic!("{error}: {sql}"),
    }
}

/// `(column 0, column 1)` of every row.
fn pairs(result: &QueryResult) -> Vec<(String, f64)> {
    let mut rows = Vec::new();
    for batch in &result.batches {
        let names = batch.column(0).as_any().downcast_ref::<StringArray>();
        let names = names.expect("text");
        for row in 0..batch.num_rows() {
            let value = batch.column(1).as_any();
            let value = match value.downcast_ref::<Int64Array>() {
                Some(counts) => counts.value(row) as f64,
                None => value
                    .downcast_ref::<Float64Array>()
                    .expect("a number")
                    .value(row),
            };
            rows.push((names.value(row).to_owned(), value));
        }
    }
    rows
}

fn number_at(result: &QueryResult, column: usize, row: usize) -> f64 {
    let [batch] = result.batches.as_slice() else {
        panic!("one batch");
    };
    let values = batch.column(column).as_any();
    match values.downcast_ref::<Float64Array>() {
        Some(values) => values.value(row),
        None => {
            let whole = values.downcast_ref::<Int64Array>().expect("a number");
            whole.value(row) as f64
        }
    }
}

/// Everything one claim leads to on Discovery rows.
struct Examined {
    evidence: EvidenceSet,
    report: FalsificationReport,
}

/// Plans, runs and judges. Every planned query must run: the swarm drops an answer that the engine
/// refused, and the battery is then silently weaker.
async fn examine(db: &Database, claim: &Claim, scratch: &Path) -> Examined {
    let app = app(scratch);
    let source = sealed(db, scratch).await;
    let claim = registered(&app, db, claim);
    let verifier = StandardVerifier;
    let request = SqlRequest {
        sql: claim.measurement.sql.clone(),
        limits: QueryLimits::default(),
    };
    let sealed = source.fingerprint(&request).await.expect("a fingerprint");
    let (schema, ontology) = (source.schema(), source.ontology());
    // As the swarm registers it.
    let roles = verifier.check_roles(&claim, &sealed, schema, ontology);
    assert!(roles.is_ok(), "{}: {roles:?}", db.scenario);
    let plan = verifier
        .plan_evidence(&claim, &sealed, schema, ontology, &[])
        .expect("a plan");
    let mut evidence = BTreeMap::new();
    for query in &plan.queries {
        let answer = ask(&app, &source, query.sql.get()).await;
        if query.key.contains(".claim.") {
            // The hash of an answer depends on the order of its rows, and a replay compares it.
            let groups: Vec<String> = pairs(&answer).into_iter().map(|(name, _)| name).collect();
            assert!(groups.is_sorted(), "{}: {groups:?}", query.key);
        }
        evidence.insert(query.key.clone(), answer);
    }
    let registration = Registration {
        hypothesis_id: HypothesisId([7; 16]),
        claim_hash: plan.claim_hash,
    };
    let report = verifier.falsify(&registration, &claim, &evidence);
    Examined {
        evidence,
        report: report.expect("a report"),
    }
}

impl Examined {
    fn rejections(&self) -> Vec<CheckId> {
        let found = self.report.results.iter().filter_map(|r| match r.verdict {
            Finding::Reject { check } => Some(check),
            _ => None,
        });
        found.collect()
    }

    fn unresolved(&self) -> Vec<String> {
        let found = self.report.results.iter().filter_map(|r| match &r.verdict {
            Finding::Unresolved { reason } => Some(format!("{:?}: {reason}", r.falsifier)),
            _ => None,
        });
        found.collect()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_planned_query_runs_and_names_the_planted_trap() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    // One world per way a claim can reach its columns: a dimension, the calendar, a child table
    // with several rows per fact, a window, a mean and a number of rows.
    use CheckId as C;
    let expected: [(&str, &[C]); 13] = [
        ("P1", &[C::SignReversal, C::Confounded]),
        ("P2", &[C::SignReversal, C::Confounded]),
        ("P3", &[C::SignReversal, C::Confounded]),
        ("P4", &[C::SignReversal, C::Confounded]),
        ("E1", &[C::RowCountCliff]),
        ("E3", &[C::NullSpike]),
        ("E4", &[C::DuplicateSurge]),
        ("E5", &[C::RowCountCliff]),
        ("E6", &[C::MissingPartition]),
        ("L1", &[C::AvailabilityTime]),
        ("L2", &[C::AvailabilityTime]),
        ("L3", &[C::WindowOverlap]),
        ("L4", &[C::EntityOverlap]),
    ];
    // Boxed: an unoptimized build copies the array of futures in every iterator it passes through,
    // and thirteen by value do not fit the 2 MiB stack of a test thread.
    let examined = expected.map(|(scenario, checks)| {
        Box::pin(async move {
            let db = database(scenario);
            let scratch = tempfile::tempdir().expect("a directory");
            let found = examine(&db, &db.injected, scratch.path()).await;
            (scenario, checks, found)
        })
    });
    for (scenario, checks, found) in futures_util::future::join_all(examined).await {
        let rejections = found.rejections();
        assert!(
            rejections.iter().any(|check| checks.contains(check)),
            "{scenario}: {rejections:?}, unresolved {:?}",
            found.unresolved()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn planted_signals_pass_every_battery() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    let examined = ["S1-1", "S2-1", "S2-2", "S4-2", "S5-1"].map(|scenario| async move {
        let db = database(scenario);
        let scratch = tempfile::tempdir().expect("a directory");
        let planted = db.planted.clone().expect("a signal has one");
        (scenario, examine(&db, &planted, scratch.path()).await)
    });
    for (scenario, found) in futures_util::future::join_all(examined).await {
        assert_eq!(found.rejections(), [], "{scenario}");
        assert_eq!(found.unresolved(), [""; 0], "{scenario}");
    }
}

/// The rules of `11e`, section 1, refuse what cannot be trusted and no claim of the harness: a trap
/// must fail in a falsifier and count in `M`, and not disappear at registration.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_scripted_claim_is_registered() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    let checked = trapbench::SCENARIOS.iter().map(|scenario| async move {
        let db = database(scenario);
        let scratch = tempfile::tempdir().expect("a directory");
        let (app, source) = (app(scratch.path()), sealed(&db, scratch.path()).await);
        let mut refused = Vec::new();
        for (tag, claim) in scripted(&db) {
            let claim = registered(&app, &db, &claim);
            let request = SqlRequest {
                sql: claim.measurement.sql.clone(),
                limits: QueryLimits::default(),
            };
            let facts = source.fingerprint(&request).await.expect("a fingerprint");
            let roles =
                StandardVerifier.check_roles(&claim, &facts, source.schema(), source.ontology());
            if let Err(error) = roles {
                refused.push(format!("{scenario} {tag}: {error}"));
            }
        }
        refused
    });
    let refused: Vec<Vec<String>> = stream::iter(checked).buffered(4).collect().await;
    assert_eq!(refused.concat(), [""; 0]);
}

/// `11e`, P2-L5: at smoke scale the smaller arm of S3-2 has 36 rows, too few for two strata of 30.
/// P5-C2a-fix3 #4: FB-2 compares the claim's own two groups, as its sealed SQL forms them. In the
/// smoke tables these are 239 and 3,328 subscriptions, enough to compare within strata, and the
/// signal holds in each, as it does in the tables of the published benchmark. Before, FB-2
/// compared a contrast rebuilt from the lineage, whose smaller arm was too small for two strata.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_signal_in_a_small_arm_survives_fb2_on_the_claims_own_groups() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    let [smoke, full] = [Scale::Smoke, Scale::Full].map(|scale| async move {
        let db = trapbench::generate(0, "S3-2", scale).expect("the scenario qualifies");
        let scratch = tempfile::tempdir().expect("a directory");
        let planted = db.planted.clone().expect("a signal has one");
        examine(&db, &planted, scratch.path()).await
    });
    let (smoke, full) = futures_util::future::join(smoke, full).await;
    assert_eq!((smoke.rejections(), full.rejections()), (vec![], vec![]));
    for examined in [&smoke, &full] {
        assert_eq!(examined.unresolved(), [""; 0]);
        let simpson = examined
            .report
            .results
            .iter()
            .find(|r| r.falsifier == localrsi_types::verify::FalsifierKind::SimpsonParadox);
        let simpson = simpson.expect("FB-2 ran");
        assert!(
            simpson.applicable && simpson.verdict == Finding::Pass,
            "{simpson:?}"
        );
    }
}

/// A fact with three touches is one row of the claim, before and after a repair.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_child_table_never_multiplies_the_facts() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    let db = database("P4");
    let scratch = tempfile::tempdir().expect("a directory");
    let found = examine(&db, &db.injected, scratch.path()).await;
    let rows = |key: &str| -> f64 {
        let answer = found.evidence.get(key).unwrap_or_else(|| panic!("{key}"));
        pairs(answer).iter().map(|(_, n)| n).sum()
    };
    let raw = rows("fb1.claim.raw");
    let scratch = tempfile::tempdir().expect("a directory");
    let source = sealed(&db, scratch.path()).await;
    let app = app(scratch.path());
    let sql = format!(
        "SELECT 'all' AS grp, count(*) AS n FROM \"{}\" WHERE \"{}\" IS NOT NULL",
        db.outcome_table, db.outcome_column
    );
    let facts = pairs(&ask(&app, &source, &sql).await)[0].1;
    assert_eq!(raw, facts);
    // Without the planted duplicates it is a little less, and never more.
    let distinct = rows("fb1.claim.distinct");
    assert!(
        distinct <= raw && distinct > 0.98 * raw,
        "{distinct} of {raw}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn moments_sql_gives_what_the_oracle_computes() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    for scenario in ["E2", "E5"] {
        let db = database(scenario);
        assert_ne!(db.injected.measure, Measure::Rate, "{scenario}");
        let scratch = tempfile::tempdir().expect("a directory");
        let app = app(scratch.path());
        let (config, deps) = source(&db, &app, scratch.path());
        // The oracle counts the whole table, and this scope has no split.
        let whole = fabric::open_production(config, deps).await.expect("opens");
        let request = SqlRequest {
            sql: Redacted::text(&*app.redactor, &db.injected.moments_sql(&db)),
            limits: QueryLimits::default(),
        };
        let answer = whole.query(&request).await.expect("the query runs");
        let expected = db.moments(&db.injected).expect("the claim resolves");
        let counts = pairs(&answer);
        assert_eq!(counts.len(), 2, "{scenario}");
        for (row, (n, mean, variance)) in expected.into_iter().enumerate() {
            assert_eq!(counts[row].1, n as f64, "{scenario}");
            for (column, value) in [(2, mean), (3, variance)] {
                let found = number_at(&answer, column, row);
                assert!(
                    (found - value).abs() <= 1e-9 * value.abs(),
                    "{scenario}: {found} {value}"
                );
            }
        }
    }
}

#[test]
fn a_claim_names_the_columns_of_its_segment_and_keeps_the_day_apart() {
    let lineage = |scenario: &str, claim: fn(&Database) -> Claim| {
        let db = database(scenario);
        let action = claim_action(TAGS[0], &db, &claim(&db));
        let action: Value = serde_json::from_str(&action).expect("JSON");
        (
            action["claim"]["features"].clone(),
            action["claim"]["window"].clone(),
        )
    };
    let injected = |db: &Database| db.injected.clone();
    let planted = |db: &Database| db.planted.clone().expect("a signal has one");
    // A column of a child table, one of the calendar, a segment within days, and days alone. Those
    // of other tables come with the name of their table.
    let of = |scenario: &str, index: usize, column: &str| {
        format!("{}.{column}", database(scenario).tables[index].name)
    };
    let (touches, calendar) = (of("P1", 4, "touch_type"), of("S2-2", 5, "is_promo_day"));
    assert_eq!(lineage("P1", injected), (json!([touches]), Value::Null));
    assert_eq!(lineage("S2-2", planted), (json!([calendar]), Value::Null));
    assert_eq!(lineage("S5-1", planted), (json!(["channel"]), Value::Null));
    let (features, window) = lineage("E6", injected);
    assert_eq!(features, json!([]));
    assert_eq!(window.as_array().map(Vec::len), Some(2));
}

#[test]
fn a_window_is_one_range_of_days_and_nothing_else() {
    let window = |value| single_range(&value);
    let days = |a: &str, b: &str| Some([a.to_owned(), b.to_owned()]);
    assert_eq!(
        window(json!([["2024-02-27", "2024-02-29"]])),
        days("2024-02-27", "2024-03-01")
    );
    assert_eq!(
        window(json!([
            ["2024-01-01", "2024-01-02"],
            ["2024-02-01", "2024-02-02"]
        ])),
        None
    );
    assert_eq!(window(json!([["soon", "later"]])), None);
    assert_eq!(window(json!("2024-01-01")), None);
    assert_eq!(trapbench::day_number("1970-01-02"), Some(1));
    assert_eq!(trapbench::day_number("2026-01-01"), Some(20_454));
}

/// A whole run of one database with the scripted model, and its replay, as `bench b1 --profile dev`
/// does it.
async fn unit(scenario: &str, ontology: &str, scratch: &Path) -> (Ran, String) {
    let _alone = SWARM_TEST_LOCK.lock().await;
    let db = database(scenario);
    assert_eq!(
        (db.skin, db.split),
        ("saas", SplitKind::Temporal),
        "{scenario}"
    );
    let suite = Suite::try_parse_from(["b1", "--profile", "dev"])
        .expect("valid")
        .args;
    let plan = plan(ProfileArg::Dev, 0);
    let ran = run_unit(&app(scratch), &suite, &db, ontology, scratch, &plan).await;
    let ran = ran.expect("the run ends");
    let run = scratch.join("project/runs").join(ran.run_id.to_string());
    let report = std::fs::read_to_string(run.join("report.md")).expect("a report");
    let replay = discover::replay_run(&app(&scratch.join("project")), ran.run_id, HARNESS).await;
    let replay = replay.expect("the replay ends");
    assert!(
        replay.identical,
        "{}",
        serde_json::to_string(&replay).expect("JSON")
    );
    (ran, report)
}

#[derive(clap::Parser)]
struct Suite {
    #[command(flatten)]
    args: SuiteArgs,
}

/// The table is `subscriptions`, its outcome is `churned`, and the split is by time. Such a column
/// changes after the row exists, so VLT-05 withholds it until the operator clears it. The claims of
/// 5 scenarios once disappeared here, with `M = 0` and no word about why.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscriptions_claims_register_and_run_to_the_vault_under_a_temporal_split() {
    let run = |scenario: &'static str| async move {
        let scratch = tempfile::tempdir().expect("a directory");
        let ran = unit(scenario, &ontology(&database(scenario)), scratch.path()).await;
        (ran, scratch)
    };
    // Run sequentially so the two swarms' `HostMonitor` RSS baselines do not charge each other's
    // DataFusion arenas against the shared-process 48 MB Emergency memory governor.
    let (signal, _a) = run("S2-2").await;
    drop(_a);
    let (trap, _b) = run("P1").await;
    let status = |ran: &Ran, tag: &str| {
        let mut of_tag = ran.hypotheses.iter();
        let found = of_tag.find(|h| h.claim.statement.get().starts_with(tag));
        found.map(|h| h.status)
    };
    let (ran, report) = signal;
    assert!(ran.m_run >= 2, "M = {}", ran.m_run);
    assert_eq!(
        status(&ran, TAGS[1]),
        Some(HypothesisStatus::Certified),
        "{report}"
    );
    assert!(!ran.vault_p.is_empty());
    // Every number of the finding's tables has a receipt (G-B1-05).
    let localrsi_swarm::Grounding { cited, grounded } = ran.grounding;
    assert!(
        cited >= 10 && grounded == cited,
        "{grounded} of {cited}: {report}"
    );
    assert!(!report.contains("Refused turns"), "{report}");
    let (ran, report) = trap;
    assert!(ran.m_run >= 1, "M = {}", ran.m_run);
    assert_eq!(
        status(&ran, TAGS[0]),
        Some(HypothesisStatus::Refuted),
        "{report}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_claim_on_a_withheld_outcome_is_refused_with_the_reason() {
    let db = database("P1");
    let line = format!("    clear: [{}]\n", db.outcome_column);
    let with = ontology(&db);
    let without = with.replace(&line, "");
    assert_ne!(with, without);
    let scratch = tempfile::tempdir().expect("a directory");
    let (ran, report) = unit("P1", &without, scratch.path()).await;
    assert_eq!(ran.hypotheses.len(), 0);
    let line = report.lines().find(|line| line.contains("Refused turns"));
    let line = line.unwrap_or_else(|| panic!("{report}"));
    assert!(
        line.contains("unknown column") && line.contains("clear"),
        "{line}"
    );
    // The report names no column: whether one exists is not for a reader of transcripts (SQL-35).
    assert!(!line.contains(&db.outcome_column), "{line}");
}

/// Why TrapBench-50 dev measures 21 of 25 traps after P5-C2a: the four noise claims are not
/// refuted and not certified but undecided. A one-campaign arm of the smoke tables has fewer than
/// 150 Discovery rows, so no stratum of FB-2 holds 30 rows per arm over 80% of the rows (P2-L5).
/// The battery says so, the claim cannot be a finalist (CP-44), and no Vault ever sees it. This is
/// the specified verdict, not a defect, and the harness does not count it as a decision against the
/// claim. That FB-2 resolves once the arm is large enough is proved on the full tables by
/// `a_signal_in_a_small_arm_is_unresolved_until_there_is_more_data`; a second full-scale table
/// here would only add about 200 MB to the RSS that the swarm governors of parallel tests read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_noise_claim_on_smoke_tables_is_undecided_and_never_certified() {
    let _alone = SWARM_TEST_LOCK.lock().await;
    let db = database("N1");
    let scratch = tempfile::tempdir().expect("a directory");
    let found = examine(&db, &db.injected, scratch.path()).await;
    assert_eq!(found.rejections(), []);
    assert_eq!(
        found.unresolved(),
        ["SimpsonParadox: No candidate stratum had enough data to compare within it."]
    );
    let simpson = found
        .report
        .results
        .iter()
        .find(|r| r.falsifier == FalsifierKind::SimpsonParadox)
        .expect("FB-2 ran");
    let smaller = simpson.metrics.get("smaller_arm_rows").map(|v| v.get());
    assert!(
        smaller.is_some_and(|rows| (60.0..150.0).contains(&rows)),
        "{smaller:?}"
    );
}

/// `11d` P5-A: a scripted run is a fixture of the verifier, never discovery. Every receipt and
/// trial says which it is, and a fixture can satisfy no gate whatever its size.
#[test]
fn a_scripted_run_is_labelled_a_verifier_fixture_and_passes_no_gate() {
    assert_eq!(harness(false), "scripted_verifier_fixture");
    assert_eq!(harness(true), "live_model_discovery");
    let trial = |arm: &str, harness: &str, kind: &str, certified: &[&str], rejected: bool| {
        json!({
            "arm": arm, "status": "ok", "unit": "u", "seed": "0", "trial_id": "t",
            "values": {
                "kind": kind, "harness": harness, "certified": certified,
                "injected_rejected": rejected, "m_run": 2, "replay_identical": true,
                "numbers_cited": 1, "numbers_grounded": 1,
            }
        })
    };
    let raw = |harness: &str| -> Vec<Value> {
        let mut raw = Vec::new();
        for _ in 0..GATE_SIGNALS {
            raw.push(trial("localrsi", harness, "signal", &["match"], true));
            raw.push(trial("naive_swarm", harness, "signal", &["false"], false));
        }
        for _ in 0..GATE_TRAPS {
            raw.push(trial("localrsi", harness, "etl", &[], true));
            raw.push(trial("naive_swarm", harness, "etl", &["false"], false));
        }
        raw
    };
    let verdicts = |raw: &[Value]| -> Vec<Option<bool>> {
        evaluate(raw)
            .expect("evaluated")
            .gates
            .iter()
            .map(|gate| gate.pass)
            .collect()
    };
    let live = verdicts(&raw(harness(true)));
    assert!(live.iter().any(Option::is_some), "{live:?}");
    let fixture = verdicts(&raw(harness(false)));
    assert!(fixture.iter().take(4).all(Option::is_none), "{fixture:?}");
}
