//! The SQL that the falsifiers plan, on the real engine behind the real guard: the counterexamples
//! of `11d` (P5-A, joined falsifiers) and `11e` (P2-H3). No crate below this one may depend on both
//! the verifier and an engine.

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use arrow_array::{Array, Float64Array, Int64Array, StringArray};
use localrsi_data_fabric::{FabricDeps, SourceConfig, SourceLocation, open};
use localrsi_redact::ByteRedactor;
use localrsi_sandbox::WorkerSandbox;
use localrsi_sql_vault::SealPolicy;
use localrsi_types::{
    data::*,
    error::VerifyError,
    id::{ContentHash, HypothesisId},
    num::FiniteF64,
    redact::Redacted,
    swarm::SplitPreference,
    time::{Clock, UnixMillis},
    verify::{
        CheckId, CheckSpec, Claim, ClaimLineage, Direction, EvidencePlan, EvidenceSet,
        FalsificationReport, FalsifierKind, Measurement, MinEffect, Registration, SampleShape,
        StatTest, Verdict, Verifier,
    },
};
use localrsi_verifier::StandardVerifier;

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> UnixMillis {
        UnixMillis(1_800_000_000_000)
    }
}

fn table(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

/// Noon of a day plus `minutes`. All months have 28 days.
fn at(day: i64, minutes: i64) -> String {
    let (month, day, minute) = (1 + day / 28, 1 + day % 28, 720 + minutes);
    format!(
        "2026-{month:02}-{day:02}T{:02}:{:02}:00Z",
        minute / 60,
        minute % 60
    )
}

/// A deterministic number between 0 and 1.
fn noise(seed: i64, salt: i64) -> f64 {
    let hash = ContentHash::of_parts("noise", &[&seed.to_le_bytes(), &salt.to_le_bytes()]);
    f64::from(u32::from_le_bytes([
        hash.0[0], hash.0[1], hash.0[2], hash.0[3],
    ])) / f64::from(u32::MAX)
}

/// The Discovery side of CSV files, each a name, a header and its rows.
struct World {
    source: DiscoveryHandle,
    _scratch: tempfile::TempDir,
}

impl World {
    async fn new(files: &[(&str, &str, Vec<String>)], ontology: &str) -> Self {
        let scratch = tempfile::tempdir().expect("a directory");
        let data = scratch.path().join("data");
        fs::create_dir_all(&data).expect("a directory");
        for (name, header, rows) in files {
            let text = format!("{header}\n{}\n", rows.join("\n"));
            fs::write(data.join(format!("{name}.csv")), text).expect("a file");
        }
        let config = SourceConfig {
            name: "world".to_owned(),
            location: SourceLocation::Files(vec![data]),
            snapshot: false,
            withheld: Vec::new(),
            ontology_yaml: Some(format!("version: 1\n{ontology}")),
            run_dir: scratch.path().join("run"),
        };
        let binary = Path::new(env!("CARGO_BIN_EXE_localrsi"));
        let deps = FabricDeps {
            redactor: Arc::new(ByteRedactor),
            sandbox: Arc::new(WorkerSandbox::for_gate(binary.to_owned())),
            clock: Arc::new(FixedClock),
            memo: None,
            memo_memory_bytes: 0,
        };
        let open = open(config, deps).await.expect("the source opens");
        let split = open.propose_split(7, SplitPreference::Auto).expect("split");
        let sealed = open.seal(split, false).await.expect("sealed");
        Self {
            source: sealed.discovery,
            _scratch: scratch,
        }
    }

    async fn ask(&self, sql: &Redacted<String>) -> QueryResult {
        let request = SqlRequest {
            sql: sql.clone(),
            limits: QueryLimits::default(),
        };
        match self.source.query(&request).await {
            Ok(result) => result,
            Err(error) => panic!("{error}: {}", sql.get()),
        }
    }

    async fn sealed(&self, claim: &Claim) -> QueryFingerprint {
        let request = SqlRequest {
            sql: claim.measurement.sql.clone(),
            limits: QueryLimits::default(),
        };
        let found = self.source.fingerprint(&request).await;
        found.expect("a fingerprint")
    }

    async fn roles(&self, claim: &Claim) -> Result<(), VerifyError> {
        let (schema, ontology) = (self.source.schema(), self.source.ontology());
        StandardVerifier.check_roles(claim, &self.sealed(claim).await, schema, ontology)
    }

    async fn plan(&self, claim: &Claim) -> Result<EvidencePlan, VerifyError> {
        let (schema, ontology) = (self.source.schema(), self.source.ontology());
        let sealed = self.sealed(claim).await;
        StandardVerifier.plan_evidence(claim, &sealed, schema, ontology, &[])
    }

    /// ST-21 on the rows that the claim measures.
    async fn independence(&self, claim: &Claim) -> Result<(), VerifyError> {
        let (schema, ontology) = (self.source.schema(), self.source.ontology());
        let sealed = self.sealed(claim).await;
        let query = StandardVerifier.independence_query(claim, &sealed, schema, ontology)?;
        let query = query.expect("an entity key");
        StandardVerifier.check_independence(&self.ask(&query.sql).await)
    }

    /// Registers, plans, runs every query and judges.
    async fn examine(&self, claim: &Claim) -> (EvidenceSet, FalsificationReport) {
        self.roles(claim).await.expect("a claim that registers");
        let plan = self.plan(claim).await.expect("a plan");
        let mut evidence = BTreeMap::new();
        for query in &plan.queries {
            evidence.insert(query.key.clone(), self.ask(&query.sql).await);
        }
        let registration = Registration {
            hypothesis_id: HypothesisId([7; 16]),
            claim_hash: plan.claim_hash,
        };
        let report = StandardVerifier.falsify(&registration, claim, &evidence);
        (evidence, report.expect("a report"))
    }
}

fn claim(
    entity: &str,
    key: &str,
    measure: &str,
    features: &[&str],
    shape: SampleShape,
    sql: &str,
) -> Claim {
    Claim {
        statement: Redacted::literal("a claim"),
        lineage: ClaimLineage {
            entity: table(entity),
            entity_key: vec![key.to_owned()],
            measure: measure.to_owned(),
            features: features.iter().map(|f| (*f).to_owned()).collect(),
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::text(&ByteRedactor, sql),
            transform: None,
            shape,
        },
        test: match shape {
            SampleShape::GroupedCounts => StatTest::TwoProportionZ,
            _ => StatTest::WelchT,
        },
        direction: Direction::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::new(0.01).expect("finite"),
        },
    }
}

/// The numbers of one column. A null is `None`.
fn numbers(result: &QueryResult, column: &str) -> Vec<Option<f64>> {
    let mut found = Vec::new();
    for batch in &result.batches {
        let column = batch.column_by_name(column).expect("the column").as_any();
        for row in 0..batch.num_rows() {
            found.push(if let Some(whole) = column.downcast_ref::<Int64Array>() {
                whole.is_valid(row).then(|| whole.value(row) as f64)
            } else {
                let real = column.downcast_ref::<Float64Array>().expect("a number");
                real.is_valid(row).then(|| real.value(row))
            });
        }
    }
    found
}

fn total(result: &QueryResult, column: &str) -> f64 {
    numbers(result, column).into_iter().flatten().sum()
}

fn labels(result: &QueryResult, column: &str) -> Vec<String> {
    let mut found = Vec::new();
    for batch in &result.batches {
        let column = batch.column_by_name(column).expect("the column").as_any();
        let column = column.downcast_ref::<StringArray>().expect("text");
        found.extend(column.iter().map(|v| v.unwrap_or("null").to_owned()));
    }
    found
}

fn verdict(report: &FalsificationReport, falsifier: FalsifierKind) -> &Verdict {
    let mut results = report.results.iter();
    &results
        .find(|r| r.falsifier == falsifier)
        .expect("all five")
        .verdict
}

const MOMENTS: SampleShape = SampleShape::GroupedMoments;

// ---------------------------------------------------------------- P2-H3

/// `11e`, P2-H3: 1,000 patients with one visit and 20 with ten are 1.18 visits per patient, which
/// is under the limit. A claim about the patients that come back has ten.
#[tokio::test(flavor = "multi_thread")]
async fn a10_rows_per_entity_are_counted_after_the_filters_of_the_claim() {
    let owner = |visit: i64| {
        if visit < 1_000 {
            visit
        } else {
            1_000 + (visit - 1_000) % 20
        }
    };
    let visits = (0..1_200).map(|v| {
        let (patient, day) = (owner(v), v * 7 % 200);
        let ward = if v % 2 == 0 { "north" } else { "south" };
        format!(
            "{v},{patient},{},{ward},{:.2}",
            at(day, v % 300),
            100.0 * noise(v, 1)
        )
    });
    let patients = (0..1_020).map(|p| {
        let returning = if p < 1_000 { "no" } else { "yes" };
        format!("{p},{returning}")
    });
    let world = World::new(
        &[
            (
                "visits",
                "visit_id,patient_id,admit_ts,ward,cost",
                visits.collect(),
            ),
            ("patients", "patient_id,returning", patients.collect()),
        ],
        "tables:\n  - {name: patients, class: static}\n  \
         - {name: visits, class: temporal, column: admit_ts, primary_key: [visit_id]}\n",
    )
    .await;
    let about = |filter: &str| {
        let sql = format!(
            "SELECT v.ward AS grp, count(*) AS n, avg(v.cost) AS mean, var_samp(v.cost) AS variance \
             FROM visits AS v JOIN patients AS p ON p.patient_id = v.patient_id {filter} \
             GROUP BY v.ward"
        );
        claim("visits", "patient_id", "cost", &["ward"], MOMENTS, &sql)
    };
    // The unit is the one that the ontology names, whatever the claim says. Here it is the patient.
    let mut ontology = world.source.ontology().clone();
    for entity in &mut ontology.entities {
        entity.key = vec!["patient_id".to_owned()];
    }
    let count = async |claim: &Claim| {
        let (schema, sealed) = (world.source.schema(), world.sealed(claim).await);
        let query = StandardVerifier.independence_query(claim, &sealed, schema, &ontology);
        let query = query.expect("a query").expect("an entity key");
        let counts = world.ask(&query.sql).await;
        let plan = StandardVerifier.plan_evidence(claim, &sealed, schema, &ontology, &[]);
        // Frozen with the plan, so the Vault Gate asks the same on the Vault.
        let frozen = localrsi_verifier::vault_checks(&plan.expect("a plan"));
        assert!(frozen.queries.contains(&query));
        (StandardVerifier.check_independence(&counts), counts)
    };
    let (all, counts) = count(&about("")).await;
    all.expect("1.18 visits per patient");
    let ratio = total(&counts, "n") / total(&counts, "entities");
    assert!((1.05..1.2).contains(&ratio), "{ratio}");
    let (returning, counts) = count(&about("WHERE p.returning = 'yes'")).await;
    assert!((100.0..140.0).contains(&total(&counts, "n")));
    assert_eq!(total(&counts, "entities"), 20.0);
    assert!(
        matches!(returning, Err(VerifyError::PseudoReplication { rows_per_entity })
            if rows_per_entity > 5.0),
        "{returning:?}"
    );
}

/// P5-C2a-fix3 #3: a regression sees complete cases only. 1,000 patients with one visit and no
/// age, and 20 with ten visits and an age: on all rows that is 1.18 visits per patient, and on
/// the rows that the regression fits it is ten. The same for a forecast whose block is missing.
#[tokio::test(flavor = "multi_thread")]
async fn fix3_3_rows_without_a_regressor_or_a_block_are_not_counted_as_independent() {
    let owner = |visit: i64| {
        if visit < 1_000 {
            visit
        } else {
            1_000 + (visit - 1_000) % 20
        }
    };
    let visits = (0..1_200).map(|v| {
        let (patient, day) = (owner(v), v * 7 % 200);
        // Only the returning patients have an age, and a week to forecast.
        let (age, week) = if v < 1_000 {
            (String::new(), String::new())
        } else {
            (format!("{}", 20 + v % 50), format!("w{:02}", day / 7))
        };
        format!(
            "{v},{patient},{},{age},{week},{:.2},{:.2}",
            at(day, v % 300),
            100.0 * noise(v, 1),
            100.0 * noise(v, 2)
        )
    });
    let world = World::new(
        &[(
            "visits",
            "visit_id,patient_id,admit_ts,age,week,cost,guess",
            visits.collect(),
        )],
        "tables:\n  - {name: visits, class: temporal, column: admit_ts, primary_key: [visit_id]}\n",
    )
    .await;
    let mut ontology = world.source.ontology().clone();
    for entity in &mut ontology.entities {
        entity.key = vec!["patient_id".to_owned()];
    }
    let count = async |claim: &Claim| {
        let (schema, sealed) = (world.source.schema(), world.sealed(claim).await);
        let query = StandardVerifier.independence_query(claim, &sealed, schema, &ontology);
        let query = query.expect("a query").expect("an entity key");
        let counts = world.ask(&query.sql).await;
        (StandardVerifier.check_independence(&counts), counts)
    };
    let design = claim(
        "visits",
        "patient_id",
        "cost",
        &["age"],
        SampleShape::Design,
        "SELECT v.cost AS y, v.age AS x1 FROM visits AS v",
    );
    let (fitted, counts) = count(&design).await;
    assert_eq!(total(&counts, "entities"), 20.0);
    assert!((100.0..140.0).contains(&total(&counts, "n")));
    assert!(
        matches!(fitted, Err(VerifyError::PseudoReplication { rows_per_entity })
            if rows_per_entity > 5.0),
        "{fitted:?}"
    );
    let forecast = claim(
        "visits",
        "patient_id",
        "cost",
        &["guess"],
        SampleShape::PairedLosses,
        "SELECT v.week AS block, v.cost AS outcome, v.guess AS prediction FROM visits AS v",
    );
    let (scored, counts) = count(&forecast).await;
    assert_eq!(total(&counts, "entities"), 20.0);
    assert!(
        matches!(scored, Err(VerifyError::PseudoReplication { .. })),
        "{scored:?}"
    );
}

// ---------------------------------------------------------------- D1, D2, D3, D5: joined tables

/// 600 visits in two wards, and `calls` with `(visit, minutes after the visit, kind, agent,
/// answered, score)`.
async fn clinic(calls: impl Fn(i64) -> Vec<(i64, &'static str, &'static str, i64, i64)>) -> World {
    let mut lines = Vec::new();
    let mut visits = Vec::new();
    for v in 0..600 {
        let ward = ["north", "south"][usize::from(v % 2 == 1)];
        let day = v * 7 % 200;
        // The calls of a visit are told apart by its outcome below, not by its ward.
        let cost = 50.0 + 20.0 * noise(v, 2) + if v % 3 == 0 { 15.0 } else { 0.0 };
        visits.push(format!("{v},{},{},{ward},{cost:.2}", v / 2, at(day, 0)));
        for (after, kind, agent, answered, score) in calls(v) {
            let id = lines.len();
            let when = at(day, after);
            lines.push(format!("{id},{v},{when},{kind},{agent},{answered},{score}"));
        }
    }
    // Two rows per ward, so a join on its name counts every visit twice.
    let floors = ["north,1,4", "north,2,5", "south,1,3", "south,2,6"].map(str::to_owned);
    World::new(
        &[
            ("visits", "visit_id,patient_id,visited_at,ward,cost", visits),
            (
                "calls",
                "call_id,visit_id,called_at,kind,agent,answered,score",
                lines,
            ),
            ("floors", "ward,floor,beds", floors.to_vec()),
        ],
        "tables:\n  - {name: visits, class: temporal, column: visited_at, primary_key: [visit_id]}\n  \
         - {name: calls, class: temporal, column: called_at, primary_key: [call_id], \
         clear: [answered, score]}\n  \
         - {name: floors, class: static}\n\
         relations:\n  - {from: calls, columns: [visit_id], to: visits, to_columns: [visit_id]}\n  \
         - {from: visits, columns: [ward], to: floors, to_columns: [ward]}\n",
    )
    .await
}

/// `11d`, P5-A: a declared link to columns that repeat. The visits stay as many as they are.
#[tokio::test(flavor = "multi_thread")]
async fn d1_a_parent_whose_key_repeats_does_not_multiply_the_rows() {
    let world = clinic(|_| vec![(5, "phone", "ann", 1, 1)]).await;
    let visits = |sql: &str| {
        claim(
            "visits",
            "visit_id",
            "cost",
            &["floors.floor"],
            MOMENTS,
            sql,
        )
    };
    let sql = "SELECT CASE WHEN EXISTS (SELECT 1 FROM floors AS f WHERE f.ward = v.ward AND \
               f.floor > 1) THEN 'a' ELSE 'b' END AS grp, count(*) AS n, avg(v.cost) AS mean, \
               var_samp(v.cost) AS variance FROM visits AS v GROUP BY 1";
    let plan = world.plan(&visits(sql)).await.expect("a plan");
    let base = plan.queries.iter().find(|q| q.key == "fb2.base");
    let base = world.ask(&base.expect("the base table").sql).await;
    let count = world
        .ask(&Redacted::literal("SELECT count(*) AS n FROM visits"))
        .await;
    assert_eq!(total(&base, "n"), total(&count, "n"));
    // As an outcome such a column has no single value, and nothing is planned.
    let sql = "SELECT v.ward AS grp, count(*) AS n, avg(f.beds) AS mean, var_samp(f.beds) AS \
               variance FROM visits AS v JOIN floors AS f ON f.ward = v.ward GROUP BY v.ward";
    let beds = claim("visits", "visit_id", "floors.beds", &["ward"], MOMENTS, sql);
    let plan = world.plan(&beds).await;
    assert!(plan.is_err(), "{plan:?}");
    // Independence is measured on the claim's own rows, and those are doubled.
    let doubled = world.independence(&beds).await;
    assert!(
        matches!(doubled, Err(VerifyError::PseudoReplication { rows_per_entity })
            if rows_per_entity == 2.0),
        "{doubled:?}"
    );
}

/// A claim that a visit has at least one row in `calls` with `column = 1`.
fn any_call(column: &str) -> Claim {
    let sql = format!(
        "SELECT v.ward AS grp, count(*) AS n, sum(c.y) AS successes FROM visits AS v JOIN \
         (SELECT visit_id, max(CASE WHEN {column} = 1 THEN 1 ELSE 0 END) AS y FROM calls \
         GROUP BY visit_id) AS c ON c.visit_id = v.visit_id GROUP BY v.ward"
    );
    let measure = format!("calls.{column}");
    let shape = SampleShape::GroupedCounts;
    claim("visits", "visit_id", &measure, &["ward"], shape, &sql)
}

/// `11d`, P5-A: the set of the levels of `{0,1}` was read as the numbers 1, 2 and 3. A visit with
/// one answered call out of three is a success, once.
#[tokio::test(flavor = "multi_thread")]
async fn d2_a_child_outcome_is_whether_any_row_is_one() {
    let world = clinic(|v| {
        (0..3)
            .map(|i| {
                (
                    i,
                    "phone",
                    "ann",
                    i64::from(v % 4 == 0 && i == 1),
                    1 + (v + i) % 2,
                )
            })
            .collect()
    })
    .await;
    let (evidence, _) = world.examine(&any_call("answered")).await;
    let base = &evidence["fb2.base"];
    let (n, successes) = (total(base, "n"), total(base, "sum_y"));
    let sql = "SELECT count(DISTINCT visit_id) AS n FROM calls WHERE answered = 1";
    let count = world.ask(&Redacted::literal(sql)).await;
    assert_eq!(successes, total(&count, "n"));
    assert!(
        successes > 0.2 * n && successes < 0.3 * n,
        "{successes} of {n}"
    );
    assert_eq!(total(base, "sum_y2"), successes);
    let domain = &evidence["fb1.domain"];
    assert_eq!((total(domain, "other"), total(domain, "n")), (0.0, 3.0 * n));
}

/// Two values are not `0` and `1`: with a score of 1 or 2, nothing of the battery means anything.
#[tokio::test(flavor = "multi_thread")]
async fn d2_a_child_outcome_with_other_values_is_unresolved() {
    let world = clinic(|v| {
        vec![
            (1, "phone", "ann", 0, 1 + v / 2 % 2),
            (2, "phone", "ann", 1, 1),
        ]
    })
    .await;
    let (evidence, report) = world.examine(&any_call("score")).await;
    assert!(total(&evidence["fb1.domain"], "other") > 0.0);
    assert!(!report.survived);
    for result in &report.results {
        assert!(
            matches!(&result.verdict, Verdict::Unresolved { reason } if reason.contains("not 0 or 1")),
            "{result:?}"
        );
    }
}

/// The cost of visits with such a call against the cost of the others.
fn with_call(condition: &str) -> String {
    format!(
        "SELECT CASE WHEN c.visit_id IS NOT NULL THEN 'a' ELSE 'b' END AS grp, count(*) AS n, \
         avg(v.cost) AS mean, var_samp(v.cost) AS variance FROM visits AS v LEFT JOIN \
         (SELECT DISTINCT visit_id FROM calls WHERE {condition}) AS c ON c.visit_id = v.visit_id \
         GROUP BY 1"
    )
}

/// `11d`, P5-A: every visit has a phone call and a mail, and calls by Ann and by Bob. Only for one
/// visit in three it was Ann who phoned. Folded one column at a time, all visits are the same.
#[tokio::test(flavor = "multi_thread")]
async fn d3_two_conditions_on_a_child_mean_one_child_row() {
    let world = clinic(|v| {
        let (phoned, mailed) = if v % 3 == 0 {
            ("ann", "bob")
        } else {
            ("bob", "ann")
        };
        vec![(-9, "phone", phoned, 1, 1), (-8, "mail", mailed, 1, 1)]
    })
    .await;
    let sql = with_call("kind = 'phone' AND agent = 'ann'");
    let features = ["calls.kind", "calls.agent"];
    let claim = claim("visits", "visit_id", "cost", &features, MOMENTS, &sql);
    let (evidence, report) = world.examine(&claim).await;
    let base = &evidence["fb2.base"];
    let mut rows = numbers(base, "n");
    rows.sort_by(|a, b| a.partial_cmp(b).expect("numbers"));
    assert_eq!(rows.len(), 2, "{:?}", labels(base, "x1"));
    let measured = world.ask(&claim.measurement.sql).await;
    assert_eq!(rows, [&numbers(&measured, "n")[..]].concat());
    // So the effect that the claim measures is there to be examined, and it is a real one.
    let means: Vec<f64> = numbers(base, "sum_y")
        .iter()
        .zip(numbers(base, "n"))
        .map(|(y, n)| y.expect("a sum") / n.expect("a count"))
        .collect();
    assert!((means[0] - means[1]).abs() > 10.0, "{means:?}");
    assert_ne!(
        verdict(&report, FalsifierKind::SimpsonParadox),
        &Verdict::Reject {
            check: CheckId::SignReversal
        }
    );
}

/// P5-C2a-fix3 #4: FB-2 compares the groups that the claim's SQL forms, row by row. The claim is
/// north against the other two wards; east against the rest is the larger contrast, and the
/// lineage, which names only `ward`, allowed it. A child column with 60 levels stratifies nothing:
/// its sets cannot tell them apart, and say so instead of folding the last ten into one.
#[tokio::test(flavor = "multi_thread")]
async fn fix3_4_fb2_compares_the_claims_own_groups_and_never_folds_a_child_silently() {
    let mut visits = Vec::new();
    let mut calls = Vec::new();
    for v in 0..900 {
        let ward = ["north", "south", "east"][(v % 3) as usize];
        let shift = match ward {
            "north" => 5.0,
            "east" => 30.0,
            _ => 0.0,
        };
        let cost = 50.0 + 20.0 * noise(v, 2) + shift;
        let day = v * 7 % 200;
        visits.push(format!("{v},{},{},{ward},{cost:.2}", v / 3, at(day, 0)));
        calls.push(format!(
            "{v},{v},{},phone,agent{:02},1,1",
            at(day, 5),
            v % 60
        ));
    }
    let world = World::new(
        &[
            ("visits", "visit_id,patient_id,visited_at,ward,cost", visits),
            (
                "calls",
                "call_id,visit_id,called_at,kind,agent,answered,score",
                calls,
            ),
        ],
        "tables:\n  - {name: visits, class: temporal, column: visited_at, primary_key: [visit_id]}\n  \
         - {name: calls, class: temporal, column: called_at, primary_key: [call_id], \
         clear: [answered, score]}\n\
         relations:\n  - {from: calls, columns: [visit_id], to: visits, to_columns: [visit_id]}\n",
    )
    .await;
    let sql = "SELECT CASE WHEN v.ward = 'north' THEN 'a' ELSE 'b' END AS grp, count(*) AS n, \
               avg(v.cost) AS mean, var_samp(v.cost) AS variance FROM visits AS v GROUP BY 1";
    let about = claim("visits", "visit_id", "cost", &["ward"], MOMENTS, sql);
    let (evidence, report) = world.examine(&about).await;
    let base = &evidence["fb2.base"];
    assert_eq!(labels(base, "x1"), ["=a", "=b"]);
    assert_eq!(numbers(base, "cohort"), [Some(1.0), Some(1.0)]);
    // The rows of each group are the claim's own, and so is the effect.
    let measured = world
        .ask(&Redacted::text(
            &ByteRedactor,
            &format!("SELECT * FROM ({sql}) AS c ORDER BY c.grp"),
        ))
        .await;
    assert_eq!(numbers(base, "n"), numbers(&measured, "n"));
    let means = numbers(&measured, "mean");
    let (a, b) = (means[0].expect("a mean"), means[1].expect("a mean"));
    let simpson = report
        .results
        .iter()
        .find(|r| r.falsifier == FalsifierKind::SimpsonParadox)
        .expect("FB-2");
    let effect = simpson.metrics["effect"].get();
    assert!(
        (effect - (a - b)).abs() < 1e-9,
        "{effect} against {}",
        a - b
    );
    // A Skeptic's stratum of the child with 60 agents: no set, and no stratum.
    let (schema, ontology) = (world.source.schema(), world.source.ontology());
    let sealed = world.sealed(&about).await;
    let proposal = CheckSpec {
        falsifier: FalsifierKind::SimpsonParadox,
        strata: vec!["calls.agent".to_owned()],
        window: None,
    };
    let plan = StandardVerifier.plan_evidence(&about, &sealed, schema, ontology, &[proposal]);
    let plan = plan.expect("a plan");
    let agents = plan
        .queries
        .iter()
        .find(|q| q.key.starts_with("fb2.z.") && q.key.ends_with("calls.agent"))
        .expect("the proposed stratum");
    let strata = world.ask(&agents.sql).await;
    let levels = labels(&strata, "z");
    assert!(levels.iter().any(|z| z == "&-1"), "{levels:?}");
    assert!(
        levels.iter().any(|z| z.starts_with('&') && z != "&-1"),
        "{levels:?}"
    );
}

/// `11d`, P5-A: a call that came after the visit is a consequence of it at best, visit by visit.
#[tokio::test(flavor = "multi_thread")]
async fn d5_children_are_compared_with_the_time_of_their_own_fact() {
    let sql = with_call("kind = 'mail'");
    let mut about = claim("visits", "visit_id", "cost", &["calls.kind"], MOMENTS, &sql);
    about.lineage.event_time = Some("visited_at".to_owned());
    let mails = |minutes: i64| {
        move |v: i64| {
            let kind = if v % 3 == 0 { "mail" } else { "phone" };
            vec![(minutes, kind, "ann", 1, 1)]
        }
    };
    // Ten minutes after the visit, and ten minutes before it.
    let (evidence, report) = clinic(mails(10)).await.examine(&about).await;
    let children = &evidence["fb3.children.00:kind"];
    assert_eq!(total(children, "late"), total(children, "n"));
    assert_eq!(
        verdict(&report, FalsifierKind::Leakage),
        &Verdict::Reject {
            check: CheckId::AvailabilityTime
        }
    );
    let (evidence, report) = clinic(mails(-10)).await.examine(&about).await;
    let children = &evidence["fb3.children.00:kind"];
    assert_eq!(total(children, "late"), 0.0);
    assert_eq!(verdict(&report, FalsifierKind::Leakage), &Verdict::Pass);
}

/// Customers with an order on day 1 and one on day 10 of their own, and for half of them a promo
/// coupon on day 5. `leaky` puts the high amounts on the first orders, which the coupon followed;
/// otherwise they are on the second orders, which the coupon came before.
async fn coupons(leaky: bool) -> (World, Claim) {
    let (mut orders, mut sent) = (Vec::new(), Vec::new());
    for customer in 0..400 {
        let start = customer * 7 % 180;
        let couponed = customer % 2 == 0;
        for (place, day) in [(0, start), (1, start + 9)] {
            let id = 2 * customer + place;
            let lifted = couponed && (place == 0) == leaky;
            let amount = 50.0 + 20.0 * noise(id, 6) + if lifted { 40.0 } else { 0.0 };
            orders.push(format!("{id},{customer},{},{amount:.2}", at(day, 0)));
        }
        if couponed {
            sent.push(format!("{customer},{customer},{},promo", at(start + 4, 0)));
        }
    }
    let world = World::new(
        &[
            ("orders", "order_id,customer_id,ordered_at,amount", orders),
            ("coupons", "coupon_id,customer_id,sent_at,kind", sent),
        ],
        "tables:\n  - {name: orders, class: temporal, column: ordered_at, primary_key: [order_id]}\n  \
         - {name: coupons, class: temporal, column: sent_at, primary_key: [coupon_id]}\n\
         relations:\n  - {from: coupons, columns: [customer_id], to: orders, \
         to_columns: [customer_id]}\n",
    )
    .await;
    let sql = "SELECT CASE WHEN c.customer_id IS NOT NULL THEN 'a' ELSE 'b' END AS grp, \
               count(*) AS n, avg(o.amount) AS mean, var_samp(o.amount) AS variance \
               FROM orders AS o LEFT JOIN (SELECT DISTINCT customer_id FROM coupons \
               WHERE kind = 'promo') AS c ON c.customer_id = o.customer_id GROUP BY 1";
    let mut about = claim(
        "orders",
        "order_id",
        "amount",
        &["coupons.kind"],
        MOMENTS,
        sql,
    );
    about.lineage.event_time = Some("ordered_at".to_owned());
    (world, about)
}

/// P5-C2a-fix3 #5: a coupon of day 5 is late for the order of day 1 and known to the order of
/// day 10 of the same customer. It is taken from the first and left to the second, so an effect
/// of the second orders stands, and one of the first orders is rejected. Taking it from both,
/// as the earliest order of the key would have it, left both undecided.
#[tokio::test(flavor = "multi_thread")]
async fn fix3_5_a_late_child_is_late_for_its_own_fact_and_known_to_a_later_one() {
    for leaky in [false, true] {
        let (world, about) = coupons(leaky).await;
        let (evidence, report) = world.examine(&about).await;
        let children = &evidence["fb3.children.00:kind"];
        // One late pair per couponed customer, its first order; the second knew the coupon. At
        // the end of Discovery some customers have one order of the two.
        let (late, pairs) = (total(children, "late"), total(children, "n"));
        assert!(
            late > 0.45 * pairs && late < 0.55 * pairs,
            "{late} of {pairs}"
        );
        assert_eq!(total(children, "inexact"), 0.0);
        let (raw, known) = (
            &evidence["fb3.claim.raw"],
            &evidence["fb3.claim.known.00:kind"],
        );
        // The first orders of couponed customers move to the other group, and no row is lost.
        let couponed = |result: &QueryResult| {
            let groups = labels(result, "grp").into_iter().zip(numbers(result, "n"));
            groups
                .filter(|(group, _)| group == "a")
                .map(|(_, n)| n.expect("a count"))
                .sum::<f64>()
        };
        assert!(couponed(known) > 0.0, "{leaky}");
        assert!(couponed(known) < couponed(raw), "{leaky}");
        assert_eq!(total(known, "n"), total(raw, "n"), "{leaky}");
        let expected = if leaky {
            Verdict::Reject {
                check: CheckId::AvailabilityTime,
            }
        } else {
            Verdict::Pass
        };
        assert_eq!(
            verdict(&report, FalsifierKind::Leakage),
            &expected,
            "{leaky}"
        );
    }
}

/// Customers with `orders` orders on consecutive days of their own, at noon. Every other customer
/// also has a coupon of each `(after, kind)` at 18:00 of the day of its order number `after`
/// (from 1), so before its next order, and orders that are `lifted` by 20.
async fn coupon_days(orders: i64, coupons: &[(i64, &str)], lifted: bool) -> World {
    let (mut placed, mut sent) = (Vec::new(), Vec::new());
    for customer in 0..200 {
        let start = customer * 3 % 60;
        let couponed = customer % 2 == 0;
        for place in 0..orders {
            let id = 100 * customer + place;
            let lift = if couponed && lifted { 20.0 } else { 0.0 };
            let amount = 50.0 + 20.0 * noise(id, 6) + lift;
            placed.push(format!(
                "{id},{customer},{},{amount:.2}",
                at(start + place, 0)
            ));
        }
        if couponed {
            for (j, (after, kind)) in coupons.iter().enumerate() {
                let id = 100 * customer + j as i64;
                sent.push(format!(
                    "{id},{customer},{},{kind}",
                    at(start + after - 1, 360)
                ));
            }
        }
    }
    World::new(
        &[
            ("orders", "order_id,customer_id,ordered_at,amount", placed),
            ("coupons", "coupon_id,customer_id,sent_at,kind", sent),
        ],
        "tables:\n  - {name: orders, class: temporal, column: ordered_at, primary_key: [order_id]}\n  \
         - {name: coupons, class: temporal, column: sent_at, primary_key: [coupon_id]}\n\
         relations:\n  - {from: coupons, columns: [customer_id], to: orders, \
         to_columns: [customer_id]}\n",
    )
    .await
}

/// Orders in `a` if their customer has a coupon of `kind`.
fn coupon_claim(kind: &str) -> Claim {
    let sql = format!(
        "SELECT CASE WHEN c.customer_id IS NOT NULL THEN 'a' ELSE 'b' END AS grp, \
         count(*) AS n, avg(o.amount) AS mean, var_samp(o.amount) AS variance \
         FROM orders AS o LEFT JOIN (SELECT DISTINCT customer_id FROM coupons \
         WHERE kind = '{kind}') AS c ON c.customer_id = o.customer_id GROUP BY 1"
    );
    let mut about = claim(
        "orders",
        "order_id",
        "amount",
        &["coupons.kind"],
        MOMENTS,
        &sql,
    );
    about.lineage.event_time = Some("ordered_at".to_owned());
    about
}

/// `n` of a query on the Discovery rows of `world`.
async fn rows_of(world: &World, sql: &str) -> f64 {
    total(&world.ask(&Redacted::text(&ByteRedactor, sql)).await, "n")
}

/// The rows of group `name` in a claim's result.
fn group_rows(result: &QueryResult, name: &str) -> f64 {
    let groups = labels(result, "grp").into_iter().zip(numbers(result, "n"));
    let rows = groups.filter(|(group, _)| group == name);
    rows.map(|(_, n)| n.expect("a count")).sum()
}

/// P5-C2a-fix4 #5: twelve orders per customer on twelve days, a coupon `a` between orders 8 and
/// 9 and a coupon `b` between orders 9 and 10. Rows past the eighth of a key shared the last
/// part and the children known to the first of them, so orders 9 to 12 lost both coupons. Each
/// order knows the coupons of its own time now: order 9 knows `a` and not `b`, order 10 both.
/// The repeated claim puts exactly the orders that came after a coupon into its group, which an
/// independent join of each order with its coupons counts.
#[tokio::test(flavor = "multi_thread")]
async fn fix4_5_the_ninth_and_tenth_facts_know_the_children_of_their_own_time() {
    let world = coupon_days(12, &[(8, "a"), (9, "b")], false).await;
    let mut known = BTreeMap::new();
    for kind in ["a", "b"] {
        let about = coupon_claim(kind);
        let (evidence, _) = world.examine(&about).await;
        let children = &evidence["fb3.children.00:kind"];
        // Three sets of known coupons per customer: none, `a`, both.
        assert_eq!(total(children, "inexact"), 0.0, "{kind}");
        assert!(total(children, "late") > 0.0, "{kind}");
        let (raw, repeated) = (
            &evidence["fb3.claim.raw"],
            &evidence["fb3.claim.known.00:kind"],
        );
        assert_eq!(total(repeated, "n"), total(raw, "n"), "{kind}");
        let exact = world
            .ask(&Redacted::text(
                &ByteRedactor,
                &format!(
                    "SELECT 'all' AS grp, count(*) AS n FROM orders AS o JOIN coupons AS c \
                     ON c.customer_id = o.customer_id WHERE c.kind = '{kind}' \
                     AND c.sent_at <= o.ordered_at"
                ),
            ))
            .await;
        let exact = total(&exact, "n");
        assert!(exact > 0.0, "{kind}");
        assert_eq!(group_rows(repeated, "a"), exact, "{kind}");
        assert!(group_rows(repeated, "a") < group_rows(raw, "a"), "{kind}");
        known.insert(kind, exact);
    }
    // The orders that know `a` and not `b` are the ninth ones: each had its own cutoff.
    let ninth = world
        .ask(&Redacted::text(
            &ByteRedactor,
            "SELECT 'all' AS grp, count(*) AS n FROM orders AS o JOIN coupons AS a \
             ON a.customer_id = o.customer_id AND a.kind = 'a' AND a.sent_at <= o.ordered_at \
             WHERE o.order_id - 100 * o.customer_id = 8",
        ))
        .await;
    assert!(total(&ninth, "n") > 0.0);
    assert_eq!(known["a"] - known["b"], total(&ninth, "n"));
}

/// P5-C2a-fix4 #5: a coupon before each of twelve orders gives a customer twelve sets of known
/// coupons, more than the eight parts of the repeat. The repeat still holds, because the lift
/// belongs to the couponed customers and not to their coupons, but it is not exact, and an
/// approximate repeat never passes. With six orders it is exact, and the claim passes.
#[tokio::test(flavor = "multi_thread")]
async fn fix4_5_an_approximate_repeat_that_holds_is_undecided() {
    for (orders, exact) in [(12, false), (6, true)] {
        let coupons: Vec<(i64, &str)> = (1..orders).map(|after| (after, "promo")).collect();
        let world = coupon_days(orders, &coupons, true).await;
        let (evidence, report) = world.examine(&coupon_claim("promo")).await;
        let children = &evidence["fb3.children.00:kind"];
        assert!(total(children, "late") > 0.0, "{orders}");
        assert_eq!(
            total(children, "inexact"),
            f64::from(u8::from(!exact)),
            "{orders}"
        );
        let (raw, repeated) = (
            &evidence["fb3.claim.raw"],
            &evidence["fb3.claim.known.00:kind"],
        );
        assert!(group_rows(repeated, "a") < group_rows(raw, "a"), "{orders}");
        let leakage = verdict(&report, FalsifierKind::Leakage);
        if exact {
            assert_eq!(leakage, &Verdict::Pass, "{orders}");
        } else {
            assert!(matches!(leakage, Verdict::Unresolved { .. }), "{leakage:?}");
        }
    }
}

/// P5-C2a-fix4 #5: the knowledge states are counted once per key and time, and every row joins
/// back to the state of its own key and time. Orders 3 and 4 of a customer are placed at the same
/// minute and share a state, each keeping its row; orders without a customer have no coupons and
/// are still measured, in part 1. The repeat has exactly the rows of the claim, and its couponed
/// group is exactly the orders that came after a coupon of their customer.
#[tokio::test(flavor = "multi_thread")]
async fn fix4_5_rows_sharing_a_key_and_a_time_or_without_a_key_are_each_measured_once() {
    let (mut placed, mut sent) = (Vec::new(), Vec::new());
    for customer in 0..200 {
        let start = customer * 3 % 60;
        for (place, offset) in [0, 1, 2, 2, 3, 4].into_iter().enumerate() {
            let id = 100 * customer + place as i64;
            let amount = 50.0 + 20.0 * noise(id, 6);
            placed.push(format!(
                "{id},{customer},{},{amount:.2}",
                at(start + offset, 0)
            ));
        }
        if customer % 2 == 0 {
            sent.push(format!(
                "{customer},{customer},{},promo",
                at(start + 1, 360)
            ));
        }
    }
    for id in 0..40 {
        let amount = 50.0 + 20.0 * noise(id, 7);
        placed.push(format!("{},,{},{amount:.2}", 100_000 + id, at(id % 60, 0)));
    }
    let world = World::new(
        &[
            ("orders", "order_id,customer_id,ordered_at,amount", placed),
            ("coupons", "coupon_id,customer_id,sent_at,kind", sent),
        ],
        "tables:\n  - {name: orders, class: temporal, column: ordered_at, primary_key: [order_id]}\n  \
         - {name: coupons, class: temporal, column: sent_at, primary_key: [coupon_id]}\n\
         relations:\n  - {from: coupons, columns: [customer_id], to: orders, \
         to_columns: [customer_id]}\n",
    )
    .await;
    let (evidence, _) = world.examine(&coupon_claim("promo")).await;
    let children = &evidence["fb3.children.00:kind"];
    assert_eq!(total(children, "inexact"), 0.0);
    assert!(total(children, "late") > 0.0);
    let (raw, repeated) = (
        &evidence["fb3.claim.raw"],
        &evidence["fb3.claim.known.00:kind"],
    );
    let keyless = "SELECT 'all' AS grp, count(*) AS n FROM orders WHERE customer_id IS NULL";
    assert!(rows_of(&world, keyless).await > 0.0);
    let shared = "SELECT 'all' AS grp, count(*) AS n FROM orders AS o JOIN orders AS p \
                  ON p.customer_id = o.customer_id AND p.ordered_at = o.ordered_at \
                  AND p.order_id <> o.order_id";
    assert!(rows_of(&world, shared).await > 0.0);
    assert_eq!(total(repeated, "n"), total(raw, "n"));
    let exact = "SELECT 'all' AS grp, count(*) AS n FROM orders AS o JOIN coupons AS c \
                 ON c.customer_id = o.customer_id WHERE c.kind = 'promo' \
                 AND c.sent_at <= o.ordered_at";
    let exact = rows_of(&world, exact).await;
    assert!(exact > 0.0 && exact < group_rows(raw, "a"), "{exact}");
    assert_eq!(group_rows(repeated, "a"), exact);
    assert_eq!(
        group_rows(repeated, "b"),
        total(raw, "n") - exact,
        "every other row, the keyless ones included, is in the other group"
    );
}

/// `11d`, P5-A: `(a|b, c)` and `(a, b|c)` were one key, so two rows looked like one loaded twice.
#[tokio::test(flavor = "multi_thread")]
async fn d5_parts_of_a_key_that_hold_the_separator_stay_apart() {
    let rows = (0..400).map(|n| {
        let (day, pair) = (n / 2, n / 2);
        let key = if n % 2 == 0 {
            format!("a|b{pair},c")
        } else {
            format!("a,b{pair}|c")
        };
        let ward = ["north", "south"][usize::from(n % 4 < 2)];
        format!("{key},{},{ward},{:.2}", at(day, 0), 100.0 * noise(n, 3))
    });
    let world = World::new(
        &[("stays", "region,code,started_at,ward,cost", rows.collect())],
        "tables:\n  - {name: stays, class: temporal, column: started_at, \
         primary_key: [region, code]}\n",
    )
    .await;
    let sql = "SELECT ward AS grp, count(*) AS n, avg(cost) AS mean, var_samp(cost) AS variance \
               FROM stays GROUP BY ward";
    let mut about = claim("stays", "region", "cost", &["ward"], MOMENTS, sql);
    about.lineage.entity_key.push("code".to_owned());
    about.lineage.event_time = Some("started_at".to_owned());
    let (evidence, report) = world.examine(&about).await;
    let (_, series) = evidence
        .iter()
        .find(|(key, _)| key.starts_with("fb1.series."))
        .expect("a series");
    assert_eq!(total(series, "n_keys"), total(series, "n_rows"));
    let counts = &evidence["fb1.independence"];
    assert_eq!(total(counts, "entities"), total(counts, "n"));
    assert_eq!(total(&evidence["fb2.base"], "entities"), total(counts, "n"));
    assert_eq!(verdict(&report, FalsifierKind::EtlOutage), &Verdict::Pass);
}

// ---------------------------------------------------------------- D4: values in another unit

/// Orders of 200 days, and what `amount` makes of an order number and its day.
async fn shop(amount: impl Fn(i64, i64) -> f64) -> (World, Claim) {
    shop_and(amount, &[]).await
}

/// [`shop`], and more app orders `(day, amount)` on top of the usual ones.
async fn shop_and(amount: impl Fn(i64, i64) -> f64, more: &[(i64, f64)]) -> (World, Claim) {
    let mut rows: Vec<String> = (0..4_000)
        .map(|n| {
            let day = n / 20;
            let channel = if n % 2 == 0 { "app" } else { "web" };
            format!("{n},{},{channel},{:.2}", at(day, n % 20), amount(n, day))
        })
        .collect();
    for (i, (day, amount)) in more.iter().enumerate() {
        let n = 4_000 + i as i64;
        rows.push(format!(
            "{n},{},app,{amount:.2}",
            at(*day, 30 + i as i64 % 20)
        ));
    }
    let world = World::new(
        &[("orders", "order_id,ordered_at,channel,amount", rows)],
        "tables:\n  - {name: orders, class: temporal, column: ordered_at, primary_key: [order_id]}\n",
    )
    .await;
    let sql = "SELECT channel AS grp, count(*) AS n, avg(amount) AS mean, \
               var_samp(amount) AS variance FROM orders GROUP BY channel";
    let mut about = claim("orders", "order_id", "amount", &["channel"], MOMENTS, sql);
    about.lineage.event_time = Some("ordered_at".to_owned());
    (world, about)
}

fn usual(n: i64) -> f64 {
    80.0 + 40.0 * noise(n, 4)
}

/// `11d`, P5-A: ten real orders at a hundred times the usual price, all in the app, on ten days.
/// The repair took them all away and rejected the claim for a load defect.
#[tokio::test(flavor = "multi_thread")]
async fn d4_real_premium_orders_keep_their_rows() {
    let premium = |n: i64| n % 220 == 0 && n < 2_200;
    let (world, claim) = shop(|n, _| {
        if premium(n) {
            100.0 * usual(n)
        } else {
            usual(n)
        }
    })
    .await;
    let (evidence, report) = world.examine(&claim).await;
    let raw = &evidence["fb1.claim.raw"];
    assert_eq!(total(&evidence["fb1.scale.day"], "n_high"), 10.0);
    for side in ["fb1.claim.scaled_high", "fb1.claim.scaled_low"] {
        assert_eq!(numbers(&evidence[side], "n"), numbers(raw, "n"), "{side}");
    }
    assert_eq!(verdict(&report, FalsifierKind::EtlOutage), &Verdict::Pass);
}

/// P5-C2a-fix3 #6: a premium line sold on three days, ten orders a day at a hundred times the usual
/// price and spread like it. They come on top of full days: no usual order is missing, so nothing
/// says they are in another unit. The effect needs them, and it is undecided, never refuted.
#[tokio::test(flavor = "multi_thread")]
async fn fix3_6_sustained_premium_purchases_are_no_unit_break() {
    let premium: Vec<(i64, f64)> = (0..30)
        .map(|i| (60 + i / 10, 100.0 * usual(10_000 + i)))
        .collect();
    let (world, claim) = shop_and(|n, _| usual(n), &premium).await;
    let (evidence, report) = world.examine(&claim).await;
    assert_eq!(total(&evidence["fb1.scale.day"], "n_high"), 30.0);
    let etl = report
        .results
        .iter()
        .find(|r| r.falsifier == FalsifierKind::EtlOutage)
        .expect("FB-1");
    assert!(
        matches!(&etl.verdict, Verdict::Unresolved { .. }),
        "{:?}",
        etl.verdict
    );
    assert!(etl.metrics["unit_break_displaced"].get() < 0.5, "{etl:?}");
    assert_eq!(etl.metrics["unit_break_days"].get(), 3.0);
}

/// Four days on which the app reported cents, and one real order at the usual price in cents on
/// another day. The repair removes the days' shifted rows, and neither that order nor a low value.
/// The shifted rows are half of each day and nothing else in the data says what an amount should
/// be, so the effect that needs them is undecided (P5-C2a-fix4 #6): a premium line that replaced
/// the app's orders on those days would look the same.
#[tokio::test(flavor = "multi_thread")]
async fn d4_a_unit_break_is_repaired_on_its_days_and_on_its_side() {
    let real = |n: i64| n == 1_000;
    let cheap = |n: i64| n == 822;
    let (world, claim) = shop(|n, day| {
        let broken = (40..44).contains(&day) && n % 2 == 0 && !cheap(n);
        match () {
            () if broken || real(n) => 100.0 * usual(n),
            () if cheap(n) => 0.01 * usual(n),
            () => usual(n),
        }
    })
    .await;
    let (evidence, report) = world.examine(&claim).await;
    let rows = |key: &str| total(&evidence[key], "n");
    let raw = rows("fb1.claim.raw");
    assert_eq!(rows("fb1.claim.scaled_high"), raw - 39.0);
    assert_eq!(rows("fb1.claim.scaled_low"), raw);
    // The shifted rows took the place of usual ones: the days are no larger than the others.
    let etl = report
        .results
        .iter()
        .find(|r| r.falsifier == FalsifierKind::EtlOutage)
        .expect("FB-1");
    assert!(etl.metrics["unit_break_displaced"].get() > 0.8, "{etl:?}");
    assert!(etl.metrics["unit_break_bulk"].get() < 0.6, "{etl:?}");
    assert!(!evidence.contains_key("fb1.scale.reference"));
    assert!(
        matches!(&etl.verdict, Verdict::Unresolved { .. }),
        "{:?}",
        etl.verdict
    );
}

fn etl_result(report: &FalsificationReport) -> &localrsi_types::verify::FalsifierResult {
    let mut results = report.results.iter();
    let found = results.find(|r| r.falsifier == FalsifierKind::EtlOutage);
    found.expect("FB-1")
}

/// P5-C2a-fix4 #6, Astra's repro: days of 100 orders, and on three of them 10 app orders at a
/// hundred times the usual price in place of 10 ordinary ones, so every day has 100 orders. The
/// displaced usual rows made this a corroborated unit break and the claim was refuted. Nothing
/// says that the 30 orders are in another unit: they are a tenth of their days, and the data has
/// no reference for what an order should cost. Undecided, never refuted.
#[tokio::test(flavor = "multi_thread")]
async fn fix4_6_premium_purchases_replacing_ordinary_ones_are_not_refuted() {
    let premium = |n: i64, day: i64| (20..23).contains(&day) && n % 100 < 20 && n % 2 == 0;
    let rows: Vec<String> = (0..8_000)
        .map(|n| {
            let day = n / 100;
            let channel = if n % 2 == 0 { "app" } else { "web" };
            let amount = if premium(n, day) {
                100.0 * usual(n)
            } else {
                usual(n)
            };
            format!("{n},{},{channel},{amount:.2}", at(day, n % 100))
        })
        .collect();
    let world = World::new(
        &[("orders", "order_id,ordered_at,channel,amount", rows)],
        "tables:\n  - {name: orders, class: temporal, column: ordered_at, primary_key: [order_id]}\n",
    )
    .await;
    let sql = "SELECT channel AS grp, count(*) AS n, avg(amount) AS mean, \
               var_samp(amount) AS variance FROM orders GROUP BY channel";
    let mut claim = claim("orders", "order_id", "amount", &["channel"], MOMENTS, sql);
    claim.lineage.event_time = Some("ordered_at".to_owned());
    let (evidence, report) = world.examine(&claim).await;
    assert_eq!(total(&evidence["fb1.scale.day"], "n_high"), 30.0);
    // The effect is the 30 orders: without them it is gone.
    let raw = &evidence["fb1.claim.raw"];
    assert_eq!(
        total(&evidence["fb1.claim.scaled_high"], "n"),
        total(raw, "n") - 30.0
    );
    let etl = etl_result(&report);
    assert!(
        matches!(&etl.verdict, Verdict::Unresolved { .. }),
        "{:?}",
        etl.verdict
    );
    // What made it a unit break before: three days, 30 rows, every one in place of a usual one.
    assert_eq!(etl.metrics["unit_break_days"].get(), 3.0);
    assert!(etl.metrics["unit_break_displaced"].get() >= 0.9, "{etl:?}");
    assert!(etl.metrics["unit_break_bulk"].get() < 0.2, "{etl:?}");
}

/// Orders of 200 days, 20 a day, each of one of 50 products with a list price in cents. `amount`
/// makes the amount of an order from its number, its day and its product's list price, and
/// `product` may give it another product.
async fn priced_shop(
    amount: impl Fn(i64, i64, f64) -> f64,
    product: impl Fn(i64, i64) -> Option<i64>,
) -> (World, Claim) {
    let price = |id: i64| (100_000.0 * (0.3 * (noise(id, 8) - 0.5)).exp()).round();
    let mut products: Vec<String> = (0..50).map(|id| format!("{id},{}", price(id))).collect();
    // A premium product at a hundred times the usual list price.
    products.push(format!("99,{}", 100.0 * price(99)));
    let list = |id: i64| {
        if id == 99 {
            100.0 * price(99)
        } else {
            price(id)
        }
    };
    let orders: Vec<String> = (0..4_000)
        .map(|n| {
            let day = n / 20;
            let channel = if n % 2 == 0 { "app" } else { "web" };
            let id = product(n, day).unwrap_or(n * 7 % 50);
            let paid = amount(n, day, list(id) * (0.1 * (noise(n, 9) - 0.5)).exp());
            format!("{n},{},{channel},{id},{paid:.2}", at(day, n % 20))
        })
        .collect();
    let world = World::new(
        &[
            (
                "orders",
                "order_id,ordered_at,channel,product_id,amount_cents",
                orders,
            ),
            ("products", "product_id,list_price_cents", products),
        ],
        "tables:\n  - {name: orders, class: temporal, column: ordered_at, primary_key: [order_id]}\n  \
         - {name: products, class: static, primary_key: [product_id]}\n\
         relations:\n  - {from: orders, columns: [product_id], to: products, \
         to_columns: [product_id]}\n",
    )
    .await;
    let sql = "SELECT channel AS grp, count(*) AS n, avg(amount_cents) AS mean, \
               var_samp(amount_cents) AS variance FROM orders GROUP BY channel";
    let mut about = claim(
        "orders",
        "order_id",
        "amount_cents",
        &["channel"],
        MOMENTS,
        sql,
    );
    about.lineage.event_time = Some("ordered_at".to_owned());
    (world, about)
}

/// P5-C2a-fix4 #6, E5: on ten days the app reported dollars instead of cents, half of each day.
/// No bulk, but each of those orders is a hundred times below its own product's list price, a
/// column in the same unit. That is a unit break, and the effect that needs it is refuted. Real
/// purchases of a premium product at its own list price are a hundred times above the usual
/// amounts too, and agree with their reference: undecided, never refuted.
#[tokio::test(flavor = "multi_thread")]
async fn fix4_6_a_unit_break_against_the_list_price_of_its_product_is_refuted() {
    let broken = |n: i64, day: i64| (40..50).contains(&day) && n % 2 == 0;
    let (world, claim) = priced_shop(
        |n, day, amount| {
            if broken(n, day) {
                amount / 100.0
            } else {
                amount
            }
        },
        |_, _| None,
    )
    .await;
    let (evidence, report) = world.examine(&claim).await;
    assert!(evidence.contains_key("fb1.scale.reference"));
    assert_eq!(total(&evidence["fb1.scale.day"], "n_low"), 100.0);
    assert_eq!(total(&evidence["fb1.scale.reference"], "r_low"), 100.0);
    let etl = etl_result(&report);
    assert_eq!(
        etl.verdict,
        Verdict::Reject {
            check: CheckId::RowCountCliff
        },
        "{etl:?}"
    );
    assert!(etl.metrics["unit_break_bulk"].get() < 0.6, "{etl:?}");
    assert_eq!(etl.metrics["unit_break_referenced"].get(), 1.0);
    // The same orders, of the premium product at its own price.
    let (world, claim) =
        priced_shop(|_, _, amount| amount, |n, day| broken(n, day).then_some(99)).await;
    let (evidence, report) = world.examine(&claim).await;
    assert_eq!(total(&evidence["fb1.scale.day"], "n_high"), 100.0);
    assert_eq!(total(&evidence["fb1.scale.reference"], "r_high"), 0.0);
    let etl = etl_result(&report);
    assert!(
        matches!(&etl.verdict, Verdict::Unresolved { .. }),
        "{:?}",
        etl.verdict
    );
    assert_eq!(etl.metrics["unit_break_referenced"].get(), 0.0);
}

/// `11d`, P5-A: the repair of a table in a schema. The guard takes the claim's own query apart, so
/// each reference is replaced and no text is searched. Postgres is the engine with schemas.
#[test]
fn d4_a_table_in_a_schema_is_repaired_wherever_the_claim_reads_it() {
    let sales = TableRef {
        schema: Some("sales".to_owned()),
        name: "orders".to_owned(),
    };
    let column = |name: &str, logical_type: LogicalType| ColumnSchema {
        name: name.to_owned(),
        logical_type,
        nullable: true,
        access: ColumnAccess::Clear,
        null_fraction: None,
        distinct_estimate: Some(2_000),
    };
    let catalog = SchemaCatalog {
        schema_version: 1,
        source_name: "fixture".to_owned(),
        dialect: SqlDialect::Postgres,
        tables: vec![TableSchema {
            table: sales.clone(),
            columns: vec![
                column("order_id", LogicalType::Int),
                column("ordered_at", LogicalType::Timestamp { utc: true }),
                column("channel", LogicalType::Text),
                column("amount", LogicalType::Float),
            ],
            primary_key: vec!["order_id".to_owned()],
            row_estimate: 4_000,
        }],
        dataset_fingerprint: ContentHash([7; 32]),
    };
    let policy = SealPolicy::production(&catalog).expect("a production policy");
    // Two spellings of the table, one of them in a CTE that is called like it.
    let sql = "WITH orders AS (SELECT * FROM sales.orders WHERE channel = 'app') \
               SELECT 'a' AS grp, count(*) AS n, avg(amount) AS mean, var_samp(amount) AS variance \
               FROM orders UNION ALL SELECT 'b', count(*), avg(o.amount), var_samp(o.amount) \
               FROM \"sales\".\"orders\" AS o WHERE o.channel <> 'app'";
    let mut about = claim("orders", "order_id", "amount", &["channel"], MOMENTS, sql);
    about.lineage.entity = sales;
    about.lineage.event_time = Some("ordered_at".to_owned());
    let seal = |sql: &str| policy.describe(sql, Partition::Unfiltered, 10_000);
    let sealed = seal(sql).expect("a fingerprint");
    let ontology = OntologyGraph {
        schema_version: 1,
        catalog_fingerprint: ContentHash([7; 32]),
        entities: Vec::new(),
        relations: Vec::new(),
        measures: Vec::new(),
    };
    let schema = policy.visible_schema();
    let roles = StandardVerifier.check_roles(&about, &sealed, schema, &ontology);
    roles.expect("an honest claim");
    let plan = StandardVerifier.plan_evidence(&about, &sealed, schema, &ontology, &[]);
    let plan = plan.expect("a plan");
    for key in [
        "fb1.claim.raw",
        "fb1.claim.distinct",
        "fb1.claim.scaled_high",
    ] {
        let query = plan.queries.iter().find(|q| q.key == key);
        let sql = query.unwrap_or_else(|| panic!("{key}")).sql.get();
        // The table is read in its definition, once, and by the claim only through that.
        assert!(sql.starts_with("WITH \"b0\" AS (SELECT "), "{sql}");
        let (_, body) = sql.split_once(") SELECT CAST(claim.grp").expect("a body");
        assert!(!body.contains("sales"), "{sql}");
        assert_eq!(body.matches(" b0 AS ").count(), 2, "{sql}");
        if let Err(error) = seal(sql) {
            panic!("{key}: {error}: {sql}");
        }
    }
}
