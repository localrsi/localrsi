//! One planted case per leakage row of `05` 6.3, and the seven hazards of `06` Track B.

use std::sync::Arc;

use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, TimestampMillisecondArray,
};
use localrsi_types::{swarm::BudgetSpec, verify::MetricKind};

use super::*;
use crate::math::Random;

pub(crate) fn settings(target: &str) -> SpecializeConfig {
    SpecializeConfig {
        schema_version: schema::SPECIALIZE_CONFIG,
        seed: 11,
        source: "data.parquet".to_owned(),
        target: target.to_owned(),
        group: vec![],
        time: None,
        task: None,
        route: None,
        min_rft_examples: 200,
        audit_only: true,
        accepted_licenses: vec![],
        budget: BudgetSpec::default(),
    }
}

fn floats(values: impl IntoIterator<Item = f64>) -> ArrayRef {
    Arc::new(Float64Array::from_iter_values(values))
}
fn ints(values: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(values))
}
fn texts(values: impl IntoIterator<Item = String>) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(values))
}
fn days(values: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(TimestampMillisecondArray::from_iter_values(
        values.into_iter().map(|d| d * 86_400_000),
    ))
}

fn audit(columns: Vec<(&str, ArrayRef)>, config: &SpecializeConfig) -> DatasetAuditReport {
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    run(Frame::read(&[batch]).unwrap(), config, Scope::WholeFile)
        .unwrap()
        .report
}

fn find(report: &DatasetAuditReport, kind: Issue) -> Option<&AuditIssue> {
    report.issues.iter().find(|issue| issue.kind == kind)
}

fn blocked_by(report: &DatasetAuditReport, kind: Issue, column: &str) {
    let hit = report.issues.iter().any(|issue| {
        issue.kind == kind
            && issue.severity == Severity::Blocker
            && issue.columns.iter().any(|c| c == column)
    });
    assert!(hit, "{kind:?} on {column}: {:#?}", report.issues);
}

/// Noise features and a label that one of them influences.
fn table(rows: usize, rate: f64) -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let mut random = Random::new("test.table", &[]);
    let a: Vec<f64> = (0..rows).map(|_| random.normal()).collect();
    let b: Vec<f64> = (0..rows).map(|_| random.normal()).collect();
    let cut = {
        let mut sorted = a.clone();
        sorted.sort_by(f64::total_cmp);
        sorted[((1.0 - rate) * rows as f64) as usize]
    };
    let y = a
        .iter()
        .map(|a| i64::from(a + 0.5 * random.normal() > cut))
        .collect();
    (a, b, y)
}

const TOPICS: [&str; 4] = ["billing", "delivery", "account", "returns"];

fn sentence(random: &mut Random) -> String {
    (0..30)
        .map(|_| format!("word{}", random.below(3_000)))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn a_clean_table_with_a_strong_legitimate_feature_passes() {
    let (a, b, y) = table(2_000, 0.4);
    let report = audit(
        vec![("a", floats(a)), ("b", floats(b)), ("label", ints(y))],
        &settings("label"),
    );
    assert!(!report.is_blocked(), "{:#?}", report.issues);
    assert_eq!(report.task, TaskKind::Binary);
    assert_eq!(report.primary_metric, MetricKind::RocAuc);
    assert_eq!(report.split.groups_shared, 0);
    let vault = report.split.vault_rows as f64 / report.rows as f64;
    assert!((vault - 0.4).abs() < 0.01, "{vault}");
}

/// Hazard 1: patients with several rows, split at random. Also checks that a type code with few
/// levels is not taken for an entity.
#[test]
fn hazard_1_grouped_rows_need_a_group_and_are_never_shared() {
    let (a, b, y) = table(3_000, 0.4);
    let columns = || {
        vec![
            ("patient_nbr", ints((0..3_000).map(|i| (i * 7919) % 900))),
            ("admission_type_id", ints((0..3_000).map(|i| i % 24))),
            ("a", floats(a.clone())),
            ("b", floats(b.clone())),
            ("readmitted", ints(y.clone())),
        ]
    };
    let mut config = settings("readmitted");
    let report = audit(columns(), &config);
    blocked_by(&report, Issue::RepeatedEntityWithoutGroup, "patient_nbr");
    let entities = report
        .issues
        .iter()
        .filter(|i| i.kind == Issue::RepeatedEntityWithoutGroup);
    assert_eq!(entities.count(), 1);

    config.group = vec!["patient_nbr".to_owned()];
    let report = audit(columns(), &config);
    assert!(!report.is_blocked(), "{:#?}", report.issues);
    assert!(find(&report, Issue::GroupOverlap).unwrap().rows_affected > 2_900);
    assert_eq!(report.split.groups_shared, 0);
}

/// Hazard 1, on the shape of `parkinsons`: 42 subjects, many rows each.
#[test]
fn hazard_1_longitudinal_subjects_are_found_by_name_and_shape() {
    let mut random = Random::new("test.voice", &[]);
    let rows = 2_000;
    let score: Vec<f64> = (0..rows).map(|i| (i % 42) as f64 + random.unit()).collect();
    let report = audit(
        vec![
            ("subject#", ints((0..rows).map(|i| i % 42))),
            ("jitter", floats((0..rows).map(|_| random.normal()))),
            ("total_UPDRS", floats(score)),
        ],
        &settings("total_UPDRS"),
    );
    assert_eq!(report.task, TaskKind::Regression);
    blocked_by(&report, Issue::RepeatedEntityWithoutGroup, "subject#");
}

/// Hazard 2: a column written after the outcome predicts it.
#[test]
fn hazard_2_target_derived_feature() {
    let (a, b, y) = table(1_500, 0.03);
    let mut random = Random::new("test.leak", &[]);
    let leak = y
        .iter()
        .map(|y| *y as f64 * 5.0 + random.normal() * 0.5)
        .collect::<Vec<_>>();
    let report = audit(
        vec![
            ("a", floats(a)),
            ("liquidation_value", floats(leak)),
            ("b", floats(b)),
            ("bankrupt", ints(y)),
        ],
        &settings("bankrupt"),
    );
    blocked_by(&report, Issue::SingleFeatureLeak, "liquidation_value");
    assert_eq!(report.primary_metric, MetricKind::PrAuc);
}

/// Hazard 3: look-ahead in a series, and a value dated after the prediction time.
#[test]
fn hazard_3_temporal_look_ahead() {
    let mut random = Random::new("test.series", &[]);
    let mut level = 100.0;
    let sales: Vec<f64> = (0..400)
        .map(|_| {
            level += random.normal();
            level
        })
        .collect();
    let mut config = settings("sales");
    config.time = Some("day".to_owned());
    let lag = std::iter::once(100.0).chain(sales[..399].iter().copied());
    let next = sales[1..].iter().copied().chain([level]);
    let report = audit(
        vec![
            ("day", days(0..400)),
            ("lag_1", floats(lag)),
            ("demand_index", floats(next)),
            ("sales", floats(sales.clone())),
        ],
        &config,
    );
    assert_eq!(report.task, TaskKind::Forecasting);
    assert_eq!(report.primary_metric, MetricKind::Mase);
    blocked_by(&report, Issue::WindowOverlap, "demand_index");
    // Yesterday's value of a smooth series is legitimate, however well it correlates.
    assert!(
        !report
            .issues
            .iter()
            .any(|i| { i.severity == Severity::Blocker && i.columns.iter().any(|c| c == "lag_1") })
    );

    let (a, _, y) = table(1_000, 0.4);
    let mut config = settings("churned");
    config.time = Some("snapshot".to_owned());
    let report = audit(
        vec![
            ("snapshot", days(0..1_000)),
            ("a", floats(a)),
            (
                "a_updated_at",
                days((0..1_000).map(|d| d + i64::from(d % 4 == 0) * 9)),
            ),
            ("renewal_due", days((0..1_000).map(|d| d + 30))),
            ("churned", ints(y)),
        ],
        &config,
    );
    blocked_by(&report, Issue::PostOutcomeFeature, "a_updated_at");
    blocked_by(&report, Issue::PostOutcomeFeature, "a");
    let due = report
        .issues
        .iter()
        .find(|i| i.columns == ["renewal_due"])
        .unwrap();
    assert_eq!(due.severity, Severity::Warning);
}

/// Hazard 4: copied and lightly edited texts, across the split that came with the file.
#[test]
fn hazard_4_duplicate_text_across_train_and_test() {
    let mut random = Random::new("test.texts", &[]);
    let mut body: Vec<String> = (0..600).map(|_| sentence(&mut random)).collect();
    for i in 0..20 {
        body[300 + i] = body[i].clone();
        body[400 + i] = body[i].replacen(' ', "  ", 1).to_uppercase();
    }
    let report = audit(
        vec![
            ("comment", texts(body)),
            (
                "split",
                texts((0..600).map(|i| if i < 300 { "train" } else { "test" }.to_owned())),
            ),
            ("topic", texts((0..600).map(|i| TOPICS[i % 4].to_owned()))),
        ],
        &settings("topic"),
    );
    assert_eq!(
        find(&report, Issue::ExactDuplicates).unwrap().rows_affected,
        20
    );
    assert_eq!(
        find(&report, Issue::NearDuplicates).unwrap().rows_affected,
        20
    );
    assert_eq!(
        find(&report, Issue::GroupOverlap).unwrap().columns,
        ["split"]
    );
}

/// Hazard 5: the label under another name, and a target encoding fitted on all rows.
#[test]
fn hazard_5_label_encodings() {
    let (a, _, y) = table(2_000, 0.4);
    let store: Vec<usize> = (0..2_000).map(|i| (i * 31 + i / 7) % 60).collect();
    let mut totals = vec![(0.0, 0.0); 60];
    for (s, y) in store.iter().zip(&y) {
        totals[*s] = (totals[*s].0 + *y as f64, totals[*s].1 + 1.0);
    }
    let encoded = store
        .iter()
        .map(|s| totals[*s].0 / totals[*s].1)
        .collect::<Vec<_>>();
    let report = audit(
        vec![
            ("a", floats(a)),
            ("store_rate", floats(encoded)),
            (
                "outcome_code",
                texts(
                    y.iter()
                        .map(|y| if *y == 1 { "K7" } else { "K2" }.to_owned()),
                ),
            ),
            ("label", ints(y)),
        ],
        &settings("label"),
    );
    blocked_by(&report, Issue::TautologicalFeature, "store_rate");
    blocked_by(&report, Issue::DeterministicFeature, "outcome_code");
    blocked_by(&report, Issue::SingleFeatureLeak, "outcome_code");
}

#[test]
fn hazard_5_label_written_in_the_text() {
    let mut random = Random::new("test.prefix", &[]);
    let body = (0..400).map(|i| format!("[{}] {}", TOPICS[i % 4], sentence(&mut random)));
    let report = audit(
        vec![
            ("ticket", texts(body)),
            ("topic", texts((0..400).map(|i| TOPICS[i % 4].to_owned()))),
        ],
        &settings("topic"),
    );
    blocked_by(&report, Issue::SingleFeatureLeak, "ticket");
}

/// Hazard 6: 97% of the rows have one label.
#[test]
fn hazard_6_imbalance_switches_the_metric() {
    let (a, b, y) = table(4_000, 0.03);
    let report = audit(
        vec![("a", floats(a)), ("b", floats(b)), ("label", ints(y))],
        &settings("label"),
    );
    assert!(find(&report, Issue::ClassImbalance).is_some());
    assert_eq!(report.primary_metric, MetricKind::PrAuc);
    let report = audit(
        vec![
            ("a", floats((0..1_000).map(f64::from).map(f64::sin))),
            (
                "label",
                texts((0..1_000).map(|i| {
                    TOPICS[usize::from(i % 10 == 0) + usize::from(i % 25 == 0)].to_owned()
                })),
            ),
        ],
        &settings("label"),
    );
    assert_eq!(report.primary_metric, MetricKind::MacroF1);
}

#[test]
fn missing_values_that_encode_the_label() {
    let (a, b, y) = table(1_000, 0.4);
    let closed: Float64Array = y
        .iter()
        .zip(&b)
        .map(|(y, b)| (*y == 1).then_some(*b))
        .collect();
    let report = audit(
        vec![
            ("a", floats(a)),
            ("close_amount", Arc::new(closed)),
            ("label", ints(y)),
        ],
        &settings("label"),
    );
    blocked_by(&report, Issue::MissingnessLeak, "close_amount");
}

#[test]
fn components_that_add_up_to_the_target() {
    let mut random = Random::new("test.sum", &[]);
    let part = |random: &mut Random| (0..500).map(|_| random.normal() * 10.0).collect::<Vec<_>>();
    let (net, tax, noise) = (part(&mut random), part(&mut random), part(&mut random));
    let gross: Vec<f64> = net.iter().zip(&tax).map(|(n, t)| 2.0 * n + t).collect();
    let report = audit(
        vec![
            ("net", floats(net)),
            ("noise", floats(noise)),
            ("tax", floats(tax)),
            ("gross", floats(gross)),
        ],
        &settings("gross"),
    );
    let issue = find(&report, Issue::TautologicalFeature).unwrap();
    assert_eq!(issue.columns, ["net", "tax"]);
}

#[test]
fn identifiers_and_constants_are_not_features() {
    let (a, _, y) = table(1_000, 0.4);
    let mut sorted = y.clone();
    sorted.sort_unstable();
    let columns = |y: Vec<i64>| {
        vec![
            ("row_id", ints(0..1_000)),
            ("country", texts((0..1_000).map(|_| "DE".to_owned()))),
            ("a", floats(a.clone())),
            ("label", ints(y)),
        ]
    };
    let report = audit(columns(y), &settings("label"));
    assert!(!report.is_blocked(), "{:#?}", report.issues);
    let ids: Vec<&AuditIssue> = report
        .issues
        .iter()
        .filter(|i| i.kind == Issue::IdLikeFeature)
        .collect();
    assert_eq!(ids.len(), 2);
    // Rows that were numbered by outcome.
    blocked_by(
        &audit(columns(sorted), &settings("label")),
        Issue::IdLikeFeature,
        "row_id",
    );
}

/// FR-061: a fixture per task type and boundary of SP-01.
#[test]
fn fr061_tasks_are_inferred() {
    let rows = 200usize;
    let mut random = Random::new("test.tasks", &[]);
    let cases: Vec<(ArrayRef, bool, TaskKind)> = vec![
        (
            ints((0..rows).map(|i| i as i64 % 2)),
            false,
            TaskKind::Binary,
        ),
        (
            floats((0..rows).map(|i| (i % 2) as f64)),
            false,
            TaskKind::Binary,
        ),
        (
            Arc::new(arrow_array::BooleanArray::from_iter(
                (0..rows).map(|i| Some(i % 3 == 0)),
            )),
            false,
            TaskKind::Binary,
        ),
        (
            texts((0..rows).map(|i| ["yes", "no"][i % 2].to_owned())),
            false,
            TaskKind::Binary,
        ),
        (
            texts((0..rows).map(|i| TOPICS[i % 4].to_owned())),
            false,
            TaskKind::Multiclass,
        ),
        (
            texts((0..rows).map(|i| format!("c{}", i % 50))),
            false,
            TaskKind::Multiclass,
        ),
        (
            texts((0..rows).map(|i| format!("c{}", i % 51))),
            false,
            TaskKind::Generation,
        ),
        (
            ints((0..rows).map(|i| i as i64 % 5)),
            false,
            TaskKind::Multiclass,
        ),
        (
            ints((0..rows).map(|i| i as i64 % 20)),
            false,
            TaskKind::Multiclass,
        ),
        (
            ints((0..rows).map(|i| i as i64 % 21)),
            false,
            TaskKind::Regression,
        ),
        (
            floats((0..rows).map(|_| random.unit())),
            false,
            TaskKind::Regression,
        ),
        (
            floats((0..rows).map(|_| random.unit())),
            true,
            TaskKind::Forecasting,
        ),
        (
            texts((0..rows).map(|i| ["up", "down"][i % 2].to_owned())),
            true,
            TaskKind::Binary,
        ),
        (
            texts((0..rows).map(|i| format!("{{\"dose\": {i}}}"))),
            false,
            TaskKind::Extraction,
        ),
        (
            texts((0..rows).map(|i| format!("[{i}, {i}]"))),
            false,
            TaskKind::Extraction,
        ),
        (
            texts((0..rows).map(|i| format!("{{broken {i}"))),
            false,
            TaskKind::Generation,
        ),
        (
            texts((0..rows).map(|_| sentence(&mut random))),
            false,
            TaskKind::Generation,
        ),
    ];
    for (index, (target, timed, wanted)) in cases.into_iter().enumerate() {
        let mut config = settings("target");
        let mut columns = vec![
            ("x", floats((0..rows).map(|i| (i as f64).cos()))),
            ("target", target),
        ];
        if timed {
            config.time = Some("day".to_owned());
            columns.push(("day", days(0..rows as i64)));
        }
        assert_eq!(audit(columns, &config).task, wanted, "case {index}");
    }
}

#[test]
fn too_little_data_is_refused_and_reports_are_deterministic() {
    let tiny = RecordBatch::try_from_iter(vec![
        ("a", floats((0..20).map(f64::from))),
        ("label", ints((0..20).map(|i| i % 2))),
    ])
    .unwrap();
    let error = run(
        Frame::read(&[tiny]).unwrap(),
        &settings("label"),
        Scope::WholeFile,
    )
    .err()
    .unwrap();
    assert_eq!(crate::preflight::exit_code(&error), 4);

    let columns = || {
        let (a, b, y) = table(500, 0.3);
        vec![("a", floats(a)), ("b", floats(b)), ("label", ints(y))]
    };
    let one = serde_json::to_string(&audit(columns(), &settings("label"))).unwrap();
    assert_eq!(
        one,
        serde_json::to_string(&audit(columns(), &settings("label"))).unwrap()
    );
    let mut other = settings("label");
    other.seed += 1;
    assert_ne!(
        one,
        serde_json::to_string(&audit(columns(), &other)).unwrap()
    );
}
