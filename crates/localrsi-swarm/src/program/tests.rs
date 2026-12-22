//! Programs over a small table in memory. The ledger is a real `project.db`.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicI64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use localrsi_types::{
    cluster::ClusterNode,
    data::*,
    error::*,
    id::{ContentHash, HypothesisId, NodeId, PredictionId, ProgramId, RunId, TrainingJobId},
    inference::LoraAdapterRef,
    num::{FiniteF64, UnitF64},
    program::*,
    sandbox::{SandboxLimits, TransformSpec},
    schema,
    store::{PredictionLedger, ProgramRecord, ProjectStore},
    time::{Clock, UnixMillis},
    verify::{Direction, Effect, EffectKind, MinEffect, SampleShape, StatTest},
};
use proptest::prelude::*;
use tokio_util::sync::CancellationToken;

use super::{
    compile::{bound, complete},
    graph,
    run::{Executed, Runner, run},
    watch::{Watch, watch},
    *,
};
use crate::{
    ProgramRun,
    frame::{
        Batches, Cell, Frame,
        tests::{frame, words},
    },
    open_sqlite,
    runtime::brief::tests::{ontology, redacted, schema as visible, table},
    sim::live::{FakeVerifier, receipt, rows},
};

const HOUR: i64 = 3_600_000;
/// 2026-01-05, a Monday, 00:00 in Berlin.
const MONDAY: i64 = 1_767_567_600_000;

fn finite(value: f64) -> FiniteF64 {
    FiniteF64::new(value).unwrap()
}

/// Answers queries by their text. An answer is a frame, filed under the hash of its query.
struct Warehouse {
    scope: AccessScope,
    schema: VisibleSchema,
    ontology: OntologyGraph,
    answers: Mutex<HashMap<String, Frame>>,
    given: Mutex<HashMap<ContentHash, Frame>>,
    asked: Mutex<Vec<String>>,
    truncated: AtomicBool,
    down: AtomicBool,
    delay_ms: AtomicI64,
}

impl Warehouse {
    fn new(schema: VisibleSchema) -> Arc<Self> {
        Arc::new(Self {
            scope: AccessScope::Production,
            schema,
            ontology: ontology(&[]),
            answers: Mutex::default(),
            given: Mutex::default(),
            asked: Mutex::default(),
            truncated: AtomicBool::new(false),
            down: AtomicBool::new(false),
            delay_ms: AtomicI64::new(0),
        })
    }

    fn put(&self, sql: &str, answer: Frame) {
        self.answers.lock().unwrap().insert(sql.to_owned(), answer);
    }
}

#[async_trait]
impl DataSource for Warehouse {
    fn scope(&self) -> AccessScope {
        self.scope
    }

    fn isolation(&self) -> VaultIsolation {
        VaultIsolation::Physical
    }

    fn catalog(&self) -> &SchemaCatalog {
        panic!("the visible schema is enough")
    }

    fn schema(&self) -> &VisibleSchema {
        &self.schema
    }

    fn ontology(&self) -> &OntologyGraph {
        &self.ontology
    }

    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        let delay = self.delay_ms.load(Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(delay as u64)).await;
        let sql = request.sql.get();
        self.asked.lock().unwrap().push(sql.clone());
        if self.down.load(Ordering::Relaxed) {
            return Err(DataError::Timeout { timeout_ms: 5 });
        }
        let answer = self.answers.lock().unwrap().get(sql).cloned();
        let answer = answer.ok_or(DataError::Execute {
            kind: QueryFailure::EngineRejected,
        })?;
        let hash = ContentHash::of_parts("test", &[sql.as_bytes()]);
        let mut result = rows(receipt(hash, Partition::Discovery, answer.rows as u64));
        result.receipt.truncated = self.truncated.load(Ordering::Relaxed);
        self.given.lock().unwrap().insert(hash, answer);
        Ok(result)
    }

    async fn fingerprint(&self, _: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        panic!("a program runs its queries at once")
    }
}

#[async_trait]
impl Batches for Warehouse {
    fn read(&self, result: &QueryResult) -> Frame {
        self.given.lock().unwrap()[&result.receipt.sealed_hash].clone()
    }

    async fn transform(
        &self,
        _: &TransformSpec,
        _: &SandboxLimits,
        input: &QueryResult,
    ) -> Option<Result<QueryResult, SandboxError>> {
        Some(Ok(input.clone()))
    }
}

#[derive(Default)]
struct HandClock(AtomicI64);

impl Clock for HandClock {
    fn now(&self) -> UnixMillis {
        UnixMillis(self.0.load(Ordering::Relaxed))
    }
}

struct NoLedger;

#[async_trait]
impl PredictionLedger for NoLedger {
    async fn append(&self, _: &PredictionDraft) -> Result<PredictionRecord, StoreError> {
        panic!("nothing is predicted")
    }
    async fn due(
        &self,
        _: ProgramId,
        _: UnixMillis,
        _: u32,
    ) -> Result<Vec<PredictionRecord>, StoreError> {
        panic!("nothing is predicted")
    }
    async fn score(&self, _: &PredictionOutcome) -> Result<(), StoreError> {
        panic!("nothing is predicted")
    }
    async fn calibration(&self, _: ProgramId, _: u32) -> Result<CalibrationSummary, StoreError> {
        panic!("nothing is predicted")
    }
    async fn verify_chain(&self, _: ProgramId) -> Result<Option<u64>, StoreError> {
        panic!("nothing is predicted")
    }
}

fn runner(
    source: &Arc<Warehouse>,
    predictions: Arc<dyn PredictionLedger>,
    clock: Arc<dyn Clock>,
) -> Runner {
    Runner {
        source: source.clone(),
        batches: source.clone(),
        verifier: Arc::new(FakeVerifier::default()),
        predictions,
        clock,
    }
}

fn node(id: &str, op: NodeOp) -> ProgramNode {
    ProgramNode {
        id: id.to_owned(),
        op,
    }
}

fn sql(query: &str) -> NodeOp {
    NodeOp::Sql {
        query: redacted(query),
    }
}

fn compare(field: &str, op: CompareOp, value: f64) -> Comparison {
    Comparison {
        field: field.to_owned(),
        op,
        value: finite(value),
    }
}

fn rule(input: &str, all: Vec<Comparison>, action: &str) -> NodeOp {
    NodeOp::Rule {
        input: input.to_owned(),
        all,
        action: action.to_owned(),
    }
}

fn program(body: ProgramBody) -> CompiledProgram {
    let hypothesis_id = HypothesisId([5; 16]);
    CompiledProgram {
        schema_version: schema::COMPILED_PROGRAM,
        program_id: graph::program_id(hypothesis_id, &body).unwrap(),
        finding: "F-0007".to_owned(),
        hypothesis_id,
        source_receipt: ContentHash([1; 32]),
        certificate: ContentHash([2; 32]),
        body,
    }
}

const GROUPS: &str = "SELECT m3 AS grp, COUNT(*) AS n, AVG(m2) AS mean, VAR_SAMP(m2) AS variance FROM orders GROUP BY 1";
const LEVEL: &str = "SELECT AVG(m1) AS level FROM orders WHERE m0 < $as_of";
const OUTCOME: &str =
    "SELECT AVG(m1) AS actual FROM orders WHERE m0 >= $as_of AND m0 < $resolves_at";

fn groups(difference: f64) -> Frame {
    let row = |name: &str, mean: f64| {
        [
            words(name),
            Cell::Int(400),
            Cell::Float(mean),
            Cell::Float(1.0),
        ]
    };
    frame(
        &["grp", "n", "mean", "variance"],
        &[&row("a", 3.0 + difference), &row("b", 3.0)],
    )
}

fn body() -> ProgramBody {
    let column = |name: &str| InputColumn {
        name: name.to_owned(),
        logical_type: LogicalType::Float,
    };
    ProgramBody {
        inputs: vec![ProgramInput {
            table: table("orders"),
            columns: vec![column("m1"), column("m2")],
        }],
        nodes: vec![
            node("measure", sql(GROUPS)),
            node(
                "test",
                NodeOp::Stat {
                    input: "measure".to_owned(),
                    shape: SampleShape::GroupedMoments,
                    test: StatTest::WelchT,
                    direction: Direction::Greater,
                },
            ),
            node(
                "alert",
                rule(
                    "test",
                    vec![
                        compare("effect", CompareOp::Ge, 0.2),
                        compare("p_value", CompareOp::Lt, 0.001),
                    ],
                    "escalate",
                ),
            ),
        ],
        drift: vec![],
        prediction: None,
    }
}

/// Predicts the level of the last week for the next day.
fn forecast(window: u32) -> ProgramBody {
    let mut body = body();
    body.nodes.push(node("level", sql(LEVEL)));
    let weights = vec![LinearTerm {
        column: "level".to_owned(),
        weight: finite(2.0),
    }];
    body.nodes.push(node(
        "score",
        NodeOp::Linear {
            input: "level".to_owned(),
            intercept: finite(1.0),
            weights,
        },
    ));
    body.prediction = Some(PredictionSpec {
        target: "level_1d".to_owned(),
        node: "score".to_owned(),
        field: "value".to_owned(),
        horizon_ms: 24 * HOUR as u64,
        outcome_query: redacted(OUTCOME),
        half_width: finite(0.5),
        coverage: UnitF64::new(0.8).unwrap(),
        min_coverage: UnitF64::new(0.6).unwrap(),
        window,
    });
    body
}

fn at(sql: &str, as_of: i64) -> String {
    let day = UnixMillis(as_of + 24 * HOUR);
    crate::sql::at_times(sql, UnixMillis(as_of), day).unwrap()
}

fn number(name: &str, value: f64) -> Frame {
    frame(&[name], &[&[Cell::Float(value)]])
}

async fn ran(program: &CompiledProgram, as_of: i64, runner: &Runner) -> ProgramRun {
    match run(program, UnixMillis(as_of), runner).await.unwrap() {
        Executed::Ran(run) => *run,
        Executed::Drifted(reason) => panic!("{reason}"),
    }
}

// ------------------------------------------------------------------------ files and graphs

#[test]
fn a_file_is_read_as_it_was_written_and_nothing_else() {
    let mut body = forecast(50);
    body.drift = vec![DriftGuard {
        node: "measure".to_owned(),
        column: "n".to_owned(),
        edges: vec![finite(-1e-300), finite(100.0)],
        reference: [0.25, 0.0, 0.75]
            .map(|share| UnitF64::new(share).unwrap())
            .to_vec(),
        max_psi: finite(0.2),
    }];
    let program = program(body);
    let yaml = program_to_yaml(&program).unwrap();
    assert_eq!(program_from_yaml(&yaml).unwrap(), program);
    assert_eq!(
        program_to_yaml(&program_from_yaml(&yaml).unwrap()).unwrap(),
        yaml
    );

    let refused = |change: &str, by: &str| {
        let changed = yaml.replacen(change, by, 1);
        assert_ne!(changed, yaml, "{change}");
        program_from_yaml(&changed).unwrap_err().to_string()
    };
    assert!(refused("value: 0.2\n", "value: 0.1\n").contains("hash"));
    assert!(refused("schema_version: 1", "schema_version: 9").contains("schema_version 9"));
    assert!(refused("kind: sql", "kind: llm").contains("not a program"));
    assert!(refused("half_width: 0.5", "half_width: .nan").contains("not a program"));
    // Beside a flattened enum, serde alone would let this pass.
    let error = refused("kind: linear\n", "kind: linear\n    model: large\n");
    assert!(error.contains("unknown field `model`"), "{error}\n{yaml}");
    assert!(refused("finding:", "note: x\nfinding:").contains("note"));
}

proptest! {
    /// Any text of a query survives the file, whatever YAML makes of its characters.
    #[test]
    fn fr_085_every_query_survives_its_file(query in "[ -~\\n\\t\u{e9}\u{4e16}]{0,200}", value in proptest::num::f64::NORMAL) {
        let mut body = body();
        body.nodes[0] = node("measure", sql(&query));
        body.nodes[2] = node("alert", rule("test", vec![compare("effect", CompareOp::Lt, value)], &query));
        let program = program(body);
        let yaml = program_to_yaml(&program).unwrap();
        prop_assert_eq!(program_from_yaml(&yaml).unwrap(), program);
    }

    /// A finding that was certified fires its own alert: the compiled bound is not stricter than
    /// the claim's.
    #[test]
    fn a_certified_effect_satisfies_its_own_rule(
        kind in prop::sample::select(vec![EffectKind::MeanDifference, EffectKind::OddsRatio]),
        size in 0.01_f64..5.0,
        rises in any::<bool>(),
        two_sided in any::<bool>(),
        least in 0.0001_f64..0.99,
        unit in 0..3,
        scale in 0.1_f64..10.0,
    ) {
        let signed = if rises { size } else { -size };
        let value = if kind == EffectKind::OddsRatio { signed.exp() } else { signed };
        let effect = Effect {
            kind,
            value: finite(value),
            ci95_low: finite(value - 0.1),
            ci95_high: finite(value + 0.1),
            relative: Some(finite(signed / scale)),
            standardized: Some(finite(signed / scale)),
        };
        let ratio = kind == EffectKind::OddsRatio;
        let min_effect = match unit {
            // Minimums below the measured size, in each of the three units.
            0 => MinEffect::Absolute { value: finite(size * least) },
            1 if !ratio => MinEffect::Relative { value: finite(size / scale * least) },
            2 if !ratio => MinEffect::Standardized { value: finite(size / scale * least) },
            _ => MinEffect::Absolute { value: finite(0.0) },
        };
        let direction = match (two_sided, rises) {
            (true, _) => Direction::TwoSided,
            (_, true) => Direction::Greater,
            (_, false) => Direction::Less,
        };
        let (op, edge) = bound(&effect, direction, &min_effect);
        let holds = |value: f64| match op {
            CompareOp::Lt => value < edge,
            CompareOp::Le => value <= edge,
            CompareOp::Gt => value > edge,
            CompareOp::Ge => value >= edge,
        };
        prop_assert!(holds(value), "{} {:?} {}", value, op, edge);
        // The opposite effect does not.
        let opposite = if ratio { (-signed).exp() } else { -signed };
        prop_assert!(!holds(opposite));
    }
}

#[test]
fn a_bad_graph_is_named() {
    let check = |change: fn(&mut ProgramBody)| {
        let mut body = forecast(5);
        change(&mut body);
        graph::check_body(&body)
    };
    assert_eq!(
        check(|_| {}).unwrap(),
        [3, 0, 4, 1, 2],
        "topological, ties by ID"
    );
    let transform = |id: &str, input: &str| {
        let spec = TransformSpec {
            schema_version: 1,
            source: redacted("pass"),
            code_hash: ContentHash([0; 32]),
            engine: "none".to_owned(),
            inputs: vec![],
            outputs: vec![],
        };
        node(
            id,
            NodeOp::Transform {
                input: input.to_owned(),
                spec,
            },
        )
    };
    // `y` and `z` read each other, `a` only reads from them.
    let mut looped = body();
    looped.nodes.extend([
        transform("a", "z"),
        transform("z", "y"),
        transform("y", "z"),
    ]);
    let error = graph::check_body(&looped).unwrap_err();
    assert!(
        matches!(&error, SwarmError::Program(ProgramError::Cycle { node }) if node == "y"),
        "{error}"
    );
    let mut lost = body();
    lost.nodes.push(transform("a", "nothing"));
    let error = graph::check_body(&lost).unwrap_err();
    assert!(
        matches!(&error, SwarmError::Program(ProgramError::UnknownInput { input, .. }) if input == "nothing")
    );

    type Fault = (fn(&mut ProgramBody), &'static str);
    let faults: [Fault; 8] = [
        (|body| body.nodes[3].id = "test".to_owned(), "two nodes"),
        (
            |body| body.nodes[2] = node("alert", rule("measure", vec![], "x")),
            "cannot read",
        ),
        (
            |body| {
                body.nodes[2] = node(
                    "alert",
                    rule("test", vec![compare("power", CompareOp::Lt, 1.0)], "x"),
                )
            },
            "`power`",
        ),
        (|body| body.nodes.clear(), "1 to 256"),
        (
            |body| body.prediction.as_mut().unwrap().field = "effect".to_owned(),
            "no node has",
        ),
        (
            |body| body.prediction.as_mut().unwrap().window = 0,
            "window",
        ),
        (
            |body| body.prediction.as_mut().unwrap().horizon_ms = 0,
            "horizon",
        ),
        (
            |body| body.prediction.as_mut().unwrap().half_width = finite(-1.0),
            "width",
        ),
    ];
    for (fault, expected) in faults {
        let error = check(fault).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}

// ------------------------------------------------------------------------ runs

#[tokio::test]
async fn rules_fire_on_what_the_data_says_now() {
    let source = Warehouse::new(visible(&["orders"], 4));
    let runner = runner(&source, Arc::new(NoLedger), Arc::new(HandClock::default()));
    let program = program(body());
    source.put(GROUPS, groups(0.5));
    let done = ran(&program, 0, &runner).await;
    assert_eq!(done.fired, ["escalate"]);
    assert_eq!(
        (done.calibration.health, done.calibration.scored),
        (ProgramHealth::Healthy, 0)
    );
    assert!(done.prediction.is_none());
    source.put(GROUPS, groups(0.1));
    assert!(ran(&program, 0, &runner).await.fired.is_empty());

    // Rows that were cut off are not a sample.
    source.truncated.store(true, Ordering::Relaxed);
    assert!(run(&program, UnixMillis(0), &runner).await.is_err());
    source.truncated.store(false, Ordering::Relaxed);

    // A changed body has another identity.
    let mut forged = program.clone();
    forged.body.nodes[2] = node("alert", rule("test", vec![], "escalate"));
    let asked = source.asked.lock().unwrap().len();
    let refused = run(&forged, UnixMillis(0), &runner).await;
    assert!(matches!(
        refused,
        Err(SwarmError::Program(ProgramError::HashMismatch))
    ));
    assert_eq!(source.asked.lock().unwrap().len(), asked, "nothing ran");
}

#[tokio::test]
async fn the_inner_holdout_runs_no_program() {
    let mut source = Arc::into_inner(Warehouse::new(visible(&["orders"], 4))).unwrap();
    source.scope = AccessScope::InnerHoldout { fold: 0 };
    let source = Arc::new(source);
    let runner = runner(&source, Arc::new(NoLedger), Arc::new(HandClock::default()));
    let refused = run(&program(body()), UnixMillis(0), &runner).await;
    assert!(matches!(
        refused,
        Err(SwarmError::Program(ProgramError::NotCertified))
    ));
}

#[tokio::test]
async fn fr_087_schema_drift_stops_the_run_and_names_the_columns() {
    let mut changed = visible(&["orders"], 4);
    changed.tables[0].columns.remove(1);
    changed.tables[0].columns[1].logical_type = LogicalType::Text;
    let source = Warehouse::new(changed);
    let runner = runner(&source, Arc::new(NoLedger), Arc::new(HandClock::default()));
    let Executed::Drifted(reason) = run(&program(body()), UnixMillis(0), &runner).await.unwrap()
    else {
        panic!("it ran")
    };
    assert_eq!(
        reason,
        "schema drift: `orders.m1` is missing, `orders.m2` changed from Float to Text"
    );
    assert!(source.asked.lock().unwrap().is_empty());
}

#[tokio::test]
async fn fr_087_discovery_deciles_guard_against_population_drift() {
    const VALUES: &str = "SELECT m2 AS x, m3 AS y FROM orders";
    let table = |shift: f64| {
        let rows: Vec<[Cell; 2]> = (0..500)
            .map(|row| [Cell::Float(f64::from(row) + shift), Cell::Float(1.0)])
            .collect();
        frame(
            &["x", "y"],
            &rows.iter().map(|row| &row[..]).collect::<Vec<_>>(),
        )
    };
    let mut plain = body();
    plain.nodes.push(node("values", sql(VALUES)));
    plain.inputs[0].columns.pop();
    let source = Warehouse::new(visible(&["orders", "stores"], 5));
    source.put(GROUPS, groups(0.5));
    source.put(VALUES, table(0.0));

    let mut discovery = Arc::into_inner(Warehouse::new(source.schema.clone())).unwrap();
    discovery.scope = AccessScope::Discovery;
    discovery.put(GROUPS, groups(0.5));
    discovery.put(VALUES, table(0.0));
    let handle = DiscoveryHandle::new(Arc::new(discovery)).unwrap();
    // The function only gets a receipt, whose row count tells the two answers apart.
    let read = |result: &QueryResult| {
        let rows: Vec<[Cell; 2]> = (0..result.receipt.rows as i32)
            .map(|row| [Cell::Float(f64::from(row)), Cell::Float(1.0)])
            .collect();
        frame(
            &["x", "y"],
            &rows.iter().map(|row| &row[..]).collect::<Vec<_>>(),
        )
    };
    let before = program(plain);
    let completed = complete(&before, &handle, None, read).await.unwrap();
    assert_ne!(completed.program_id, before.program_id);
    let columns: Vec<&str> = completed.body.inputs[0]
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    assert_eq!(
        (completed.body.inputs.len(), columns),
        (1, vec!["m1", "m2", "m3"]),
        "what the queries name"
    );
    let guarded: Vec<_> = completed
        .body
        .drift
        .iter()
        .map(|guard| (&*guard.node, &*guard.column, guard.edges.len()))
        .collect();
    assert_eq!(
        guarded,
        [("values", "x", 9), ("values", "y", 1)],
        "two rows have no deciles"
    );
    let shares: f64 = completed.body.drift[0]
        .reference
        .iter()
        .map(|share| share.get())
        .sum();
    assert!((shares - 1.0).abs() < 1e-12);

    let runner = runner(&source, Arc::new(NoLedger), Arc::new(HandClock::default()));
    assert_eq!(
        ran(&completed, 0, &runner).await.calibration.health,
        ProgramHealth::Healthy
    );
    source.put(VALUES, table(200.0));
    let drifted = ran(&completed, 0, &runner).await;
    assert_eq!(
        (drifted.calibration.health, &*drifted.fired),
        (ProgramHealth::Degraded, &["escalate".to_owned()][..]),
        "it still runs"
    );

    let mut other = completed.clone();
    other.body.inputs[0].columns[0].name = "gone".to_owned();
    let other = program(other.body);
    assert!(
        complete(&other, &handle, None, read)
            .await
            .unwrap_err()
            .to_string()
            .contains("`orders.gone`")
    );
}

#[tokio::test]
async fn fr_089_predictions_are_written_first_and_scored_later() {
    const DAY: i64 = 24 * HOUR;
    let dir = tempfile::tempdir().unwrap();
    let clock = Arc::new(HandClock::default());
    let stores = open_sqlite(dir.path(), RunId([9; 16]), clock.clone())
        .await
        .unwrap();
    let source = Warehouse::new(visible(&["orders"], 4));
    source.put(GROUPS, groups(0.5));
    let runner = runner(&source, stores.predictions.clone(), clock.clone());
    let program = program(forecast(3));
    stores.project.put_program(&program).await.unwrap();

    // The level is the number of the day. The outcome is as predicted until day 4.
    let mut health = Vec::new();
    for day in 0..8_i64 {
        let now = MONDAY + day * DAY;
        let actual = 2.0 * day as f64 + if day < 4 { 1.4 } else { 9.0 };
        source.put(&at(LEVEL, now), number("level", day as f64));
        source.put(&at(OUTCOME, now), number("actual", actual));
        clock.0.store(now + 5, Ordering::Relaxed);
        let done = ran(&program, now, &runner).await;
        let record = done.prediction.unwrap();
        assert_eq!(
            (record.seq, record.draft.point.get()),
            (day as u64 + 1, 2.0 * day as f64 + 1.0)
        );
        assert_eq!(
            (record.draft.lower.get(), record.draft.upper.get()),
            (
                record.draft.point.get() - 0.5,
                record.draft.point.get() + 0.5
            )
        );
        assert_eq!(
            (done.calibration.scored, done.calibration.pending),
            (day as u64, 1)
        );
        health.push(done.calibration.health);
        // The same time again predicts the same.
        assert_eq!(ran(&program, now, &runner).await.prediction, Some(record));
    }
    use ProgramHealth::{Degraded, Healthy, Warming};
    assert_eq!(
        health,
        [
            Warming, Warming, Warming, Healthy, Healthy, Healthy, Degraded, Degraded
        ]
    );
    let calibration = stores
        .predictions
        .calibration(program.program_id, 3)
        .await
        .unwrap();
    assert_eq!(
        (
            calibration.coverage.unwrap().get(),
            calibration.mean_absolute_error.unwrap().get()
        ),
        (0.0, 8.0)
    );
    assert_eq!(
        stores
            .predictions
            .verify_chain(program.program_id)
            .await
            .unwrap(),
        None
    );

    // An outcome that is missing, unknown or unreachable leaves the prediction due.
    let due = |now: i64| {
        stores
            .predictions
            .due(program.program_id, UnixMillis(now), 10)
    };
    let later = MONDAY + 8 * DAY;
    clock.0.store(later + 5, Ordering::Relaxed);
    source.put(&at(LEVEL, later), number("level", 8.0));
    source.put(
        &at(OUTCOME, later - DAY),
        frame(&["actual"], &[&[Cell::Null]]),
    );
    ran(&program, later, &runner).await;
    assert_eq!(due(later).await.unwrap().len(), 1);
    // A wrong outcome query is a fault of the program.
    source.put(&at(OUTCOME, later - DAY), number("value", 1.0));
    assert!(run(&program, UnixMillis(later), &runner).await.is_err());
    source.put(&at(OUTCOME, later - DAY), number("actual", 1.0));

    // Hindsight: the time to predict has passed, so there is a run and no prediction.
    source.put(&at(LEVEL, MONDAY - 9 * DAY), number("level", 1.0));
    let late = ran(&program, MONDAY - 9 * DAY, &runner).await;
    assert!(late.prediction.is_none() && late.fired == ["escalate"]);
    assert_eq!(due(later).await.unwrap().len(), 0);

    // Another draft for a time that has one is refused.
    let record = PredictionDraft {
        schema_version: schema::PREDICTION,
        prediction_id: PredictionId([1; 16]),
        program_id: program.program_id,
        as_of: UnixMillis(later),
        resolves_at: UnixMillis(later + DAY),
        point: finite(1.0),
        lower: finite(0.0),
        upper: finite(2.0),
        inputs_hash: ContentHash([0; 32]),
    };
    stores.predictions.append(&record).await.unwrap();
    let changed = PredictionDraft {
        point: finite(1.5),
        ..record.clone()
    };
    assert!(matches!(
        stores.predictions.append(&changed).await,
        Err(StoreError::IllegalTransition { .. })
    ));
    let hindsight = PredictionDraft {
        prediction_id: PredictionId([2; 16]),
        resolves_at: UnixMillis(later),
        ..record
    };
    assert!(stores.predictions.append(&hindsight).await.is_err());
}

// ------------------------------------------------------------------------ schedule

/// The wall clock of a machine that can sleep: timers stop, the time goes on.
struct Laptop {
    start: tokio::time::Instant,
    base: i64,
    slept: AtomicI64,
}

impl Clock for Laptop {
    fn now(&self) -> UnixMillis {
        UnixMillis(
            self.base
                + self.start.elapsed().as_millis() as i64
                + self.slept.load(Ordering::Relaxed),
        )
    }
}

#[derive(Default)]
struct Notebook {
    program: Mutex<Option<CompiledProgram>>,
    last_run: Mutex<Option<UnixMillis>>,
    runs: Mutex<Vec<(i64, ProgramHealth)>>,
}

#[async_trait]
impl ProjectStore for Notebook {
    async fn put_program(&self, program: &CompiledProgram) -> Result<(), StoreError> {
        *self.program.lock().unwrap() = Some(program.clone());
        Ok(())
    }
    async fn program(&self, _: ProgramId) -> Result<ProgramRecord, StoreError> {
        let program = self.program.lock().unwrap().clone().unwrap();
        Ok(ProgramRecord {
            program,
            health: ProgramHealth::Warming,
            last_run: *self.last_run.lock().unwrap(),
        })
    }
    async fn record_program_run(
        &self,
        _: ProgramId,
        at: UnixMillis,
        health: ProgramHealth,
    ) -> Result<(), StoreError> {
        self.runs
            .lock()
            .unwrap()
            .push(((at.0 - MONDAY) / 60_000, health));
        *self.last_run.lock().unwrap() = Some(at);
        Ok(())
    }
    async fn put_adapter(&self, _: TrainingJobId, _: &LoraAdapterRef) -> Result<(), StoreError> {
        unreachable!()
    }
    async fn promote_adapter(&self, _: ContentHash, _: ContentHash) -> Result<(), StoreError> {
        unreachable!()
    }
    async fn active_adapter(&self, _: &str) -> Result<Option<LoraAdapterRef>, StoreError> {
        unreachable!()
    }
    async fn put_node(&self, _: &ClusterNode) -> Result<(), StoreError> {
        unreachable!()
    }
    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError> {
        unreachable!()
    }
    async fn revoke_node(&self, _: NodeId) -> Result<(), StoreError> {
        unreachable!()
    }
}

struct Desk {
    source: Arc<Warehouse>,
    clock: Arc<Laptop>,
    notebook: Arc<Notebook>,
}

impl Desk {
    /// At `minute` after midnight of the Monday, in Berlin.
    fn new(minute: i64) -> Self {
        let source = Warehouse::new(visible(&["orders"], 4));
        source.put(GROUPS, groups(0.5));
        let clock = Laptop {
            start: tokio::time::Instant::now(),
            base: MONDAY + minute * 60_000,
            slept: AtomicI64::new(0),
        };
        Self {
            source,
            clock: Arc::new(clock),
            notebook: Arc::default(),
        }
    }

    /// Watches while `during` goes on, then cancels.
    async fn watch(&self, cron: &str, during: impl Future<Output = ()>) {
        let plan = Watch::new(program(body()), cron, "Europe/Berlin").unwrap();
        let runner = runner(&self.source, Arc::new(NoLedger), self.clock.clone());
        let cancel = CancellationToken::new();
        let stop = async {
            during.await;
            cancel.cancel();
        };
        let (ended, ()) = tokio::join!(watch(plan, &runner, &*self.notebook, &cancel), stop);
        ended.unwrap();
    }

    fn minutes(&self) -> Vec<i64> {
        self.notebook
            .runs
            .lock()
            .unwrap()
            .iter()
            .map(|(minute, _)| *minute)
            .collect()
    }
}

async fn minutes(count: u64) {
    tokio::time::sleep(Duration::from_secs(count * 60)).await;
}

#[tokio::test(start_paused = true)]
async fn fr_088_runs_on_the_local_schedule() {
    let desk = Desk::new(5 * 60 + 30);
    desk.watch("0 6 * * *", minutes(3 * 24 * 60)).await;
    assert_eq!(
        desk.minutes(),
        [6 * 60, 30 * 60, 54 * 60],
        "six in Berlin, and nothing before the first six"
    );
}

#[tokio::test(start_paused = true)]
async fn fr_088_a_missed_run_happens_once() {
    // Off from Monday to Thursday. The last run was on Monday.
    let desk = Desk::new((3 * 24 + 9) * 60);
    *desk.notebook.last_run.lock().unwrap() = Some(UnixMillis(MONDAY + 6 * HOUR));
    desk.watch("0 6 * * *", minutes(60)).await;
    assert_eq!(
        desk.minutes(),
        [(3 * 24 + 6) * 60],
        "Thursday's run, and neither Tuesday's nor Wednesday's"
    );
    // A restart has nothing to make up for.
    desk.watch("0 6 * * *", minutes(60)).await;
    assert_eq!(desk.minutes().len(), 1);

    // The lid closes for ten hours while a watch waits.
    let desk = Desk::new(30);
    let clock = desk.clock.clone();
    let nap = async move {
        minutes(70).await;
        clock.slept.store(10 * HOUR, Ordering::Relaxed);
        minutes(70).await;
    };
    desk.watch("0 * * * *", nap).await;
    assert_eq!(desk.minutes(), [60, 11 * 60, 12 * 60]);
}

#[tokio::test(start_paused = true)]
async fn fr_088_an_overlapping_run_is_skipped() {
    let desk = Desk::new(30);
    desk.source.delay_ms.store(90 * 60_000, Ordering::Relaxed);
    desk.watch("0 * * * *", minutes(7 * 60)).await;
    assert_eq!(
        desk.minutes(),
        [60, 180, 300],
        "each run covers the next full hour"
    );
}

#[tokio::test(start_paused = true)]
async fn a_failed_run_is_made_up_for_and_a_drifted_one_is_marked() {
    let desk = Desk::new(30);
    desk.source.down.store(true, Ordering::Relaxed);
    desk.watch("0 6 * * *", minutes(6 * 60)).await;
    assert!(desk.minutes().is_empty());
    *desk.notebook.last_run.lock().unwrap() = Some(UnixMillis(MONDAY - 18 * HOUR));
    desk.source.down.store(false, Ordering::Relaxed);
    desk.watch("0 6 * * *", minutes(5)).await;
    assert_eq!(
        *desk.notebook.runs.lock().unwrap(),
        [(360, ProgramHealth::Healthy)]
    );

    let mut changed = Desk::new(30);
    changed.source = Warehouse::new(visible(&["stores"], 4));
    changed.watch("0 * * * *", minutes(45)).await;
    assert_eq!(
        *changed.notebook.runs.lock().unwrap(),
        [(60, ProgramHealth::SchemaDrift)]
    );
}

#[test]
fn a_bad_schedule_is_refused_at_once() {
    let new = |cron: &str, zone: &str| {
        Watch::new(program(body()), cron, zone)
            .map(drop)
            .unwrap_err()
            .to_string()
    };
    assert!(new("every day", "Europe/Berlin").contains("every day"));
    assert!(new("0 6 * * *", "Europe/Atlantis").contains("Europe/Atlantis"));
    assert!(new("0 0 30 2 *", "Europe/Berlin").contains("no next time"));
}
