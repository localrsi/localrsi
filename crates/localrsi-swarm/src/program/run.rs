//! One execution of a program (`02`, section 9.2).

use std::{collections::BTreeMap, sync::Arc};

use futures_util::{StreamExt, TryStreamExt};
use localrsi_redact::ByteRedactor;
use localrsi_types::{
    data::{AccessScope, DataSource, Partition, QueryLimits, QueryResult, SqlRequest, TableRef},
    error::{Classify, DataError, ErrorClass, ProgramError, SwarmError, VerifyError},
    id::{ContentHash, PredictionId},
    num::FiniteF64,
    program::{
        CalibrationSummary, CompareOp, Comparison, CompiledProgram, DriftGuard, LinearTerm, NodeOp,
        PredictionDraft, PredictionOutcome, PredictionRecord, PredictionSpec, ProgramHealth,
        ProgramInput,
    },
    redact::Redacted,
    sandbox::{SandboxLimits, TransformSpec},
    schema,
    store::PredictionLedger,
    time::{Clock, UnixMillis},
    verify::{
        Claim, ClaimLineage, Direction, Measurement, MinEffect, Registration, SampleShape,
        StatTest, TestResult, Verifier,
    },
};

use super::{
    compile::is_unrecorded,
    graph::{self, LINEAR_FIELD, STAT_FIELDS, invalid},
};
use crate::{
    ProgramDeps, ProgramRun,
    frame::{ArrowBatches, Batches},
    runtime::{engine::Fetched, tool::run_test, turn::claim_hash},
    sql,
    store::sqlite::backend,
};

/// No agent is involved, so there may be more rows than FR-024 gives one. The bytes stay bounded.
pub(super) const LIMITS: QueryLimits = QueryLimits {
    max_rows: 1_000_000,
    max_result_bytes: 16 * 1_024 * 1_024,
    timeout_ms: 30_000,
};
const PARALLEL_QUERIES: usize = 4;
/// Most predictions scored by one run. The oldest go first.
const SCORED_PER_RUN: u32 = 1_000;
/// Floor of a share in the population stability index.
const LEAST_SHARE: f64 = 1e-4;

/// What a run needs. Tests put values in the place of batches.
pub(crate) struct Runner {
    pub(crate) source: Arc<dyn DataSource>,
    pub(crate) batches: Arc<dyn Batches>,
    pub(crate) verifier: Arc<dyn Verifier>,
    pub(crate) predictions: Arc<dyn PredictionLedger>,
    pub(crate) clock: Arc<dyn Clock>,
}

impl From<&ProgramDeps> for Runner {
    fn from(deps: &ProgramDeps) -> Self {
        Self {
            source: Arc::clone(&deps.source),
            batches: Arc::new(ArrowBatches(Arc::clone(&deps.sandbox))),
            verifier: Arc::clone(&deps.verifier),
            predictions: Arc::clone(&deps.predictions),
            clock: Arc::clone(&deps.clock),
        }
    }
}

pub(crate) enum Executed {
    /// Nothing ran. The text names every column that is missing or changed its type.
    Drifted(String),
    Ran(Box<ProgramRun>),
}

enum Output {
    Table(Arc<Fetched>),
    /// Without the fields that are undefined, such as an odds ratio with an empty margin.
    Record(BTreeMap<&'static str, f64>),
}

pub(crate) async fn run(
    program: &CompiledProgram,
    as_of: UnixMillis,
    runner: &Runner,
) -> Result<Executed, SwarmError> {
    let order = graph::check(program)?;
    // The inner holdout is for the reward process alone (`04`).
    if !matches!(
        runner.source.scope(),
        AccessScope::Production | AccessScope::Discovery
    ) {
        return Err(ProgramError::NotCertified.into());
    }
    if let Some(changes) = schema_drift(&program.body.inputs, &*runner.source) {
        return Ok(Executed::Drifted(changes));
    }
    let spec = program.body.prediction.as_ref();
    if let Some(spec) = spec {
        score_due(program, spec, runner).await?;
    }

    let outputs = execute(program, &order, as_of, runner).await?;
    let record = |node: &str| match outputs.get(node) {
        Some(Output::Record(record)) => Some(record),
        _ => None,
    };
    let fires = |input: &str, all: &[Comparison]| {
        record(input).is_some_and(|record| all.iter().all(|one| holds(record, one)))
    };
    let fired = program.body.nodes.iter().filter_map(|node| match &node.op {
        NodeOp::Rule { input, all, action } if fires(input, all) => Some(action.clone()),
        _ => None,
    });
    let fired = fired.collect();
    let drifted = population_drift(program, &outputs).await?;

    let mut prediction = None;
    let mut calibration = CalibrationSummary {
        program_id: program.program_id,
        scored: 0,
        pending: 0,
        coverage: None,
        mean_absolute_error: None,
        // Nothing is predicted, so there is nothing to wait for.
        health: ProgramHealth::Healthy,
    };
    if let Some(spec) = spec {
        let point = record(&spec.node)
            .and_then(|record| record.get(spec.field.as_str()))
            .copied();
        prediction = predict(program, spec, point, as_of, &outputs, runner).await?;
        calibration = runner
            .predictions
            .calibration(program.program_id, spec.window)
            .await?;
    }
    if drifted {
        calibration.health = ProgramHealth::Degraded;
    }
    Ok(Executed::Ran(Box::new(ProgramRun {
        fired,
        prediction,
        calibration,
    })))
}

/// FR-087. A column that is withheld now is as good as gone.
fn schema_drift(inputs: &[ProgramInput], source: &dyn DataSource) -> Option<String> {
    let tables = &source.schema().tables;
    let mut changes = Vec::new();
    for input in inputs {
        let table = tables.iter().find(|table| table.table == input.table);
        for column in &input.columns {
            let now =
                table.and_then(|table| table.columns.iter().find(|now| now.name == column.name));
            match now {
                None => changes.push(format!("`{}.{}` is missing", input.table, column.name)),
                Some(now)
                    if is_unrecorded(&column.logical_type)
                        || now.logical_type == column.logical_type => {}
                Some(now) => changes.push(format!(
                    "`{}.{}` changed from {:?} to {:?}",
                    input.table, column.name, column.logical_type, now.logical_type
                )),
            }
        }
    }
    (!changes.is_empty()).then(|| format!("schema drift: {}", changes.join(", ")))
}

async fn compute<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, SwarmError> {
    Ok(tokio::task::spawn_blocking(work).await.map_err(backend)?)
}

async fn read(runner: &Runner, result: QueryResult) -> Result<Arc<Fetched>, SwarmError> {
    let batches = Arc::clone(&runner.batches);
    let fetched = compute(move || Fetched {
        frame: batches.read(&result),
        result,
    });
    Ok(Arc::new(fetched.await?))
}

/// The guard behind the source checks the text again on every execution (FR-086).
async fn query(
    runner: &Runner,
    sql: &Redacted<String>,
    from: UnixMillis,
    until: UnixMillis,
) -> Result<Arc<Fetched>, SwarmError> {
    let sql = at_times(sql, from, until)?;
    let result = runner
        .source
        .query(&SqlRequest {
            sql,
            limits: LIMITS,
        })
        .await?;
    if matches!(
        result.receipt.partition,
        Partition::SealedVault | Partition::InnerHoldout { .. }
    ) {
        return Err(DataError::IsolationTooWeak.into());
    }
    if result.receipt.truncated {
        // A test on whichever rows came first would look like a result.
        return Err(invalid(format!(
            "a query of the program returns more than {} rows",
            LIMITS.max_rows
        )));
    }
    read(runner, result).await
}

/// New text, so it goes through the scanner again.
fn at_times(
    sql: &Redacted<String>,
    from: UnixMillis,
    until: UnixMillis,
) -> Result<Redacted<String>, SwarmError> {
    let filled = sql::at_times(sql.get(), from, until).map_err(DataError::Guard)?;
    Ok(Redacted::text(&ByteRedactor, &filled))
}

// ------------------------------------------------------------------------ nodes

async fn execute<'a>(
    program: &'a CompiledProgram,
    order: &[usize],
    as_of: UnixMillis,
    runner: &Runner,
) -> Result<BTreeMap<&'a str, Output>, SwarmError> {
    let nodes = &program.body.nodes;
    let horizon = program
        .body
        .prediction
        .as_ref()
        .map_or(0, |spec| spec.horizon_ms);
    let until = resolves_at(as_of, horizon);
    // A query reads no other node, so all of them can start at once.
    let queries = nodes.iter().filter_map(|node| match &node.op {
        NodeOp::Sql { query: sql } => Some(async move {
            Ok::<_, SwarmError>((&*node.id, query(runner, sql, as_of, until).await?))
        }),
        _ => None,
    });
    let tables: Vec<_> = futures_util::stream::iter(queries)
        .buffer_unordered(PARALLEL_QUERIES)
        .try_collect()
        .await?;
    let mut outputs: BTreeMap<&str, Output> = tables
        .into_iter()
        .map(|(id, table)| (id, Output::Table(table)))
        .collect();
    for place in order {
        let node = &nodes[*place];
        let table = |input: &str| match outputs.get(input) {
            Some(Output::Table(table)) => Ok(Arc::clone(table)),
            _ => Err(ProgramError::UnknownInput {
                node: node.id.clone(),
                input: input.to_owned(),
            }),
        };
        let output = match &node.op {
            NodeOp::Sql { .. } | NodeOp::Rule { .. } => continue,
            NodeOp::Transform { input, spec } => {
                let data = table(input)?;
                Output::Table(transform(runner, spec, &data).await?)
            }
            NodeOp::Stat {
                input,
                shape,
                test,
                direction,
            } => {
                let claim = claim(program, *shape, *test, *direction);
                Output::Record(measure(runner, program, claim, table(input)?).await?)
            }
            NodeOp::Linear {
                input,
                intercept,
                weights,
            } => {
                let data = table(input)?;
                Output::Record(BTreeMap::from([(
                    LINEAR_FIELD,
                    linear(&data, *intercept, weights)?,
                )]))
            }
        };
        outputs.insert(&node.id, output);
    }
    Ok(outputs)
}

/// In a worker process, like all code of agents (SBX-01).
async fn transform(
    runner: &Runner,
    spec: &TransformSpec,
    input: &Fetched,
) -> Result<Arc<Fetched>, SwarmError> {
    let output = runner
        .batches
        .transform(spec, &SandboxLimits::default(), &input.result)
        .await;
    // See `Batches::transform`.
    let output = output.ok_or_else(|| invalid("a transform needs an input of one batch"))??;
    read(runner, output).await
}

/// The verifier takes a whole claim. What a program does not know about it has no part in a test.
fn claim(
    program: &CompiledProgram,
    shape: SampleShape,
    test: StatTest,
    direction: Direction,
) -> Claim {
    let input = program.body.inputs.first();
    let nowhere = TableRef {
        schema: None,
        name: String::new(),
    };
    Claim {
        statement: Redacted::literal("a certified finding, measured again"),
        lineage: ClaimLineage {
            entity: input.map_or(nowhere, |input| input.table.clone()),
            entity_key: Vec::new(),
            measure: String::new(),
            features: Vec::new(),
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal(""),
            transform: None,
            shape,
        },
        test,
        direction,
        min_effect: MinEffect::Absolute {
            value: FiniteF64::default(),
        },
    }
}

async fn measure(
    runner: &Runner,
    program: &CompiledProgram,
    claim: Claim,
    data: Arc<Fetched>,
) -> Result<BTreeMap<&'static str, f64>, SwarmError> {
    let claim_hash = claim_hash(&claim).ok_or(ProgramError::HashMismatch)?;
    let registration = Registration {
        hypothesis_id: program.hypothesis_id,
        claim_hash,
    };
    let (verifier, shape) = (Arc::clone(&runner.verifier), claim.measurement.shape);
    let result =
        compute(move || run_test(&*verifier, &registration, &claim, &data, shape)).await??;
    Ok(fields(&result))
}

fn fields(result: &TestResult) -> BTreeMap<&'static str, f64> {
    let effect = result.effect.as_ref();
    let values = [
        Some(result.statistic.get()),
        // Never 0: a p-value below the range of `f64` is its smallest number.
        Some(result.p.p().max(f64::from_bits(1))),
        effect.map(|effect| effect.value.get()),
        effect.map(|effect| effect.ci95_low.get()),
        effect.map(|effect| effect.ci95_high.get()),
        Some(result.n as f64),
    ];
    STAT_FIELDS
        .into_iter()
        .zip(values)
        .filter_map(|(name, value)| Some((name, value?)))
        .collect()
}

fn linear(
    table: &Fetched,
    intercept: FiniteF64,
    weights: &[LinearTerm],
) -> Result<f64, SwarmError> {
    if table.frame.rows != 1 {
        let found = table.frame.rows as u64;
        return Err(VerifyError::InsufficientData {
            test: "linear".to_owned(),
            needed: 1,
            found,
        }
        .into());
    }
    let mut sum = intercept.get();
    for term in weights {
        let value = table.frame.single(&term.column);
        let value =
            value.ok_or_else(|| invalid(format!("the column `{}` has no number", term.column)))?;
        sum += term.weight.get() * value;
    }
    Ok(FiniteF64::new(sum).map_err(VerifyError::from)?.get())
}

/// An undefined field satisfies no comparison.
fn holds(record: &BTreeMap<&'static str, f64>, one: &Comparison) -> bool {
    let bound = one.value.get();
    record
        .get(one.field.as_str())
        .is_some_and(|value| match one.op {
            CompareOp::Lt => *value < bound,
            CompareOp::Le => *value <= bound,
            CompareOp::Gt => *value > bound,
            CompareOp::Ge => *value >= bound,
        })
}

// ------------------------------------------------------------------------ population drift

/// Share of the values in each bin. The upper edge belongs to its bin. `None` without values.
pub(super) fn shares(edges: &[f64], values: &[f64]) -> Option<Vec<f64>> {
    let mut counts = vec![0_u32; edges.len() + 1];
    for value in values {
        counts[edges.partition_point(|edge| edge < value)] += 1;
    }
    (!values.is_empty()).then(|| {
        counts
            .into_iter()
            .map(|count| f64::from(count) / values.len() as f64)
            .collect()
    })
}

fn psi(reference: &[f64], new: &[f64]) -> f64 {
    let floor = |share: &f64| share.max(LEAST_SHARE);
    let pairs = reference.iter().map(floor).zip(new.iter().map(floor));
    pairs
        .map(|(reference, new)| (new - reference) * (new / reference).ln())
        .sum()
}

async fn population_drift(
    program: &CompiledProgram,
    outputs: &BTreeMap<&str, Output>,
) -> Result<bool, SwarmError> {
    let mut drifted = false;
    for guard in &program.body.drift {
        let Some(Output::Table(table)) = outputs.get(guard.node.as_str()) else {
            continue;
        };
        let (table, checked) = (Arc::clone(table), guard.clone());
        let index = compute(move || stability(&checked, &table)).await?;
        // A column without a number left has drifted as far as it can.
        if index.is_none_or(|index| index > guard.max_psi.get()) {
            drifted = true;
            let index = index.unwrap_or(f64::INFINITY);
            tracing::warn!(program = %program.program_id, node = guard.node, column = guard.column, index, "population drift");
        }
    }
    Ok(drifted)
}

fn stability(guard: &DriftGuard, table: &Fetched) -> Option<f64> {
    let edges: Vec<f64> = guard.edges.iter().map(|edge| edge.get()).collect();
    let reference: Vec<f64> = guard.reference.iter().map(|share| share.get()).collect();
    let new = shares(&edges, &table.frame.numbers(&guard.column)?)?;
    Some(psi(&reference, &new))
}

// ------------------------------------------------------------------------ predictions

fn resolves_at(as_of: UnixMillis, horizon_ms: u64) -> UnixMillis {
    UnixMillis(
        as_of
            .0
            .saturating_add(i64::try_from(horizon_ms).unwrap_or(i64::MAX)),
    )
}

/// Compares every prediction whose time has come with what happened.
async fn score_due(
    program: &CompiledProgram,
    spec: &PredictionSpec,
    runner: &Runner,
) -> Result<(), SwarmError> {
    let id = program.program_id;
    for record in runner
        .predictions
        .due(id, runner.clock.now(), SCORED_PER_RUN)
        .await?
    {
        let draft = &record.draft;
        let answer = match query(runner, &spec.outcome_query, draft.as_of, draft.resolves_at).await
        {
            Ok(answer) => answer,
            // It stays due and the next run asks again.
            Err(error)
                if matches!(error.class(), ErrorClass::Transient | ErrorClass::Cancelled) =>
            {
                tracing::warn!(program = %id, seq = record.seq, class = ?error.class(), "outcome not available");
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        if answer.frame.rows != 1 || !answer.frame.names.iter().any(|name| name == "actual") {
            return Err(invalid(
                "the outcome query must return one row with the column `actual`",
            ));
        }
        let Some(actual) = answer
            .frame
            .single("actual")
            .and_then(|actual| FiniteF64::new(actual).ok())
        else {
            tracing::warn!(program = %id, seq = record.seq, "the outcome is not known yet");
            continue;
        };
        let covered = (draft.lower.get()..=draft.upper.get()).contains(&actual.get());
        let absolute_error =
            FiniteF64::new((actual.get() - draft.point.get()).abs()).map_err(VerifyError::from)?;
        let scored_at = runner.clock.now();
        let outcome = PredictionOutcome {
            prediction_id: draft.prediction_id,
            actual,
            covered,
            absolute_error,
            scored_at,
        };
        runner.predictions.score(&outcome).await?;
    }
    Ok(())
}

async fn predict(
    program: &CompiledProgram,
    spec: &PredictionSpec,
    point: Option<f64>,
    as_of: UnixMillis,
    outputs: &BTreeMap<&str, Output>,
    runner: &Runner,
) -> Result<Option<PredictionRecord>, SwarmError> {
    let id = program.program_id;
    let resolves_at = resolves_at(as_of, spec.horizon_ms);
    let Some(point) = point else {
        tracing::warn!(program = %id, "the predicted field is undefined");
        return Ok(None);
    };
    if resolves_at <= runner.clock.now() {
        tracing::warn!(program = %id, "no prediction: its outcome has happened already");
        return Ok(None);
    }
    let finite = |value| FiniteF64::new(value).map_err(VerifyError::from);
    let width = spec.half_width.get();
    let draft = PredictionDraft {
        schema_version: schema::PREDICTION,
        // A program predicts one thing, so its name takes the place of an entity.
        prediction_id: PredictionId::derive(&[
            &id.0,
            spec.target.as_bytes(),
            &as_of.0.to_le_bytes(),
            &spec.horizon_ms.to_le_bytes(),
        ]),
        program_id: id,
        as_of,
        resolves_at,
        point: finite(point)?,
        lower: finite(point - width)?,
        upper: finite(point + width)?,
        inputs_hash: inputs_hash(program, outputs),
    };
    Ok(Some(runner.predictions.append(&draft).await?))
}

/// Over the receipts of all queries, in the order of the nodes.
fn inputs_hash(program: &CompiledProgram, outputs: &BTreeMap<&str, Output>) -> ContentHash {
    let mut parts: Vec<&[u8]> = Vec::new();
    for node in &program.body.nodes {
        if let (NodeOp::Sql { .. }, Some(Output::Table(table))) =
            (&node.op, outputs.get(node.id.as_str()))
        {
            let receipt = &table.result.receipt;
            parts.extend([
                node.id.as_bytes(),
                &receipt.sealed_hash.0,
                &receipt.result_hash.0,
            ]);
        }
    }
    ContentHash::of_parts("localrsi.input.v1", &parts)
}
