//! What an agent asked for: queries, transforms, tests and checks (spec `08`, sections 5 to 7).
//!
//! A tool reads its action from the stored model message, so a restart runs exactly the same one.

use std::{collections::BTreeMap, sync::Arc};

use futures_util::StreamExt;
use localrsi_types::{
    data::{QueryFingerprint, QueryReceipt, TableRef},
    error::{ErrorClass, StoreError, VerifyError},
    id::{ContentHash, HypothesisId},
    redact::Redacted,
    sandbox::TransformSpec,
    schema,
    store::{ReceiptKind, StoredReceipt},
    verify::{
        CheckId, CheckSpec, Claim, Direction, EffectKind, FalsificationReport, FalsifierKind,
        FalsifierResult, MinEffect, Registration, SampleShape, TestResult, TestSample, TestWarning,
        Verdict,
    },
};
use serde::Serialize;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{
    action::{self, Action},
    engine::{Answer, Engines, Failed, Fetched, SQL_PLACES, millis_since, steady},
    pool::{Place, Priority},
    prompt::{Spoken, falsifier_name},
    turn::claim_hash,
};
use crate::{
    core::{
        arena::{AgentSlot, Archetype},
        event::{
            self, BatteryVerdict, Cause, ControlEvent, Evidence, ToolOutcome, ToolResult, TurnKey,
            digest,
        },
    },
    search::{blackboard::CardFact, island::UNNAMED},
    sql::{self, JoinSize},
    store::{access::receipt_hash, control::Side},
};

/// NUM-07.
const MANY_NULLS_PERCENT: u64 = 20;
/// FR-044: the Discovery threshold of a candidate.
const DISCOVERY_ALPHA: f64 = 0.05;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Tool {
    Query { claim: bool },
    Transform { claim: bool },
    Test { hypothesis: HypothesisId },
    Check { target: HypothesisId },
}

#[derive(Debug, Clone)]
pub(crate) struct ToolJob {
    pub(crate) key: TurnKey,
    pub(crate) tool: Tool,
    /// Blob of the model message.
    output: ContentHash,
    archetype: Archetype,
    priority: Priority,
}

impl ToolJob {
    /// `None` for actions that are not a tool.
    pub(crate) fn new(action: &event::Action, slot: &AgentSlot, lingers: bool) -> Option<Self> {
        let (key, output, tool) = match *action {
            event::Action::Query { key, output, claim } => (
                key,
                output,
                Tool::Query {
                    claim: claim.is_some(),
                },
            ),
            event::Action::Transform { key, output, claim } => (
                key,
                output,
                Tool::Transform {
                    claim: claim.is_some(),
                },
            ),
            event::Action::Test { key, output, claim } => {
                (key, output, Tool::Test { hypothesis: claim })
            }
            event::Action::Check {
                key,
                output,
                target,
            } => (key, output, Tool::Check { target }),
            _ => return None,
        };
        let priority = match () {
            () if slot.is_skeptic() => Priority::Skeptic,
            () if lingers => Priority::Warm,
            () => Priority::Usual,
        };
        Some(Self {
            key,
            tool,
            output,
            archetype: slot.archetype,
            priority,
        })
    }
}

/// What a tool found, before it is packed.
struct Found {
    result: ToolResult,
    memo: bool,
    message: Spoken,
    side: Side,
}

pub(crate) type ToolCompletion = (ControlEvent, Box<Side>);

pub(crate) async fn run(
    engines: &Arc<Engines>,
    job: &ToolJob,
    cancel: &CancellationToken,
) -> ToolCompletion {
    let start = Instant::now();
    let found = tokio::select! {
        biased;
        () = cancel.cancelled() => Err(Failed::new(ErrorClass::Cancelled, Cause::Other)),
        found = work(engines, job) => found,
    };
    let packed = match found {
        Ok((found, _place)) => {
            let message = found.message.pack();
            message
                .map(|message| (message, found.result, found.memo, found.side))
                .map_err(|error| Failed::from(&error))
        }
        Err(failed) => Err(failed),
    };
    let elapsed_ms = millis_since(start);
    match packed {
        Ok((message, result, memo, mut side)) => {
            engines.keep_warm(&message);
            let outcome = ToolOutcome {
                message: message.hash,
                message_bytes: message.raw_bytes as u32,
                elapsed_ms,
                memo,
                deadline: false,
                result,
            };
            side.blobs.push(message);
            (
                ControlEvent::ToolEnded {
                    key: job.key,
                    outcome: Box::new(outcome),
                },
                Box::new(side),
            )
        }
        Err(failed) => (failure(job.key, &failed, elapsed_ms), Box::default()),
    }
}

pub(crate) fn failure(key: TurnKey, failed: &Failed, elapsed_ms: u32) -> ControlEvent {
    let outcome = ToolOutcome {
        message: ContentHash([0; 32]),
        message_bytes: 0,
        elapsed_ms,
        memo: false,
        deadline: failed.deadline,
        result: ToolResult::Error {
            class: failed.class,
            worker_died: failed.worker_died,
            cause: failed.cause,
        },
    };
    ControlEvent::ToolEnded {
        key,
        outcome: Box::new(outcome),
    }
}

fn permanent(cause: Cause) -> Failed {
    Failed::new(ErrorClass::Permanent, cause)
}

async fn work(engines: &Arc<Engines>, job: &ToolJob) -> Result<(Found, Place), Failed> {
    // Until then only the job is in memory, however many agents wait (CP-109). The box is part of
    // that: without it each of them has room for everything that the tool will do, 4 KB.
    let place = engines.shared.tools.enter(job.priority).await;
    let found = Box::pin(act(engines, job)).await?;
    Ok((found, place))
}

async fn act(engines: &Arc<Engines>, job: &ToolJob) -> Result<Found, Failed> {
    let stored = |error: StoreError| Failed::from(&error);
    let blob = engines.packed(job.output).await.map_err(stored)?;
    let Spoken::Assistant { text } = Spoken::unpack(&blob).map_err(stored)? else {
        return Err(permanent(Cause::Other));
    };
    let schema = engines.discovery.schema();
    let action = action::parse(
        &text,
        job.archetype,
        engines.header.seed,
        schema,
        &*engines.redactor,
    );
    match (job.tool, action) {
        (Tool::Query { claim: false }, Ok(Action::Query { sql })) => {
            explore(engines, job, &sql).await
        }
        (Tool::Query { claim: true }, Ok(Action::Claim(claim))) => {
            measure(engines, job, &claim).await
        }
        (Tool::Transform { claim: false }, Ok(Action::Transform { sql, spec })) => {
            try_transform(engines, job, &sql, &spec).await
        }
        (Tool::Transform { claim: true }, Ok(Action::Claim(claim))) => {
            // The test reads the output again. Its hash is the same (SBX-05), so nothing is kept.
            let (answer, _) = sample_frame(engines, job.priority, &claim).await?;
            Ok(Found {
                result: ToolResult::Transformed,
                memo: answer.memo,
                message: Spoken::Tool {
                    summary: "The transform ran.".to_owned(),
                    data: None,
                },
                side: Side::default(),
            })
        }
        (Tool::Test { hypothesis }, Ok(Action::Claim(claim))) => {
            test(engines, job, hypothesis, &claim).await
        }
        (Tool::Check { target }, Ok(Action::Check(spec))) => {
            check(engines, job, target, spec).await
        }
        _ => Err(permanent(Cause::Other)),
    }
}

// ------------------------------------------------------------------------ exploring

async fn explore(
    engines: &Arc<Engines>,
    job: &ToolJob,
    sql: &Redacted<String>,
) -> Result<Found, Failed> {
    let answer = engines.fetch(sql, job.priority).await?;
    let (data, canonical) = (
        Arc::clone(&answer.data),
        answer.fingerprint.canonical_sql.clone(),
    );
    let (shown, outline) = engines
        .compute(job.priority, move || {
            (
                data.frame.render(data.result.receipt.truncated),
                sql::outline(canonical.get()),
            )
        })
        .await?;
    let rows = answer.data.frame.rows as u64;
    let implicit = if outline.grouped {
        rows.saturating_sub(1).min(u64::from(u32::MAX)) as u32
    } else {
        0
    };
    let size = match outline.join {
        _ if answer.data.result.receipt.truncated => None,
        Some(JoinSize::Rows) => Some(rows),
        Some(JoinSize::Counted) => {
            let frame = &answer.data.frame;
            frame
                .names
                .first()
                .and_then(|name| frame.single(name))
                .map(|count| count as u64)
        }
        None => None,
    };
    let receipt = query_receipt(&answer.data.result.receipt)?;
    Ok(Found {
        result: ToolResult::Queried {
            sealed: answer.fingerprint.sealed_hash,
            implicit,
            dead_join: size.and_then(|size| dead_join(engines, &answer, size)),
            receipt: receipt.receipt_hash,
        },
        memo: answer.memo,
        message: Spoken::Tool {
            summary: format!("Your query returned {rows} rows."),
            data: Some(shown),
        },
        side: Side {
            receipts: vec![receipt],
            ..Side::default()
        },
    })
}

/// Section 5.1: two tables whose join has under 1% of the rows of the smaller one.
fn dead_join(engines: &Engines, answer: &Answer, size: u64) -> Option<(u16, u16, u16)> {
    let [from, to] = &answer.fingerprint.tables[..] else {
        return None;
    };
    let schema = engines.discovery.schema();
    let rows = |name: &TableRef| {
        schema
            .tables
            .iter()
            .find(|table| table.table == *name)
            .map(|table| table.discovery_rows)
    };
    let smaller = rows(from)?.min(rows(to)?);
    let space = &engines.header.space;
    let (from, to) = (
        space.intern(&from.to_string()),
        space.intern(&to.to_string()),
    );
    let dead =
        smaller >= 100 && size.saturating_mul(100) < smaller && from != UNNAMED && to != UNNAMED;
    dead.then(|| (from.min(to), from.max(to), (size * 1_000 / smaller) as u16))
}

/// The measurement of a claim. The agent sees the test and not the rows.
async fn measure(engines: &Arc<Engines>, job: &ToolJob, claim: &Claim) -> Result<Found, Failed> {
    let answer = engines.fetch(&claim.measurement.sql, job.priority).await?;
    let receipt = query_receipt(&answer.data.result.receipt)?;
    let rows = answer.data.frame.rows;
    Ok(Found {
        result: ToolResult::Queried {
            sealed: answer.fingerprint.sealed_hash,
            implicit: 0,
            dead_join: None,
            receipt: receipt.receipt_hash,
        },
        memo: answer.memo,
        message: Spoken::Tool {
            summary: format!("The measurement returned {rows} rows."),
            data: None,
        },
        side: Side {
            receipts: vec![receipt],
            ..Side::default()
        },
    })
}

async fn try_transform(
    engines: &Arc<Engines>,
    job: &ToolJob,
    sql: &Redacted<String>,
    spec: &TransformSpec,
) -> Result<Found, Failed> {
    let answer = engines.fetch(sql, job.priority).await?;
    let output = transform(engines, job.priority, &answer.data, spec).await?;
    let data = Arc::clone(&output);
    let shown = engines
        .compute(job.priority, move || {
            data.frame.render(data.result.receipt.truncated)
        })
        .await?;
    let receipt = query_receipt(&answer.data.result.receipt)?;
    let summary = format!("Your transform returned {} rows.", output.frame.rows);
    Ok(Found {
        result: ToolResult::Transformed,
        memo: answer.memo,
        message: Spoken::Tool {
            summary,
            data: Some(shown),
        },
        side: Side {
            receipts: vec![receipt],
            ..Side::default()
        },
    })
}

async fn transform(
    engines: &Arc<Engines>,
    priority: Priority,
    input: &Fetched,
    spec: &TransformSpec,
) -> Result<Arc<Fetched>, Failed> {
    let output = {
        let _place = engines.shared.transforms.enter(priority).await;
        engines
            .batches
            .transform(spec, &engines.sandbox_limits, &input.result)
            .await
    };
    let result = match output {
        Some(output) => output.map_err(|error| Failed::from(&error))?,
        None if input.frame.rows == 0 => return Err(permanent(Cause::TooFewRows)),
        None => return Err(permanent(Cause::ResultTooLarge)),
    };
    let batches = Arc::clone(&engines.batches);
    let read = engines.compute(priority, move || Fetched {
        frame: batches.read(&result),
        result,
    });
    Ok(Arc::new(read.await?))
}

// ------------------------------------------------------------------------ tests

/// The rows that the test of a claim reads.
async fn sample_frame(
    engines: &Arc<Engines>,
    priority: Priority,
    claim: &Claim,
) -> Result<(Answer, Arc<Fetched>), Failed> {
    // Code between the query and the test could write the groups from the outcome. No claim with a
    // transform is registered, and one from an older log gets no sample either.
    if claim.measurement.transform.is_some() {
        return Err(permanent(Cause::Other));
    }
    let answer = engines.fetch(&claim.measurement.sql, priority).await?;
    let data = Arc::clone(&answer.data);
    Ok((answer, data))
}

/// What the guard proves about the SQL of a claim. The plans of the verifier need it.
async fn sealed(engines: &Arc<Engines>, claim: &Claim) -> Result<QueryFingerprint, Failed> {
    let request = engines.request(&claim.measurement.sql);
    let found = engines.discovery.fingerprint(&request).await;
    found.map_err(|error| Failed::from(&error))
}

/// Test and standard battery in one effect (CP-70). The reducer has registered the claim before
/// (MT-03).
async fn test(
    engines: &Arc<Engines>,
    job: &ToolJob,
    hypothesis: HypothesisId,
    claim: &Claim,
) -> Result<Found, Failed> {
    let hash = claim_hash(claim).ok_or_else(|| permanent(Cause::Other))?;
    let registration = Registration {
        hypothesis_id: hypothesis,
        claim_hash: hash,
    };
    let independence = independent(engines, job.priority, claim).await?;
    let (answer, data) = sample_frame(engines, job.priority, claim).await?;
    let result = {
        let (verifier, claim, shape) = (
            Arc::clone(&engines.verifier),
            claim.clone(),
            claim.measurement.shape,
        );
        let test = move || run_test(&*verifier, &registration, &claim, &data, shape);
        engines
            .compute(job.priority, test)
            .await?
            .map_err(|error| test_failure(&error))?
    };
    let (log10p_milli, effect_q16, band_milli) = digest(&result);
    let supported = is_supported(claim, &result);
    let measured = query_receipt(&answer.data.result.receipt)?;
    let mut evidence = Evidence {
        log10p_milli,
        effect_q16,
        band_milli,
        supported,
        battery: [BatteryVerdict::NotApplicable; 5],
        card: None,
        receipt: measured.receipt_hash,
    };
    let mut receipts = vec![measured];
    receipts.extend(independence);
    if supported {
        let report = battery(
            engines,
            job.priority,
            &registration,
            claim,
            None,
            &mut receipts,
        )
        .await?;
        evidence.battery = verdicts(&report);
        let rejected = report
            .results
            .iter()
            .find(|line| matches!(line.verdict, Verdict::Reject { .. }));
        evidence.card = rejected.and_then(|line| card(engines, claim, line, None));
        let receipt = stored(
            ReceiptKind::Falsification,
            Some(hypothesis),
            schema::FALSIFICATION_REPORT,
            &report,
        )?;
        evidence.receipt = receipt.receipt_hash;
        receipts.push(receipt);
    }
    let summary = verdict_text(&result, &evidence);
    Ok(Found {
        result: ToolResult::Tested(evidence),
        memo: answer.memo,
        message: Spoken::Tool {
            summary,
            data: None,
        },
        side: Side {
            result: Some((hypothesis, result)),
            receipts,
            ..Side::default()
        },
    })
}

/// ST-21 before the test (P2-H3): the rows that the claim's own SQL measures may not repeat the
/// entities of the ontology, or they are not independent and no p-value of theirs is valid. The
/// receipt of the count, if one was made.
async fn independent(
    engines: &Arc<Engines>,
    priority: Priority,
    claim: &Claim,
) -> Result<Option<StoredReceipt>, Failed> {
    let fingerprint = sealed(engines, claim).await?;
    let (shared, owned) = (Arc::clone(engines), claim.clone());
    let query = engines
        .compute(priority, move || {
            let discovery = &shared.discovery;
            shared.verifier.independence_query(
                &owned,
                &fingerprint,
                discovery.schema(),
                discovery.ontology(),
            )
        })
        .await?
        .map_err(|error| Failed::from(&error))?;
    let Some(query) = query else {
        return Ok(None);
    };
    let answer = engines.fetch(&query.sql, priority).await?;
    let (shared, data) = (Arc::clone(engines), Arc::clone(&answer.data));
    engines
        .compute(priority, move || {
            shared.verifier.check_independence(&data.result)
        })
        .await?
        .map_err(|error| Failed::from(&error))?;
    Ok(Some(query_receipt(&answer.data.result.receipt)?))
}

/// A sample that cannot be read has the wrong columns. One that is too small says so.
fn test_failure(error: &VerifyError) -> Failed {
    match error {
        VerifyError::InsufficientData { found: 0, .. } => permanent(Cause::Columns),
        _ => Failed::from(error),
    }
}

/// CPU-bound. Discovery and the Vault Gate read samples the same way.
pub(crate) fn run_test(
    verifier: &dyn localrsi_types::verify::Verifier,
    registration: &Registration,
    claim: &Claim,
    data: &Fetched,
    shape: SampleShape,
) -> Result<TestResult, VerifyError> {
    let (sample, dropped): (TestSample, u64) = data.frame.sample(shape)?;
    let mut result = verifier.test(registration, claim, &sample)?;
    note_nulls(&mut result, dropped, data.frame.rows as u64);
    Ok(result)
}

/// NUM-07. A sample has no place for the number of dropped rows, so the verifier cannot know it.
fn note_nulls(result: &mut TestResult, dropped: u64, rows: u64) {
    result.nulls_dropped = dropped;
    if dropped * 100 > rows * MANY_NULLS_PERCENT
        && !result.warnings.contains(&TestWarning::ManyNulls)
    {
        result.warnings.push(TestWarning::ManyNulls);
    }
}

/// A candidate: significant on Discovery, in the claimed direction, and large enough (MT-10).
pub(crate) fn is_supported(claim: &Claim, result: &TestResult) -> bool {
    let Some(effect) = &result.effect else {
        return false;
    };
    let value = effect.value.get();
    // An odds ratio has no effect at 1, everything else at 0.
    let signed = if effect.kind == EffectKind::OddsRatio {
        value.ln()
    } else {
        value
    };
    let direction = match claim.direction {
        Direction::Less => signed < 0.0,
        Direction::Greater => signed > 0.0,
        Direction::TwoSided => signed != 0.0,
    };
    let large = match claim.min_effect {
        MinEffect::Absolute { value: least } => signed.abs() >= least.get(),
        MinEffect::Standardized { value: least } => effect
            .standardized
            .is_some_and(|size| size.get().abs() >= least.get()),
        // Without a baseline value, a relative change has no meaning, and direction is all there is.
        MinEffect::Relative { value: least } => effect
            .relative
            .is_none_or(|size| size.get().abs() >= least.get()),
    };
    result.p.p() <= DISCOVERY_ALPHA && direction && large
}

// ------------------------------------------------------------------------ falsifiers

/// Runs the batteries. Every receipt they rest on is stored too.
async fn battery(
    engines: &Arc<Engines>,
    priority: Priority,
    registration: &Registration,
    claim: &Claim,
    proposal: Option<CheckSpec>,
    receipts: &mut Vec<StoredReceipt>,
) -> Result<FalsificationReport, Failed> {
    let plan = {
        let fingerprint = sealed(engines, claim).await?;
        let (shared, claim) = (Arc::clone(engines), claim.clone());
        let plan = move || {
            let (schema, ontology) = (shared.discovery.schema(), shared.discovery.ontology());
            shared.verifier.plan_evidence(
                &claim,
                &fingerprint,
                schema,
                ontology,
                proposal.as_slice(),
            )
        };
        engines
            .compute(priority, plan)
            .await?
            .map_err(|error| Failed::from(&error))?
    };
    // As many at once as the pool can run. The plan of a claim has dozens, and each one that waits in
    // the pool has been analysed already (CP-109). A lost caller drops them all.
    let fetches = plan.queries.into_iter().map(|query| {
        let engines = Arc::clone(engines);
        async move { (query.key, engines.fetch(&query.sql, priority).await) }
    });
    let mut answers = futures_util::stream::iter(fetches).buffered(SQL_PLACES);
    let mut evidence = BTreeMap::new();
    while let Some((key, answer)) = answers.next().await {
        match answer {
            Ok(answer) => {
                receipts.push(query_receipt(&answer.data.result.receipt)?);
                evidence.insert(key, answer.data.result.clone());
            }
            Err(failed) if failed.class == ErrorClass::Transient => return Err(failed),
            // The verifier decides what a missing answer means for its battery.
            Err(_) => {}
        }
    }
    let (verifier, claim, registration) =
        (Arc::clone(&engines.verifier), claim.clone(), *registration);
    let falsify = move || verifier.falsify(&registration, &claim, &evidence);
    engines
        .compute(priority, falsify)
        .await?
        .map_err(|error| Failed::from(&error))
}

pub(crate) fn verdicts(report: &FalsificationReport) -> [BatteryVerdict; 5] {
    FalsifierKind::ALL.map(|kind| {
        let line = report.results.iter().find(|line| line.falsifier == kind);
        match line.map(|line| (&line.verdict, line.applicable)) {
            // A battery without a line did not answer.
            None | Some((Verdict::Unresolved { .. }, _)) => BatteryVerdict::Unresolved,
            Some((Verdict::Reject { check }, _)) => BatteryVerdict::Reject(*check),
            Some((Verdict::Pass, true)) => BatteryVerdict::Pass,
            Some((Verdict::Pass, false)) => BatteryVerdict::NotApplicable,
        }
    })
}

/// A Skeptic's proposal. Only what the battery finds counts (CP-74).
async fn check(
    engines: &Arc<Engines>,
    job: &ToolJob,
    target: HypothesisId,
    spec: CheckSpec,
) -> Result<Found, Failed> {
    let claim = engines
        .store
        .claim(target)
        .await
        .map_err(|error| Failed::from(&error))?;
    let hash = claim_hash(&claim).ok_or_else(|| permanent(Cause::Other))?;
    let registration = Registration {
        hypothesis_id: target,
        claim_hash: hash,
    };
    let mut receipts = Vec::new();
    let report = battery(
        engines,
        job.priority,
        &registration,
        &claim,
        Some(spec.clone()),
        &mut receipts,
    )
    .await?;
    let line = report
        .results
        .iter()
        .find(|line| line.falsifier == spec.falsifier);
    let confirmed = line.and_then(|line| match line.verdict {
        Verdict::Reject { check } => Some(check),
        _ => None,
    });
    let card = line
        .filter(|_| confirmed.is_some())
        .and_then(|line| card(engines, &claim, line, Some(&spec)));
    let receipt = stored(
        ReceiptKind::Falsification,
        Some(target),
        schema::FALSIFICATION_REPORT,
        &report,
    )?;
    let hash = receipt.receipt_hash;
    receipts.push(receipt);
    let name = falsifier_name(spec.falsifier);
    let summary = match line.map(|line| &line.verdict) {
        Some(Verdict::Reject { .. }) => format!("The check {name} refutes the claim."),
        Some(Verdict::Pass) if line.is_some_and(|line| !line.applicable) => {
            format!("The check {name} does not apply here.")
        }
        Some(Verdict::Pass) => format!("The claim passes the check {name}."),
        _ => format!("The data cannot answer the check {name}."),
    };
    Ok(Found {
        result: ToolResult::Checked {
            confirmed,
            card,
            receipt: hash,
        },
        memo: false,
        message: Spoken::Tool {
            summary,
            data: None,
        },
        side: Side {
            receipts,
            ..Side::default()
        },
    })
}

/// The fact that other agents should know (section 5.1). `None` for what concerns this claim only.
fn card(
    engines: &Engines,
    claim: &Claim,
    line: &FalsifierResult,
    spec: Option<&CheckSpec>,
) -> Option<CardFact> {
    let Verdict::Reject { check } = line.verdict else {
        return None;
    };
    let space = &engines.header.space;
    let known = |name: &str| Some(space.intern(name)).filter(|index| *index != UNNAMED);
    let table = known(&claim.lineage.entity.to_string())?;
    match line.falsifier {
        FalsifierKind::EtlOutage => {
            let ratio = line.metrics.get("row_count_ratio").map(|ratio| ratio.get());
            Some(CardFact::EtlOutage {
                table,
                check,
                window: spec.and_then(|spec| spec.window).or(claim.lineage.window),
                ratio_milli: ratio
                    .filter(|ratio| (0.0..1_000.0).contains(ratio))
                    .map(|ratio| (ratio * 1_000.0) as u32),
            })
        }
        FalsifierKind::SimpsonParadox => Some(CardFact::Confounder {
            table,
            measure: known(&claim.lineage.measure)?,
            stratum: spec
                .and_then(|spec| spec.strata.first())
                .and_then(|name| known(name)),
            reversed: check == CheckId::SignReversal,
        }),
        FalsifierKind::Leakage => {
            let column = known(claim.lineage.features.first()?)?;
            Some(CardFact::LeakyColumn {
                table,
                column,
                check,
            })
        }
        FalsifierKind::NaiveBaseline | FalsifierKind::Fragility => None,
    }
}

// ------------------------------------------------------------------------ texts and receipts

/// All numbers come from the result, so there is nothing to check for grounding.
fn verdict_text(result: &TestResult, evidence: &Evidence) -> String {
    let effect = result
        .effect
        .as_ref()
        .map_or("undefined".to_owned(), |effect| {
            format!(
                "{:.4e} (95% interval {:.4e} to {:.4e})",
                effect.value.get(),
                effect.ci95_low.get(),
                effect.ci95_high.get()
            )
        });
    let mut text = format!(
        "Test {}: n = {}, log10(p) = {:.2}, effect = {effect}.",
        localrsi_types::swarm::method_tag(&result.test),
        result.n,
        result.p.log10_p(),
    );
    if result.nulls_dropped > 0 {
        text.push_str(&format!(
            " {} rows with null were left out.",
            result.nulls_dropped
        ));
    }
    if !evidence.supported {
        text.push_str(" Not supported: p above 0.05, the wrong direction, or too small an effect.");
        return text;
    }
    text.push_str(" Supported.");
    let named = |kind: fn(&BatteryVerdict) -> bool| {
        let lines = FalsifierKind::ALL
            .iter()
            .zip(&evidence.battery)
            .filter(|(_, line)| kind(line));
        lines
            .map(|(falsifier, _)| falsifier_name(*falsifier))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let refuted = named(|line| matches!(line, BatteryVerdict::Reject(_)));
    let open = named(|line| matches!(line, BatteryVerdict::Unresolved));
    match (refuted.is_empty(), open.is_empty()) {
        (false, _) => text.push_str(&format!(" Refuted by: {refuted}.")),
        (true, false) => text.push_str(&format!(" The data cannot answer: {open}.")),
        (true, true) => text.push_str(" It passed the automatic checks and goes to the Skeptics."),
    }
    text
}

fn query_receipt(receipt: &QueryReceipt) -> Result<StoredReceipt, Failed> {
    stored(
        ReceiptKind::Query,
        None,
        schema::QUERY_RECEIPT,
        &steady(receipt),
    )
}

pub(crate) fn stored<T: Serialize>(
    kind: ReceiptKind,
    subject: Option<HypothesisId>,
    schema_version: u32,
    body: &T,
) -> Result<StoredReceipt, Failed> {
    let failed = |error: &StoreError| Failed::from(error);
    let receipt_hash = receipt_hash(body).map_err(|error| failed(&error))?;
    let body_json = serde_json::to_string(body).map_err(|error| failed(&error.into()))?;
    Ok(StoredReceipt {
        receipt_hash,
        kind,
        subject,
        schema_version,
        body_json,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::{runtime::engine::TOOL_PLACES, sim::live};

    /// Gives every task that can go on the time to do so.
    async fn settle(what: impl Fn() -> bool) {
        for _ in 0..2_000 {
            if what() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        // Whoever has no place must not go on, however long it takes.
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert!(what());
    }

    /// `11f`, B4: hundreds of agents wait for a query. Eight of them have begun. The others have
    /// their job, and nothing has been read, analysed or queued for them (CP-109).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cp_109_an_agent_that_waits_has_only_its_job() {
        const AGENTS: usize = 200;
        let (_site, engines, data) = live::engines().await;
        let mut places = Vec::new();
        for _ in 0..SQL_PLACES {
            places.push(engines.shared.sql.enter(Priority::Usual).await);
        }
        let jobs = (0..AGENTS).map(|agent| {
            let text = format!(
                r#"{{"action":"query","sql":"SELECT m000_1 FROM t000 LIMIT {}"}}"#,
                agent + 1
            );
            let output = Spoken::Assistant { text }.pack().unwrap();
            engines.keep_warm(&output);
            ToolJob {
                key: TurnKey {
                    slot: agent as u32,
                    generation: 0,
                    turn: 0,
                },
                tool: Tool::Query { claim: false },
                output: output.hash,
                archetype: Archetype::HypothesisScout,
                priority: Priority::Usual,
            }
        });
        let tools: Vec<_> = jobs
            .map(|job| {
                let engines = Arc::clone(&engines);
                tokio::spawn(async move {
                    run(&engines, &job, &CancellationToken::new()).await;
                })
            })
            .collect();
        let begun = (TOOL_PLACES as u32, (AGENTS - TOOL_PLACES) as u32);
        settle(|| {
            engines.shared.tools.load() == begun
                && engines.shared.sql.load() == (SQL_PLACES as u32, TOOL_PLACES as u32)
        })
        .await;
        assert_eq!(data.queries.load(Ordering::Relaxed), 0);
        drop(places);
        for tool in tools {
            tool.await.unwrap();
        }
        assert_eq!(data.queries.load(Ordering::Relaxed), AGENTS as u32);
        assert_eq!(engines.shared.tools.load(), (0, 0));
        assert_eq!(engines.shared.sql.load(), (0, 0));
    }

    /// The plan of a claim has more queries than run at once. The others are not even analysed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cp_109_a_battery_asks_for_as_many_queries_as_can_run() {
        let (_site, engines, data) = live::engines().await;
        let claim = live::a_claim(&engines);
        let registration = Registration {
            hypothesis_id: HypothesisId::derive(&[b"battery"]),
            claim_hash: claim_hash(&claim).unwrap(),
        };
        let mut places = Vec::new();
        for _ in 0..SQL_PLACES {
            places.push(engines.shared.sql.enter(Priority::Usual).await);
        }
        let battery = {
            let engines = Arc::clone(&engines);
            tokio::spawn(async move {
                let mut receipts = Vec::new();
                let found = battery(
                    &engines,
                    Priority::Usual,
                    &registration,
                    &claim,
                    None,
                    &mut receipts,
                );
                found.await.is_ok()
            })
        };
        settle(|| engines.shared.sql.load() == (SQL_PLACES as u32, SQL_PLACES as u32)).await;
        assert_eq!(data.queries.load(Ordering::Relaxed), 0);
        drop(places);
        assert!(battery.await.unwrap());
        // The fake verifier asks one question for each falsifier.
        let asked = data.queries.load(Ordering::Relaxed) as usize;
        assert_eq!(asked, FalsifierKind::ALL.len());
        assert!(asked > SQL_PLACES);
    }
}
