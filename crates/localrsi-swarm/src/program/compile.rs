//! From a certified finding to a program, and between a program and its file.

use std::collections::BTreeSet;

use localrsi_types::{
    data::{DiscoveryHandle, LogicalType, QueryResult, SqlRequest, TableRef, VisibleTable},
    error::{ProgramError, SwarmError},
    num::{FiniteF64, UnitF64},
    program::{
        CompareOp, Comparison, CompiledProgram, DriftGuard, InputColumn, NodeOp, PredictionSpec,
        ProgramBody, ProgramInput, ProgramNode,
    },
    schema,
    swarm::{HypothesisCandidate, RunReceipt},
    verify::{Direction, Effect, EffectKind, MinEffect, VaultCertificate, VaultVerdict},
};
use serde_json::Value;

use super::{
    graph::{self, invalid},
    run::{LIMITS, shares},
};
use crate::{
    frame::Frame,
    report,
    runtime::{engine::discovery_only, turn::claim_hash},
    sql,
    store::{access::receipt_hash, sqlite::backend},
};

/// Stands for the type of a column until `complete_program` has looked it up. The certificate and
/// the receipt carry no types.
const UNRECORDED: &str = "unrecorded";
/// Fewer rows have no deciles worth comparing.
const GUARDED_ROWS: usize = 100;
/// `DriftGuard::max_psi` by default.
const MAX_PSI: f64 = 0.2;
const MAX_FILE_BYTES: usize = 1 << 20;

pub(super) fn is_unrecorded(kind: &LogicalType) -> bool {
    matches!(kind, LogicalType::Other { name } if name == UNRECORDED)
}

/// The three documents must belong together, and the certificate must say `Certified` (FR-085).
/// The result depends on them alone.
pub(crate) fn compile(
    candidate: &HypothesisCandidate,
    certificate: &VaultCertificate,
    receipt: &RunReceipt,
) -> Result<CompiledProgram, ProgramError> {
    let mismatch = |_| ProgramError::HashMismatch;
    let certificate_hash = receipt_hash(certificate).map_err(mismatch)?;
    let same_run = candidate.run_id == certificate.run_id && certificate.run_id == receipt.run_id;
    let listed = receipt.freeze_hash == Some(certificate.freeze_hash)
        && receipt.certified.contains(&certificate_hash);
    if certificate.verdict != VaultVerdict::Certified || !same_run || !listed {
        return Err(ProgramError::NotCertified);
    }
    // Without a code it was never frozen.
    let finding = candidate
        .finding
        .clone()
        .ok_or(ProgramError::NotCertified)?;
    let claim = &candidate.claim;
    let sound = candidate.hypothesis_id == certificate.hypothesis_id
        && claim_hash(claim) == Some(certificate.claim_hash)
        && report::hash_of(receipt).map_err(mismatch)? == receipt.receipt_hash;
    if !sound {
        return Err(ProgramError::HashMismatch);
    }

    let node = |id: &str, op| ProgramNode {
        id: id.to_owned(),
        op,
    };
    let mut nodes = vec![node(
        "measure",
        NodeOp::Sql {
            query: claim.measurement.sql.clone(),
        },
    )];
    let mut last = "measure";
    if let Some(spec) = &claim.measurement.transform {
        nodes.push(node(
            "features",
            NodeOp::Transform {
                input: last.to_owned(),
                spec: spec.clone(),
            },
        ));
        last = "features";
    }
    nodes.push(node(
        "test",
        NodeOp::Stat {
            input: last.to_owned(),
            shape: claim.measurement.shape,
            test: claim.test,
            direction: claim.direction,
        },
    ));
    let action = format!("alert_{}", finding.to_lowercase().replace('-', "_"));
    nodes.push(node(
        "alert",
        NodeOp::Rule {
            input: "test".to_owned(),
            all: conditions(candidate, certificate),
            action,
        },
    ));

    let lineage = &claim.lineage;
    let names = lineage
        .entity_key
        .iter()
        .chain([&lineage.measure])
        .chain(&lineage.features)
        .chain(&lineage.event_time);
    let names: BTreeSet<&String> = names.filter(|name| !name.is_empty()).collect();
    let unrecorded = |name: &&String| InputColumn {
        name: (*name).clone(),
        logical_type: LogicalType::Other {
            name: UNRECORDED.to_owned(),
        },
    };
    let body = ProgramBody {
        inputs: vec![ProgramInput {
            table: lineage.entity.clone(),
            columns: names.iter().map(unrecorded).collect(),
        }],
        nodes,
        drift: Vec::new(),
        prediction: None,
    };
    Ok(CompiledProgram {
        schema_version: schema::COMPILED_PROGRAM,
        program_id: graph::program_id(candidate.hypothesis_id, &body)
            .map_err(|_| ProgramError::HashMismatch)?,
        finding,
        hypothesis_id: candidate.hypothesis_id,
        source_receipt: receipt.receipt_hash,
        certificate: certificate_hash,
        body,
    })
}

/// The finding still holds: same direction, at least the certified claim's smallest effect, and
/// significant for a test that is planned and runs once.
fn conditions(candidate: &HypothesisCandidate, certificate: &VaultCertificate) -> Vec<Comparison> {
    let compare = |field: &str, op, value: f64| {
        FiniteF64::new(value).ok().map(|value| Comparison {
            field: field.to_owned(),
            op,
            value,
        })
    };
    let effect = certificate
        .vault
        .as_ref()
        .and_then(|vault| vault.effect.as_ref());
    let bound = effect.and_then(|effect| {
        let (op, value) = bound(
            effect,
            candidate.claim.direction,
            &candidate.claim.min_effect,
        );
        compare("effect", op, value)
    });
    bound
        .into_iter()
        .chain(compare("p_value", CompareOp::Le, certificate.alpha.get()))
        .collect()
}

/// The smallest effect that counts, in the unit of the effect. A relative or standardized minimum
/// is converted with the baseline or the deviation the Vault showed.
pub(super) fn bound(effect: &Effect, direction: Direction, least: &MinEffect) -> (CompareOp, f64) {
    let value = effect.value.get();
    let ratio = effect.kind == EffectKind::OddsRatio;
    let unit = |size: Option<FiniteF64>| size.map_or(0.0, |size| (value / size.get()).abs());
    let least = match least {
        MinEffect::Absolute { value } => value.get(),
        MinEffect::Relative { value } => value.get() * unit(effect.relative),
        MinEffect::Standardized { value } => value.get() * unit(effect.standardized),
    };
    let least = if least.is_finite() { least.abs() } else { 0.0 };
    let rises = match direction {
        Direction::Greater => true,
        Direction::Less => false,
        Direction::TwoSided => value > if ratio { 1.0 } else { 0.0 },
    };
    let signed = if rises { least } else { -least };
    // An odds ratio has no effect at 1, and its size is that of its logarithm.
    let edge = if ratio { signed.exp() } else { signed };
    let op = match (rises, least > 0.0) {
        (true, true) => CompareOp::Ge,
        (true, false) => CompareOp::Gt,
        (false, true) => CompareOp::Le,
        (false, false) => CompareOp::Lt,
    };
    // `-0.0` and `0.0` compare the same and hash differently.
    (op, if edge == 0.0 { 0.0 } else { edge })
}

/// Adds what the certificate cannot tell: the types of the input columns, a drift guard on the
/// Discovery deciles of every numeric column with at least 100 rows (FR-087), and what to predict.
/// The identity of the program changes with its body.
///
/// Until this has run, a changed column type goes unnoticed; a missing column does not.
pub async fn complete_program(
    program: &CompiledProgram,
    discovery: &DiscoveryHandle,
    prediction: Option<PredictionSpec>,
) -> Result<CompiledProgram, SwarmError> {
    complete(program, discovery, prediction, Frame::read).await
}

pub(crate) async fn complete(
    program: &CompiledProgram,
    discovery: &DiscoveryHandle,
    prediction: Option<PredictionSpec>,
    read: fn(&QueryResult) -> Frame,
) -> Result<CompiledProgram, SwarmError> {
    graph::check(program)?;
    let mut body = program.body.clone();
    let queries = body.nodes.iter().filter_map(|node| match &node.op {
        NodeOp::Sql { query } => Some((node.id.clone(), query.clone())),
        _ => None,
    });
    let queries: Vec<_> = queries.collect();
    let mut words = BTreeSet::new();
    for (_, query) in &queries {
        words.extend(sql::words(query.get()).map_err(localrsi_types::error::DataError::Guard)?);
    }
    body.inputs = inputs(&body.inputs, &discovery.schema().tables, &words)?;
    body.drift.clear();
    for (node, sql) in queries {
        let result = discovery
            .query(&SqlRequest {
                sql,
                limits: LIMITS,
            })
            .await
            .and_then(discovery_only)?;
        let guards = tokio::task::spawn_blocking(move || guards(&node, &read(&result)));
        body.drift.extend(guards.await.map_err(backend)?);
    }
    if prediction.is_some() {
        body.prediction = prediction;
    }
    graph::check_body(&body)?;
    let program_id = graph::program_id(program.hypothesis_id, &body)?;
    Ok(CompiledProgram {
        program_id,
        body,
        ..program.clone()
    })
}

/// The recorded columns, and every column of a table in the queries whose name occurs in them.
fn inputs(
    known: &[ProgramInput],
    tables: &[VisibleTable],
    words: &BTreeSet<String>,
) -> Result<Vec<ProgramInput>, SwarmError> {
    let mut found = Vec::new();
    for table in tables {
        let before = known.iter().find(|input| input.table == table.table);
        if before.is_none() && !words.contains(&table.table.name) {
            continue;
        }
        let expected = |name: &str| {
            before.is_some_and(|input| input.columns.iter().any(|column| column.name == name))
        };
        let read = table
            .columns
            .iter()
            .filter(|column| expected(&column.name) || words.contains(&column.name));
        let columns: Vec<InputColumn> = read
            .map(|column| InputColumn {
                name: column.name.clone(),
                logical_type: column.logical_type.clone(),
            })
            .collect();
        if !columns.is_empty() {
            found.push(ProgramInput {
                table: table.table.clone(),
                columns,
            });
        }
    }
    let has = |table: &TableRef, name: &str| {
        found.iter().any(|input: &ProgramInput| {
            input.table == *table && input.columns.iter().any(|column| column.name == name)
        })
    };
    for input in known {
        if let Some(lost) = input
            .columns
            .iter()
            .find(|column| !has(&input.table, &column.name))
        {
            return Err(invalid(format!(
                "this source has no column `{}.{}`",
                input.table, lost.name
            )));
        }
    }
    found.sort_by(|a, b| a.table.cmp(&b.table));
    Ok(found)
}

fn guards(node: &str, frame: &Frame) -> Vec<DriftGuard> {
    let guard = |column: &String| {
        let mut values = frame
            .numbers(column)
            .filter(|values| values.len() >= GUARDED_ROWS)?;
        values.sort_by(f64::total_cmp);
        let mut edges: Vec<f64> = (1..10)
            .map(|tenth| values[(tenth * values.len()).div_ceil(10) - 1])
            .collect();
        edges.dedup();
        let reference = shares(&edges, &values)?;
        Some(DriftGuard {
            node: node.to_owned(),
            column: column.clone(),
            edges: edges
                .into_iter()
                .map(FiniteF64::new)
                .collect::<Result<_, _>>()
                .ok()?,
            reference: reference
                .into_iter()
                .map(UnitF64::new)
                .collect::<Result<_, _>>()
                .ok()?,
            max_psi: FiniteF64::new(MAX_PSI).ok()?,
        })
    };
    frame.names.iter().filter_map(guard).collect()
}

// ------------------------------------------------------------------------ files

/// Fields in the order of their declaration, so equal programs have equal files (FR-085).
pub fn program_to_yaml(program: &CompiledProgram) -> Result<String, SwarmError> {
    Ok(serde_saphyr::to_string(program).map_err(backend)?)
}

/// Checks version, hash, graph and field names. An unknown field is an error at every level.
pub fn program_from_yaml(text: &str) -> Result<CompiledProgram, SwarmError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(invalid(format!(
            "a program file has at most {MAX_FILE_BYTES} bytes"
        )));
    }
    let program: CompiledProgram =
        serde_saphyr::from_str(text).map_err(|error| invalid(format!("not a program: {error}")))?;
    let given: Value = serde_saphyr::from_str(text).map_err(backend)?;
    let read = serde_json::to_value(&program).map_err(backend)?;
    // Serde ignores unknown fields next to a flattened enum, which is what a node is.
    if let Some(name) = unknown(&given, &read) {
        return Err(invalid(format!("unknown field `{name}`")));
    }
    graph::check(&program)?;
    Ok(program)
}

/// The first key that has no place in what was read.
fn unknown(given: &Value, read: &Value) -> Option<String> {
    match (given, read) {
        (Value::Object(given), Value::Object(read)) => {
            given.iter().find_map(|(name, value)| match read.get(name) {
                Some(known) => unknown(value, known),
                None => Some(name.clone()),
            })
        }
        (Value::Array(given), Value::Array(read)) => given
            .iter()
            .zip(read)
            .find_map(|(value, known)| unknown(value, known)),
        _ => None,
    }
}
