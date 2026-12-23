//! What a Skeptic is told about a claim (spec `08`, section 6.2).
//!
//! The Scout's words stay behind: its transcript, its statement, its SQL comments and aliases,
//! the source of its transform, and who it is. [`SkepticBrief::new`] cannot leak them, because
//! none of its parameters holds them.

use std::collections::BTreeSet;

use localrsi_types::{
    data::{Cardinality, OntologyGraph, QueryFingerprint, TableRef, VisibleSchema, VisibleTable},
    error::{SwarmError, VerifyError},
    num::PValue,
    sandbox::{TransformColumn, TransformSpec},
    verify::{
        CheckId, ClaimLineage, Direction, Effect, FalsificationReport, FalsifierKind, MinEffect,
        StatTest, TestResult, TestWarning, Verdict,
    },
};
use serde::Serialize;

use crate::search::blackboard::DiscoveryWitness;

const SCHEMA_VERSION: u32 = 1;
/// Characters of a string literal that a Skeptic sees.
const LITERAL_CHARS: usize = 64;
/// Tables shown. Those of the claim come first.
const TABLES: usize = 8;
/// Columns shown per table. Those the claim names come first.
const COLUMNS: usize = 32;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct SkepticBrief {
    schema_version: u32,
    /// Built from a template over the typed fields.
    claim: String,
    /// Aliases are neutral and comments are gone.
    sql: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    transform: Option<TransformView>,
    discovery: DiscoverySummary,
    battery: [BatteryLine; 5],
    neighborhood: Vec<VisibleTable>,
    relations: Vec<RelationView>,
    focus: [FalsifierKind; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct TransformView {
    inputs: Vec<TransformColumn>,
    outputs: Vec<TransformColumn>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct DiscoverySummary {
    n: u64,
    nulls_dropped: u64,
    p: PValue,
    effect: Option<Effect>,
    warnings: Vec<TestWarning>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
struct BatteryLine {
    falsifier: FalsifierKind,
    applicable: bool,
    verdict: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    check: Option<CheckId>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct RelationView {
    from: TableRef,
    from_columns: Vec<String>,
    to: TableRef,
    to_columns: Vec<String>,
    cardinality: Cardinality,
}

impl SkepticBrief {
    /// The witness proves that no Vault result exists yet.
    #[expect(
        clippy::too_many_arguments,
        reason = "every input is a typed field; a struct would hide what a Skeptic is told"
    )]
    pub(crate) fn new(
        _: &DiscoveryWitness<'_>,
        lineage: &ClaimLineage,
        test: &StatTest,
        direction: Direction,
        min_effect: &MinEffect,
        fingerprint: &QueryFingerprint,
        transform: Option<&TransformSpec>,
        result: &TestResult,
        report: &FalsificationReport,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
        focus: [FalsifierKind; 2],
    ) -> Result<Self, SwarmError> {
        let mut battery = [BatteryLine {
            falsifier: FalsifierKind::EtlOutage,
            applicable: false,
            verdict: "not_run",
            check: None,
        }; 5];
        for (line, kind) in battery.iter_mut().zip(FalsifierKind::ALL) {
            let found = report
                .results
                .iter()
                .find(|result| result.falsifier == kind);
            let found = found.ok_or_else(|| VerifyError::MissingEvidence {
                key: format!("{kind:?}"),
            })?;
            let (verdict, check) = match &found.verdict {
                _ if !found.applicable => ("not_applicable", None),
                Verdict::Pass => ("pass", None),
                Verdict::Reject { check } => ("reject", Some(*check)),
                // The reason is left out. It may quote a value of the data.
                Verdict::Unresolved { .. } => ("unresolved", None),
            };
            *line = BatteryLine {
                falsifier: kind,
                applicable: found.applicable,
                verdict,
                check,
            };
        }

        let tables = around(lineage, fingerprint, ontology);
        let shown = |table: &TableRef| tables.contains(&table);
        let relations = ontology
            .relations
            .iter()
            .filter(|relation| shown(&relation.from) && shown(&relation.to));
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            claim: template(lineage, test, direction, min_effect),
            sql: shorten_literals(fingerprint.canonical_sql.get()),
            transform: transform.map(|transform| TransformView {
                inputs: transform.inputs.clone(),
                outputs: transform.outputs.clone(),
            }),
            discovery: DiscoverySummary {
                n: result.n,
                nulls_dropped: result.nulls_dropped,
                p: result.p,
                effect: result.effect,
                warnings: result.warnings.clone(),
            },
            battery,
            neighborhood: tables
                .iter()
                .filter_map(|table| schema.tables.iter().find(|entry| entry.table == **table))
                .map(|table| trimmed(table, lineage))
                .collect(),
            relations: relations
                .map(|relation| RelationView {
                    from: relation.from.clone(),
                    from_columns: relation.from_columns.clone(),
                    to: relation.to.clone(),
                    to_columns: relation.to_columns.clone(),
                    cardinality: relation.cardinality,
                })
                .collect(),
            focus,
        })
    }

    /// Text of the data block.
    pub(crate) fn render(&self) -> Result<String, SwarmError> {
        serde_json::to_string_pretty(self)
            .map_err(|error| localrsi_types::error::StoreError::from(error).into())
    }
}

/// Tables of the claim, then those one relation away, each group sorted.
fn around<'a>(
    lineage: &'a ClaimLineage,
    fingerprint: &'a QueryFingerprint,
    ontology: &'a OntologyGraph,
) -> Vec<&'a TableRef> {
    let mut own: BTreeSet<&TableRef> = fingerprint.tables.iter().collect();
    own.insert(&lineage.entity);
    let mut near = BTreeSet::new();
    for relation in &ontology.relations {
        for (one, other) in [
            (&relation.from, &relation.to),
            (&relation.to, &relation.from),
        ] {
            if own.contains(one) && !own.contains(other) {
                near.insert(other);
            }
        }
    }
    own.into_iter().chain(near).take(TABLES).collect()
}

fn trimmed(table: &VisibleTable, lineage: &ClaimLineage) -> VisibleTable {
    let mut table = table.clone();
    if table.columns.len() > COLUMNS {
        let named = |name: &String| {
            lineage.measure == *name
                || lineage.features.contains(name)
                || lineage.entity_key.contains(name)
                || lineage.event_time.as_ref() == Some(name)
        };
        // Stable, so the columns keep their order inside both groups.
        table.columns.sort_by_key(|column| !named(&column.name));
        table.columns.truncate(COLUMNS);
    }
    table
}

pub(crate) fn template(
    lineage: &ClaimLineage,
    test: &StatTest,
    direction: Direction,
    min_effect: &MinEffect,
) -> String {
    let method = localrsi_types::swarm::method_tag(test);
    let direction = match direction {
        Direction::Less => "negative",
        Direction::Greater => "positive",
        Direction::TwoSided => "non-zero",
    };
    let (size, unit) = match min_effect {
        MinEffect::Relative { value } => (value, " of the baseline value"),
        MinEffect::Standardized { value } => (value, " standard deviations"),
        MinEffect::Absolute { value } => (value, " in the unit of the test"),
    };
    let key = match &lineage.entity_key[..] {
        [] => String::new(),
        key => format!(" (key {})", key.join(", ")),
    };
    let mut text = format!(
        "In table {}{key}, `{}` has a {direction} effect by {method}",
        lineage.entity, lineage.measure
    );
    if !lineage.features.is_empty() {
        text.push_str(" against ");
        text.push_str(&lineage.features.join(", "));
    }
    text.push_str(&format!(", of at least {}{unit}", size.get()));
    if let Some(column) = &lineage.event_time {
        text.push_str(&format!(". Event time: {column}"));
    }
    if let Some((from, until)) = lineage.window {
        text.push_str(&format!(". Window: [{}, {}) ms", from.0, until.0));
    }
    text.push('.');
    text
}

/// Cuts string literals of canonical SQL. This only shortens what is shown. The text is never
/// parsed again or run.
fn shorten_literals(sql: &str) -> String {
    let mut out = String::with_capacity(sql.len());
    let mut chars = sql.chars().peekable();
    // The open quote and the characters since then.
    let mut open: Option<(char, usize)> = None;
    while let Some(next) = chars.next() {
        let Some((quote, seen)) = open else {
            if matches!(next, '\'' | '"') {
                open = Some((next, 0));
            }
            out.push(next);
            continue;
        };
        let doubled = next == quote && chars.next_if_eq(&quote).is_some();
        if next == quote && !doubled {
            if quote == '\'' && seen > LITERAL_CHARS {
                out.push('…');
            }
            out.push(next);
            open = None;
            continue;
        }
        if quote == '"' || seen < LITERAL_CHARS {
            out.push(next);
            if doubled {
                out.push(next);
            }
        }
        open = Some((quote, seen + 1));
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;

    use localrsi_types::{
        data::{Inference, LogicalType, OntologyRelation, SqlDialect, VisibleColumn},
        id::{ContentHash, HypothesisId},
        num::{FiniteF64, UnitF64},
        redact::Redacted,
        verify::{Claim, EffectKind, FalsifierResult, Measurement, SampleShape},
    };
    use proptest::prelude::*;

    use super::*;
    use crate::core::state::{SwarmState, tests::header};

    fn number(value: f64) -> FiniteF64 {
        FiniteF64::new(value).unwrap()
    }

    pub(crate) fn redacted(text: &str) -> Redacted<String> {
        serde_json::from_value(serde_json::Value::String(text.to_owned())).unwrap()
    }

    pub(crate) fn table(name: &str) -> TableRef {
        TableRef {
            schema: None,
            name: name.to_owned(),
        }
    }

    pub(crate) fn schema(names: &[&str], columns: usize) -> VisibleSchema {
        VisibleSchema {
            dialect: SqlDialect::DataFusion,
            tables: names
                .iter()
                .map(|name| VisibleTable {
                    table: table(name),
                    columns: (0..columns)
                        .map(|at| VisibleColumn {
                            name: format!("m{at}"),
                            logical_type: LogicalType::Float,
                            nullable: true,
                            null_fraction: None,
                            distinct_estimate: None,
                        })
                        .collect(),
                    primary_key: vec!["m0".to_owned()],
                    discovery_rows: 100,
                })
                .collect(),
        }
    }

    pub(crate) fn ontology(pairs: &[(&str, &str)]) -> OntologyGraph {
        OntologyGraph {
            schema_version: 1,
            catalog_fingerprint: ContentHash([0; 32]),
            entities: vec![],
            relations: pairs
                .iter()
                .map(|(from, to)| OntologyRelation {
                    from: table(from),
                    from_columns: vec!["m1".to_owned()],
                    to: table(to),
                    to_columns: vec!["m0".to_owned()],
                    cardinality: Cardinality::ManyToOne,
                    inference: Inference {
                        confidence: UnitF64::new(1.0).unwrap(),
                        declared: true,
                        evidence: vec![],
                    },
                })
                .collect(),
            measures: vec![],
        }
    }

    pub(crate) fn fingerprint(sql: &str, tables: &[&str]) -> QueryFingerprint {
        QueryFingerprint {
            schema_version: 1,
            sealed_hash: ContentHash([1; 32]),
            memo_key: ContentHash([2; 32]),
            tables: tables.iter().map(|name| table(name)).collect(),
            canonical_sql: redacted(sql),
            predicate_shape: 1,
            grouping: 2,
            sketch: 3,
            complexity: 1,
            roles: Default::default(),
            parts: None,
        }
    }

    pub(crate) fn result(log10_p: f64, effect: f64) -> TestResult {
        TestResult {
            test: StatTest::WelchT,
            direction: Direction::Greater,
            n: 200,
            nulls_dropped: 3,
            statistic: number(4.0),
            df: Some(number(180.0)),
            p: PValue::from_log10(log10_p).unwrap(),
            effect: Some(Effect {
                kind: EffectKind::MeanDifference,
                value: number(effect),
                ci95_low: number(effect - 0.1),
                ci95_high: number(effect + 0.1),
                relative: None,
                standardized: Some(number(effect)),
            }),
            warnings: vec![],
            input_hash: ContentHash([3; 32]),
        }
    }

    pub(crate) fn report(hypothesis: HypothesisId, claim: ContentHash) -> FalsificationReport {
        FalsificationReport {
            schema_version: 1,
            hypothesis_id: hypothesis,
            claim_hash: claim,
            results: FalsifierKind::ALL
                .into_iter()
                .map(|falsifier| FalsifierResult {
                    falsifier,
                    applicable: falsifier != FalsifierKind::NaiveBaseline,
                    verdict: Verdict::Pass,
                    metrics: BTreeMap::new(),
                    explanation: Redacted::literal("passed"),
                    query_receipts: vec![],
                })
                .collect(),
            survived: true,
        }
    }

    pub(crate) fn claim(statement: &str, entity: &str, transform: Option<TransformSpec>) -> Claim {
        Claim {
            statement: redacted(statement),
            lineage: ClaimLineage {
                entity: table(entity),
                entity_key: vec!["m0".to_owned()],
                measure: "m2".to_owned(),
                features: vec!["m3".to_owned()],
                event_time: None,
                window: None,
            },
            measurement: Measurement {
                sql: redacted("SELECT 1"),
                transform,
                shape: SampleShape::GroupedMoments,
            },
            test: StatTest::WelchT,
            direction: Direction::Greater,
            min_effect: MinEffect::Relative {
                value: number(0.01),
            },
        }
    }

    fn brief(claim: &Claim, author: u8) -> String {
        let state = SwarmState::new(header(1, 8, 2, 4, 2), 0);
        SkepticBrief::new(
            &state.witness(),
            &claim.lineage,
            &claim.test,
            claim.direction,
            &claim.min_effect,
            &fingerprint(
                "SELECT t1.m2 FROM orders AS t1 WHERE t1.m3 = 'paid'",
                &["orders"],
            ),
            claim.measurement.transform.as_ref(),
            &result(-9.0, 0.4),
            // The ID and hash depend on the author's words. They are not shown.
            &report(HypothesisId([author; 16]), ContentHash([author; 32])),
            &schema(&["customers", "orders", "regions", "stores"], 40),
            &ontology(&[("orders", "customers"), ("customers", "regions")]),
            [FalsifierKind::EtlOutage, FalsifierKind::Leakage],
        )
        .unwrap()
        .render()
        .unwrap()
    }

    fn transform(source: &str) -> TransformSpec {
        let column = |name: &str| TransformColumn {
            name: name.to_owned(),
            logical_type: LogicalType::Float,
            nullable: false,
        };
        TransformSpec {
            schema_version: 1,
            source: redacted(source),
            code_hash: ContentHash::of_parts("localrsi.transform.v1", &[source.as_bytes()]),
            engine: "monty=1.5.0".to_owned(),
            inputs: vec![column("value")],
            outputs: vec![column("value")],
        }
    }

    proptest! {
        /// CP-80: everything a Scout can phrase freely varies, and the brief does not.
        #[test]
        fn skeptic_noninterference(
            words in "\\PC{1,80}", source in "\\PC{1,80}", author in 1u8..,
        ) {
            let one = brief(&claim("plain", "orders", Some(transform("def transform(c): return c"))), 0);
            let statement = format!("MARK {words}");
            let other = brief(&claim(&statement, "orders", Some(transform(&source))), author);
            prop_assert_eq!(&one, &other);
        }

        #[test]
        fn literals_are_cut_and_quotes_stay_balanced(text in "[a-z']{0,200}") {
            let sql = format!("SELECT \"a'b\" FROM t WHERE c = '{}' AND d = 1", text.replace('\'', "''"));
            let short = shorten_literals(&sql);
            prop_assert!(short.starts_with("SELECT \"a'b\" FROM t WHERE c = '"));
            prop_assert!(short.ends_with("' AND d = 1"));
            prop_assert_eq!(short.matches('\'').count() % 2, 1);
            if text.chars().count() <= LITERAL_CHARS {
                prop_assert_eq!(short, sql);
            } else {
                prop_assert!(short.chars().count() <= 48 + 2 * LITERAL_CHARS);
            }
        }
    }

    #[test]
    fn a_brief_shows_the_tables_around_the_claim() {
        let text = brief(&claim("x", "orders", None), 0);
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let tables = value["neighborhood"].as_array().unwrap();
        let names: Vec<_> = tables
            .iter()
            .map(|table| table["table"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            ["orders", "customers"],
            "own tables, then one relation away"
        );
        assert_eq!(tables[0]["columns"].as_array().unwrap().len(), COLUMNS);
        assert_eq!(
            tables[0]["columns"][1]["name"], "m2",
            "named columns come first"
        );
        assert_eq!(value["relations"].as_array().unwrap().len(), 1);
        assert_eq!(value["battery"][3]["verdict"], "not_applicable");
        assert_eq!(value["discovery"]["n"], 200);
        assert!(text.contains("has a positive effect by welch_t against m3, of at least 0.01"));
    }
}
