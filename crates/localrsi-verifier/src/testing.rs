//! Query results for tests.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use localrsi_types::{
    data::*,
    id::ContentHash,
    num::{FiniteF64, UnitF64},
    redact::Redacted,
    schema,
    verify::*,
};

pub(crate) fn receipt() -> QueryReceipt {
    let hash = ContentHash::of_parts("test", &[]);
    QueryReceipt {
        schema_version: schema::QUERY_RECEIPT,
        sealed_hash: hash,
        split_hash: hash,
        partition: Partition::Discovery,
        result_hash: hash,
        rows: 0,
        bytes: 0,
        truncated: false,
        elapsed_us: 0,
        cache: CacheOutcome::Miss,
    }
}

pub(crate) fn text<S: AsRef<str>>(values: impl IntoIterator<Item = S>) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(values))
}

/// Counts, as a database returns them.
pub(crate) fn whole(values: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(values))
}

pub(crate) fn real(values: impl IntoIterator<Item = f64>) -> ArrayRef {
    Arc::new(Float64Array::from_iter_values(values))
}

pub(crate) fn table(columns: Vec<(&str, ArrayRef)>) -> QueryResult {
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let mut receipt = receipt();
    receipt.rows = batch.num_rows() as u64;
    QueryResult {
        schema: batch.schema(),
        batches: vec![batch],
        receipt,
    }
}

// ---------------------------------------------------------------- a small schema

pub(crate) fn table_ref(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

/// `table.column`, or a column of `visits`.
pub(crate) fn base(name: &str) -> BaseColumn {
    let (table, column) = name.split_once('.').unwrap_or(("visits", name));
    BaseColumn {
        table: table_ref(table),
        column: column.to_owned(),
    }
}

pub(crate) fn inference(evidence: &[&str]) -> Inference {
    Inference {
        confidence: UnitF64::ONE,
        declared: true,
        evidence: evidence.iter().map(|e| (*e).to_owned()).collect(),
    }
}

pub(crate) fn relation(from: &str, column: &str, to: &str, key: &str) -> OntologyRelation {
    OntologyRelation {
        from: table_ref(from),
        from_columns: vec![column.to_owned()],
        to: table_ref(to),
        to_columns: vec![key.to_owned()],
        cardinality: Cardinality::ManyToOne,
        inference: inference(&[]),
    }
}

/// Visits of patients in wards, and the calls after a visit.
pub(crate) fn clinic() -> (VisibleSchema, OntologyGraph) {
    use LogicalType::{Bool, Float, Int, Text};
    let time = LogicalType::Timestamp { utc: true };
    let table = |name: &str, key: &[&str], columns: Vec<(&str, LogicalType, u64)>| VisibleTable {
        table: table_ref(name),
        columns: columns
            .into_iter()
            .map(|(name, logical_type, distinct)| VisibleColumn {
                name: name.to_owned(),
                logical_type,
                nullable: true,
                null_fraction: None,
                distinct_estimate: Some(distinct),
            })
            .collect(),
        primary_key: key.iter().map(|k| (*k).to_owned()).collect(),
        discovery_rows: 1_000,
    };
    let schema = VisibleSchema {
        dialect: SqlDialect::DataFusion,
        tables: vec![
            table(
                "calls",
                &["call_id"],
                vec![
                    ("call_id", Int, 1_000),
                    ("visit_id", Int, 700),
                    ("called_at", time.clone(), 900),
                    ("kind", Text, 3),
                    ("agent", Text, 4),
                    ("minutes", Float, 300),
                    ("answered", Int, 2),
                    ("complained", Bool, 2),
                ],
            ),
            table(
                "patients",
                &["patient_id"],
                vec![
                    ("patient_id", Int, 500),
                    ("region", Text, 4),
                    ("cost", Float, 400),
                    ("label", Text, 5),
                ],
            ),
            table(
                "visits",
                &["visit_id"],
                vec![
                    ("visit_id", Int, 1_000),
                    ("patient_id", Int, 500),
                    ("ward", Text, 6),
                    ("visited_at", time, 900),
                    ("severity", Int, 5),
                    ("cost", Float, 900),
                    ("readmitted", Int, 2),
                ],
            ),
            table(
                "wards",
                &["name"],
                vec![("name", Text, 6), ("label", Text, 6)],
            ),
        ],
    };
    let entity = |name: &str, key: &str, time: Option<&str>| OntologyEntity {
        name: name.to_owned(),
        table: table_ref(name),
        key: vec![key.to_owned()],
        event_time: time.map(str::to_owned),
        inference: inference(&[]),
    };
    let ontology = OntologyGraph {
        schema_version: schema::ONTOLOGY,
        catalog_fingerprint: ContentHash::of_parts("test", &[]),
        entities: vec![
            entity("visits", "visit_id", Some("visited_at")),
            entity("calls", "call_id", Some("called_at")),
        ],
        relations: vec![
            relation("visits", "patient_id", "patients", "patient_id"),
            relation("visits", "ward", "wards", "name"),
            relation("calls", "visit_id", "visits", "visit_id"),
        ],
        measures: Vec::new(),
    };
    (schema, ontology)
}

/// A claim about visits.
pub(crate) fn claim_on(measure: &str, features: &[&str], shape: SampleShape) -> Claim {
    Claim {
        statement: Redacted::literal("a claim about visits"),
        lineage: ClaimLineage {
            entity: table_ref("visits"),
            entity_key: vec!["visit_id".to_owned()],
            measure: measure.to_owned(),
            features: features.iter().map(|f| (*f).to_owned()).collect(),
            event_time: Some("visited_at".to_owned()),
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal("SELECT 1"),
            transform: None,
            shape,
        },
        test: StatTest::WelchT,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Absolute {
            value: FiniteF64::ZERO,
        },
    }
}

/// What the guard says about a query that reads every table and loses no column.
pub(crate) fn fingerprint(roles: QueryRoles, schema: &VisibleSchema) -> QueryFingerprint {
    let tables: Vec<TableRef> = schema.tables.iter().map(|t| t.table.clone()).collect();
    let measured = schema
        .tables
        .iter()
        .map(|table| MeasuredRows {
            table: table.table.clone(),
            columns: table.columns.iter().map(|c| c.name.clone()).collect(),
            sql: Redacted::literal("SELECT * FROM b2 AS t1"),
        })
        .collect();
    QueryFingerprint {
        schema_version: schema::QUERY_FINGERPRINT,
        sealed_hash: ContentHash([0; 32]),
        memo_key: ContentHash([0; 32]),
        tables: tables.clone(),
        canonical_sql: Redacted::literal("SELECT 1"),
        predicate_shape: 0,
        grouping: 0,
        sketch: 0,
        complexity: 0,
        roles,
        parts: Some(QueryParts {
            tables,
            body: Redacted::literal("SELECT * FROM b2 AS t1"),
            measured,
        }),
    }
}
