//! P2-C1, P2-H2: a claim is checked against the roles that the sealed SQL gives each column, with
//! the real guard and the real verifier, before it is registered.

use localrsi_sql_vault::SealPolicy;
use localrsi_types::{
    data::{
        ColumnAccess, ColumnSchema, LogicalType, Partition, QueryFingerprint, SchemaCatalog,
        SqlDialect, TableRef, TableSchema,
    },
    error::VerifyError,
    id::ContentHash,
    num::FiniteF64,
    redact::Redacted,
    verify::{
        Claim, ClaimLineage, Direction, Measurement, MinEffect, SampleShape, StatTest, Verifier,
    },
};
use localrsi_verifier::StandardVerifier;

fn orders() -> TableRef {
    TableRef {
        schema: None,
        name: "orders".to_owned(),
    }
}

fn policy() -> SealPolicy {
    let column = |name: &str, logical_type: LogicalType| ColumnSchema {
        name: name.to_owned(),
        logical_type,
        nullable: true,
        access: ColumnAccess::Clear,
        null_fraction: None,
        distinct_estimate: None,
    };
    let catalog = SchemaCatalog {
        schema_version: 1,
        source_name: "fixture".to_owned(),
        dialect: SqlDialect::Postgres,
        tables: vec![TableSchema {
            table: orders(),
            columns: vec![
                column("id", LogicalType::Int),
                column("region", LogicalType::Text),
                column("status", LogicalType::Text),
                column("revenue", LogicalType::Float),
            ],
            primary_key: vec!["id".to_owned()],
            row_estimate: 1_000,
        }],
        dataset_fingerprint: ContentHash([7; 32]),
    };
    SealPolicy::production(&catalog).expect("a production policy")
}

fn fingerprint(sql: &str) -> QueryFingerprint {
    let sealed = policy()
        .seal(sql, Partition::Unfiltered, 10_000)
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    sealed.fingerprint().clone()
}

fn claim(measure: &str, features: &[&str], sql: &'static str) -> Claim {
    Claim {
        statement: Redacted::literal("a claim"),
        lineage: ClaimLineage {
            entity: orders(),
            entity_key: vec!["id".to_owned()],
            measure: measure.to_owned(),
            features: features.iter().map(|f| (*f).to_owned()).collect(),
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal(sql),
            transform: None,
            shape: SampleShape::GroupedMoments,
        },
        test: StatTest::WelchT,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::new(0.01).expect("finite"),
        },
    }
}

fn check(measure: &str, features: &[&str], sql: &'static str) -> Result<(), VerifyError> {
    StandardVerifier.check_roles(&claim(measure, features, sql), &fingerprint(sql))
}

fn refused(result: Result<(), VerifyError>) -> bool {
    matches!(result, Err(VerifyError::ClaimRoles { .. }))
}

/// The repro of P2-C1, test 6 of its fix: the group is defined by the outcome.
const CIRCULAR: &str = "SELECT CASE WHEN revenue > 100 THEN 'a' ELSE 'b' END AS grp, count(*) AS n, \
     avg(revenue) AS mean, var_samp(revenue) AS variance FROM orders GROUP BY 1";

#[test]
fn the_circular_claim_of_p2_c1_is_refused_at_registration() {
    // As submitted: a row count over an outcome that the SQL averages.
    assert!(refused(check("*", &[], CIRCULAR)));
    // Named honestly, the grouping still reads the measure.
    assert!(refused(check("revenue", &[], CIRCULAR)));
    assert!(refused(check("revenue", &["status"], CIRCULAR)));
}

#[test]
fn an_honest_claim_passes_and_its_lineage_must_match() {
    let honest = "SELECT status AS grp, count(*) AS n, avg(revenue) AS mean, \
                  var_samp(revenue) AS variance FROM orders GROUP BY status";
    assert!(check("revenue", &["status"], honest).is_ok());
    // The SQL averages revenue, not a row count, and groups by status, not region.
    assert!(refused(check("*", &["status"], honest)));
    assert!(refused(check("revenue", &["region"], honest)));
    // A row count is a row count only if nothing else is aggregated.
    let volume = "SELECT status AS grp, count(*) AS n, avg(d.c) AS mean, var_samp(d.c) AS variance \
                  FROM (SELECT status, id, count(*) AS c FROM orders GROUP BY status, id) AS d \
                  GROUP BY status";
    assert!(check("*", &["status"], volume).is_ok());
}

/// P2-H2: the SQL may not pick its winner again on the rows it runs on.
#[test]
fn a_claim_that_selects_on_its_own_rows_is_refused() {
    let winner = "WITH best AS (SELECT region FROM orders GROUP BY region \
                  ORDER BY avg(revenue) DESC LIMIT 1) \
                  SELECT CASE WHEN region = (SELECT region FROM best) THEN 'best' ELSE 'rest' END \
                  AS grp, count(*) AS n, avg(revenue) AS mean, var_samp(revenue) AS variance \
                  FROM orders GROUP BY 1";
    assert!(refused(check("revenue", &["region"], winner)));
    let ranked = "SELECT CASE WHEN r <= 5 THEN 'top' ELSE 'rest' END AS grp, count(*) AS n, \
                  avg(revenue) AS mean, var_samp(revenue) AS variance \
                  FROM (SELECT revenue, row_number() OVER (ORDER BY revenue DESC) AS r \
                  FROM orders) AS q GROUP BY 1";
    assert!(refused(check("revenue", &[], ranked)));
}
