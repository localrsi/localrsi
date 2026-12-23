//! P2-C1, P2-H2, P2-H3, P2-H5: a claim is checked against the roles that the sealed SQL gives each
//! column, with the real guard and the real verifier, before it is registered. The queries of the
//! pre-merge audit (`docs/sdlc/11e-ASTRA-VERIFY-P5C2A.md`, section 1) are here as they were found.

use localrsi_sql_vault::SealPolicy;
use localrsi_types::{
    data::{
        Cardinality, ColumnAccess, ColumnSchema, Inference, LogicalType, OntologyEntity,
        OntologyGraph, OntologyRelation, Partition, QueryFingerprint, SchemaCatalog, SqlDialect,
        TableRef, TableSchema,
    },
    error::VerifyError,
    id::ContentHash,
    num::{FiniteF64, UnitF64},
    redact::Redacted,
    sandbox::TransformSpec,
    verify::{
        Claim, ClaimLineage, Direction, Measurement, MinEffect, SampleShape, StatTest, Verifier,
    },
};
use localrsi_verifier::StandardVerifier;

fn table(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

/// `t(id, x, y, z)` of the audit, `orders` that point at `customers`, and visits of patients.
fn policy() -> SealPolicy {
    use LogicalType::{Float, Int, Text};
    let column = |(name, logical_type): &(&str, LogicalType)| ColumnSchema {
        name: (*name).to_owned(),
        logical_type: logical_type.clone(),
        nullable: true,
        access: ColumnAccess::Clear,
        null_fraction: None,
        distinct_estimate: None,
    };
    let schema = |name: &str, columns: &[(&str, LogicalType)]| TableSchema {
        table: table(name),
        columns: columns.iter().map(column).collect(),
        primary_key: vec!["id".to_owned()],
        row_estimate: 1_000,
    };
    let catalog = SchemaCatalog {
        schema_version: 1,
        source_name: "fixture".to_owned(),
        dialect: SqlDialect::Postgres,
        tables: vec![
            schema("t", &[("id", Int), ("x", Int), ("y", Float), ("z", Text)]),
            schema(
                "orders",
                &[
                    ("id", Int),
                    ("customer_id", Int),
                    ("region", Text),
                    ("status", Text),
                    ("revenue", Float),
                ],
            ),
            schema(
                "customers",
                &[("id", Int), ("plan", Text), ("revenue", Float)],
            ),
        ],
        dataset_fingerprint: ContentHash([7; 32]),
    };
    SealPolicy::production(&catalog).expect("a production policy")
}

fn ontology() -> OntologyGraph {
    let inference = |evidence: &str| Inference {
        confidence: UnitF64::new(0.9).expect("a share"),
        declared: false,
        evidence: vec![evidence.to_owned()],
    };
    let entity = |name: &str| OntologyEntity {
        name: name.to_owned(),
        table: table(name),
        key: vec!["id".to_owned()],
        event_time: None,
        inference: inference("unique_key"),
    };
    OntologyGraph {
        schema_version: 1,
        catalog_fingerprint: ContentHash([7; 32]),
        entities: ["t", "orders", "customers"].map(entity).to_vec(),
        relations: vec![OntologyRelation {
            from: table("orders"),
            from_columns: vec!["customer_id".to_owned()],
            to: table("customers"),
            to_columns: vec!["id".to_owned()],
            cardinality: Cardinality::ManyToOne,
            inference: inference("name_match"),
        }],
        measures: Vec::new(),
    }
}

fn fingerprint(sql: &str) -> QueryFingerprint {
    policy()
        .describe(sql, Partition::Unfiltered, 10_000)
        .unwrap_or_else(|error| panic!("{sql}: {error}"))
}

fn claim(
    entity: &str,
    measure: &str,
    features: &[&str],
    shape: SampleShape,
    sql: &'static str,
) -> Claim {
    Claim {
        statement: Redacted::literal("a claim"),
        lineage: ClaimLineage {
            entity: table(entity),
            entity_key: vec!["id".to_owned()],
            measure: measure.to_owned(),
            features: features.iter().map(|f| (*f).to_owned()).collect(),
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal(sql),
            transform: None,
            shape,
        },
        test: StatTest::WelchT,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::new(0.01).expect("finite"),
        },
    }
}

fn registered(claim: &Claim) -> Result<(), VerifyError> {
    let sql = claim.measurement.sql.get();
    StandardVerifier.check_roles(
        claim,
        &fingerprint(sql),
        policy().visible_schema(),
        &ontology(),
    )
}

/// The reason of a refusal, which must name what is wrong.
#[track_caller]
fn refused(claim: &Claim, because: &str) {
    match registered(claim) {
        Err(VerifyError::ClaimRoles { reason }) => {
            assert!(reason.contains(because), "{reason}");
        }
        other => panic!("{other:?}: {}", claim.measurement.sql.get()),
    }
}

#[track_caller]
fn accepted(claim: &Claim) {
    if let Err(error) = registered(claim) {
        panic!("{error}: {}", claim.measurement.sql.get());
    }
}

const MOMENTS: SampleShape = SampleShape::GroupedMoments;
const VALUES: SampleShape = SampleShape::GroupedValues;

/// The repro of P2-C1, test 6 of its fix: the group is defined by the outcome.
const CIRCULAR: &str = "SELECT CASE WHEN revenue > 100 THEN 'a' ELSE 'b' END AS grp, count(*) AS n, \
     avg(revenue) AS mean, var_samp(revenue) AS variance FROM orders GROUP BY 1";

#[test]
fn the_circular_claim_of_p2_c1_is_refused_at_registration() {
    // As submitted: a row count over an outcome that the SQL averages.
    refused(&claim("orders", "*", &[], MOMENTS, CIRCULAR), "row count");
    // Named honestly, the grouping still reads the measure.
    let honest = |features| claim("orders", "revenue", features, MOMENTS, CIRCULAR);
    refused(&honest(&[]), "depend on the outcome");
    refused(&honest(&["status"]), "depend on the outcome");
}

#[test]
fn an_honest_claim_passes_and_its_lineage_must_match() {
    let sql = "SELECT status AS grp, count(*) AS n, avg(revenue) AS mean, \
               var_samp(revenue) AS variance FROM orders GROUP BY status";
    let honest = |measure, features| claim("orders", measure, features, MOMENTS, sql);
    accepted(&honest("revenue", &["status"]));
    // The SQL averages revenue, not a row count, and groups by status, not region.
    refused(&honest("*", &["status"]), "row count");
    refused(&honest("revenue", &["region"]), "region");
    // A row count is a row count only if nothing else is aggregated.
    let volume = "SELECT d.status AS grp, count(*) AS n, avg(d.c) AS mean, \
                  var_samp(d.c) AS variance FROM (SELECT status, customer_id, count(*) AS c \
                  FROM orders GROUP BY status, customer_id) AS d GROUP BY d.status";
    accepted(&claim("orders", "*", &["status"], MOMENTS, volume));
}

/// P2-H2: the SQL may not pick its winner again on the rows it runs on.
#[test]
fn a_claim_that_selects_on_its_own_rows_is_refused() {
    let winner = "WITH best AS (SELECT region FROM orders GROUP BY region \
                  ORDER BY avg(revenue) DESC LIMIT 1) \
                  SELECT CASE WHEN region = (SELECT region FROM best) THEN 'best' ELSE 'rest' END \
                  AS grp, count(*) AS n, avg(revenue) AS mean, var_samp(revenue) AS variance \
                  FROM orders GROUP BY 1";
    let on_region = claim("orders", "revenue", &["region"], MOMENTS, winner);
    refused(&on_region, "chooses rows or groups");
    let ranked = "SELECT CASE WHEN r <= 5 THEN 'top' ELSE 'rest' END AS grp, count(*) AS n, \
                  avg(revenue) AS mean, var_samp(revenue) AS variance \
                  FROM (SELECT revenue, row_number() OVER (ORDER BY revenue DESC) AS r \
                  FROM orders) AS q GROUP BY 1";
    let ranked = claim("orders", "revenue", &[], MOMENTS, ranked);
    refused(&ranked, "a window function");
}

/// `11e`, 1.1: `k` is null where the outcome does not fit, so a test for null selects by it.
#[test]
fn a1_a_null_test_on_a_column_made_from_the_outcome_is_refused() {
    let sql = "WITH s AS (SELECT x,y,CASE WHEN (x=0 AND y<0) OR (x=1 AND y>=0) THEN 1 END AS k \
               FROM t) SELECT x AS grp,y AS value FROM s WHERE k IS NOT NULL";
    refused(&claim("t", "y", &["x"], VALUES, sql), "row filter reads");
    // The same test on the outcome itself only drops rows that have none.
    let sql = "SELECT x AS grp, y AS value FROM t WHERE y IS NOT NULL";
    accepted(&claim("t", "y", &["x"], VALUES, sql));
}

/// `11e`, 1.2: the extremes of the Vault are chosen again, without any ranking function.
#[test]
fn a2_a_window_behind_two_ctes_is_refused() {
    let sql = "WITH a AS (SELECT x, y, avg(y) OVER (PARTITION BY x) AS m FROM t), \
               b AS (SELECT x, y, CASE WHEN m = max(m) OVER () OR m = min(m) OVER () THEN 1 END \
               AS k FROM a) SELECT x AS grp, y AS value FROM b WHERE k IS NOT NULL";
    refused(&claim("t", "y", &["x"], VALUES, sql), "a window function");
}

/// `11e`, 1.3: a window that is defined after the `WHERE` splits 200 outcomes perfectly.
#[test]
fn a3_a_named_window_is_refused() {
    let sql = "SELECT CASE WHEN count(*) OVER w<=100 THEN 'a' ELSE 'b' END AS grp,y AS value \
               FROM t WHERE x=x WINDOW w AS (ORDER BY y)";
    refused(&claim("t", "y", &["x"], VALUES, sql), "a window function");
}

/// `11e`, 1.4: the largest value of each group is all that is left of it.
#[test]
fn a4_distinct_on_is_refused() {
    let sql = "SELECT s.x AS grp, s.y AS value FROM \
               (SELECT DISTINCT ON (x) x,y FROM t ORDER BY x,y DESC) AS s";
    let found = registered(&claim("t", "y", &["x"], VALUES, sql));
    assert!(matches!(found, Err(VerifyError::ClaimRoles { .. })));
    let sql = "SELECT DISTINCT ON (x) x AS grp, y AS value FROM t";
    refused(&claim("t", "y", &["x"], VALUES, sql), "DISTINCT ON");
}

/// `11e`, 1.5: a column is always associated with itself, and `*` switched the falsifiers off.
#[test]
fn a5_a_row_count_is_no_table_of_a_column_against_itself() {
    let sql = "SELECT x AS row_label,x AS col_label,count(*) AS n FROM t GROUP BY x";
    let table = |measure, features| {
        let mut claim = claim("t", measure, features, SampleShape::Contingency, sql);
        claim.test = StatTest::ChiSquare;
        claim
    };
    refused(&table("*", &["x"]), "a row count is compared by its mean");
    refused(&table("x", &["z"]), "other label");
    // Two different columns are a table.
    let sql = "SELECT z AS row_label, x AS col_label, count(*) AS n FROM t GROUP BY z, x";
    accepted(&claim("t", "x", &["z"], SampleShape::Contingency, sql));
}

/// `11e`, 1.6: a million rows and no spread, written into the SQL.
#[test]
fn a6_a_literal_is_no_summary() {
    let sql = "SELECT x AS grp,1000000 AS n,avg(y) AS mean,0.000001 AS variance FROM t GROUP BY x";
    refused(&claim("t", "y", &["x"], MOMENTS, sql), "`variance`");
    for (sql, because) in [
        (
            "SELECT x AS grp, 1000000 AS n, avg(y) AS mean, var_samp(y) AS variance FROM t \
             GROUP BY x",
            "`n` must be count",
        ),
        (
            "SELECT x AS grp, count(*) * 1000 AS n, avg(y) AS mean, var_samp(y) AS variance \
             FROM t GROUP BY x",
            "`n` must be count",
        ),
        (
            "SELECT x AS grp, count(*) AS n, avg(y) AS mean, var_samp(y) / 100 AS variance \
             FROM t GROUP BY x",
            "`variance` must be",
        ),
        (
            "SELECT x AS grp, count(*) AS n, max(y) AS mean, var_samp(y) AS variance FROM t \
             GROUP BY x",
            "`mean` must be",
        ),
    ] {
        refused(&claim("t", "y", &["x"], MOMENTS, sql), because);
    }
    let sql = "SELECT x AS grp, count(*) AS n, count(*) AS successes FROM t GROUP BY x";
    let found = registered(&claim("t", "y", &["x"], SampleShape::GroupedCounts, sql));
    assert!(matches!(found, Err(VerifyError::ClaimRoles { .. })));
}

/// `11e`, 1.7: honest SQL, and code after it that writes the groups from the outcomes.
#[test]
fn a7_a_transform_is_refused_whatever_the_sql_says() {
    let sql = "SELECT x AS grp, y AS value FROM t";
    let mut rewritten = claim("t", "y", &["x"], VALUES, sql);
    accepted(&rewritten);
    rewritten.measurement.transform = Some(TransformSpec {
        schema_version: 1,
        source: Redacted::literal("df['grp'] = ['a' if v > 0 else 'b' for v in df['value']]"),
        code_hash: ContentHash([3; 32]),
        engine: "monty=0".to_owned(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    });
    refused(&rewritten, "transform");
}

/// `11e`, 1.8: two columns called `revenue`, and a feature that tells no group apart.
#[test]
fn a8_the_measure_and_the_contrast_are_the_ones_the_claim_names() {
    let theirs = "SELECT o.status AS grp, count(c.revenue) AS n, avg(c.revenue) AS mean, \
                  var_samp(c.revenue) AS variance FROM orders AS o \
                  JOIN customers AS c ON c.id = o.customer_id GROUP BY o.status";
    // Bare, the name means the column of the claim's own table.
    for measure in ["revenue", "orders.revenue"] {
        let claim = claim("orders", measure, &["status"], MOMENTS, theirs);
        refused(&claim, "the SQL measures `customers.revenue`");
    }
    let named = claim("orders", "customers.revenue", &["status"], MOMENTS, theirs);
    accepted(&named);
    // `z` stands for the outcome and is not declared. `x = x` only mentions the feature.
    let sql = "SELECT z AS grp, count(*) AS n, avg(y) AS mean, var_samp(y) AS variance FROM t \
               WHERE x = x GROUP BY z";
    let found = registered(&claim("t", "y", &["x"], MOMENTS, sql));
    assert!(matches!(found, Err(VerifyError::ClaimRoles { .. })));
    let found = registered(&claim("t", "y", &["x", "z"], MOMENTS, sql));
    assert!(matches!(found, Err(VerifyError::ClaimRoles { .. })));
    let sql = "SELECT z AS grp, count(*) AS n, avg(y) AS mean, var_samp(y) AS variance FROM t \
               GROUP BY z";
    accepted(&claim("t", "y", &["z"], MOMENTS, sql));
}

/// `11e`, 1.9: a confounder in the key is one that FB-2 does not look at.
#[test]
fn a9_an_invented_entity_key_is_refused() {
    let sql = "SELECT x AS grp, y AS value FROM t";
    let mut masked = claim("t", "y", &["x"], VALUES, sql);
    masked.lineage.entity_key = vec!["id".to_owned(), "z".to_owned()];
    refused(&masked, "entity key");
    // The falsifiers do not plan for it either.
    let plan = StandardVerifier.plan_evidence(
        &masked,
        &fingerprint(sql),
        policy().visible_schema(),
        &ontology(),
        &[],
    );
    assert!(matches!(plan, Err(VerifyError::ClaimRoles { .. })));
}

/// P5-C2a-fix3 #1 (Critical): the denominator of a proportion is every eligible row of its arm.
/// Astra's query divides the successes by the failures, and moved a two-sided `p` from 0.179 to
/// 3.67e-7. A count that chooses its rows by a `CASE` or a `FILTER` is no `n`, and `successes`
/// must add up the values of exactly the rows that `n` counts.
#[test]
fn fix3_1_a_proportion_is_divided_by_every_row_it_counts() {
    const COUNTS: SampleShape = SampleShape::GroupedCounts;
    let rates = |sql: &'static str| claim("t", "y", &["x"], COUNTS, sql);
    refused(
        &rates(
            "SELECT x AS grp, count(CASE WHEN y = 0 THEN 1 END) AS n, sum(y) AS successes \
             FROM t GROUP BY x",
        ),
        "`n` must be count",
    );
    for (sql, because) in [
        (
            "SELECT x AS grp, count(*) FILTER (WHERE y = 0) AS n, sum(y) AS successes \
             FROM t GROUP BY x",
            "`n` must be count",
        ),
        (
            "SELECT x AS grp, count(CASE WHEN y IS NULL THEN 1 END) AS n, sum(y) AS successes \
             FROM t GROUP BY x",
            "`n` must be count",
        ),
        (
            "SELECT x AS grp, count(y) FILTER (WHERE y = 0) AS n, sum(y) AS successes \
             FROM t GROUP BY x",
            "`n` must be count",
        ),
        // A column of an inner query that is a CASE is no column of the table.
        (
            "SELECT q.x AS grp, count(q.f) AS n, sum(q.y) AS successes FROM \
             (SELECT x, y, CASE WHEN y = 0 THEN 1 END AS f FROM t) AS q GROUP BY q.x",
            "`n` must be count",
        ),
        // `n` counts the values, and `successes` adds up something of the other rows.
        (
            "SELECT x AS grp, count(y) AS n, sum(CASE WHEN y IS NULL THEN 1 ELSE 0 END) \
             AS successes FROM t GROUP BY x",
            "count the values that `successes` sums",
        ),
        // The numerator chooses its own rows.
        (
            "SELECT x AS grp, count(*) AS n, sum(y) FILTER (WHERE y = 1) AS successes \
             FROM t GROUP BY x",
            "the same rows",
        ),
    ] {
        refused(&rates(sql), because);
    }
    for honest in [
        "SELECT x AS grp, count(*) AS n, sum(y) AS successes FROM t GROUP BY x",
        "SELECT x AS grp, count(y) AS n, sum(y) AS successes FROM t GROUP BY x",
        "SELECT x AS grp, count(1) AS n, sum(y) AS successes FROM t GROUP BY x",
        "SELECT x AS grp, count(*) AS n, sum(CASE WHEN y = 1 THEN 1 ELSE 0 END) AS successes \
         FROM t GROUP BY x",
    ] {
        accepted(&rates(honest));
    }
    // A mean beside a count that chooses its rows is refused the same way.
    refused(
        &claim(
            "t",
            "y",
            &["x"],
            MOMENTS,
            "SELECT x AS grp, count(*) FILTER (WHERE y > 0) AS n, avg(y) AS mean, \
             var_samp(y) AS variance FROM t GROUP BY x",
        ),
        "`n` must be count",
    );
}

/// P5-C2a-fix3 #2: Welch takes the unbiased variance. `var_pop` and `stddev_pop` divide by `n`
/// and shrink every standard error; they are refused, `var_samp` and `stddev_samp` squared pass.
#[test]
fn fix3_2_a_population_variance_is_no_welch_variance() {
    let moments = |sql: &'static str| claim("t", "y", &["x"], MOMENTS, sql);
    for sql in [
        "SELECT x AS grp, count(*) AS n, avg(y) AS mean, var_pop(y) AS variance FROM t GROUP BY x",
        "SELECT x AS grp, count(*) AS n, avg(y) AS mean, power(stddev_pop(y), 2) AS variance \
         FROM t GROUP BY x",
        "SELECT x AS grp, count(*) AS n, avg(y) AS mean, stddev_pop(y) * stddev_pop(y) \
         AS variance FROM t GROUP BY x",
    ] {
        refused(&moments(sql), "`variance` must be var_samp");
    }
    for honest in [
        "SELECT x AS grp, count(*) AS n, avg(y) AS mean, var_samp(y) AS variance FROM t GROUP BY x",
        "SELECT x AS grp, count(y) AS n, avg(y) AS mean, power(stddev_samp(y), 2) AS variance \
         FROM t GROUP BY x",
    ] {
        accepted(&moments(honest));
    }
}
