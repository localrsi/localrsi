//! The fixture of spec `04`, section 4.2, and a confinement check that shares no code with the
//! rewriter.

use localrsi_types::{
    data::*,
    error::{SqlGuardError, SqlRejection},
    id::ContentHash,
    time::UnixMillis,
};

use crate::{
    SealPolicy, SealedSql,
    policy::{Compiled, Rules, TemporalRule},
};

/// 2026-06-01T00:00:00Z.
pub const CUTOFF: UnixMillis = UnixMillis(1_780_272_000_000);
/// 2026-12-01T00:00:00Z.
pub const UPPER: UnixMillis = UnixMillis(1_796_083_200_000);

pub fn table_ref(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

/// A trailing `!` withholds the column.
pub fn table(name: &str, key: &str, columns: &[(&str, LogicalType)]) -> TableSchema {
    TableSchema {
        table: table_ref(name),
        columns: columns
            .iter()
            .map(|(name, logical_type)| ColumnSchema {
                name: name.trim_end_matches('!').to_owned(),
                logical_type: logical_type.clone(),
                nullable: true,
                access: if name.ends_with('!') {
                    ColumnAccess::Withheld
                } else {
                    ColumnAccess::Clear
                },
                null_fraction: None,
                distinct_estimate: None,
            })
            .collect(),
        primary_key: vec![key.to_owned()],
        row_estimate: 100,
    }
}

pub const DECIMAL: LogicalType = LogicalType::Decimal {
    precision: 12,
    scale: 2,
};

pub fn catalog(dialect: SqlDialect) -> SchemaCatalog {
    use LogicalType::{Int, Text, Timestamp};
    let orders = [
        ("id", Int),
        ("customer_id", Int),
        ("event_ts", Timestamp { utc: true }),
        ("amount", DECIMAL),
        ("status", Text),
        ("email!", Text),
    ];
    SchemaCatalog {
        schema_version: 1,
        source_name: "fixture".to_owned(),
        dialect,
        tables: vec![
            table(
                "customers",
                "customer_id",
                &[
                    ("customer_id", Int),
                    ("region", Text),
                    ("score", DECIMAL),
                    ("email!", Text),
                ],
            ),
            table(
                "order_items",
                "item_id",
                &[("item_id", Int), ("order_id", Int), ("qty", Int)],
            ),
            table("orders", "id", &orders),
            // In the source, but without a split class.
            table("orders_2027", "id", &orders),
            table("regions", "region", &[("region", Text), ("label", Text)]),
            table("v_orders", "id", &orders),
        ],
        dataset_fingerprint: ContentHash([7; 32]),
    }
}

pub fn policy(dialect: SqlDialect) -> SealPolicy {
    let classes = [
        (
            table_ref("orders"),
            TableClass::Temporal {
                column: "event_ts".to_owned(),
            },
        ),
        (
            table_ref("customers"),
            TableClass::Entity {
                column: "customer_id".to_owned(),
            },
        ),
        (
            table_ref("order_items"),
            TableClass::Inherits {
                columns: vec!["order_id".to_owned()],
                parent: table_ref("orders"),
                parent_columns: vec!["id".to_owned()],
            },
        ),
        (
            table_ref("regions"),
            TableClass::Static {
                reason: "reference data".to_owned(),
            },
        ),
    ];
    let classes = classes.iter().map(|(t, c)| (t, c)).collect::<Vec<_>>();
    let rules = Rules {
        temporal: Some(TemporalRule {
            cutoff: CUTOFF,
            upper: UPPER,
            embargo_ms: 0,
        }),
        salt: Some("s1".to_owned()),
    };
    let split_hash = ContentHash([1; 32]);
    SealPolicy::new(
        Compiled::build(
            &catalog(dialect),
            Some(&classes),
            rules,
            split_hash,
            None,
            &[],
        )
        .unwrap(),
    )
}

pub const DIALECTS: [SqlDialect; 2] = [SqlDialect::Postgres, SqlDialect::DataFusion];

thread_local! {
    static POLICY: SealPolicy = policy(SqlDialect::Postgres);
}

/// Seals for Discovery on PostgreSQL.
pub fn seal(sql: &str) -> Result<SealedSql, SqlGuardError> {
    POLICY.with(|policy| policy.seal(sql, Partition::Discovery, 10_000))
}

/// The fingerprint of a claim, with its parts.
pub fn describe(sql: &str) -> Result<QueryFingerprint, SqlGuardError> {
    POLICY.with(|policy| policy.describe(sql, Partition::Discovery, 10_000))
}

pub fn code(sql: &str) -> Option<SqlRejection> {
    seal(sql).err().map(|error| error.code)
}

/// Every guard this fixture may produce, written out by hand.
fn guards(dialect: SqlDialect, partition: Partition) -> Vec<String> {
    let postgres = dialect == SqlDialect::Postgres;
    let vault = partition == Partition::SealedVault;
    let fence = if postgres { " OFFSET 0" } else { "" };
    let time = |relation: &str| {
        if vault {
            format!(
                "(\"{relation}\".\"event_ts\" >= TIMESTAMPTZ '2026-06-01 00:00:00.000+00' AND \
                 \"{relation}\".\"event_ts\" <= TIMESTAMPTZ '2026-12-01 00:00:00.000+00') IS TRUE"
            )
        } else {
            format!(
                "(\"{relation}\".\"event_ts\" < TIMESTAMPTZ '2026-06-01 00:00:00.000+00') IS TRUE"
            )
        }
    };
    let bucket = if postgres {
        "(CAST(CAST('x' || SUBSTR(encode(sha256(convert_to('s1:' || CAST(\"_b\".\"customer_id\" \
         AS TEXT), 'UTF8')), 'hex'), 1, 15) AS BIT(60)) AS BIGINT) % 100)"
    } else {
        "_localrsi_entity_bucket('s1', CAST(\"_b\".\"customer_id\" AS TEXT))"
    };
    let side = if vault { ">= 60" } else { "< 60" };
    let guard = |columns: &[&str], table: &str, predicate: String| {
        let columns = columns
            .iter()
            .map(|column| format!("\"_b\".\"{column}\""))
            .collect::<Vec<_>>()
            .join(", ");
        format!("(SELECT {columns} FROM \"public\".\"{table}\" AS \"_b\" WHERE {predicate}{fence})")
    };
    vec![
        guard(
            &["id", "customer_id", "event_ts", "amount", "status"],
            "orders",
            time("_b"),
        ),
        guard(
            &["customer_id", "region", "score"],
            "customers",
            format!("({bucket} {side}) IS TRUE"),
        ),
        guard(
            &["item_id", "order_id", "qty"],
            "order_items",
            format!(
                "(EXISTS (SELECT 1 FROM \"public\".\"orders\" AS \"_p0\" WHERE \"_p0\".\"id\" = \
                 \"_b\".\"order_id\" AND {}))",
                time("_p0")
            ),
        ),
        guard(&["region", "label"], "regions", "true".to_owned()),
    ]
}

/// `vault_no_bare_relation`: takes out every exact guard. What is left must not name a schema, a
/// base alias, a withheld column of a base table or the salt. Returns the number of guards.
pub fn assert_confined(sealed: &SealedSql, dialect: SqlDialect) -> usize {
    let mut rest = sealed.as_sql().to_owned();
    let mut found = 0;
    for guard in guards(dialect, sealed.receipt().partition) {
        found += rest.matches(&guard).count();
        rest = rest.replace(&guard, "<guard>");
    }
    for forbidden in [
        "\"public\"",
        "\"_b\"",
        "\"_p",
        "s1:",
        "_localrsi",
        "OFFSET 0)",
    ] {
        assert!(!rest.contains(forbidden), "{forbidden} is left in {rest}");
    }
    // Each guard is a relation with a generated alias.
    assert_eq!(rest.matches("<guard> AS \"t").count(), found, "{rest}");
    assert_eq!(rest.matches("<guard>").count(), found, "{rest}");
    // What the skeptic sees has no trace of the split.
    let canonical = sealed.fingerprint().canonical_sql.get();
    for secret in ["2026-06-01 00:00:00.000+00", "s1:", "_b", "_p0", "bucket"] {
        assert!(!canonical.contains(secret), "{secret} is in {canonical}");
    }
    found
}
