//! A policy that the public constructor accepts, for the tables the generator reads.

use localrsi_sql_vault::SealPolicy;
use localrsi_types::{data::*, id::ContentHash};

pub mod generator;

fn table_ref(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

fn table(name: &str, columns: &[(&str, LogicalType)]) -> TableSchema {
    let columns = columns.iter().map(|(name, logical_type)| ColumnSchema {
        name: (*name).to_owned(),
        logical_type: logical_type.clone(),
        nullable: true,
        access: if *name == "email" {
            ColumnAccess::Withheld
        } else {
            ColumnAccess::Clear
        },
        null_fraction: None,
        distinct_estimate: None,
    });
    let columns = columns.collect::<Vec<_>>();
    TableSchema {
        table: table_ref(name),
        primary_key: vec![columns[0].name.clone()],
        columns,
        row_estimate: 1_000,
    }
}

/// An entity split on PostgreSQL. Its guards are the longest of all policies.
pub fn policy() -> SealPolicy {
    use LogicalType::{Int, Text};
    let amount = LogicalType::Decimal {
        precision: 12,
        scale: 2,
    };
    let time = LogicalType::Timestamp { utc: true };
    let catalog = SchemaCatalog {
        schema_version: 1,
        source_name: "latency".to_owned(),
        dialect: SqlDialect::Postgres,
        tables: vec![
            table(
                "customers",
                &[
                    ("customer_id", Int),
                    ("region", Text),
                    ("score", amount.clone()),
                    ("email", Text),
                ],
            ),
            table(
                "order_items",
                &[("item_id", Int), ("order_id", Int), ("qty", Int)],
            ),
            table(
                "orders",
                &[
                    ("id", Int),
                    ("customer_id", Int),
                    ("event_ts", time),
                    ("amount", amount),
                    ("status", Text),
                    ("email", Text),
                ],
            ),
            table("regions", &[("region", Text), ("label", Text)]),
        ],
        dataset_fingerprint: ContentHash([7; 32]),
    };
    let entity = || TableClass::Entity {
        column: "customer_id".to_owned(),
    };
    let classes = [
        ("customers", entity()),
        (
            "order_items",
            TableClass::Inherits {
                columns: vec!["order_id".to_owned()],
                parent: table_ref("orders"),
                parent_columns: vec!["id".to_owned()],
            },
        ),
        ("orders", entity()),
        (
            "regions",
            TableClass::Static {
                reason: "reference data".to_owned(),
            },
        ),
    ];
    let split = VaultSplitSpec {
        schema_version: 1,
        seed: 7,
        rule: SplitRule::Entity {
            salt: "0f3c5a7e9b1d2c4f6a8e0b3d5c7f9a1b".to_owned(),
        },
        tables: classes
            .map(|(name, class)| TableSplit {
                table: table_ref(name),
                class,
            })
            .into(),
    };
    SealPolicy::compile(&catalog, &split, None).unwrap()
}
