//! Tables, columns and declared keys, read with fixed statements.

use std::collections::BTreeMap;

use localrsi_types::{
    data::{ColumnAccess, ColumnSchema, LogicalType, TableRef, TableSchema},
    error::DataError,
};
use sqlx::{Executor, Row, postgres::PgConnection};

use super::{
    decode::{Wire, wire_of},
    failure,
};

/// Ordinary and partitioned tables that the role can read. A partition is read through its
/// parent. Views have no rows of their own and could join over the split. Foreign tables would
/// make the server connect elsewhere.
const COLUMNS: &str = "SELECT c.oid::int8, n.nspname::text, c.relname::text, a.attnum::int4, \
    a.attname::text, a.attnotnull, t.typtype::text, \
    (CASE WHEN t.typtype = 'd' THEN t.typbasetype ELSE t.oid END)::int8, \
    CASE WHEN t.typtype = 'd' THEN t.typtypmod ELSE a.atttypmod END \
    FROM pg_catalog.pg_class c \
    JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
    JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid \
    JOIN pg_catalog.pg_type t ON t.oid = a.atttypid \
    WHERE c.relkind IN ('r', 'p') AND NOT c.relispartition \
    AND n.nspname <> 'information_schema' AND left(n.nspname, 3) <> 'pg_' \
    AND a.attnum > 0 AND NOT a.attisdropped \
    AND pg_catalog.has_schema_privilege(n.oid, 'USAGE') \
    AND pg_catalog.has_table_privilege(c.oid, 'SELECT') \
    ORDER BY 2, 3, 4";

const KEYS: &str = "SELECT conrelid::int8, conkey::int2[], confrelid::int8, confkey::int2[] \
    FROM pg_catalog.pg_constraint WHERE contype IN ('p', 'f') ORDER BY conrelid, oid";

/// A declared foreign key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeclaredLink {
    pub(crate) from: TableRef,
    pub(crate) from_columns: Vec<String>,
    pub(crate) to: TableRef,
    pub(crate) to_columns: Vec<String>,
}

pub(crate) struct Declared {
    pub(crate) tables: Vec<TableSchema>,
    pub(crate) links: Vec<DeclaredLink>,
    /// `numeric` without a precision, by table position and column position.
    pub(crate) unscaled: Vec<(usize, usize)>,
}

fn logical(oid: i64, modifier: i32) -> Option<LogicalType> {
    Some(match wire_of(u32::try_from(oid).ok()?)? {
        Wire::Bool => LogicalType::Bool,
        Wire::Int => LogicalType::Int,
        Wire::Float4 | Wire::Float8 => LogicalType::Float,
        Wire::Numeric => match modifier.checked_sub(4).filter(|packed| *packed >= 0) {
            Some(packed) => {
                let precision = u8::try_from(packed >> 16).unwrap_or(u8::MAX);
                // Eleven bits, signed since PostgreSQL 15.
                let scale = ((packed & 0x7ff) ^ 1_024) - 1_024;
                match i8::try_from(scale) {
                    Ok(scale) if precision <= 38 && (0..=38).contains(&scale) => {
                        LogicalType::Decimal {
                            precision: precision.max(scale.unsigned_abs()),
                            scale,
                        }
                    }
                    _ => LogicalType::Float,
                }
            }
            None => LogicalType::Float,
        },
        Wire::Text | Wire::Padded => LogicalType::Text,
        Wire::Json | Wire::Jsonb => LogicalType::Json,
        Wire::Bytes => LogicalType::Bytes,
        Wire::Date => LogicalType::Date,
        Wire::Timestamp { utc } => LogicalType::Timestamp { utc },
        Wire::Uuid => LogicalType::Uuid,
        Wire::Time => LogicalType::Other {
            name: "time".to_owned(),
        },
        Wire::Interval => LogicalType::Other {
            name: "interval".to_owned(),
        },
    })
}

pub(super) async fn read(connection: &mut PgConnection) -> Result<Declared, DataError> {
    let failed = |error: sqlx::Error| failure(&error, 0);
    let rows = connection.fetch_all(COLUMNS).await.map_err(failed)?;
    let mut tables = Vec::<TableSchema>::new();
    let mut positions = BTreeMap::new();
    let mut names = BTreeMap::new();
    let (mut unscaled, mut skipped) = (Vec::new(), 0u32);
    for row in &rows {
        let table = row.try_get::<i64, _>(0).map_err(failed)?;
        let schema = row.try_get::<String, _>(1).map_err(failed)?;
        let position = *positions.entry(table).or_insert(tables.len());
        if position == tables.len() {
            tables.push(TableSchema {
                table: TableRef {
                    schema: (schema != "public").then_some(schema),
                    name: row.try_get(2).map_err(failed)?,
                },
                columns: Vec::new(),
                primary_key: Vec::new(),
                row_estimate: 0,
            });
        }
        let name = row.try_get::<String, _>(4).map_err(failed)?;
        let number = row.try_get::<i32, _>(3).map_err(failed)?;
        names.insert((table, number), name.clone());
        let kind = row.try_get::<String, _>(6).map_err(failed)?;
        let base = row.try_get::<i64, _>(7).map_err(failed)?;
        let modifier = row.try_get::<i32, _>(8).map_err(failed)?;
        let logical_type = match kind.as_str() {
            "e" => Some(LogicalType::Text),
            "b" | "d" => logical(base, modifier),
            _ => None,
        };
        let Some(logical_type) = logical_type else {
            skipped += 1;
            continue;
        };
        if base == 1700 && modifier < 4 {
            unscaled.push((position, tables[position].columns.len()));
        }
        tables[position].columns.push(ColumnSchema {
            name,
            logical_type,
            nullable: !row.try_get::<bool, _>(5).map_err(failed)?,
            access: ColumnAccess::Clear,
            null_fraction: None,
            distinct_estimate: None,
        });
    }
    if skipped > 0 {
        tracing::warn!(skipped, "columns of unsupported types are not visible");
    }

    let mut links = Vec::new();
    for row in connection.fetch_all(KEYS).await.map_err(failed)? {
        let table = row.try_get::<i64, _>(0).map_err(failed)?;
        let Some(position) = positions.get(&table) else {
            continue;
        };
        let columns = |table: i64, key: Vec<i16>| {
            let names = key
                .iter()
                .map(|number| names.get(&(table, i32::from(*number))));
            names.map(|name| name.cloned()).collect::<Option<Vec<_>>>()
        };
        let own = columns(table, row.try_get(1).map_err(failed)?).unwrap_or_default();
        let parent = row.try_get::<i64, _>(2).map_err(failed)?;
        if parent == 0 {
            tables[*position].primary_key = own;
            continue;
        }
        let key = row.try_get::<Option<Vec<i16>>, _>(3).map_err(failed)?;
        let key = columns(parent, key.unwrap_or_default());
        if let (Some(to), Some(to_columns)) = (positions.get(&parent), key) {
            links.push(DeclaredLink {
                from: tables[*position].table.clone(),
                from_columns: own,
                to: tables[*to].table.clone(),
                to_columns,
            });
        }
    }
    Ok(Declared {
        tables,
        links,
        unscaled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_modifiers() {
        let modifier = |precision: i32, scale: i32| ((precision << 16) | (scale & 0x7ff)) + 4;
        let decimal = |precision, scale| LogicalType::Decimal { precision, scale };
        assert_eq!(logical(1700, modifier(12, 2)), Some(decimal(12, 2)));
        assert_eq!(logical(1700, modifier(2, 4)), Some(decimal(4, 4)));
        assert_eq!(logical(1700, modifier(50, 2)), Some(LogicalType::Float));
        assert_eq!(logical(1700, modifier(5, -2)), Some(LogicalType::Float));
        assert_eq!(logical(1700, -1), Some(LogicalType::Float));
        assert_eq!(logical(869, -1), None, "inet");
    }
}
