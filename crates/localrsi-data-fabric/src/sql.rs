//! SQL text for this crate's own statements, and typed access to their results.

use arrow_array::{Array, RecordBatch, cast::AsArray, types::Int64Type};
use arrow_schema::DataType;
use datafusion::arrow::compute::cast;
use localrsi_types::data::{SqlDialect, TableRef};

pub(crate) fn identifier(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

pub(crate) fn literal(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

pub(crate) fn relation(table: &TableRef) -> String {
    let schema = table.schema.as_deref().unwrap_or("public");
    format!("{}.{}", identifier(schema), identifier(&table.name))
}

/// Seconds since the epoch of a time column. `infinity` is not a time.
pub(crate) fn epoch(column: &str, dialect: SqlDialect) -> String {
    let column = identifier(column);
    match dialect {
        SqlDialect::DataFusion => format!("EXTRACT(EPOCH FROM {column})"),
        SqlDialect::Postgres => {
            format!("CASE WHEN isfinite({column}) THEN EXTRACT(EPOCH FROM {column}) END")
        }
    }
}

/// `None` for `NULL` and for a value that is not a number.
pub(crate) fn integer(batch: &RecordBatch, row: usize, column: usize) -> Option<i64> {
    let array = cast(batch.columns().get(column)?, &DataType::Int64).ok()?;
    let array = array.as_primitive_opt::<Int64Type>()?;
    (row < array.len() && array.is_valid(row)).then(|| array.value(row))
}

/// The same for a count. A missing value counts as zero.
pub(crate) fn count(batch: &RecordBatch, row: usize, column: usize) -> u64 {
    integer(batch, row, column).map_or(0, |value| u64::try_from(value).unwrap_or(0))
}
