//! Column statistics and PII detection, both on Discovery rows and through the guard (FR-011,
//! VLT-40, spec `04` section 2.5).

use std::collections::{BTreeMap, BTreeSet};

use arrow_array::{Array, RecordBatch, cast::AsArray};
use datafusion::arrow::{compute::cast, util::display::array_value_to_string};
use futures_util::{StreamExt, TryStreamExt};
use localrsi_redact::ByteRedactor;
use localrsi_sql_vault::SealPolicy;
use localrsi_types::{
    data::{
        ColumnAccess, LogicalType, Partition, QueryLimits, SchemaCatalog, TableRef, TableSchema,
    },
    error::{DataError, QueryFailure},
    num::{FiniteF64, UnitF64},
    redact::Redacted,
};
use serde::Serialize;

use crate::{
    backend::Backend,
    ontology::Contained,
    sql,
    survey::{self, Survey},
};

const SAMPLE_ROWS: u32 = 1_000;
/// Columns per statement.
const CHUNK: usize = 8;
const TOP_VALUES: u32 = 10;
/// Text with more values than this is not a category, and its values are not shown.
const MAX_LEVELS: u64 = 1_000;

const LIMITS: QueryLimits = QueryLimits {
    max_rows: SAMPLE_ROWS,
    max_result_bytes: 64 * 1024 * 1024,
    timeout_ms: 600_000,
};

/// Statistics of one visible column, from Discovery rows only.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ColumnProfile {
    pub name: String,
    pub null_fraction: Option<UnitF64>,
    pub distinct: Option<u64>,
    /// Numbers and times only. The extreme values of a text column can identify someone.
    pub min: Option<Redacted<String>>,
    pub max: Option<Redacted<String>>,
    /// 5%, 25%, 50%, 75% and 95%, for numbers.
    pub quantiles: Option<[FiniteF64; 5]>,
    /// Most frequent values of a category, with their counts.
    pub top: Vec<(Redacted<String>, u64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TableProfile {
    pub table: TableRef,
    pub rows: u64,
    /// In catalog order.
    pub columns: Vec<ColumnProfile>,
}

const fn is_number(logical_type: &LogicalType) -> bool {
    matches!(
        logical_type,
        LogicalType::Int | LogicalType::Float | LogicalType::Decimal { .. }
    )
}

const fn is_ordered(logical_type: &LogicalType) -> bool {
    is_number(logical_type)
        || matches!(
            logical_type,
            LogicalType::Date | LogicalType::Timestamp { .. }
        )
}

/// `COUNT(DISTINCT)` has no meaning for these on every engine.
const fn is_countable(logical_type: &LogicalType) -> bool {
    !matches!(
        logical_type,
        LogicalType::Json | LogicalType::Bytes | LogicalType::Other { .. }
    )
}

/// Everything here goes through the same guard as an agent query.
pub(crate) struct Profiler<'a> {
    pub(crate) source: &'a Backend,
    pub(crate) policy: &'a SealPolicy,
    /// `Discovery`, or `Unfiltered` for a certified program.
    pub(crate) partition: Partition,
}

impl Profiler<'_> {
    async fn ask(&self, statement: &str, rows: u32) -> Result<RecordBatch, DataError> {
        let sealed = self.policy.seal(statement, self.partition, rows)?;
        let row_limit = sealed.receipt().row_limit;
        let fetched = self
            .source
            .fetch(sealed.as_sql(), row_limit, &LIMITS)
            .await?;
        Ok(fetched.batch)
    }

    /// `None` when the engine cannot answer. A missing statistic is not an error.
    async fn try_ask(&self, statement: &str, rows: u32) -> Result<Option<RecordBatch>, DataError> {
        match self.ask(statement, rows).await {
            Ok(batch) => Ok(Some(batch)),
            Err(
                error @ DataError::Execute {
                    kind: QueryFailure::SourceUnavailable | QueryFailure::WriteAttempt,
                },
            ) => Err(error),
            Err(error) => {
                tracing::debug!(%error, "a statistic is missing");
                Ok(None)
            }
        }
    }

    /// Visible text columns that contain personal data by their values.
    pub(crate) async fn personal_columns(
        &self,
        catalog: &SchemaCatalog,
    ) -> Result<BTreeSet<(TableRef, String)>, DataError> {
        let tables = catalog
            .tables
            .iter()
            .filter(|table| self.is_visible(&table.table));
        let found = tables.map(|table| async move {
            let suspects = table.columns.iter().filter(|column| {
                column.access == ColumnAccess::Clear
                    && matches!(column.logical_type, LogicalType::Text | LogicalType::Int)
            });
            let suspects = suspects.collect::<Vec<_>>();
            if suspects.is_empty() {
                return Ok(Vec::new());
            }
            let list = suspects.iter().map(|column| sql::identifier(&column.name));
            let statement = format!(
                "SELECT {} FROM {} LIMIT {SAMPLE_ROWS}",
                list.collect::<Vec<_>>().join(", "),
                sql::relation(&table.table)
            );
            // Without a sample the values are unknown, so this must not fail quietly.
            let sample = self.ask(&statement, SAMPLE_ROWS).await?;
            let mut personal = Vec::new();
            for (at, column) in suspects.iter().enumerate() {
                let text = cast(sample.column(at), &arrow_schema::DataType::Utf8)?;
                let is_text = column.logical_type == LogicalType::Text;
                if is_personal(text.as_string::<i32>().iter().flatten(), is_text) {
                    personal.push((table.table.clone(), column.name.clone()));
                }
            }
            Ok::<_, DataError>(personal)
        });
        let found = futures_util::stream::iter(found)
            .buffered(self.source.parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        Ok(found.into_iter().flatten().collect())
    }

    fn is_visible(&self, table: &TableRef) -> bool {
        let mut tables = self.policy.visible_schema().tables.iter();
        tables.any(|visible| visible.table == *table)
    }

    pub(crate) async fn profile(
        &self,
        catalog: &SchemaCatalog,
    ) -> Result<Vec<TableProfile>, DataError> {
        let tables = catalog
            .tables
            .iter()
            .filter(|table| self.is_visible(&table.table));
        let profiles = tables.map(|table| self.profile_table(table));
        futures_util::stream::iter(profiles)
            .buffered(self.source.parallelism())
            .try_collect()
            .await
    }

    async fn profile_table(&self, table: &TableSchema) -> Result<TableProfile, DataError> {
        let relation = sql::relation(&table.table);
        let count = self
            .ask(&format!("SELECT COUNT(*) AS n FROM {relation}"), 1)
            .await?;
        let rows = sql::count(&count, 0, 0);
        let clear = table
            .columns
            .iter()
            .filter(|column| column.access == ColumnAccess::Clear);
        let clear = clear.collect::<Vec<_>>();
        let mut columns = Vec::with_capacity(clear.len());
        for chunk in clear.chunks(CHUNK) {
            let mut parts = Vec::new();
            for column in chunk {
                let name = sql::identifier(&column.name);
                let logical_type = &column.logical_type;
                parts.push(format!("COUNT({name})"));
                parts.push(if is_countable(logical_type) {
                    format!("COUNT(DISTINCT {name})")
                } else {
                    "NULL".to_owned()
                });
                for bound in ["MIN", "MAX"] {
                    parts.push(if is_ordered(logical_type) {
                        format!("{bound}({name})")
                    } else {
                        "NULL".to_owned()
                    });
                }
            }
            let parts = parts
                .iter()
                .enumerate()
                .map(|(at, part)| format!("{part} AS c{at}"));
            let statement = format!(
                "SELECT {} FROM {relation}",
                parts.collect::<Vec<_>>().join(", ")
            );
            let answer = self.try_ask(&statement, 1).await?;
            for (at, column) in chunk.iter().enumerate() {
                let batch = answer.as_ref();
                let at = at * 4;
                let filled = batch.map(|batch| sql::count(batch, 0, at));
                let nulls = filled.filter(|_| rows > 0);
                let nulls = nulls.map(|filled| 1.0 - filled as f64 / rows as f64);
                let distinct = batch.filter(|_| is_countable(&column.logical_type));
                columns.push(ColumnProfile {
                    name: column.name.clone(),
                    null_fraction: nulls.and_then(|share| UnitF64::new(share.max(0.0)).ok()),
                    distinct: distinct.map(|batch| sql::count(batch, 0, at + 1)),
                    min: batch.and_then(|batch| shown(batch, 0, at + 2)),
                    max: batch.and_then(|batch| shown(batch, 0, at + 3)),
                    quantiles: None,
                    top: Vec::new(),
                });
            }
        }
        for (profile, column) in columns.iter_mut().zip(&clear) {
            let name = sql::identifier(&column.name);
            if is_number(&column.logical_type) && rows > 0 {
                profile.quantiles = self.quantiles(&name, &relation).await?;
            }
            let levels = profile.distinct.unwrap_or(0);
            // A value that occurs once can identify a row.
            let category = matches!(column.logical_type, LogicalType::Text | LogicalType::Bool)
                && (1..=MAX_LEVELS).contains(&levels)
                && levels.saturating_mul(2) <= rows;
            if category {
                let statement = format!(
                    "SELECT {name} AS v, COUNT(*) AS n FROM {relation} WHERE {name} IS NOT NULL \
                     GROUP BY {name} ORDER BY COUNT(*) DESC, {name} LIMIT {TOP_VALUES}"
                );
                if let Some(batch) = self.try_ask(&statement, TOP_VALUES).await? {
                    let rows = 0..batch.num_rows();
                    let top = rows.filter_map(|row| {
                        Some((shown(&batch, row, 0)?, sql::count(&batch, row, 1)))
                    });
                    profile.top = top.collect();
                }
            }
        }
        Ok(TableProfile {
            table: table.table.clone(),
            rows,
            columns,
        })
    }

    async fn quantiles(
        &self,
        column: &str,
        relation: &str,
    ) -> Result<Option<[FiniteF64; 5]>, DataError> {
        let parts = [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .enumerate()
            .map(|(at, share)| {
                format!(
                    "PERCENTILE_CONT({share}) WITHIN GROUP \
                 (ORDER BY CAST({column} AS DOUBLE PRECISION)) AS q{at}"
                )
            });
        let parts = parts.collect::<Vec<_>>().join(", ");
        let answer = self
            .try_ask(&format!("SELECT {parts} FROM {relation}"), 1)
            .await?;
        let Some(batch) = answer else {
            return Ok(None);
        };
        let mut quantiles = [FiniteF64::ZERO; 5];
        for (at, slot) in quantiles.iter_mut().enumerate() {
            let array = cast(batch.column(at), &arrow_schema::DataType::Float64)?;
            let array = array.as_primitive::<arrow_array::types::Float64Type>();
            let value = array.iter().next().flatten().map(FiniteF64::new);
            let Some(Ok(value)) = value else {
                return Ok(None);
            };
            *slot = value;
        }
        Ok(Some(quantiles))
    }

    /// Containment of every visible link, as an agent would measure it.
    pub(crate) async fn contained(
        &self,
        survey: &Survey,
        catalog: &SchemaCatalog,
    ) -> Result<Contained, DataError> {
        let mut found = BTreeMap::new();
        for (at, link) in survey.links.iter().enumerate() {
            let ([column], [key]) = (link.from_columns.as_slice(), link.to_columns.as_slice())
            else {
                continue;
            };
            let clear = |table: usize, name: &str| {
                let table = &catalog.tables[table];
                let mut columns = table.columns.iter();
                self.is_visible(&table.table)
                    && columns.any(|c| c.name == name && c.access == ColumnAccess::Clear)
            };
            if !clear(link.from, column) || !clear(link.to, key) {
                continue;
            }
            let statement = survey::containment(
                &sql::relation(&catalog.tables[link.from].table),
                &sql::identifier(column),
                &sql::relation(&catalog.tables[link.to].table),
                &sql::identifier(key),
            );
            if let Some(batch) = self.try_ask(&statement, 1).await? {
                let (values, matched) = (sql::count(&batch, 0, 0), sql::count(&batch, 0, 1));
                if values > 0 {
                    found.insert(at, matched as f64 / values as f64);
                }
            }
        }
        Ok(found)
    }
}

/// Columns with the two values 0 and 1.
pub(crate) fn binary_columns(profiles: &[TableProfile]) -> BTreeSet<(TableRef, String)> {
    let columns = profiles.iter().flat_map(|table| {
        let columns = table
            .columns
            .iter()
            .map(move |column| (&table.table, column));
        columns.filter(|(_, column)| {
            let is = |bound: &Option<Redacted<String>>, digit: &str| {
                let text = bound.as_ref().map(|text| text.get().as_str());
                text.is_some_and(|text| text == digit || text == format!("{digit}.0"))
            };
            column.distinct == Some(2) && is(&column.min, "0") && is(&column.max, "1")
        })
    });
    columns
        .map(|(table, column)| (table.clone(), column.name.clone()))
        .collect()
}

fn shown(batch: &RecordBatch, row: usize, column: usize) -> Option<Redacted<String>> {
    let array = batch.columns().get(column)?;
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    let text = array_value_to_string(array, row).ok()?;
    Some(Redacted::text(&ByteRedactor, &text))
}

/// At least 20% of the non-null values look like one kind of personal data. Integer columns are
/// checked for card numbers only.
fn is_personal<'v>(values: impl Iterator<Item = &'v str>, is_text: bool) -> bool {
    let (mut total, mut hits) = (0u32, [0u32; 4]);
    for value in values {
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        total += 1;
        let checks = [
            is_card(value),
            is_text && is_email(value),
            is_text && is_iban(value),
            is_text && is_phone(value),
        ];
        for (hit, matched) in hits.iter_mut().zip(checks) {
            *hit += u32::from(matched);
        }
    }
    total > 0 && hits.iter().any(|hits| hits * 5 >= total)
}

fn is_email(value: &str) -> bool {
    let Some((user, domain)) = value.rsplit_once('@') else {
        return false;
    };
    let Some((host, top)) = domain.rsplit_once('.') else {
        return false;
    };
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || b".-_".contains(&byte);
    value.len() <= 254
        && !user.is_empty()
        && !value.contains(char::is_whitespace)
        && !host.is_empty()
        && host.bytes().all(plain)
        && (2..=24).contains(&top.len())
        && top.bytes().all(|byte| byte.is_ascii_alphabetic())
}

/// Digits with the separators people use. A bare number is not enough: order numbers look the
/// same.
fn is_phone(value: &str) -> bool {
    let digits = value.bytes().filter(u8::is_ascii_digit).count();
    let shape = |byte: u8| byte.is_ascii_digit() || b"+-(). /".contains(&byte);
    let separators = value
        .bytes()
        .filter(|byte| b"-(). /".contains(byte))
        .count();
    if !(8..=15).contains(&digits) || !value.bytes().all(shape) || is_time_like(value) {
        return false;
    }
    value.starts_with('+') || (value.starts_with('(') || separators >= 2) && digits >= 9
}

/// `2026-01-02 10` and `192.168.10.20` have the digits and separators of a phone number.
fn is_time_like(value: &str) -> bool {
    let bytes = value.as_bytes();
    let year = bytes.len() >= 8 && bytes[..4].iter().all(u8::is_ascii_digit);
    let date = year && matches!(bytes[4], b'-' | b'/' | b'.');
    date || value.bytes().filter(|byte| *byte == b'.').count() == 1
}

fn is_card(value: &str) -> bool {
    let mut digits = Vec::new();
    for byte in value.bytes() {
        match byte {
            b'0'..=b'9' => digits.push(u32::from(byte - b'0')),
            b' ' | b'-' => {}
            _ => return false,
        }
    }
    if !(13..=19).contains(&digits.len()) || digits.iter().all(|digit| *digit == digits[0]) {
        return false;
    }
    let sum = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(at, digit)| match at % 2 {
            0 => *digit,
            _ if *digit > 4 => digit * 2 - 9,
            _ => digit * 2,
        });
    // Issuers start at 2. This also excludes timestamps in milliseconds.
    sum.sum::<u32>() % 10 == 0 && (2..=6).contains(&digits[0])
}

/// ISO 13616: country, check digits, and the whole number is 1 modulo 97.
fn is_iban(value: &str) -> bool {
    let compact = value
        .bytes()
        .filter(|byte| *byte != b' ')
        .collect::<Vec<_>>();
    let [c1, c2, d1, d2, account @ ..] = compact.as_slice() else {
        return false;
    };
    let head = c1.is_ascii_uppercase() && c2.is_ascii_uppercase() && d1.is_ascii_digit();
    if !head || !d2.is_ascii_digit() || !(11..=30).contains(&account.len()) {
        return false;
    }
    let mut remainder = 0u32;
    for byte in account.iter().chain([c1, c2, d1, d2]) {
        remainder = match byte {
            b'0'..=b'9' => (remainder * 10 + u32::from(byte - b'0')) % 97,
            b'A'..=b'Z' => (remainder * 100 + u32::from(byte - b'A') + 10) % 97,
            _ => return false,
        };
    }
    remainder == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn personal_values_by_structure() {
        for value in ["a.b@example.com", "x@y.co.uk"] {
            assert!(is_email(value), "{value}");
        }
        for value in ["@handle", "a@b", "a b@c.de", "a@b.c1"] {
            assert!(!is_email(value), "{value}");
        }
        for value in ["+49 170 1234567", "(555) 123-4567", "+15551234567"] {
            assert!(is_phone(value), "{value}");
        }
        for value in [
            "123456789",
            "2026-01-02 10",
            "2026-01-02",
            "12.3456789012",
            "ABC-123-456-789",
        ] {
            assert!(!is_phone(value), "{value}");
        }
        assert!(is_card("4111 1111 1111 1111") && is_card("5500005555555559"));
        for value in [
            "4111111111111112",
            "1700000000000",
            "0000000000000000",
            "41111",
        ] {
            assert!(!is_card(value), "{value}");
        }
        assert!(is_iban("DE89 3704 0044 0532 0130 00") && is_iban("GB82WEST12345698765432"));
        assert!(!is_iban("DE88370400440532013000") && !is_iban("ORDER12345678901"));
    }

    #[test]
    fn a_fifth_of_the_values_is_enough() {
        let mixed = ["n/a", "n/a", "n/a", "n/a", "a@example.com"];
        assert!(is_personal(mixed.into_iter(), true));
        assert!(!is_personal(
            ["n/a", "x", "y", "z", "w", "a@example.com"].into_iter(),
            true
        ));
        assert!(!is_personal(["a@example.com"].into_iter(), false));
        assert!(!is_personal(["", " "].into_iter(), true));
    }
}
