//! Which rows a source holds, whatever columns it has (`11f`, H-2).
//!
//! The lineage of VLT-51 is made of column names, so one more column would start M and the looks
//! again. A sketch of a table is a sample of its rows: the 128 keys that a fixed order puts first,
//! and a hash of every attribute of each of them. The order depends on the key only, so a table
//! with more rows, fewer rows or other columns gives mostly the same sample. Two sources hold the
//! same population if an attribute has the same values for the same keys. Keys alone say nothing,
//! because every shop has an order 17.
//!
//! The sample is taken from both sides of the split. It never leaves the ledger: agents see
//! neither it nor what it was compared with.

use std::{cmp::Reverse, collections::HashMap};

use datafusion::arrow::compute::cast;
use localrsi_sql_vault::ENTITY_BUCKET_FUNCTION;
use localrsi_types::{
    data::{ColumnAccess, LogicalType, QueryLimits, SchemaCatalog, SqlDialect, VaultSplitSpec},
    error::{DataError, QueryFailure},
};

use crate::{
    backend::Backend,
    plan, sql,
    survey::{Survey, Surveyed},
};

/// Rows in a sample.
const KEYS: usize = 128;
/// Attributes of a sample, the first ones by name.
const COLUMNS: usize = 32;
/// Key columns that are sampled per table. A new column may be the better key.
const HANDLES: usize = 2;
/// Characters of an attribute that count.
const PREFIX: usize = 64;
/// Fewer common keys prove nothing.
const COMMON: usize = 8;
/// How surprising the agreement has to be, in bits: as much as 40 equal tosses of a coin. A column
/// that is nearly constant does not get there, however often it agrees.
const EVIDENCE: f64 = 40.0;
/// Identifiers of this length are one of a kind, as a UUID or an address, and an attribute too.
const UNIQUE_KEY: usize = 16;
const VERSION: u8 = 1;

const LIMITS: QueryLimits = QueryLimits {
    max_rows: KEYS as u32,
    max_result_bytes: 16 * 1024 * 1024,
    timeout_ms: 3_600_000,
};

#[derive(Debug, PartialEq)]
struct Sketch {
    /// Ascending.
    keys: Vec<u64>,
    /// One value per key. 0 is `NULL`.
    columns: Vec<Vec<u32>>,
}

fn digest(text: &str) -> u64 {
    let hash = blake3::hash(text.as_bytes());
    let head = hash.as_bytes().iter().take(8);
    head.fold(0, |value, byte| value << 8 | u64::from(*byte))
}

fn cell(text: &str) -> u32 {
    (digest(text) as u32).max(1)
}

impl Sketch {
    /// `rows` are the keys with their attributes, all of the same number.
    fn of(mut rows: Vec<(String, Vec<Option<String>>)>) -> Self {
        rows.sort_by_cached_key(|(key, _)| digest(key));
        rows.dedup_by_key(|(key, _)| digest(key));
        let width = rows.first().map_or(0, |(_, cells)| cells.len());
        let mut columns: Vec<Vec<u32>> = (0..width)
            .map(|at| {
                let cells = rows.iter().map(|(_, cells)| cells.get(at)?.as_deref());
                cells.map(|text| text.map_or(0, cell)).collect()
            })
            .collect();
        let keys: Vec<u32> = rows.iter().map(|(key, _)| cell(key)).collect();
        // A copy of the key is no attribute. A key that is one of a kind is one by itself.
        columns.retain(|column| *column != keys);
        if rows.iter().all(|(key, _)| key.len() >= UNIQUE_KEY) {
            columns.push(keys);
        }
        Self {
            keys: rows.iter().map(|(key, _)| digest(key)).collect(),
            columns,
        }
    }

    /// Version, number of keys, number of columns, the keys, then column by column.
    fn encode(&self) -> Vec<u8> {
        let mut bytes = vec![VERSION, self.keys.len() as u8, self.columns.len() as u8];
        for key in &self.keys {
            bytes.extend(key.to_le_bytes());
        }
        for cell in self.columns.iter().flatten() {
            bytes.extend(cell.to_le_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let [VERSION, keys, columns, rest @ ..] = bytes else {
            return None;
        };
        let (count, columns) = (usize::from(*keys), usize::from(*columns));
        if rest.len() != count * 8 + count * columns * 4 {
            return None;
        }
        let (keys, cells) = rest.split_at(count * 8);
        let (keys, _) = keys.as_chunks::<8>();
        let (cells, _) = cells.as_chunks::<4>();
        let cells: Vec<u32> = cells.iter().map(|cell| u32::from_le_bytes(*cell)).collect();
        Some(Self {
            keys: keys.iter().map(|key| u64::from_le_bytes(*key)).collect(),
            columns: cells.chunks(count.max(1)).map(<[u32]>::to_vec).collect(),
        })
    }

    fn is_same_population(&self, other: &Self) -> bool {
        let common = self.keys.iter().enumerate();
        let common = common.filter_map(|(at, key)| Some((at, other.keys.binary_search(key).ok()?)));
        let common: Vec<(usize, usize)> = common.collect();
        common.len() >= COMMON
            && self.columns.iter().any(|mine| {
                let mut others = other.columns.iter();
                others.any(|theirs| agree(mine, theirs, &common))
            })
    }
}

/// Whether two attributes are one, by their values for the common keys. A rare value says more than
/// a frequent one, and a constant says nothing.
fn agree(mine: &[u32], theirs: &[u32], common: &[(usize, usize)]) -> bool {
    let mut seen = HashMap::<u32, f64>::new();
    for value in mine.iter().chain(theirs) {
        *seen.entry(*value).or_default() += 1.0;
    }
    let all = (mine.len() + theirs.len()) as f64;
    let (mut filled, mut equal, mut bits) = (0, 0, 0.0);
    for (left, right) in common {
        let (Some(left), Some(right)) = (mine.get(*left), theirs.get(*right)) else {
            return false;
        };
        if (*left, *right) == (0, 0) {
            continue;
        }
        filled += 1;
        if left == right {
            equal += 1;
            bits += (all / seen.get(left).copied().unwrap_or(all)).log2();
        }
    }
    filled >= COMMON && equal * 10 >= filled * 9 && bits >= EVIDENCE
}

/// Whether two sketches of [`crate::SealedSource::populations`] were taken from the same rows. The
/// store of the Vault ledger compares with it (VLT-51).
#[must_use]
pub fn same_population(one: &[u8], other: &[u8]) -> bool {
    match (Sketch::decode(one), Sketch::decode(other)) {
        (Some(one), Some(other)) => one.is_same_population(&other),
        _ => false,
    }
}

const fn is_scalar(logical_type: &LogicalType) -> bool {
    !matches!(
        logical_type,
        LogicalType::Bytes | LogicalType::Json | LogicalType::Other { .. }
    )
}

/// The columns that name a row best, and whether a value of theirs can come twice. A time names one
/// only if nothing else does.
fn handles(table: &Surveyed) -> Vec<(&str, bool)> {
    let keys = table.keys.iter();
    let mut keys: Vec<_> = keys
        .filter(|(_, facts)| facts.distinct >= COMMON as u64)
        .collect();
    keys.sort_by_key(|(name, facts)| (Reverse(facts.distinct), *name));
    keys.truncate(HANDLES);
    if keys.is_empty() {
        let time = table.event_time.as_deref();
        return time.map(|time| (time, true)).into_iter().collect();
    }
    keys.into_iter()
        .map(|(name, facts)| (name.as_str(), facts.distinct < facts.non_null))
        .collect()
}

/// The same order on a server and on files, for keys of the same text.
fn order(dialect: SqlDialect) -> String {
    let bucket = |salt: &str| match dialect {
        SqlDialect::DataFusion => format!("{ENTITY_BUCKET_FUNCTION}('{salt}', d.k)"),
        SqlDialect::Postgres => format!(
            "CAST(CAST('x' || SUBSTR(encode(sha256(convert_to('{salt}:' || d.k, 'UTF8')), 'hex'), \
             1, 15) AS BIT(60)) AS BIGINT) % 100"
        ),
    };
    format!(
        "{}, {}, d.k{}",
        bucket("population a"),
        bucket("population b"),
        bytewise(dialect)
    )
}

/// Text is compared by its bytes, whatever the locale of the server is.
const fn bytewise(dialect: SqlDialect) -> &'static str {
    match dialect {
        SqlDialect::DataFusion => "",
        SqlDialect::Postgres => " COLLATE \"C\"",
    }
}

/// One statement per key column: the sampled keys, each with the smallest text of every attribute.
fn statement(
    relation: &str,
    dialect: SqlDialect,
    (key, repeats): (&str, bool),
    attributes: &[&str],
) -> String {
    let key = sql::identifier(key);
    let bytewise = bytewise(dialect);
    let mut outputs = vec!["s.k AS k".to_owned()];
    outputs.extend(attributes.iter().enumerate().map(|(at, name)| {
        let name = sql::identifier(name);
        format!("MIN(SUBSTR(CAST(t.{name} AS VARCHAR), 1, {PREFIX}){bytewise}) AS c{at}")
    }));
    let distinct = if repeats { "DISTINCT " } else { "" };
    format!(
        "SELECT {} FROM (SELECT d.k FROM (SELECT {distinct}CAST({key} AS VARCHAR) AS k \
         FROM {relation} WHERE {key} IS NOT NULL) AS d ORDER BY {} LIMIT {KEYS}) AS s \
         JOIN {relation} AS t ON CAST(t.{key} AS VARCHAR) = s.k GROUP BY s.k",
        outputs.join(", "),
        order(dialect),
    )
}

/// Sketches of every table that the split divides. A table with reference data is left out: two
/// unrelated sources may both know all countries.
pub(crate) async fn sample(
    source: &Backend,
    survey: &Survey,
    catalog: &SchemaCatalog,
    split: &VaultSplitSpec,
) -> Result<Vec<Vec<u8>>, DataError> {
    let divided = split.tables.iter().filter(|e| !plan::is_static(&e.class));
    let mut sketches = Vec::new();
    for entry in divided {
        let known = catalog
            .tables
            .iter()
            .find(|table| table.table == entry.table);
        let surveyed = survey.position(&entry.table).map(|at| &survey.tables[at]);
        let (Some(known), Some(surveyed)) = (known, surveyed) else {
            continue;
        };
        let relation = sql::relation(&entry.table);
        for handle in handles(surveyed) {
            // A withheld column names rows, by its hash, and says nothing about them.
            let attributes = known.columns.iter().filter(|column| {
                column.name != handle.0
                    && column.access == ColumnAccess::Clear
                    && is_scalar(&column.logical_type)
            });
            let mut attributes: Vec<&str> = attributes.map(|c| c.name.as_str()).collect();
            attributes.sort_unstable();
            attributes.truncate(COLUMNS);
            let statement = statement(&relation, source.dialect(), handle, &attributes);
            let batch = match source.fetch(&statement, LIMITS.max_rows, &LIMITS).await {
                Ok(fetched) => fetched.batch,
                Err(DataError::Execute {
                    kind: QueryFailure::ResourceLimit,
                }) => {
                    tracing::warn!(
                        table = %entry.table,
                        "too many keys to sample; with another set of columns this table would \
                         count as other data in the Vault ledger"
                    );
                    continue;
                }
                Err(error) => return Err(error),
            };
            let text = batch.columns().iter().map(|column| {
                let text = cast(column, &arrow_schema::DataType::Utf8);
                text.map_err(|_| crate::reason::connect("a sample of the keys cannot be read"))
            });
            let text = text.collect::<Result<Vec<_>, _>>()?;
            let sketch = rows(&text);
            if sketch.keys.len() >= COMMON && !sketch.columns.is_empty() {
                sketches.push(sketch.encode());
            }
        }
    }
    Ok(sketches)
}

fn rows(columns: &[arrow_array::ArrayRef]) -> Sketch {
    use arrow_array::{Array as _, cast::AsArray as _};
    let columns: Vec<_> = columns
        .iter()
        .filter_map(|c| c.as_string_opt::<i32>())
        .collect();
    let [keys, attributes @ ..] = columns.as_slice() else {
        return Sketch::of(Vec::new());
    };
    let value = |column: &arrow_array::StringArray, row: usize| {
        column.is_valid(row).then(|| column.value(row).to_owned())
    };
    let rows = (0..keys.len()).filter_map(|row| {
        let cells = attributes.iter().map(|column| value(column, row));
        Some((value(keys, row)?, cells.collect()))
    });
    Sketch::of(rows.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed function of its arguments that looks random.
    fn draw(seed: u64, row: u64, below: u64) -> String {
        (digest(&format!("{seed}/{row}")) % below).to_string()
    }

    /// What [`statement`] answers for a table with these rows.
    fn sketch(
        ids: impl Iterator<Item = String>,
        attributes: &[&dyn Fn(&str) -> String],
    ) -> Vec<u8> {
        let mut ids: Vec<String> = ids.collect();
        ids.sort_by_cached_key(|id| digest(&format!("order {id}")));
        ids.truncate(KEYS);
        let rows = ids.into_iter().map(|id| {
            let cells = attributes.iter().map(|attribute| Some(attribute(&id)));
            let cells = cells.collect();
            (id, cells)
        });
        Sketch::of(rows.collect()).encode()
    }

    fn numbers(n: u64) -> impl Iterator<Item = String> {
        (1..=n).map(|id| id.to_string())
    }

    #[test]
    fn h2_other_columns_and_more_rows_are_the_same_population() {
        let row = |id: &str| id.parse::<u64>().unwrap();
        let sold = |id: &str| draw(1, row(id), 2);
        let age = |id: &str| draw(2, row(id), 90);
        let weather = |id: &str| draw(3, row(id), 5);
        let first = sketch(numbers(3_000), &[&sold, &age]);
        for (what, later) in [
            ("one more", sketch(numbers(3_000), &[&sold, &age, &weather])),
            ("one less", sketch(numbers(3_000), &[&sold])),
            ("another order", sketch(numbers(3_000), &[&weather, &age])),
            ("twice the rows", sketch(numbers(6_000), &[&weather, &age])),
            ("a third of them", sketch(numbers(1_000), &[&weather, &age])),
        ] {
            assert!(same_population(&first, &later), "{what}");
            assert!(same_population(&later, &first), "{what}");
        }
        // Nothing is left that both have.
        let other = sketch(numbers(3_000), &[&weather]);
        assert!(!same_population(&first, &other));
    }

    /// Unrelated tables have the IDs 1 to n as well, and attributes with few values.
    #[test]
    fn h2_the_same_keys_are_not_the_same_population() {
        let mut found = 0;
        for seed in 0..200 {
            let table = |table: u64| {
                let row = |id: &str| id.parse::<u64>().unwrap();
                let coin = move |id: &str| draw(seed * 10 + table, row(id), 2);
                let rare = move |id: &str| {
                    let rare = draw(seed * 10 + table + 2, row(id), 12) == "0";
                    u8::from(rare).to_string()
                };
                let age = move |id: &str| draw(seed * 10 + table + 4, row(id), 90);
                let same = |_: &str| "EUR".to_owned();
                let copy = str::to_owned;
                sketch(numbers(2_000), &[&coin, &rare, &age, &same, &copy])
            };
            found += u32::from(same_population(&table(0), &table(1)));
        }
        assert_eq!(found, 0);
    }

    /// The same identifiers are the same entities, whatever was measured, if nobody else has them.
    #[test]
    fn h2_a_key_that_is_one_of_a_kind_is_enough() {
        let long = |id: String| format!("{:016x}", digest(&id));
        let one = sketch(
            numbers(500).map(long),
            &[&|id: &str| draw(1, digest(id), 9)],
        );
        let two = sketch(
            numbers(500).map(long),
            &[&|id: &str| draw(2, digest(id), 9)],
        );
        assert!(same_population(&one, &two));
        let others = (501..=1_000).map(|id: u64| long(id.to_string()));
        let three = sketch(others, &[&|id: &str| draw(1, digest(id), 9)]);
        assert!(!same_population(&one, &three));
    }

    #[test]
    fn a_sketch_survives_the_ledger_and_a_broken_one_matches_nothing() {
        let row = |id: &str| draw(1, id.parse().unwrap(), 50);
        let bytes = sketch(numbers(300), &[&row]);
        assert_eq!(bytes.len(), 3 + KEYS * 12);
        assert_eq!(Sketch::decode(&bytes).unwrap().encode(), bytes);
        for broken in [
            &bytes[1..],
            &bytes[..bytes.len() - 1],
            &[][..],
            &[VERSION, 0, 0],
        ] {
            assert!(!same_population(broken, &bytes));
            assert!(!same_population(broken, broken));
        }
    }
}
