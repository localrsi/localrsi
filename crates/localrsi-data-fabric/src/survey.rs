//! What the planner knows about the whole table: keys, links and times (VLT-01).
//!
//! These numbers include vault rows, so they stay in this crate. They decide the split and which
//! tables take part in it. What an agent sees is computed again from Discovery.

use std::collections::{BTreeMap, BTreeSet};

use futures_util::{StreamExt, TryStreamExt};
use localrsi_types::{
    data::{LogicalType, QueryLimits, TableRef, TableSchema},
    error::{DataError, QueryFailure},
};

use crate::{backend::Backend, names, ontology::Overrides, postgres::DeclaredLink, sql};

/// Share of child values that must exist in the parent.
const CONTAINMENT: f64 = 0.98;
/// Share of rows that need an event time.
const TIMED: f64 = 0.99;
/// Key candidates that are tried in pairs.
const PAIRED: usize = 6;
/// More days than any real history has.
const MAX_DAYS: u32 = 1_000_000;

const LIMITS: QueryLimits = QueryLimits {
    max_rows: MAX_DAYS,
    max_result_bytes: 256 * 1024 * 1024,
    timeout_ms: 3_600_000,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KeyFacts {
    pub(crate) non_null: u64,
    pub(crate) distinct: u64,
    /// Text values that differ only by case or outer spaces (VLT-04).
    pub(crate) collides: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Surveyed {
    pub(crate) schema: TableSchema,
    pub(crate) rows: u64,
    pub(crate) keys: BTreeMap<String, KeyFacts>,
    pub(crate) event_time: Option<String>,
}

/// A foreign key, declared or inferred. Tables are positions in [`Survey::tables`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Link {
    pub(crate) from: usize,
    pub(crate) from_columns: Vec<String>,
    pub(crate) to: usize,
    pub(crate) to_columns: Vec<String>,
    pub(crate) declared: bool,
    pub(crate) name_score: f64,
    /// Whether one row of the child finds at most one row of the parent, counted and not declared.
    pub(crate) unique: bool,
}

/// Rows per day of the table that places the cutoff.
#[derive(Debug, Clone)]
pub(crate) struct Anchor {
    /// Days since 1970-01-01 and their rows, in order.
    pub(crate) days: Vec<(i64, u64)>,
    /// Latest event time of all temporal tables, in milliseconds, rounded up.
    pub(crate) upper_ms: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct Survey {
    pub(crate) tables: Vec<Surveyed>,
    pub(crate) links: Vec<Link>,
    pub(crate) anchor: Option<Anchor>,
}

pub(crate) const fn is_key_type(logical_type: &LogicalType) -> bool {
    match logical_type {
        LogicalType::Int | LogicalType::Text | LogicalType::Uuid => true,
        // Always integral, and within the range of `bigint`.
        LogicalType::Decimal { precision, scale } => *scale == 0 && *precision <= 18,
        _ => false,
    }
}

const fn is_time(logical_type: &LogicalType) -> bool {
    matches!(
        logical_type,
        LogicalType::Date | LogicalType::Timestamp { .. }
    )
}

/// Whether a comparison of the two never needs a cast that can fail.
pub(crate) fn comparable(left: &LogicalType, right: &LogicalType) -> bool {
    use LogicalType as T;
    match (left, right) {
        (T::Int | T::Decimal { .. }, T::Int | T::Decimal { .. }) => true,
        (T::Text | T::Uuid | T::Date | T::Bool | T::Timestamp { .. }, _) => left == right,
        _ => false,
    }
}

impl Surveyed {
    pub(crate) fn column_type(&self, name: &str) -> Option<&LogicalType> {
        let mut columns = self.schema.columns.iter();
        columns
            .find(|column| column.name == name)
            .map(|column| &column.logical_type)
    }

    /// The primary key, if it is one column.
    pub(crate) fn single_key(&self) -> Option<&str> {
        match self.schema.primary_key.as_slice() {
            [key] => Some(key),
            _ => None,
        }
    }
}

fn normalized(name: &str) -> String {
    names::words(name).join("_")
}

/// Runs one statement of the planner. Too little memory for an exact answer gives `None`.
async fn ask(
    source: &Backend,
    statement: &str,
) -> Result<Option<arrow_array::RecordBatch>, DataError> {
    match source.fetch(statement, MAX_DAYS, &LIMITS).await {
        Ok(fetched) => Ok(Some(fetched.batch)),
        Err(DataError::Execute {
            kind: QueryFailure::ResourceLimit,
        }) => Ok(None),
        Err(error) => Err(error),
    }
}

impl Survey {
    pub(crate) async fn take(
        source: &Backend,
        tables: Vec<TableSchema>,
        declared: &[DeclaredLink],
        overrides: &Overrides,
    ) -> Result<Self, DataError> {
        // Names that occur in more than one table may be join keys without looking like keys.
        let mut seen = BTreeMap::<String, u32>::new();
        for column in tables.iter().flat_map(|table| &table.columns) {
            *seen.entry(normalized(&column.name)).or_default() += 1;
        }
        let shared = seen.into_iter().filter(|(_, tables)| *tables > 1);
        let shared = shared.map(|(name, _)| name).collect::<BTreeSet<_>>();

        let surveys = tables
            .into_iter()
            .map(|table| survey_table(source, table, &shared));
        let tables = futures_util::stream::iter(surveys)
            .buffered(source.parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        let mut survey = Self {
            tables,
            links: Vec::new(),
            anchor: None,
        };
        overrides.apply(source, &mut survey).await?;
        survey.link(source, declared).await?;
        survey.find_anchor(source, overrides).await?;
        Ok(survey)
    }

    pub(crate) fn position(&self, table: &TableRef) -> Option<usize> {
        self.tables
            .iter()
            .position(|entry| entry.schema.table == *table)
    }

    async fn link(&mut self, source: &Backend, declared: &[DeclaredLink]) -> Result<(), DataError> {
        for link in declared {
            let (Some(from), Some(to)) = (self.position(&link.from), self.position(&link.to))
            else {
                continue;
            };
            self.links.push(Link {
                from,
                from_columns: link.from_columns.clone(),
                to,
                to_columns: link.to_columns.clone(),
                declared: true,
                name_score: 1.0,
                unique: false,
            });
        }
        let candidates = self.candidates();
        let checks = candidates.into_iter().map(|link| async {
            let contained = self.containment(source, &link).await?;
            Ok::<_, DataError>((link, contained))
        });
        let checked = futures_util::stream::iter(checks)
            .buffered(source.parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        // The best parent of each column. A column has one meaning, so it has one parent.
        let mut best = BTreeMap::<(usize, String), Link>::new();
        for (link, contained) in checked {
            if contained < CONTAINMENT {
                continue;
            }
            let key = (link.from, link.from_columns.concat());
            let rows = |link: &Link| self.tables[link.to].rows;
            let better = best
                .get(&key)
                .is_none_or(|old| (link.name_score, rows(&link)) > (old.name_score, rows(old)));
            if better {
                best.insert(key, link);
            }
        }
        self.links.extend(best.into_values());
        self.links.sort_by(|a, b| {
            let key = |link: &Link| (link.from, !link.declared, link.from_columns.clone());
            key(a).cmp(&key(b))
        });
        let unique = self.links.iter().map(|link| self.unique(source, link));
        let unique = futures_util::stream::iter(unique)
            .buffered(source.parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        for (link, unique) in self.links.iter_mut().zip(unique) {
            link.unique = unique;
        }
        Ok(())
    }

    /// `11d`, P5-A: a link that the operator declares may name columns that repeat in the parent.
    /// A join on them counts a child row once per copy. The primary key is counted already.
    async fn unique(&self, source: &Backend, link: &Link) -> Result<bool, DataError> {
        let parent = &self.tables[link.to].schema;
        let key = &parent.primary_key;
        if !key.is_empty() && key.iter().all(|column| link.to_columns.contains(column)) {
            return Ok(true);
        }
        let columns = link.to_columns.iter().map(|column| sql::identifier(column));
        let columns = columns.collect::<Vec<_>>();
        if columns.is_empty() {
            return Ok(false);
        }
        // A null matches nothing, so it cannot repeat.
        let filled = columns.iter().map(|column| format!("{column} IS NOT NULL"));
        let filled = filled.collect::<Vec<_>>().join(" AND ");
        let relation = sql::relation(&parent.table);
        let statement = format!(
            "SELECT a.n AS n, b.m AS m FROM \
             (SELECT COUNT(*) AS n FROM {relation} WHERE {filled}) AS a CROSS JOIN \
             (SELECT COUNT(*) AS m FROM (SELECT DISTINCT {} FROM {relation} WHERE {filled}) AS d) \
             AS b",
            columns.join(", ")
        );
        // Without an answer nothing is proven.
        let answer = ask(source, &statement).await?;
        Ok(answer.is_some_and(|batch| sql::count(&batch, 0, 0) == sql::count(&batch, 0, 1)))
    }

    /// Column pairs whose names and types fit, without those that are declared.
    fn candidates(&self) -> Vec<Link> {
        let mut found = Vec::new();
        for (from, child) in self.tables.iter().enumerate() {
            for (column, facts) in &child.keys {
                let taken = |link: &Link| link.from == from && link.from_columns.contains(column);
                if facts.non_null == 0 || self.links.iter().any(taken) {
                    continue;
                }
                for (to, parent) in self.tables.iter().enumerate() {
                    let Some(key) = parent.single_key().filter(|_| from != to) else {
                        continue;
                    };
                    let types = (child.column_type(column), parent.column_type(key));
                    let fits = matches!(types, (Some(a), Some(b)) if comparable(a, b));
                    let score = name_score(column, &parent.schema.table.name, key);
                    if !fits || score == 0.0 || !self.points_up(from, column, to) {
                        continue;
                    }
                    found.push(Link {
                        from,
                        from_columns: vec![column.clone()],
                        to,
                        to_columns: vec![key.to_owned()],
                        declared: false,
                        name_score: score,
                        unique: false,
                    });
                }
            }
        }
        found
    }

    /// Two tables with the same key are one to one. Only one of them is the parent: the one the
    /// key is named after, else the larger one, else the first.
    fn points_up(&self, from: usize, column: &str, to: usize) -> bool {
        let (child, parent) = (&self.tables[from], &self.tables[to]);
        if child.single_key() != Some(column) {
            return true;
        }
        let named = |table: &Surveyed| {
            let stem = names::stem(&table.schema.table.name);
            names::words(column).starts_with(&stem)
        };
        match (named(child), named(parent)) {
            (false, true) => true,
            (true, false) => false,
            _ => (child.rows, std::cmp::Reverse(from)) < (parent.rows, std::cmp::Reverse(to)),
        }
    }

    async fn containment(&self, source: &Backend, link: &Link) -> Result<f64, DataError> {
        let (Some(column), Some(key)) = (link.from_columns.first(), link.to_columns.first()) else {
            return Ok(0.0);
        };
        let statement = containment(
            &sql::relation(&self.tables[link.from].schema.table),
            &sql::identifier(column),
            &sql::relation(&self.tables[link.to].schema.table),
            &sql::identifier(key),
        );
        let answer = ask(source, &statement).await?;
        Ok(answer.map_or(0.0, |batch| {
            let (values, found) = (sql::count(&batch, 0, 0), sql::count(&batch, 0, 1));
            if values == 0 {
                0.0
            } else {
                found as f64 / values as f64
            }
        }))
    }

    async fn find_anchor(
        &mut self,
        source: &Backend,
        overrides: &Overrides,
    ) -> Result<(), DataError> {
        let dialect = source.dialect();
        let mut upper = None;
        for table in &self.tables {
            let Some(column) = table.event_time.as_deref() else {
                continue;
            };
            let latest = format!(
                "SELECT CAST(CEIL(MAX({}) * 1000) AS BIGINT) FROM {}",
                sql::epoch(column, dialect),
                sql::relation(&table.schema.table)
            );
            let latest = ask(source, &latest).await?;
            upper = upper.max(latest.and_then(|batch| sql::integer(&batch, 0, 0)));
        }
        let chosen = overrides
            .anchor
            .as_ref()
            .and_then(|table| self.position(table));
        let largest = || {
            let timed = self.tables.iter().enumerate();
            let timed = timed.filter(|(_, table)| table.event_time.is_some() && table.rows > 0);
            // The first of equals, so that the choice does not depend on anything else.
            timed
                .max_by_key(|(at, table)| (table.rows, std::cmp::Reverse(*at)))
                .map(|(at, _)| at)
        };
        let Some(table) = chosen.or_else(largest) else {
            return Ok(());
        };
        let entry = &self.tables[table];
        let (Some(column), Some(upper_ms)) = (entry.event_time.as_deref(), upper) else {
            return Ok(());
        };
        let statement = format!(
            "SELECT day, COUNT(*) AS n FROM (SELECT CAST(FLOOR(({}) / 86400) AS BIGINT) AS day \
             FROM {}) AS d WHERE day IS NOT NULL GROUP BY day ORDER BY day",
            sql::epoch(column, dialect),
            sql::relation(&entry.schema.table)
        );
        let Some(batch) = ask(source, &statement).await? else {
            return Ok(());
        };
        let days = (0..batch.num_rows())
            .filter_map(|row| Some((sql::integer(&batch, row, 0)?, sql::count(&batch, row, 1))));
        self.anchor = Some(Anchor {
            days: days.collect(),
            upper_ms,
        });
        Ok(())
    }
}

/// Distinct values of the child column, and how many of them the parent has.
pub(crate) fn containment(child: &str, column: &str, parent: &str, key: &str) -> String {
    format!(
        "SELECT COUNT(*) AS n, COUNT(p.k) AS m FROM \
         (SELECT DISTINCT c.{column} AS k FROM {child} AS c WHERE c.{column} IS NOT NULL) AS a \
         LEFT JOIN (SELECT DISTINCT q.{key} AS k FROM {parent} AS q) AS p ON p.k = a.k"
    )
}

/// 0 for names that do not suggest a link.
fn name_score(column: &str, parent: &str, key: &str) -> f64 {
    let (column, key) = (names::words(column), names::words(key));
    let stem = names::stem(parent);
    let named = |prefix: &[String]| {
        let expected = prefix.iter().chain(key.last()).cloned().collect::<Vec<_>>();
        (column == expected, column.ends_with(&expected))
    };
    let generic = key.len() == 1 && matches!(key[0].as_str(), "id" | "key" | "code" | "uuid");
    if generic {
        return match named(&stem) {
            (true, _) => 1.0,
            (_, true) => 0.85, // `billing_customer_id`
            _ => 0.0,
        };
    }
    if column == key {
        // `customer_id` is the key of `customers` rather than of `customer_profiles`.
        return if key.starts_with(&stem) { 1.0 } else { 0.9 };
    }
    if column.ends_with(&key) { 0.8 } else { 0.0 }
}

async fn survey_table(
    source: &Backend,
    mut schema: TableSchema,
    shared: &BTreeSet<String>,
) -> Result<Surveyed, DataError> {
    let relation = sql::relation(&schema.table);
    let candidates = schema.columns.iter().enumerate().filter(|(at, column)| {
        is_key_type(&column.logical_type)
            && (*at == 0
                || names::is_key(&column.name)
                || shared.contains(&normalized(&column.name))
                || schema.primary_key.contains(&column.name))
    });
    let candidates = candidates
        .map(|(_, column)| (column.name.clone(), column.logical_type.clone()))
        .collect::<Vec<_>>();
    let times = schema
        .columns
        .iter()
        .filter(|column| is_time(&column.logical_type));
    let times = times.map(|column| column.name.clone()).collect::<Vec<_>>();

    let mut parts = vec!["COUNT(*)".to_owned()];
    parts.extend(
        candidates
            .iter()
            .map(|(name, _)| format!("COUNT({})", sql::identifier(name))),
    );
    parts.extend(
        times
            .iter()
            .map(|name| format!("COUNT({})", sql::identifier(name))),
    );
    let statement = format!("SELECT {} FROM {relation}", numbered(&parts));
    let counts = ask(source, &statement).await?;
    let counted = |at: usize| counts.as_ref().map_or(0, |batch| sql::count(batch, 0, at));
    let rows = counted(0);

    let mut keys = BTreeMap::new();
    for (at, (name, logical_type)) in candidates.iter().enumerate() {
        let column = sql::identifier(name);
        let folded = match logical_type {
            LogicalType::Text => format!("COUNT(DISTINCT LOWER(TRIM({column})))"),
            _ => "0".to_owned(),
        };
        let statement =
            format!("SELECT COUNT(DISTINCT {column}) AS a, {folded} AS b FROM {relation}");
        // Without an answer the column is not used as a key.
        if let Some(batch) = ask(source, &statement).await? {
            let distinct = sql::count(&batch, 0, 0);
            keys.insert(
                name.clone(),
                KeyFacts {
                    non_null: counted(at + 1),
                    distinct,
                    collides: *logical_type == LogicalType::Text
                        && sql::count(&batch, 0, 1) != distinct,
                },
            );
        }
    }
    if schema.primary_key.is_empty() && rows > 0 {
        schema.primary_key = primary_key(source, &schema, &keys, rows).await?;
    }

    let mut event_time = None;
    for (at, name) in times.iter().enumerate() {
        let filled = counted(1 + candidates.len() + at) as f64 >= TIMED * rows as f64;
        let rank = names::event_time(name).filter(|_| filled && rows > 0);
        // The first column wins among equals.
        if let Some(rank) = rank
            && event_time.as_ref().is_none_or(|(best, _)| rank > *best)
        {
            event_time = Some((rank, name.clone()));
        }
    }
    Ok(Surveyed {
        schema,
        rows,
        keys,
        event_time: event_time.map(|(_, name)| name),
    })
}

/// Aliases, because PostgreSQL would name every output column `count`.
fn numbered(parts: &[String]) -> String {
    let parts = parts
        .iter()
        .enumerate()
        .map(|(at, part)| format!("{part} AS c{at}"));
    parts.collect::<Vec<_>>().join(", ")
}

/// One unique column, or the first unique pair of key columns.
async fn primary_key(
    source: &Backend,
    schema: &TableSchema,
    keys: &BTreeMap<String, KeyFacts>,
    rows: u64,
) -> Result<Vec<String>, DataError> {
    let in_order = schema.columns.iter().filter_map(|column| {
        let facts = keys.get(&column.name)?;
        (facts.non_null == rows).then_some((column.name.as_str(), facts))
    });
    let in_order = in_order.collect::<Vec<_>>();
    let stem = names::stem(&schema.table.name);
    let rank = |name: &str| {
        let words = names::words(name);
        match words.as_slice() {
            [only] if only == "id" => 3,
            _ if words.starts_with(&stem) && names::is_key(name) => 2,
            _ => u8::from(names::is_key(name)),
        }
    };
    let unique = in_order
        .iter()
        .enumerate()
        .filter(|(_, (_, facts))| facts.distinct == rows);
    let single = unique.max_by_key(|(at, (name, _))| (rank(name), std::cmp::Reverse(*at)));
    if let Some((_, (name, _))) = single {
        return Ok(vec![(*name).to_owned()]);
    }
    let paired = &in_order[..in_order.len().min(PAIRED)];
    for (at, (first, a)) in paired.iter().enumerate() {
        for (second, b) in &paired[at + 1..] {
            if a.distinct.saturating_mul(b.distinct) < rows {
                continue;
            }
            let statement = format!(
                "SELECT COUNT(*) AS n FROM (SELECT DISTINCT {}, {} FROM {}) AS d",
                sql::identifier(first),
                sql::identifier(second),
                sql::relation(&schema.table)
            );
            let answer = ask(source, &statement).await?;
            if answer.is_some_and(|batch| sql::count(&batch, 0, 0) == rows) {
                return Ok(vec![(*first).to_owned(), (*second).to_owned()]);
            }
        }
    }
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_names() {
        for (column, parent, key, expected) in [
            ("customer_id", "customers", "id", 1.0),
            ("customer_id", "customers", "customer_id", 1.0),
            ("customer_id", "customer_profiles", "customer_id", 0.9),
            ("billing_customer_id", "customers", "id", 0.85),
            ("raceId", "races", "raceId", 1.0),
            ("year", "seasons", "year", 0.9),
            ("id", "customers", "id", 0.0),
            ("order_id", "customers", "id", 0.0),
            (
                "product_category_name",
                "translation",
                "product_category_name",
                0.9,
            ),
        ] {
            assert_eq!(
                name_score(column, parent, key),
                expected,
                "{column} {parent}.{key}"
            );
        }
    }
}
