//! Entities at the Vault cutoff (`11b` and `11e`, P2-H1).
//!
//! A temporal split puts every row on the side of its time, so an entity with a history has rows
//! on both sides. With `--group` beside `--time` each entity is kept on one side as well: one
//! that crosses the cutoff goes to the side its hash bucket names, exactly as an entity split
//! would place it, and its rows on the other side are quarantined. So the Vault holds later rows
//! only, and no entity that Discovery has seen. Nothing here looks at another column.
//!
//! The counts below are measured on the source with the statements that fill the partition files.

use localrsi_sql_vault::SealPolicy;
use localrsi_types::{
    data::{
        ColumnAccess, LogicalType, Partition, QueryLimits, SchemaCatalog, SplitRule, TableClass,
        TableRef, TableSplit, VaultSplitSpec,
    },
    error::{DataError, QueryFailure},
    id::ContentHash,
};
use serde::{Deserialize, Serialize};

use crate::{
    backend::Backend,
    names, plan,
    reason::split as split_error,
    sql,
    survey::{Survey, is_key_type},
};

const LIMITS: QueryLimits = QueryLimits {
    max_rows: 1,
    max_result_bytes: 1 << 20,
    timeout_ms: 3_600_000,
};

/// Values of one key-like column with rows in Discovery and in the Vault. Counts only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityOverlap {
    /// One table, or every divided table that has the column when it is the pinned group.
    pub tables: Vec<TableRef>,
    pub column: String,
    /// Rows of both sides that have a value.
    pub rows: u64,
    /// Different values on both sides together. Text that differs only by case or by outer
    /// spaces counts as one value (VLT-04).
    pub distinct: u64,
    /// Values with rows on both sides.
    pub shared: u64,
}

/// The entity rule beside a temporal split. Stored with the partition files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Isolation {
    pub(crate) column: String,
    salt: String,
}

impl Isolation {
    pub(crate) fn new(column: &str, split: &VaultSplitSpec, dataset: ContentHash) -> Self {
        Self {
            column: column.to_owned(),
            salt: plan::salt(split.seed, dataset),
        }
    }

    /// The entity split that decides about entities on both sides of the cutoff.
    fn buckets(&self, split: &VaultSplitSpec) -> VaultSplitSpec {
        let timed = split.tables.iter().filter(|e| !plan::is_static(&e.class));
        VaultSplitSpec {
            schema_version: split.schema_version,
            seed: split.seed,
            rule: SplitRule::Entity {
                salt: self.salt.clone(),
            },
            tables: timed
                .map(|entry| TableSplit {
                    table: entry.table.clone(),
                    class: TableClass::Entity {
                        column: self.column.clone(),
                    },
                })
                .collect(),
        }
    }
}

/// Writes the statement that reads one side of a table from the source.
pub(crate) struct Sides<'a> {
    policy: &'a SealPolicy,
    buckets: Option<Buckets>,
}

/// The entity rule: its column, its policy, and the tables that it divides.
struct Buckets {
    column: String,
    policy: SealPolicy,
    tables: Vec<TableRef>,
}

impl<'a> Sides<'a> {
    pub(crate) fn new(
        policy: &'a SealPolicy,
        catalog: &SchemaCatalog,
        split: &VaultSplitSpec,
        isolation: Option<&Isolation>,
    ) -> Result<Self, DataError> {
        let buckets = isolation
            .map(|rule| {
                let spec = rule.buckets(split);
                Ok::<_, DataError>(Buckets {
                    column: sql::identifier(&rule.column),
                    policy: SealPolicy::compile(catalog, &spec, None)?,
                    tables: spec.tables.into_iter().map(|entry| entry.table).collect(),
                })
            })
            .transpose()?;
        Ok(Self { policy, buckets })
    }

    pub(crate) fn statement(
        &self,
        entry: &TableSplit,
        side: Partition,
    ) -> Result<String, DataError> {
        let placed = self.policy.seal_partition(&entry.table, side)?;
        let Some(buckets) = self
            .buckets
            .as_ref()
            .filter(|_| !plan::is_static(&entry.class))
        else {
            return Ok(placed.as_sql().to_owned());
        };
        let other = match side {
            Partition::Discovery => Partition::SealedVault,
            Partition::SealedVault => Partition::Discovery,
            _ => {
                return Err(split_error(
                    "a split by entity and time has no inner folds; use one of --group and --time",
                ));
            }
        };
        let column = &buckets.column;
        // In every table: an entity may have its early rows in one and its late rows in another.
        let mut others = Vec::new();
        for table in &buckets.tables {
            let rows = self.policy.seal_partition(table, other)?;
            others.push(format!(
                "SELECT a.{column} AS e FROM ({}) AS a",
                rows.as_sql()
            ));
        }
        let own = buckets.policy.seal_partition(&entry.table, side)?;
        // Every row stays whose entity is on this side only, or belongs to this side by bucket.
        // An entity on both sides has one bucket, so exactly one side keeps it. A row without an
        // entity cannot be placed (VLT-03).
        Ok(format!(
            "SELECT k.* FROM ({}) AS k \
             LEFT JOIN (SELECT DISTINCT u.e FROM ({}) AS u) AS o ON o.e = k.{column} \
             LEFT JOIN (SELECT DISTINCT b.{column} AS e FROM ({}) AS b) AS m ON m.e = k.{column} \
             WHERE k.{column} IS NOT NULL AND (o.e IS NULL OR m.e IS NOT NULL)",
            placed.as_sql(),
            others.join(" UNION ALL "),
            own.as_sql()
        ))
    }
}

type Candidate<'s> = (&'s TableSplit, &'s str, &'s LogicalType);

/// Columns that could name an entity, of every table that the split divides, with their types.
fn candidates<'s>(
    survey: &'s Survey,
    split: &'s VaultSplitSpec,
    group: Option<&'s str>,
) -> impl Iterator<Item = Candidate<'s>> {
    let divided = split.tables.iter().filter(|e| !plan::is_static(&e.class));
    divided.flat_map(move |entry| {
        let table = survey.position(&entry.table).map(|at| &survey.tables[at]);
        let columns = table.into_iter().flat_map(|table| {
            let columns = table.schema.columns.iter();
            columns.map(move |column| (table, column))
        });
        columns.filter_map(move |(table, column)| {
            let name = column.name.as_str();
            let named = table.keys.contains_key(name)
                || names::is_key(name)
                || names::is_subject(name)
                || names::is_personal(name);
            (group == Some(name) || named && is_key_type(&column.logical_type)).then_some((
                entry,
                name,
                &column.logical_type,
            ))
        })
    })
}

/// Counts, for every column that could name an entity, the values on both sides of `split`.
/// With `only`, for the pinned group and nothing else.
pub(crate) async fn overlap(
    source: &Backend,
    catalog: &SchemaCatalog,
    survey: &Survey,
    split: &VaultSplitSpec,
    group: Option<&str>,
    isolation: Option<&Isolation>,
    only_group: bool,
) -> Result<Vec<EntityOverlap>, DataError> {
    // Personal columns name entities too. Only counts leave this function.
    let mut open = SchemaCatalog {
        dialect: source.dialect(),
        ..catalog.clone()
    };
    for column in open.tables.iter_mut().flat_map(|table| &mut table.columns) {
        column.access = ColumnAccess::Clear;
    }
    let policy = SealPolicy::compile(&open, split, None)?;
    let sides = Sides::new(&policy, &open, split, isolation)?;
    // The pinned group is one entity in all tables. Another column says so only of its own table:
    // two tables may both have an `id`.
    let mut columns: Vec<Vec<Candidate<'_>>> = Vec::new();
    let mut pinned = Vec::new();
    for candidate in candidates(survey, split, group) {
        if group == Some(candidate.1) {
            pinned.push(candidate);
        } else if !only_group {
            columns.push(vec![candidate]);
        }
    }
    let first = usize::from(!pinned.is_empty());
    if first == 1 {
        columns.insert(0, pinned);
    }
    let mut found = Vec::new();
    for (number, places) in columns.iter().enumerate() {
        let Some((_, name, logical_type)) = places.first() else {
            continue;
        };
        let column = sql::identifier(name);
        let same = places.iter().all(|(_, _, other)| other == logical_type);
        let value = match (same, logical_type) {
            (true, LogicalType::Text) => format!("LOWER(TRIM(x.{column}))"),
            (true, _) => format!("x.{column}"),
            (false, _) => format!("LOWER(TRIM(CAST(x.{column} AS VARCHAR)))"),
        };
        let mut rows = Vec::new();
        for (entry, _, _) in places {
            for (side, flags) in [
                (Partition::Discovery, "1 AS d, 0 AS v"),
                (Partition::SealedVault, "0 AS d, 1 AS v"),
            ] {
                rows.push(format!(
                    "SELECT {value} AS e, {flags} FROM ({}) AS x WHERE x.{column} IS NOT NULL",
                    sides.statement(entry, side)?
                ));
            }
        }
        let statement = format!(
            "SELECT COUNT(*) AS n, CAST(SUM(s.d + s.v) AS BIGINT) AS r, \
             COUNT(CASE WHEN s.d > 0 AND s.v > 0 THEN 1 END) AS b FROM (\
             SELECT p.e, SUM(p.d) AS d, SUM(p.v) AS v FROM ({}) AS p GROUP BY p.e) AS s",
            rows.join(" UNION ALL "),
        );
        let answer = match source.fetch(&statement, 1, &LIMITS).await {
            Ok(answer) => answer,
            // Too many values to count within the limits. The pinned group has to be counted.
            Err(DataError::Execute {
                kind: QueryFailure::ResourceLimit,
            }) if number >= first => continue,
            Err(error) => return Err(error),
        };
        found.push(EntityOverlap {
            tables: places.iter().map(|(e, _, _)| e.table.clone()).collect(),
            column: (*name).to_owned(),
            distinct: sql::count(&answer.batch, 0, 0),
            rows: sql::count(&answer.batch, 0, 1),
            shared: sql::count(&answer.batch, 0, 2),
        });
    }
    Ok(found)
}

/// Rows of one side of all divided tables, by the same statements.
pub(crate) async fn placed(
    source: &Backend,
    sides: &Sides<'_>,
    split: &VaultSplitSpec,
    side: Partition,
) -> Result<u64, DataError> {
    let mut rows = 0;
    for entry in split.tables.iter().filter(|e| !plan::is_static(&e.class)) {
        let statement = format!(
            "SELECT COUNT(*) FROM ({}) AS t",
            sides.statement(entry, side)?
        );
        let answer = source.fetch(&statement, 1, &LIMITS).await?;
        rows += sql::count(&answer.batch, 0, 0);
    }
    Ok(rows)
}
