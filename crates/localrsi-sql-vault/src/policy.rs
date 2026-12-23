//! The compiled policy: which tables and columns exist, and the predicate that confines each
//! table to one side of the split.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};

use localrsi_types::{
    data::{
        ColumnAccess, DISCOVERY_PERCENT, InnerFold, InnerSplit, LogicalType, Partition,
        SchemaCatalog, SplitRule, SqlDialect, TableClass, TableRef, VaultSplitSpec, VisibleColumn,
        VisibleSchema, VisibleTable,
    },
    error::{DataError, SqlGuardError, SqlRejection},
    id::ContentHash,
    schema,
    time::UnixMillis,
};
use sqlparser::ast::{BinaryOperator, DataType, Expr, Query, TableFactor, TimezoneInfo};

use crate::{ALLOWLIST_VERSION, ENTITY_BUCKET_FUNCTION, ast, reject};

/// What a `TableRef` without a schema means, on both engines.
const DEFAULT_SCHEMA: &str = "public";
/// Alias of the base table inside its guard. Not visible to agent SQL.
const BASE: &str = "_b";
const MAX_HOPS: usize = 4;
const FOLDS: usize = 4;
const SLOTS: usize = 2 + 2 * FOLDS;
const DAY_MS: i64 = 86_400_000;
/// Gaps in these reveal hidden rows (SQL-34).
const SYSTEM_COLUMNS: [&str; 6] = ["ctid", "xmin", "xmax", "cmin", "cmax", "tableoid"];

/// A column that agent SQL can name. `name` is folded and escaped.
#[derive(Debug, Clone)]
pub(crate) struct Column {
    pub(crate) name: Arc<str>,
    /// The base column it came from, unchanged. Used for fingerprints only.
    pub(crate) origin: Option<Origin>,
    /// Every base column its value depends on, sorted and distinct (P2-C1). A base column reads
    /// itself.
    pub(crate) reads: Reads,
}

pub(crate) type Columns = Arc<[Column]>;

/// Sorted and distinct.
pub(crate) type Reads = Arc<[Origin]>;

/// `origins` sorted and without repeats.
pub(crate) fn reads(origins: impl IntoIterator<Item = Origin>) -> Reads {
    let mut origins: Vec<Origin> = origins.into_iter().collect();
    origins.sort_unstable();
    origins.dedup();
    origins.into()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Origin {
    pub(crate) table: usize,
    pub(crate) column: usize,
}

pub(crate) struct Table {
    pub(crate) reference: TableRef,
    schema: Arc<str>,
    pub(crate) name: Arc<str>,
    pub(crate) columns: Columns,
    /// Type names of `columns`.
    pub(crate) types: Vec<&'static str>,
    /// Columns that guards read, withheld or not. Partition files need them.
    keys: Vec<Arc<str>>,
    placement: Placement,
    guards: [OnceLock<Box<TableFactor>>; SLOTS],
}

/// How a row is assigned to a side (spec `04`, section 3.2).
enum Placement {
    /// Static reference data, or any table of a production policy.
    Everywhere,
    Temporal {
        column: Arc<str>,
        kind: TimeKind,
    },
    Entity {
        column: Arc<str>,
        integral_decimal: bool,
    },
    Inherits {
        /// `(child column, parent column)`
        pairs: Vec<(Arc<str>, Arc<str>)>,
        parent: usize,
        /// All parents with the same key are on the same side. If that is not known, a child
        /// whose parents disagree is quarantined.
        decisive: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimeKind {
    Date,
    Timestamp { utc: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Everything,
    Discovery,
    Vault,
    Fit(usize),
    Inner(usize),
}

impl Side {
    const fn slot(self) -> usize {
        match self {
            Self::Everything | Self::Discovery => 0,
            Self::Vault => 1,
            Self::Fit(fold) => 2 + 2 * fold,
            Self::Inner(fold) => 3 + 2 * fold,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TemporalRule {
    pub(crate) cutoff: UnixMillis,
    pub(crate) upper: UnixMillis,
    pub(crate) embargo_ms: u64,
}

/// A public policy has exactly one of the two (VLT-02). The test fixture of spec `04`, section
/// 4.2, has both, to cover every predicate in one schema.
#[derive(Debug, Clone, Default)]
pub(crate) struct Rules {
    pub(crate) temporal: Option<TemporalRule>,
    pub(crate) salt: Option<String>,
}

pub(crate) struct Compiled {
    pub(crate) id: ContentHash,
    pub(crate) dialect: SqlDialect,
    pub(crate) split_hash: ContentHash,
    pub(crate) dataset_fingerprint: ContentHash,
    pub(crate) visible: VisibleSchema,
    pub(crate) tables: Vec<Table>,
    /// Escaped schema, then escaped table name.
    index: HashMap<Arc<str>, HashMap<Arc<str>, usize>>,
    production: bool,
    rules: Rules,
    /// Start of the embargo gap: `cutoff - embargo`.
    discovery_end: UnixMillis,
    folds: Vec<InnerFold>,
}

fn split_error(reason: impl Into<String>) -> DataError {
    DataError::Split {
        reason: reason.into(),
    }
}

/// Escaped form of a catalog name. See [`crate::ast`].
fn escape(name: &str) -> Arc<str> {
    if name.contains('"') {
        name.replace('"', "\"\"").into()
    } else {
        name.into()
    }
}

fn is_system_schema(schema: &str) -> bool {
    schema.starts_with("pg_") || schema == "information_schema"
}

impl Compiled {
    pub(crate) fn split(
        catalog: &SchemaCatalog,
        split: &VaultSplitSpec,
        inner: Option<&InnerSplit>,
    ) -> Result<Self, DataError> {
        let hashing = |_| split_error("the split cannot be hashed");
        schema::check("vault split", split.schema_version, schema::VAULT_SPLIT)
            .map_err(|error| split_error(error.to_string()))?;
        let split_hash = ContentHash::of_json("localrsi.split.v1", split).map_err(hashing)?;
        let rules = match &split.rule {
            SplitRule::Temporal {
                cutoff,
                upper,
                embargo_ms,
            } => Rules {
                temporal: Some(TemporalRule {
                    cutoff: *cutoff,
                    upper: *upper,
                    embargo_ms: *embargo_ms,
                }),
                salt: None,
            },
            SplitRule::Entity { salt } => Rules {
                temporal: None,
                salt: Some(salt.clone()),
            },
        };
        let mut inner_hash = None;
        if let Some(inner) = inner {
            schema::check("inner split", inner.schema_version, schema::INNER_SPLIT)
                .map_err(|error| split_error(error.to_string()))?;
            if inner.split_hash != split_hash {
                return Err(split_error("the inner split belongs to another split"));
            }
            inner_hash =
                Some(ContentHash::of_json("localrsi.inner_split.v1", inner).map_err(hashing)?);
        }
        let classes = split
            .tables
            .iter()
            .map(|table| (&table.table, &table.class))
            .collect::<Vec<_>>();
        Self::build(
            catalog,
            Some(&classes),
            rules,
            split_hash,
            inner_hash,
            inner.map_or(&[], |inner| &inner.folds),
        )
    }

    pub(crate) fn production(catalog: &SchemaCatalog) -> Result<Self, DataError> {
        // No split exists, so the receipt carries the zero hash.
        let no_split = ContentHash([0; 32]);
        Self::build(catalog, None, Rules::default(), no_split, None, &[])
    }

    /// `classes` is `None` for a production policy. A table without a class is invisible.
    pub(crate) fn build(
        catalog: &SchemaCatalog,
        classes: Option<&[(&TableRef, &TableClass)]>,
        rules: Rules,
        split_hash: ContentHash,
        inner_hash: Option<ContentHash>,
        folds: &[InnerFold],
    ) -> Result<Self, DataError> {
        schema::check("catalog", catalog.schema_version, schema::CATALOG)
            .map_err(|error| split_error(error.to_string()))?;
        let discovery_end = check_rules(&rules, folds)?;

        let mut compiled = Self {
            id: policy_id(catalog, split_hash, inner_hash, classes.is_none())?,
            dialect: catalog.dialect,
            split_hash,
            dataset_fingerprint: catalog.dataset_fingerprint,
            visible: VisibleSchema {
                dialect: catalog.dialect,
                tables: Vec::new(),
            },
            tables: Vec::new(),
            index: HashMap::new(),
            production: classes.is_none(),
            rules,
            discovery_end,
            folds: folds.to_vec(),
        };
        // Catalog position of each compiled table.
        let mut sources = Vec::new();
        for (position, table) in catalog.tables.iter().enumerate() {
            let known = |(reference, _): &(&TableRef, &TableClass)| same(reference, &table.table);
            if classes.is_none_or(|classes| classes.iter().any(known)) {
                compiled.add_table(catalog, position)?;
                sources.push(position);
            }
        }
        for (reference, class) in classes.unwrap_or_default() {
            let child = compiled
                .find(reference)
                .ok_or_else(|| split_error(format!("table {reference} is not in the catalog")))?;
            if !matches!(compiled.tables[child].placement, Placement::Everywhere) {
                return Err(split_error(format!("table {reference} has two classes")));
            }
            let source = |table: usize| &catalog.tables[sources[table]];
            compiled.tables[child].placement = compiled.placement(child, class, source)?;
        }
        compiled.finish_inheritance()?;
        Ok(compiled)
    }

    fn add_table(&mut self, catalog: &SchemaCatalog, position: usize) -> Result<(), DataError> {
        let source = &catalog.tables[position];
        let schema = source.table.schema.as_deref().unwrap_or(DEFAULT_SCHEMA);
        if is_system_schema(schema) {
            return Err(split_error(format!(
                "system schema {schema} cannot be a data schema"
            )));
        }
        let table = self.tables.len();
        let mut seen = HashSet::new();
        let (mut columns, mut types, mut visible) = (Vec::new(), Vec::new(), Vec::new());
        for column in &source.columns {
            let unusable = column.name.is_empty() || column.name.contains('\0');
            if unusable || !seen.insert(column.name.as_str()) {
                return Err(split_error(format!(
                    "table {} has an empty, duplicate or malformed column name",
                    source.table
                )));
            }
            if column.access != ColumnAccess::Clear
                || SYSTEM_COLUMNS.contains(&column.name.as_str())
            {
                continue;
            }
            let origin = Origin {
                table,
                column: columns.len(),
            };
            columns.push(Column {
                name: escape(&column.name),
                origin: Some(origin),
                reads: reads([origin]),
            });
            types.push(type_name(&column.logical_type));
            visible.push(VisibleColumn {
                name: column.name.clone(),
                logical_type: column.logical_type.clone(),
                nullable: column.nullable,
                null_fraction: column.null_fraction,
                distinct_estimate: column.distinct_estimate,
            });
        }
        // A key that names a withheld column would reveal that the column exists.
        let key_is_visible = source
            .primary_key
            .iter()
            .all(|key| visible.iter().any(|column| column.name == *key));
        self.visible.tables.push(VisibleTable {
            table: source.table.clone(),
            columns: visible,
            primary_key: if key_is_visible {
                source.primary_key.clone()
            } else {
                Vec::new()
            },
            discovery_rows: source.row_estimate,
        });

        let (schema, name) = (escape(schema), escape(&source.table.name));
        let taken = self
            .index
            .entry(Arc::clone(&schema))
            .or_default()
            .insert(Arc::clone(&name), table);
        if taken.is_some() {
            return Err(split_error(format!(
                "table {} appears twice in the catalog",
                source.table
            )));
        }
        self.tables.push(Table {
            reference: source.table.clone(),
            schema,
            name,
            columns: columns.into(),
            types,
            keys: Vec::new(),
            placement: Placement::Everywhere,
            guards: [const { OnceLock::new() }; SLOTS],
        });
        Ok(())
    }

    fn find(&self, reference: &TableRef) -> Option<usize> {
        let schema = reference.schema.as_deref().unwrap_or(DEFAULT_SCHEMA);
        self.index
            .get(&escape(schema))?
            .get(&escape(&reference.name))
            .copied()
    }

    fn placement<'c>(
        &mut self,
        child: usize,
        class: &TableClass,
        source: impl Fn(usize) -> &'c localrsi_types::data::TableSchema,
    ) -> Result<Placement, DataError> {
        let type_of = |table: usize, column: &str| {
            let schema = source(table);
            schema
                .columns
                .iter()
                .find(|candidate| candidate.name == column)
                .map(|found| &found.logical_type)
                .ok_or_else(|| {
                    split_error(format!("table {} has no column {column}", schema.table))
                })
        };
        let refuse = |column: &str, why: &str| {
            split_error(format!(
                "column {column} of {} cannot be a split key: {why}",
                source(child).table
            ))
        };
        match class {
            TableClass::Static { .. } => Ok(Placement::Everywhere),
            TableClass::Temporal { column } => {
                if self.rules.temporal.is_none() {
                    return Err(refuse(column, "the run uses an entity split"));
                }
                let kind = match type_of(child, column)? {
                    LogicalType::Date => TimeKind::Date,
                    LogicalType::Timestamp { utc } => TimeKind::Timestamp { utc: *utc },
                    // The catalog does not say whether an integer counts seconds or
                    // milliseconds. A wrong guess would put every row into Discovery.
                    LogicalType::Int => {
                        return Err(refuse(column, "the unit of an integer epoch is unknown"));
                    }
                    _ => return Err(refuse(column, "it is not a native time type (VLT-21)")),
                };
                let column = escape(column);
                self.tables[child].keys.push(Arc::clone(&column));
                Ok(Placement::Temporal { column, kind })
            }
            TableClass::Entity { column } => {
                if self.rules.salt.is_none() {
                    return Err(refuse(column, "the run uses a temporal split"));
                }
                let integral_decimal = match type_of(child, column)? {
                    LogicalType::Int | LogicalType::Text | LogicalType::Uuid => false,
                    LogicalType::Decimal { .. } => true,
                    _ => return Err(refuse(column, "its type has no canonical text (VLT-04)")),
                };
                let column = escape(column);
                self.tables[child].keys.push(Arc::clone(&column));
                Ok(Placement::Entity {
                    column,
                    integral_decimal,
                })
            }
            TableClass::Inherits {
                columns,
                parent: parent_ref,
                parent_columns,
            } => {
                let parent = self.find(parent_ref).ok_or_else(|| {
                    split_error(format!("parent table {parent_ref} is not classified"))
                })?;
                if columns.is_empty() || columns.len() != parent_columns.len() {
                    return Err(split_error(format!(
                        "table {} and its parent {parent_ref} need equally many key columns",
                        source(child).table
                    )));
                }
                let mut pairs = Vec::with_capacity(columns.len());
                for (column, parent_column) in columns.iter().zip(parent_columns) {
                    if !comparable(type_of(child, column)?, type_of(parent, parent_column)?) {
                        return Err(refuse(column, "its type differs from the parent's key"));
                    }
                    let pair = (escape(column), escape(parent_column));
                    self.tables[child].keys.push(Arc::clone(&pair.0));
                    self.tables[parent].keys.push(Arc::clone(&pair.1));
                    pairs.push(pair);
                }
                let primary_key = &source(parent).primary_key;
                let unique = !primary_key.is_empty()
                    && primary_key.iter().all(|key| parent_columns.contains(key));
                Ok(Placement::Inherits {
                    pairs,
                    parent,
                    decisive: unique,
                })
            }
        }
    }

    /// Checks that every chain ends at a table with its own key within [`MAX_HOPS`], and marks
    /// links whose key alone decides the side.
    fn finish_inheritance(&mut self) -> Result<(), DataError> {
        for start in 0..self.tables.len() {
            let mut at = start;
            for hop in 0.. {
                let Placement::Inherits { parent, .. } = &self.tables[at].placement else {
                    break;
                };
                at = *parent;
                if hop >= MAX_HOPS {
                    return Err(split_error(format!(
                        "table {} is more than {MAX_HOPS} hops from its split key",
                        self.tables[start].reference
                    )));
                }
                if matches!(self.tables[at].placement, Placement::Everywhere) {
                    return Err(split_error(format!(
                        "table {} inherits from {}, which has no split key",
                        self.tables[start].reference, self.tables[at].reference
                    )));
                }
            }
            let Placement::Inherits {
                pairs,
                parent,
                decisive: false,
            } = &self.tables[start].placement
            else {
                continue;
            };
            let key = pairs
                .iter()
                .map(|(_, parent_column)| Arc::clone(parent_column))
                .collect::<Vec<_>>();
            if self.decides_side(*parent, &key)
                && let Placement::Inherits { decisive, .. } = &mut self.tables[start].placement
            {
                *decisive = true;
            }
        }
        Ok(())
    }

    /// Whether rows of `table` that agree on `key` are always on the same side.
    fn decides_side(&self, table: usize, key: &[Arc<str>]) -> bool {
        match &self.tables[table].placement {
            Placement::Everywhere => false,
            Placement::Temporal { column, .. } | Placement::Entity { column, .. } => {
                key.contains(column)
            }
            Placement::Inherits {
                pairs,
                parent,
                decisive,
            } => {
                let parent_key = pairs
                    .iter()
                    .map(|(_, parent_column)| Arc::clone(parent_column))
                    .collect::<Vec<_>>();
                pairs.iter().all(|(column, _)| key.contains(column))
                    && (*decisive || self.decides_side(*parent, &parent_key))
            }
        }
    }

    pub(crate) fn side(&self, partition: Partition) -> Option<Side> {
        let fold = |fold: u8| Some(usize::from(fold)).filter(|fold| *fold < self.folds.len());
        match (partition, self.production) {
            (Partition::Unfiltered, true) => Some(Side::Everything),
            (Partition::Discovery, false) => Some(Side::Discovery),
            (Partition::SealedVault, false) => Some(Side::Vault),
            (Partition::Fit { fold: k }, false) => fold(k).map(Side::Fit),
            (Partition::InnerHoldout { fold: k }, false) => fold(k).map(Side::Inner),
            (Partition::Unfiltered, false)
            | (
                Partition::Discovery
                | Partition::SealedVault
                | Partition::Fit { .. }
                | Partition::InnerHoldout { .. },
                true,
            ) => None,
        }
    }

    /// SQL-22. Names are folded and escaped. The error does not carry a name.
    pub(crate) fn lookup(&self, schema: Option<&str>, name: &str) -> Result<usize, SqlRejection> {
        match (self.index.get(schema.unwrap_or(DEFAULT_SCHEMA)), schema) {
            (Some(tables), _) => tables
                .get(name)
                .copied()
                .ok_or(SqlRejection::UnknownRelation),
            (None, Some(_)) => Err(SqlRejection::ForbiddenSchema),
            (None, None) => Err(SqlRejection::UnknownRelation),
        }
    }

    /// The only expression that may stand for a base table in sealed SQL (SQL-30). It has no
    /// alias yet. Built once per table and side, then cloned (VLT-16).
    pub(crate) fn guard(&self, table: usize, side: Side) -> TableFactor {
        self.tables[table].guards[side.slot()]
            .get_or_init(|| {
                let columns = self.tables[table].columns.iter().map(|column| &column.name);
                Box::new(ast::derived(self.guard_query(table, side, columns)))
            })
            .as_ref()
            .clone()
    }

    fn guard_query<'n>(
        &self,
        table: usize,
        side: Side,
        columns: impl Iterator<Item = &'n Arc<str>>,
    ) -> Query {
        let mut projection = columns
            .map(|name| ast::column(BASE, name))
            .collect::<Vec<_>>();
        if projection.is_empty() {
            // Every column is withheld. Rows can still be counted.
            projection.push(ast::number(1));
        }
        let from = self.base(table, BASE);
        let mut query = ast::select(projection, from, self.predicate(table, BASE, side, 0));
        if self.dialect == SqlDialect::Postgres {
            // VLT-20: PostgreSQL does not merge a subquery that has an `OFFSET`, and pushes no
            // outer predicate into it. Agent expressions run only on rows that passed.
            query.limit_clause = Some(ast::limit(None, Some(ast::number(0))));
        }
        query
    }

    /// Visible columns plus the keys that guards read, for partition files.
    pub(crate) fn partition_query(&self, table: usize, side: Side) -> Query {
        let table_ref = &self.tables[table];
        let mut names = table_ref
            .columns
            .iter()
            .map(|column| &column.name)
            .collect::<Vec<_>>();
        for key in &table_ref.keys {
            if !names.contains(&key) {
                names.push(key);
            }
        }
        self.guard_query(table, side, names.into_iter())
    }

    pub(crate) fn find_ref(&self, table: &TableRef) -> Result<usize, SqlGuardError> {
        self.find(table).ok_or_else(|| SqlGuardError {
            code: SqlRejection::UnknownRelation,
            name: Some(table.to_string()),
        })
    }

    fn base(&self, table: usize, alias: &str) -> TableFactor {
        let table = &self.tables[table];
        ast::base_table(&table.schema, &table.name, alias)
    }

    /// Total by construction: it cannot raise an error for any stored value (VLT-21).
    fn predicate(&self, table: usize, relation: &str, side: Side, hop: usize) -> Expr {
        if side == Side::Everything {
            return ast::all(Vec::new());
        }
        match &self.tables[table].placement {
            Placement::Everywhere => ast::all(Vec::new()),
            Placement::Temporal { column, kind } => {
                let time = ast::column(relation, column);
                ast::is_true(self.time_range(&time, *kind, side))
            }
            Placement::Entity {
                column,
                integral_decimal,
            } => {
                let mut key = ast::column(relation, column);
                if *integral_decimal {
                    key = ast::cast(key, DataType::BigInt(None));
                }
                let bucket = self.bucket(ast::cast(key, DataType::Text));
                ast::is_true(self.bucket_range(&bucket, side))
            }
            Placement::Inherits {
                pairs,
                parent,
                decisive,
            } => {
                let alias = format!("_p{hop}");
                let parents = |condition: Expr, negated: bool| {
                    let mut terms = pairs
                        .iter()
                        .map(|(child, key)| {
                            ast::binary(
                                ast::column(&alias, key),
                                BinaryOperator::Eq,
                                ast::column(relation, child),
                            )
                        })
                        .collect::<Vec<_>>();
                    terms.push(condition);
                    let from = self.base(*parent, &alias);
                    let query = ast::select(vec![ast::number(1)], from, ast::all(terms));
                    ast::exists(query, negated)
                };
                let on_side = self.predicate(*parent, &alias, side, hop + 1);
                let mut terms = vec![parents(on_side.clone(), false)];
                if !decisive {
                    let elsewhere = Expr::IsNotTrue(Box::new(ast::nested(on_side)));
                    terms.push(parents(elsewhere, true));
                }
                ast::nested(ast::all(terms))
            }
        }
    }

    fn time_range(&self, time: &Expr, kind: TimeKind, side: Side) -> Expr {
        let before = |at| compare(time, BinaryOperator::Lt, kind.literal(at, Round::Up));
        let from = |at| compare(time, BinaryOperator::GtEq, kind.literal(at, Round::Up));
        let until = |at| compare(time, BinaryOperator::LtEq, kind.literal(at, Round::Down));
        let nothing = || ast::value(sqlparser::ast::Value::Boolean(false));
        let Some(rule) = self.rules.temporal else {
            return nothing();
        };
        let fold = |fold: usize| match self.folds.get(fold) {
            Some(InnerFold::Temporal {
                fit_before,
                from,
                until,
            }) => Some((*fit_before, *from, *until)),
            Some(InnerFold::Entity { .. }) | None => None,
        };
        match side {
            Side::Everything => nothing(),
            Side::Discovery => before(self.discovery_end),
            Side::Vault => ast::all(vec![from(rule.cutoff), until(rule.upper)]),
            Side::Fit(k) => fold(k).map_or_else(nothing, |(fit_before, _, _)| before(fit_before)),
            Side::Inner(k) => fold(k).map_or_else(nothing, |(_, start, end)| {
                ast::all(vec![from(start), before(end)])
            }),
        }
    }

    fn bucket_range(&self, bucket: &Expr, side: Side) -> Expr {
        let below = |limit: u8| compare(bucket, BinaryOperator::Lt, ast::number(u64::from(limit)));
        let at_least =
            |limit: u8| compare(bucket, BinaryOperator::GtEq, ast::number(u64::from(limit)));
        let nothing = || ast::value(sqlparser::ast::Value::Boolean(false));
        let fold = |fold: usize| match self.folds.get(fold) {
            Some(InnerFold::Entity { low, high }) => Some((*low, *high)),
            Some(InnerFold::Temporal { .. }) | None => None,
        };
        match side {
            Side::Everything => nothing(),
            Side::Discovery => below(DISCOVERY_PERCENT),
            Side::Vault => at_least(DISCOVERY_PERCENT),
            Side::Fit(k) => fold(k).map_or_else(nothing, |(low, high)| {
                let above = ast::all(vec![at_least(high), below(DISCOVERY_PERCENT)]);
                ast::binary(below(low), BinaryOperator::Or, ast::nested(above))
            }),
            Side::Inner(k) => fold(k).map_or_else(nothing, |(low, high)| {
                ast::all(vec![at_least(low), below(high)])
            }),
        }
    }

    /// `bucket(key)` of spec `04`, section 3.4. `key` is canonical text.
    fn bucket(&self, key: Expr) -> Expr {
        let salt = self.rules.salt.as_deref().unwrap_or_default();
        match self.dialect {
            SqlDialect::DataFusion => {
                ast::call(ENTITY_BUCKET_FUNCTION, vec![ast::string(salt), key])
            }
            SqlDialect::Postgres => {
                let concat = |left, right| ast::binary(left, BinaryOperator::StringConcat, right);
                let salted = concat(ast::string(format!("{salt}:")), key);
                let bytes = ast::call("convert_to", vec![salted, ast::string("UTF8")]);
                let digest = ast::call("sha256", vec![bytes]);
                let head = Expr::Substring {
                    expr: Box::new(ast::call("encode", vec![digest, ast::string("hex")])),
                    substring_from: Some(Box::new(ast::number(1))),
                    substring_for: Some(Box::new(ast::number(15))),
                    special: true,
                    shorthand: true,
                };
                let bits = ast::cast(concat(ast::string("x"), head), DataType::Bit(Some(60)));
                ast::nested(ast::binary(
                    ast::cast(bits, DataType::BigInt(None)),
                    BinaryOperator::Modulo,
                    ast::number(100),
                ))
            }
        }
    }
}

fn compare(left: &Expr, op: BinaryOperator, right: Expr) -> Expr {
    ast::binary(left.clone(), op, right)
}

/// `None` and `Some("public")` are the same schema.
fn same(left: &TableRef, right: &TableRef) -> bool {
    let schema = |table: &TableRef| {
        table
            .schema
            .clone()
            .unwrap_or_else(|| DEFAULT_SCHEMA.to_owned())
    };
    left.name == right.name && schema(left) == schema(right)
}

fn comparable(left: &LogicalType, right: &LogicalType) -> bool {
    use LogicalType as T;
    match (left, right) {
        (T::Int | T::Decimal { .. }, T::Int | T::Decimal { .. }) => true,
        (T::Text | T::Uuid | T::Date | T::Bool | T::Timestamp { .. }, _) => left == right,
        _ => false,
    }
}

fn type_name(logical_type: &LogicalType) -> &'static str {
    match logical_type {
        LogicalType::Bool => "bool",
        LogicalType::Int => "int",
        LogicalType::Float => "float",
        LogicalType::Decimal { .. } => "decimal",
        LogicalType::Text => "text",
        LogicalType::Bytes => "bytes",
        LogicalType::Uuid => "uuid",
        LogicalType::Date => "date",
        LogicalType::Timestamp { .. } => "timestamp",
        LogicalType::Json => "json",
        LogicalType::Other { .. } => "other",
    }
}

/// Covers everything that changes the sealed text or its meaning, and no statistics.
fn policy_id(
    catalog: &SchemaCatalog,
    split_hash: ContentHash,
    inner_hash: Option<ContentHash>,
    production: bool,
) -> Result<ContentHash, DataError> {
    let structure = catalog
        .tables
        .iter()
        .map(|table| {
            let columns = table
                .columns
                .iter()
                .map(|column| (&column.name, &column.logical_type, column.access))
                .collect::<Vec<_>>();
            (&table.table, columns, &table.primary_key)
        })
        .collect::<Vec<_>>();
    let structure = ContentHash::of_json(
        "localrsi.policy_schema.v1",
        &(catalog.dialect, structure, production),
    )
    .map_err(|_| split_error("the catalog cannot be hashed"))?;
    Ok(ContentHash::of_parts(
        "localrsi.policy.v1",
        &[
            &structure.0,
            &split_hash.0,
            inner_hash.as_ref().map_or(&[], |hash| &hash.0[..]),
            &ALLOWLIST_VERSION.to_le_bytes(),
        ],
    ))
}

/// Returns the end of Discovery, `cutoff - embargo`.
fn check_rules(rules: &Rules, folds: &[InnerFold]) -> Result<UnixMillis, DataError> {
    if let Some(salt) = &rules.salt {
        let plain = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
        if salt.is_empty() || salt.len() > 64 || !salt.bytes().all(plain) {
            return Err(split_error("the split salt is malformed"));
        }
    }
    let mut discovery_end = UnixMillis(i64::MIN);
    let mut embargo = 0;
    if let Some(rule) = &rules.temporal {
        embargo = i64::try_from(rule.embargo_ms)
            .map_err(|_| split_error("the embargo is out of range"))?;
        discovery_end = rule
            .cutoff
            .0
            .checked_sub(embargo)
            .map(UnixMillis)
            .ok_or_else(|| split_error("the embargo is out of range"))?;
        if rule.upper < rule.cutoff {
            return Err(split_error("the vault ends before it starts"));
        }
        for at in [discovery_end, rule.cutoff, rule.upper] {
            check_time(at)?;
        }
    }
    if !folds.is_empty() && folds.len() != FOLDS {
        return Err(split_error(format!("an inner split has {FOLDS} folds")));
    }
    for fold in folds {
        match fold {
            InnerFold::Entity { low, high } => {
                if rules.salt.is_none() || low >= high || *high > DISCOVERY_PERCENT {
                    return Err(split_error("an inner fold is not inside Discovery"));
                }
            }
            InnerFold::Temporal {
                fit_before,
                from,
                until,
            } => {
                let gap = from.0.checked_sub(fit_before.0);
                if rules.temporal.is_none()
                    || gap.is_none_or(|gap| gap < embargo)
                    || from >= until
                    || *until > discovery_end
                {
                    return Err(split_error(
                        "an inner fold is not inside Discovery or ignores the embargo",
                    ));
                }
                check_time(*fit_before)?;
            }
        }
    }
    Ok(discovery_end)
}

/// Years 1 to 9999 have the same four-digit text on every engine.
fn check_time(at: UnixMillis) -> Result<(), DataError> {
    const YEAR_1: i64 = -62_135_596_800_000;
    const YEAR_10000: i64 = 253_402_300_800_000;
    if (YEAR_1..YEAR_10000 - DAY_MS).contains(&at.0) {
        Ok(())
    } else {
        Err(split_error("a split boundary is outside years 1 to 9999"))
    }
}

#[derive(Debug, Clone, Copy)]
enum Round {
    Up,
    Down,
}

impl TimeKind {
    /// A native literal. Dates round so that `date < literal` means `midnight < at`.
    fn literal(self, at: UnixMillis, round: Round) -> Expr {
        let days = at.0.div_euclid(DAY_MS);
        let in_day = at.0.rem_euclid(DAY_MS);
        match self {
            Self::Date => {
                let up = matches!(round, Round::Up) && in_day > 0;
                ast::typed_string(DataType::Date, date_text(days + i64::from(up)))
            }
            Self::Timestamp { utc } => {
                let (seconds, millis) = (in_day / 1_000, in_day % 1_000);
                let text = format!(
                    "{} {:02}:{:02}:{:02}.{millis:03}{}",
                    date_text(days),
                    seconds / 3_600,
                    seconds / 60 % 60,
                    seconds % 60,
                    if utc { "+00" } else { "" }
                );
                let zone = if utc {
                    TimezoneInfo::Tz
                } else {
                    TimezoneInfo::None
                };
                ast::typed_string(DataType::Timestamp(None, zone), text)
            }
        }
    }
}

/// `YYYY-MM-DD` of a day since 1970-01-01 in the proleptic Gregorian calendar.
fn date_text(days: i64) -> String {
    // Days since 0000-03-01, so that leap days end a cycle.
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let of_era = shifted.rem_euclid(146_097);
    let year_of_era = (of_era - of_era / 1_460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * of_year + 2) / 153;
    let day = of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

pub(crate) fn unavailable() -> SqlGuardError {
    reject(SqlRejection::NotAQuery)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_match_known_days() {
        for (days, text) in [
            (0, "1970-01-01"),
            (-1, "1969-12-31"),
            (11_016, "2000-02-29"),
            (11_017, "2000-03-01"),
            (20_605, "2026-06-01"),
            (-719_162, "0001-01-01"),
            (2_932_896, "9999-12-31"),
            (-25_509, "1900-02-28"),
            (-25_508, "1900-03-01"),
        ] {
            assert_eq!(date_text(days), text);
        }
    }

    #[test]
    fn date_bounds_round_towards_the_vault_side() {
        let text = |at: i64, round| TimeKind::Date.literal(UnixMillis(at), round).to_string();
        assert_eq!(text(DAY_MS, Round::Up), "DATE '1970-01-02'");
        assert_eq!(text(DAY_MS + 1, Round::Up), "DATE '1970-01-03'");
        assert_eq!(text(DAY_MS + 1, Round::Down), "DATE '1970-01-02'");
        assert_eq!(text(-1, Round::Down), "DATE '1969-12-31'");
    }
}
