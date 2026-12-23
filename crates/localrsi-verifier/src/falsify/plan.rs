//! Writes the evidence queries.
//!
//! Every query keeps to the allowlist of `04` section 2.6 and works on Postgres and DataFusion.
//! Times are compared as Unix seconds, which does not depend on a session time zone. All results
//! are aggregates below the default limit of 10,000 rows.
//!
//! # Which columns a claim can reach
//!
//! | From a row of the entity table | How its columns are read |
//! | :--- | :--- |
//! | Its own row and its parents, up to two many-to-one links away | As they are |
//! | Its children: any number of rows that point at it, like the touches of an order | Folded to one value per key **before** the join, see [`Planner::folded`] |
//! | The calendar row of its day | The same way, by day |
//!
//! A join never repeats a row of the entity table, so no sum counts one twice. For a parent that
//! takes proof: its link must compare a key that the survey found unique ([`unique_target`]).
//!
//! # The claim's own query
//!
//! Some checks run the claim again over a repaired table, or count what it measured. The guard
//! took the query apart for that ([`QueryParts`]): every base table in it has the name `b<i>`,
//! which these queries define ([`definitions`]).

use std::{borrow::Cow, collections::BTreeSet};

use localrsi_types::{
    data::{
        BaseColumn, Cardinality, LogicalType, OntologyGraph, OntologyRelation, OutputForm,
        QueryFingerprint, QueryParts, TableRef, VisibleColumn, VisibleSchema, VisibleTable,
    },
    error::{LocalRsiError, RedactError, VerifyError},
    redact::{Redacted, RedactionReport, RedactionStream, Redactor},
    verify::*,
};

use super::{is_predictive, is_volume};
use crate::{math::invalid, multiplicity::claim_hash, names};

const DAY_MS: i64 = 86_400_000;
/// Baseline of FB-1.
const BASELINE_MS: i64 = 56 * DAY_MS;
/// Candidate strata per claim. FB-2 keeps the best 20 of them.
const MAX_STRATA: usize = 40;
/// Pairs are planned before the ranking is known, so all pairs of this many candidates are asked.
const PAIR_STRATA: usize = 8;
const MAX_GROUPS: u64 = 9_000;
/// Levels that a set of child levels tells apart. A sum of 51 powers of two is exact in a double.
const MAX_SET: u32 = 51;
/// The set of a key whose child rows have more levels than [`MAX_SET`]: no set can say which
/// (P5-C2a-fix3 #4). Read as the level `&-1`, which no condition and no stratum uses.
const TOO_MANY_LEVELS: i64 = -1;
/// The claim's own measured rows, with their groups, in the queries of FB-2.
const COHORT: &str = "claim_cohort";
/// Columns of [`COHORT`]: the group that the claim's SQL gives a row, and the value it measures.
const COHORT_GROUP: &str = "localrsi_cohort_group";
const COHORT_VALUE: &str = "localrsi_cohort_value";
/// Sets of known children that the rows of one key of the entity table may have when late
/// children are taken away, one part of the repeated claim each (P5-C2a-fix4 #5). A key with
/// more makes the repeat inexact, and FB-3 undecided.
const FACT_PARTS: usize = 8;
/// Columns of the knowledge states of the entity table, one row per key and time.
const FACT_TIME: &str = "localrsi_fact_time";
const FACT_PART: &str = "localrsi_fact_part";
const FACT_STATE: &str = "localrsi_fact_state";
/// Delays after a calendar day that an exposure may have.
const MAX_LAG_DAYS: u32 = 7;
/// Days between two short loads of one incident. A day in between is suspicious too: it may count as
/// complete only because it had no row of the kind that got lost.
const MAX_INCIDENT_GAP_DAYS: u32 = 4;
/// Off the usual scale: a factor of 10^1.5 from the median. The factor 100 of a unit break is as
/// far beyond it as it is beyond the usual values.
const OFF_SCALE: f64 = 1.5;
/// A day belongs to a unit break if its share of values off the scale is this many times the share
/// over all days, and if it has [`INCIDENT_ROWS`] of them.
pub(super) const INCIDENT_SHARE: f64 = 1.25;
pub(super) const INCIDENT_ROWS: f64 = 2.0;
/// Bins of a number that is folded together with other columns of its table.
const JOINT_BINS: u32 = 5;
/// Levels of an identifier. One with fewer is a group like any other.
const MAX_LEVELS: u64 = 50;

/// Wraps SQL that this module wrote. Its parts are fixed text, integers, and identifiers of the
/// visible schema, which holds no secrets and no data values. The only text of an agent is the
/// claim's own query, which is redacted already.
struct Template;

impl Redactor for Template {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        (Cow::Borrowed(input), RedactionReport::default())
    }

    fn redact_json(&self, _raw: &str) -> Result<(String, RedactionReport), RedactError> {
        Err(LocalRsiError::NotImplemented {
            feature: "JSON templates",
        }
        .into())
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        struct Closed;
        impl RedactionStream for Closed {
            fn push(&mut self, _chunk: &[u8], _out: &mut Vec<u8>) -> Result<(), RedactError> {
                Err(RedactError::Finished)
            }
            fn finish(self: Box<Self>, _out: &mut Vec<u8>) -> RedactionReport {
                RedactionReport::default()
            }
        }
        Box::new(Closed)
    }
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn table_name(table: &TableRef) -> String {
    match &table.schema {
        Some(schema) => format!("{}.{}", quoted(schema), quoted(&table.name)),
        None => quoted(&table.name),
    }
}

/// How many rows of a table belong to one row of the entity table.
#[derive(Debug, Clone, PartialEq)]
enum Reach {
    /// At most one, through many-to-one links.
    One,
    /// Any number: the rows whose `foreign` columns point at the `own` columns of the entity table.
    Many {
        foreign: Vec<String>,
        own: Vec<String>,
    },
    /// The calendar row of the same day, by the calendar's column `day`.
    Day { day: String },
}

/// A table that a row of the entity table reaches.
struct Joined<'a> {
    table: &'a VisibleTable,
    alias: String,
    /// `LEFT JOIN` clauses from `f` to this table. Empty unless `reach` is [`Reach::One`].
    joins: Vec<String>,
    /// Columns that the last of these joins compares, which identify a row of this table.
    key: Vec<String>,
    reach: Reach,
}

/// What the rows of a child table become.
#[derive(Debug, Clone, PartialEq)]
enum Fold<'a> {
    /// The set of the levels, or the largest number.
    Levels,
    /// The set of the combinations with these other columns of the same table. A condition on two
    /// columns of a child means one child row that satisfies both.
    Jointly(Vec<&'a VisibleColumn>),
    /// 1 if any row has a 1, for an outcome.
    Any,
}

#[derive(Clone)]
struct Column<'a> {
    source: usize,
    column: &'a VisibleColumn,
    fold: Fold<'a>,
}

impl<'a> Column<'a> {
    const fn new(source: usize, column: &'a VisibleColumn) -> Self {
        Self {
            source,
            column,
            fold: Fold::Levels,
        }
    }
}

struct Planner<'a> {
    claim: &'a Claim,
    sealed: &'a QueryFingerprint,
    schema: &'a VisibleSchema,
    ontology: &'a OntologyGraph,
    sources: Vec<Joined<'a>>,
    queries: Vec<EvidenceQuery>,
}

/// Evidence of a relation whose target columns the survey found unique, although they are not the
/// primary key.
const UNIQUE_TARGET: &str = "unique_target";

/// Whether a join on this relation finds at most one row. A declared cardinality is not enough:
/// two rows with one key would count a row of the entity table twice.
fn unique_target(relation: &OntologyRelation, target: &VisibleTable) -> bool {
    let key = &target.primary_key;
    let covered = !key.is_empty() && key.iter().all(|c| relation.to_columns.contains(c));
    covered
        || relation
            .inference
            .evidence
            .iter()
            .any(|e| e == UNIQUE_TARGET)
}

/// Queries for all five batteries plus the Skeptics' proposals, sorted by key.
pub(crate) fn plan(
    claim: &Claim,
    sealed: &QueryFingerprint,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
    proposals: &[CheckSpec],
) -> Result<EvidencePlan, VerifyError> {
    names::check_key(&claim.lineage, schema, ontology)?;
    let find = |table: &TableRef| names::table(schema, table);
    let entity = find(&claim.lineage.entity)
        .ok_or_else(|| invalid("the claim's table is not in the visible schema"))?;
    let mut sources = vec![Joined {
        table: entity,
        alias: "f".to_owned(),
        joins: Vec::new(),
        key: Vec::new(),
        reach: Reach::One,
    }];
    // Two hops, breadth first. A table that is reached twice keeps its shortest path.
    let mut next = 0;
    while next < sources.len() {
        if sources[next].joins.len() < 2 {
            for relation in &ontology.relations {
                let known = sources.iter().any(|s| s.table.table == relation.to);
                let single = matches!(
                    relation.cardinality,
                    Cardinality::ManyToOne | Cardinality::OneToOne
                );
                let (Some(table), false, true, true) = (
                    find(&relation.to),
                    known,
                    single,
                    relation.from == sources[next].table.table,
                ) else {
                    continue;
                };
                if !unique_target(relation, table) {
                    continue;
                }
                let alias = format!("p{}", sources.len());
                let on: Vec<String> = relation
                    .from_columns
                    .iter()
                    .zip(&relation.to_columns)
                    .map(|(a, b)| {
                        format!(
                            "{}.{} = {alias}.{}",
                            sources[next].alias,
                            quoted(a),
                            quoted(b)
                        )
                    })
                    .collect();
                if on.is_empty() {
                    continue;
                }
                let mut joins = sources[next].joins.clone();
                joins.push(format!(
                    " LEFT JOIN {} AS {alias} ON {}",
                    table_name(&table.table),
                    on.join(" AND ")
                ));
                sources.push(Joined {
                    table,
                    alias,
                    joins,
                    key: relation.to_columns.clone(),
                    reach: Reach::One,
                });
            }
        }
        next += 1;
    }
    many(schema, ontology, &mut sources);
    if claim.lineage.event_time.is_some() {
        calendars(schema, ontology, &mut sources);
    }
    let mut planner = Planner {
        claim,
        sealed,
        schema,
        ontology,
        sources,
        queries: Vec::new(),
    };
    planner.write(proposals)?;
    let mut queries = planner.queries;
    // Frozen with the FB-1 queries, so the Vault Gate counts the same thing on the Vault.
    queries.extend(independence(claim, sealed, schema, ontology)?);
    queries.sort_by(|a, b| a.key.cmp(&b.key));
    queries.dedup_by(|a, b| a.key == b.key);
    Ok(EvidencePlan {
        claim_hash: claim_hash(claim)?,
        queries,
    })
}

/// Tables with any number of rows per row of the entity table: those that point at it, and those
/// whose key it holds without the key being unique. A table that is also a parent stays one.
fn many<'a>(schema: &'a VisibleSchema, ontology: &OntologyGraph, sources: &mut Vec<Joined<'a>>) {
    let entity = &sources[0].table.table.clone();
    for relation in &ontology.relations {
        let (child, foreign, own) = if relation.to == *entity {
            (&relation.from, &relation.from_columns, &relation.to_columns)
        } else if relation.from == *entity && relation.cardinality == Cardinality::ManyToMany {
            // A key that several rows of the other table share. A link that only claims to lead
            // to one row, without proof, is no link at all.
            (&relation.to, &relation.to_columns, &relation.from_columns)
        } else {
            continue;
        };
        let known = sources.iter().any(|s| s.table.table == *child);
        let Some(table) = schema.tables.iter().find(|t| t.table == *child) else {
            continue;
        };
        if known || foreign.is_empty() || foreign.len() != own.len() {
            continue;
        }
        sources.push(Joined {
            table,
            alias: format!("c{}", sources.len()),
            joins: Vec::new(),
            key: Vec::new(),
            reach: Reach::Many {
                foreign: foreign.clone(),
                own: own.clone(),
            },
        });
    }
}

/// Tables with one row per day and no link to anything. Nobody declares a foreign key to those.
fn calendars<'a>(
    schema: &'a VisibleSchema,
    ontology: &OntologyGraph,
    sources: &mut Vec<Joined<'a>>,
) {
    for entity in &ontology.entities {
        let linked = ontology
            .relations
            .iter()
            .any(|r| r.from == entity.table || r.to == entity.table);
        let known = sources.iter().any(|s| s.table.table == entity.table);
        let table = schema.tables.iter().find(|t| t.table == entity.table);
        let (Some(table), Some(day), false, false) = (table, &entity.event_time, linked, known)
        else {
            continue;
        };
        let single = table.columns.iter().any(|c| {
            c.name == *day
                && is_time(&c.logical_type)
                && (table.primary_key == [c.name.clone()]
                    || c.distinct_estimate == Some(table.discovery_rows))
        });
        if single {
            sources.push(Joined {
                table,
                alias: format!("d{}", sources.len()),
                joins: Vec::new(),
                key: Vec::new(),
                reach: Reach::Day { day: day.clone() },
            });
        }
    }
}

impl<'a> Planner<'a> {
    fn add(&mut self, falsifier: FalsifierKind, key: impl Into<String>, sql: &str) {
        self.queries.push(EvidenceQuery {
            key: key.into(),
            falsifier,
            sql: Redacted::text(&Template, sql),
        });
    }

    /// The column of a source that reaches the entity table.
    fn reached(&self, base: &BaseColumn) -> Option<Column<'a>> {
        self.sources.iter().enumerate().find_map(|(source, s)| {
            let mut columns = s.table.columns.iter();
            let column = columns.find(|c| s.table.table == base.table && c.name == base.column)?;
            Some(Column::new(source, column))
        })
    }

    /// A name of the lineage: the column that the role check found for it in the claim's SQL.
    fn required(&self, name: &str) -> Result<Column<'a>, VerifyError> {
        let entity = &self.claim.lineage.entity;
        let base = names::resolve(name, entity, self.schema, &self.sealed.tables)?;
        self.reached(&base).ok_or_else(|| {
            invalid(format!(
                "column `{name}` is not reachable from the claim's table: no link of the \
                 ontology leads to `{}` by a key that is known to be unique",
                base.table
            ))
        })
    }

    /// A name in a proposal: any reachable column, if there is only one it can mean.
    fn proposed(&self, name: &str) -> Option<Column<'a>> {
        let entity = &self.claim.lineage.entity;
        let tables: Vec<TableRef> = self
            .sources
            .iter()
            .map(|source| source.table.table.clone())
            .collect();
        self.reached(&names::resolve(name, entity, self.schema, &tables).ok()?)
    }

    /// An outcome has one value per row of the entity table. Of several rows it is only defined as
    /// "at least one of them", which is what folding a yes-or-no column gives. That it holds
    /// nothing but 0 and 1 is counted as well ([`Planner::domain`]).
    fn required_outcome(&self, name: &str) -> Result<Column<'a>, VerifyError> {
        let mut column = self.required(name)?;
        let binary = column.column.logical_type == LogicalType::Bool
            || is_numeric(&column.column.logical_type)
                && column.column.distinct_estimate.is_some_and(|n| n <= 2);
        if self.is_single(&column) {
            return Ok(column);
        }
        if binary && self.is_child(&column) {
            column.fold = Fold::Any;
            return Ok(column);
        }
        Err(invalid(format!(
            "outcome `{name}` has several values per row of the entity table"
        )))
    }

    /// The columns that conditions apply to, at most two. Columns of one child table become one.
    fn exposures(&self, features: &[Column<'a>]) -> Vec<Column<'a>> {
        let mut found: Vec<Column<'a>> = Vec::new();
        for feature in features {
            let known = found
                .iter_mut()
                .find(|known| known.source == feature.source && self.is_child(feature));
            let Some(known) = known else {
                found.push(feature.clone());
                continue;
            };
            match &mut known.fold {
                Fold::Jointly(others) => others.push(feature.column),
                _ => known.fold = Fold::Jointly(vec![feature.column]),
            }
        }
        found.truncate(2);
        found
    }

    fn is_single(&self, column: &Column<'_>) -> bool {
        self.sources[column.source].reach == Reach::One
    }

    fn is_child(&self, column: &Column<'_>) -> bool {
        matches!(self.sources[column.source].reach, Reach::Many { .. })
    }

    /// Cut by rank. A time of a child row is, because its latest value is one number.
    fn ordered(&self, column: &Column<'_>) -> bool {
        match column.fold {
            Fold::Levels => self.ranked(column.source, column.column),
            Fold::Jointly(_) | Fold::Any => false,
        }
    }

    fn ranked(&self, source: usize, column: &VisibleColumn) -> bool {
        let child = matches!(self.sources[source].reach, Reach::Many { .. });
        is_ordered(column) || (child && is_time(&column.logical_type))
    }

    /// Levels of the column in one exposure or stratum, at most.
    fn level_count(&self, column: &Column<'_>) -> u64 {
        match self.sources[column.source].reach {
            // A day has one set of calendar levels.
            Reach::Day { .. } => 1,
            Reach::Many { .. } if !self.ordered(column) => {
                let levels = self.parts_of(column).into_iter().map(|part| {
                    if self.ranked(column.source, part) {
                        u64::from(JOINT_BINS)
                    } else {
                        part.distinct_estimate.unwrap_or(20)
                    }
                });
                let levels = levels.fold(1, u64::saturating_mul).clamp(1, 60);
                // Every set of them, or in practice none, one or two of many.
                if levels <= 6 {
                    1 << levels
                } else {
                    1 + levels * (levels + 1) / 2
                }
            }
            Reach::Many { .. } => 11,
            Reach::One => level_count(column.column),
        }
    }

    /// The column, and those that are folded with it.
    fn parts_of<'c>(&self, column: &Column<'c>) -> Vec<&'c VisibleColumn> {
        let mut parts = vec![column.column];
        if let Fold::Jointly(others) = &column.fold {
            parts.extend(others);
        }
        parts
    }

    /// Alias of a column that is folded before the join. Each way to fold it has its own.
    fn folded_alias(&self, column: &Column<'_>) -> String {
        let source = &self.sources[column.source];
        let mut alias = source.alias.clone();
        for part in self.parts_of(column) {
            let mut columns = source.table.columns.iter();
            let place = columns.position(|c| c.name == part.name).unwrap_or(0);
            alias.push_str(&format!("_{place}"));
        }
        if column.fold == Fold::Any {
            alias.push_str("_any");
        }
        alias
    }

    fn sql(&self, column: &Column<'_>) -> String {
        if self.is_single(column) {
            format!(
                "{}.{}",
                self.sources[column.source].alias,
                quoted(&column.column.name)
            )
        } else {
            format!("{}.v", self.folded_alias(column))
        }
    }

    /// `LEFT JOIN` clauses that bring `column` to a row of the entity table.
    fn joins(&self, column: &Column<'_>) -> Vec<String> {
        let source = &self.sources[column.source];
        match &source.reach {
            Reach::One => source.joins.clone(),
            Reach::Many { foreign, own } => {
                let alias = self.folded_alias(column);
                let on: Vec<String> = own
                    .iter()
                    .enumerate()
                    .map(|(i, own)| format!("{alias}.k{i} = f.{}", quoted(own)))
                    .collect();
                vec![format!(
                    " LEFT JOIN ({}) AS {alias} ON {}",
                    self.folded(column, foreign),
                    on.join(" AND ")
                )]
            }
            Reach::Day { day } => {
                let Some(time) = &self.claim.lineage.event_time else {
                    return Vec::new();
                };
                let alias = self.folded_alias(column);
                vec![format!(
                    " LEFT JOIN ({}) AS {alias} ON {alias}.k0 = {}",
                    Self::by_day(source.table, column, day),
                    day_of(&format!("f.{}", quoted(time)))
                )]
            }
        }
    }

    /// One row per key of a child table. A claim about a child says "at least one of them is so",
    /// and these are the smallest facts that answer it:
    ///
    /// - A number is folded to its maximum: one of them is at least `c` if the largest is.
    /// - Any other column becomes the set of its levels, as a sum of powers of two. Bit `r` is the
    ///   level with rank `r`. A key with a level beyond the first 51 gets [`TOO_MANY_LEVELS`]
    ///   instead of a set that would put it together with level 51 (P5-C2a-fix3 #4).
    /// - Several columns become the set of their combinations, so that a condition on two of them
    ///   holds only where one child row satisfies both. Numbers are cut into bins for that.
    /// - An outcome is 1 if any of its rows is.
    fn folded(&self, column: &Column<'_>, foreign: &[String]) -> String {
        let source = &self.sources[column.source];
        let c = format!("g.{}", quoted(&column.column.name));
        let keys = |with: &dyn Fn(usize, &String) -> String| {
            let parts: Vec<String> = foreign
                .iter()
                .enumerate()
                .map(|(i, key)| with(i, key))
                .collect();
            parts.join(", ")
        };
        let known: Vec<String> = foreign
            .iter()
            .map(|key| format!("g.{} IS NOT NULL", quoted(key)))
            .collect();
        let from = format!(
            "FROM {} AS g WHERE {c} IS NOT NULL AND {}",
            table_name(&source.table.table),
            known.join(" AND ")
        );
        let named = keys(&|i, key| format!("g.{} AS k{i}", quoted(key)));
        if column.fold == Fold::Any {
            let plain = keys(&|_, key| format!("g.{}", quoted(key)));
            let yes = if column.column.logical_type == LogicalType::Bool {
                c.clone()
            } else {
                format!("{c} = 1")
            };
            return format!(
                "SELECT {named}, max(CASE WHEN {yes} THEN 1.0 ELSE 0.0 END) AS v {from} \
                 GROUP BY {plain}"
            );
        }
        if self.ordered(column) {
            let value = if is_time(&column.column.logical_type) {
                format!("date_part('epoch', {c})")
            } else {
                format!("CAST({c} AS double precision)")
            };
            let plain = keys(&|_, key| format!("g.{}", quoted(key)));
            return format!("SELECT {named}, max({value}) AS v {from} GROUP BY {plain}");
        }
        let (d, s) = (
            keys(&|i, _| format!("d.k{i} AS k{i}")),
            keys(&|i, _| format!("s.k{i} AS k{i}")),
        );
        let grouped = keys(&|i, _| format!("s.k{i}"));
        let ranked = match &column.fold {
            Fold::Jointly(_) => self.combined(column, foreign, &known),
            _ => format!("SELECT {named}, dense_rank() OVER (ORDER BY {c}) AS r {from}"),
        };
        format!(
            "SELECT {s}, {} AS v \
             FROM (SELECT DISTINCT {d}, d.r AS r, {} AS b FROM ({ranked}) AS d) AS s \
             GROUP BY {grouped}",
            set_or_overflow("s"),
            power_of_two(&format!("least(d.r, {}) - 1", MAX_SET))
        )
    }

    /// Child rows with the rank of their combination of levels.
    fn combined(&self, column: &Column<'_>, foreign: &[String], known: &[String]) -> String {
        let (mut inner, mut order, mut filter) = (Vec::new(), Vec::new(), known.to_vec());
        for (i, key) in foreign.iter().enumerate() {
            inner.push(format!("g.{} AS k{i}", quoted(key)));
        }
        for (i, part) in self.parts_of(column).into_iter().enumerate() {
            let c = format!("g.{}", quoted(&part.name));
            let level = if self.ranked(column.source, part) {
                format!(
                    "floor(least(percent_rank() OVER (ORDER BY {c}) * {JOINT_BINS}, {}))",
                    JOINT_BINS - 1
                )
            } else {
                c.clone()
            };
            inner.push(format!("{level} AS l{i}"));
            order.push(format!("l.l{i}"));
            filter.push(format!("{c} IS NOT NULL"));
        }
        let keys: Vec<String> = (0..foreign.len())
            .map(|i| format!("l.k{i} AS k{i}"))
            .collect();
        format!(
            "SELECT {}, dense_rank() OVER (ORDER BY {}) AS r FROM (SELECT {} FROM {} AS g \
             WHERE {}) AS l",
            keys.join(", "),
            order.join(", "),
            inner.join(", "),
            table_name(&self.sources[column.source].table.table),
            filter.join(" AND ")
        )
    }

    /// One row per day of a calendar. The effect of a holiday may come days later, and a lineage
    /// has no place for the delay. So a yes-or-no column becomes the set of the delays, 0 to 7
    /// days, after which it held. Any other column becomes the set of the levels of its own day.
    fn by_day(table: &VisibleTable, column: &Column<'_>, day: &str) -> String {
        let (c, name) = (
            format!("g.{}", quoted(&column.column.name)),
            table_name(&table.table),
        );
        let day = day_of(&format!("g.{}", quoted(day)));
        if column.column.distinct_estimate.is_some_and(|n| n <= 2)
            || column.column.logical_type == LogicalType::Bool
        {
            return format!(
                "SELECT a.k0 AS k0, CAST(sum({}) AS bigint) AS v \
                 FROM (SELECT DISTINCT {day} AS k0 FROM {name} AS g) AS a \
                 JOIN (SELECT DISTINCT r.k0 AS k0 FROM (SELECT {day} AS k0, \
                 dense_rank() OVER (ORDER BY {c} DESC) AS r FROM {name} AS g \
                 WHERE {c} IS NOT NULL) AS r WHERE r.r = 1) AS b \
                 ON a.k0 - b.k0 >= 0 AND a.k0 - b.k0 <= {MAX_LAG_DAYS} GROUP BY a.k0",
                power_of_two("a.k0 - b.k0")
            );
        }
        format!(
            "SELECT s.k0 AS k0, {} AS v \
             FROM (SELECT DISTINCT d.k0 AS k0, d.r AS r, {} AS b \
             FROM (SELECT {day} AS k0, dense_rank() OVER (ORDER BY {c}) AS r FROM {name} AS g \
             WHERE {c} IS NOT NULL) AS d) AS s GROUP BY s.k0",
            set_or_overflow("s"),
            power_of_two(&format!("least(d.r, {}) - 1", MAX_SET))
        )
    }

    /// `FROM` with the claim's rows of `rows`, if any, and the joins that `columns` need.
    fn rows_from(&self, rows: &Rows<'_>, columns: &[&Column<'_>]) -> String {
        let mut needs: Vec<&Column<'_>> = rows.needs.iter().collect();
        needs.extend(columns);
        let table = (!rows.table.is_empty()).then_some(rows.table.as_str());
        self.joined_to(&needs, table, &rows.join)
    }

    /// `FROM` with the joins that `columns` need.
    fn from(&self, columns: &[&Column<'_>]) -> String {
        self.joined(columns, "")
    }

    /// `FROM` with `first` right after the entity table, then the joins that `columns` need.
    fn joined(&self, columns: &[&Column<'_>], first: &str) -> String {
        self.joined_to(columns, None, first)
    }

    /// [`Self::joined`] with `table`, if any, in the place of the entity table.
    fn joined_to(&self, columns: &[&Column<'_>], table: Option<&str>, first: &str) -> String {
        let mut joins: Vec<String> = Vec::new();
        for column in columns {
            for join in self.joins(column) {
                if !joins.contains(&join) {
                    joins.push(join);
                }
            }
        }
        let table = table.map_or_else(|| table_name(&self.sources[0].table.table), str::to_owned);
        format!("{table} AS f{first}{}", joins.concat())
    }

    fn seconds(&self, column: &Column<'_>) -> String {
        format!("date_part('epoch', {})", self.sql(column))
    }

    /// `y` as a double. A boolean becomes 0 or 1.
    fn outcome(&self, column: &Column<'_>) -> String {
        let y = self.sql(column);
        if column.column.logical_type == LogicalType::Bool && column.fold != Fold::Any {
            format!("CASE WHEN {y} THEN 1.0 WHEN NOT {y} THEN 0.0 END")
        } else {
            format!("CAST({y} AS double precision)")
        }
    }

    /// Text level of a column: its value, or one of `bins` equal parts of its range of ranks.
    /// Equal values always share a level. A row without child rows is not a row with an unknown
    /// value: it has the empty set `&0`, or the level `#00` below every other.
    fn level(&self, column: &Column<'_>, bins: u32) -> String {
        let c = self.sql(column);
        let single = self.is_single(column);
        let (none, level) = if self.ordered(column) {
            let among = if single {
                String::new()
            } else {
                format!("PARTITION BY CASE WHEN {c} IS NULL THEN 1 ELSE 0 END ")
            };
            let level = format!(
                "'#' || CAST(CAST(floor(least(percent_rank() OVER ({among}ORDER BY {c}) * {bins}, {})) AS bigint) + 10 AS text)",
                bins - 1
            );
            (if single { "!" } else { "#00" }, level)
        } else if single {
            ("!", format!("'=' || CAST({c} AS text)"))
        } else {
            ("&0", format!("'&' || CAST({c} AS text)"))
        };
        format!("CASE WHEN {c} IS NULL THEN '{none}' ELSE {level} END")
    }

    /// Row filter for the claim's window, in Unix seconds.
    fn between(&self, time: &Column<'_>, from_ms: i64, until_ms: i64) -> String {
        let t = self.seconds(time);
        format!(
            "{t} >= {} AND {t} < {}",
            decimal_seconds(from_ms),
            decimal_seconds(until_ms)
        )
    }

    fn tagged(&self, column: &Column<'_>, tag: &str) -> bool {
        self.ontology.measures.iter().any(|m| {
            m.table == self.sources[column.source].table.table
                && m.column == column.column.name
                && m.inference.evidence.iter().any(|e| e == tag)
        })
    }

    // ------------------------------------------------------------ the claim, measured again

    /// The claim's own query, as it is or over a repaired copy of a table.
    ///
    /// The battery otherwise rebuilds a claim's comparison from its lineage, and a lineage cannot
    /// say "region two on these thirty days". The query can. `body` selects the repaired rows, and
    /// takes the table's place wherever the claim reads it.
    ///
    /// `None` if the claim has a transform or a sample that is not one row per group, or if the
    /// guard could not take its query apart.
    fn remeasured(&self, repair: Option<(&TableRef, &str)>) -> Option<String> {
        let repairs: Vec<(&TableRef, &str)> = repair.into_iter().collect();
        Some(format!("{} ORDER BY grp", self.measured_once(&repairs)?))
    }

    /// The claim over `repairs`, one row per group and without an order.
    fn measured_once(&self, repairs: &[(&TableRef, &str)]) -> Option<String> {
        let measurement = &self.claim.measurement;
        let columns = match measurement.shape {
            SampleShape::GroupedCounts => "claim.successes",
            SampleShape::GroupedMoments => "claim.mean, claim.variance",
            _ => return None,
        };
        let parts = self.sealed.parts.as_ref()?;
        if measurement.transform.is_some() {
            return None;
        }
        // The text is redacted already, and sealed again like any other query. An order inside a
        // subquery is lost, and the hash of an answer, which the freeze and a replay compare,
        // depends on it.
        Some(format!(
            "WITH {} SELECT CAST(claim.grp AS text) AS grp, claim.n, {columns} FROM ({}) AS claim",
            definitions_with(parts, self.schema, repairs)?,
            parts.body.get()
        ))
    }

    /// The claim once over each set of `parts`, with one row per part and group. The verifier
    /// adds up the groups of all parts ([`super::repeat`]).
    fn measured_in_parts(&self, parts: &[Vec<(&TableRef, String)>]) -> Option<String> {
        let columns = match self.claim.measurement.shape {
            SampleShape::GroupedCounts => "successes",
            _ => "mean, variance",
        };
        let mut branches = Vec::with_capacity(parts.len());
        for (i, repairs) in parts.iter().enumerate() {
            let repairs: Vec<(&TableRef, &str)> = repairs
                .iter()
                .map(|(table, body)| (*table, body.as_str()))
                .collect();
            let alias = format!("p{i}");
            let picked: Vec<String> = columns
                .split(", ")
                .map(|column| format!("{alias}.{column} AS {column}"))
                .collect();
            branches.push(format!(
                "SELECT {alias}.grp AS grp, {alias}.n AS n, {} FROM ({}) AS {alias}",
                picked.join(", "),
                self.measured_once(&repairs)?
            ));
        }
        Some(format!("{} ORDER BY grp", branches.join(" UNION ALL ")))
    }

    /// Adds one repair, with the claim as it is next to it.
    fn repair(&mut self, falsifier: FalsifierKind, name: &str, table: &TableRef, body: &str) {
        let raw = self.remeasured(None);
        let (Some(raw), Some(sql)) = (raw, self.remeasured(Some((table, body)))) else {
            return;
        };
        let family = if falsifier == FalsifierKind::EtlOutage {
            "fb1"
        } else {
            "fb3"
        };
        self.add(falsifier, format!("{family}.claim.{name}"), &sql);
        self.add(falsifier, format!("{family}.claim.raw"), &raw);
    }

    fn write(&mut self, proposals: &[CheckSpec]) -> Result<(), VerifyError> {
        let lineage = &self.claim.lineage;
        let features = lineage
            .features
            .iter()
            .map(|name| self.required(name))
            .collect::<Result<Vec<_>, _>>()?;
        let time = lineage
            .event_time
            .as_ref()
            .map(|name| self.required(name))
            .transpose()?;
        let outcome = if is_volume(self.claim) {
            None
        } else {
            Some(self.required_outcome(&lineage.measure)?)
        };
        let exposures = self.exposures(&features);
        if let Some(outcome) = &outcome {
            self.domain(outcome);
        }
        if let Some(time) = &time {
            self.series(time, outcome.as_ref(), &features, &exposures);
            if let Some(outcome) = &outcome {
                self.repairs(time, outcome);
            }
        }
        if let Some(outcome) = &outcome {
            // FB-2 compares the claim's own groups within strata, or nothing (P5-C2a-fix3 #4).
            // Without them it says so, in a result that the Vault reproduces, so that a missing
            // result is still an error.
            match self.cohort() {
                Some(cohort) => self.strata(&cohort, outcome, &features, time.as_ref(), proposals),
                None => {
                    let sql = format!(
                        "SELECT CAST(0 AS bigint) AS cohort, CAST(count(*) AS bigint) AS n \
                         FROM {} AS f",
                        table_name(&self.sources[0].table.table)
                    );
                    self.add(FalsifierKind::SimpsonParadox, "fb2.base", &sql);
                }
            }
            if let Some(rows) = self.exposed_rows(outcome, &exposures, time.as_ref()) {
                self.entities(&rows);
            }
            self.leakage(outcome, &features, time.as_ref());
        }
        if is_predictive(self.claim) {
            self.blocks(time.as_ref());
            // Already redacted, and sealed again like any other query.
            self.queries.push(EvidenceQuery {
                key: "fb4.losses".to_owned(),
                falsifier: FalsifierKind::NaiveBaseline,
                sql: self.claim.measurement.sql.clone(),
            });
        }
        Ok(())
    }

    /// When the rows of each block happened, for the order that the labels claim (P2-H4). Under
    /// FB-1, so that it is asked again on the Vault, where the same labels are used.
    fn blocks(&mut self, time: Option<&Column<'a>>) {
        let entity = &self.claim.lineage.entity;
        let (Some(time), Some(parts)) = (time.filter(|t| t.source == 0), &self.sealed.parts) else {
            return;
        };
        let mut measured = parts.measured.iter();
        let Some(rows) = measured.find(|rows| rows.table == *entity) else {
            return;
        };
        let place = rows.columns.iter().position(|c| *c == time.column.name);
        let (Some(at), Some(definitions)) = (place, definitions(parts, self.schema, None)) else {
            return;
        };
        let sql = format!(
            "WITH {definitions} SELECT u.b AS block, CAST(min(u.t) AS double precision) AS first, \
             CAST(max(u.t) AS double precision) AS last FROM (SELECT CAST(m.\"block\" AS text) \
             AS b, date_part('epoch', m.unit_key_{at}) AS t FROM ({}) AS m \
             WHERE m.\"block\" IS NOT NULL AND m.unit_key_{at} IS NOT NULL) AS u \
             GROUP BY u.b ORDER BY u.b",
            rows.sql.get()
        );
        self.add(FalsifierKind::EtlOutage, BLOCKS_KEY, &sql);
    }

    /// The values of an outcome that is folded, as far as they are not 0 or 1. The catalog's
    /// estimate says how many values there are, not which.
    fn domain(&mut self, outcome: &Column<'a>) {
        if outcome.fold != Fold::Any || outcome.column.logical_type == LogicalType::Bool {
            return;
        }
        let y = format!("g.{}", quoted(&outcome.column.name));
        let sql = format!(
            "SELECT CAST(count({y}) AS bigint) AS n, \
             CAST(sum(CASE WHEN {y} = 0 OR {y} = 1 THEN 0 ELSE 1 END) AS bigint) AS other \
             FROM {} AS g WHERE {y} IS NOT NULL",
            table_name(&self.sources[outcome.source].table.table)
        );
        self.add(FalsifierKind::EtlOutage, DOMAIN_KEY, &sql);
    }

    // ------------------------------------------------------------ FB-1

    fn series(
        &mut self,
        time: &Column<'a>,
        outcome: Option<&Column<'a>>,
        features: &[Column<'a>],
        exposures: &[Column<'a>],
    ) {
        const FB: FalsifierKind = FalsifierKind::EtlOutage;
        let window = self.claim.lineage.window.map(|(a, b)| (a.0, b.0));
        // Exposure levels, as far as one partition per level fits the row limit.
        let days = window.map_or(400, |(a, b)| {
            b.saturating_sub(a).saturating_add(BASELINE_MS) / DAY_MS + 2
        });
        let days = u64::try_from(days).unwrap_or(1).max(1);
        let mut used: Vec<&Column<'a>> = exposures.iter().collect();
        let groups = |used: &[&Column<'a>]| {
            used.iter()
                .map(|c| self.level_count(c))
                .fold(1u64, u64::saturating_mul)
        };
        while !used.is_empty() && groups(&used).saturating_mul(days / 7 + 1) > MAX_GROUPS {
            used.pop();
        }
        let short = window.is_some_and(|(a, b)| b.saturating_sub(a) <= 3 * DAY_MS);
        let (unit, seconds) = if short && groups(&used).saturating_mul(days * 24) <= MAX_GROUPS {
            ("hour", 3_600)
        } else if groups(&used).saturating_mul(days) <= MAX_GROUPS {
            ("day", 86_400)
        } else {
            ("week", 604_800)
        };
        let bucket = |t: &str| format!("CAST(floor({t} / {seconds}) AS bigint)");
        let range = window.map(|(a, b)| {
            // One more day or partition on each side, for the shifted windows of FB-5.
            let step = DAY_MS.max(seconds * 1000);
            (a.saturating_sub(BASELINE_MS + step), b.saturating_add(step))
        });
        let filter = |time: &str| {
            range.map_or_else(
                || format!("{time} IS NOT NULL"),
                |(a, b)| {
                    format!(
                        "{time} >= {} AND {time} < {}",
                        decimal_seconds(a),
                        decimal_seconds(b)
                    )
                },
            )
        };
        let level = |i: usize| used.get(i).map_or("''".to_owned(), |c| self.level(c, 10));
        // A row without child rows misses nothing.
        let any: Vec<String> = features
            .iter()
            .filter(|c| self.is_single(c))
            .map(|c| format!("{} IS NULL", self.sql(c)))
            .collect();
        let nulls = if any.is_empty() {
            "0".to_owned()
        } else {
            format!("CASE WHEN {} THEN 1 ELSE 0 END", any.join(" OR "))
        };
        // The row key, for duplicates. Without one none can be recognized.
        let key = row_key(&identity(self.sources[0].table));
        let keys = if key.is_some() {
            "count(DISTINCT s.k)"
        } else {
            "count(*)"
        };
        // A feature that is not a single value is only read as an exposure.
        let single = features.iter().filter(|c| self.is_single(c));
        let mut columns: Vec<&Column<'_>> = used.iter().copied().chain(single).collect();
        columns.push(time);
        columns.extend(outcome);
        let seconds_of_row = self.seconds(time);
        let sql = format!(
            "SELECT s.x1 AS x1, s.x2 AS x2, s.bucket AS bucket, CAST(count(*) AS bigint) AS n_rows, \
             CAST(count(s.y) AS bigint) AS n, CAST(sum(s.y) AS double precision) AS sum_y, \
             CAST(sum(s.y * s.y) AS double precision) AS sum_y2, CAST({keys} AS bigint) AS n_keys, \
             CAST(sum(s.missing) AS bigint) AS x_null \
             FROM (SELECT {} AS x1, {} AS x2, {} AS bucket, {} AS y, {} AS k, {nulls} AS missing \
             FROM {} WHERE {}) AS s \
             GROUP BY s.x1, s.x2, s.bucket ORDER BY s.x1, s.x2, s.bucket",
            level(0),
            level(1),
            bucket(&seconds_of_row),
            outcome.map_or("CAST(1 AS double precision)".to_owned(), |y| self
                .outcome(y)),
            key.unwrap_or_else(|| "0".to_owned()),
            self.from(&columns),
            filter(&seconds_of_row),
        );
        self.add(FB, format!("fb1.series.{unit}"), &sql);
        if let Some(sql) = self.sibling(&bucket, &filter) {
            self.add(FB, format!("fb1.sibling.{unit}"), &sql);
        }
        if let Some(sql) = self.manifest(&bucket, &filter) {
            self.add(FB, format!("fb1.manifest.{unit}"), &sql);
        }
    }

    /// The claim without the rows of each kind of load defect.
    fn repairs(&mut self, time: &Column<'a>, outcome: &Column<'a>) {
        const FB: FalsifierKind = FalsifierKind::EtlOutage;
        // Defects of the entity table's own rows. A joined time or outcome has other partitions.
        if time.source != 0 || outcome.source != 0 {
            return;
        }
        let entity = self.sources[0].table;
        let (table, name) = (&entity.table, table_name(&entity.table));
        let columns = all_columns(entity, "f");
        let day = day_of(&self.sql(time));
        // Rows that are equal in every column, the identifier too, were loaded twice.
        if !identity(entity).is_empty() {
            let body = format!("SELECT DISTINCT {columns} FROM {name} AS f");
            self.repair(FB, "distinct", table, &body);
        }
        let without = |bad: &str| {
            format!(
                "SELECT {columns} FROM {name} AS f LEFT JOIN ({bad}) AS bad ON bad.k0 = {day} \
                 WHERE bad.k0 IS NULL"
            )
        };
        if let Some(audit) = self.audit() {
            let loads = |also: &str| {
                format!(
                    "SELECT {} AS k0, CAST(sum(g.\"expected_rows\") AS double precision) AS e, \
                     CAST(sum(g.\"loaded_rows\") AS double precision) AS l{also} \
                     FROM {} AS g WHERE g.\"table_name\" = '{}' GROUP BY {}",
                    day_of(&format!("g.{}", quoted(&audit.day))),
                    table_name(&audit.table.table),
                    table.name,
                    day_of(&format!("g.{}", quoted(&audit.day))),
                )
            };
            let short = format!(
                "SELECT a.k0 AS k0 FROM ({}) AS a WHERE a.l < 0.99 * a.e",
                loads("")
            );
            let bad = format!(
                "SELECT DISTINCT d.k0 AS k0 FROM ({}) AS d JOIN ({short}) AS a \
                 ON d.k0 - a.k0 >= 0 AND d.k0 - a.k0 <= {MAX_INCIDENT_GAP_DAYS} \
                 JOIN ({short}) AS b \
                 ON b.k0 - d.k0 >= 0 AND b.k0 - a.k0 <= {MAX_INCIDENT_GAP_DAYS}",
                loads("")
            );
            self.repair(FB, "loaded", table, &without(&bad));
            if let Some(nulls) = &audit.nulls {
                let y = self.sql(outcome);
                let also = format!(", CAST(sum(g.{}) AS double precision) AS z", quoted(nulls));
                // Shares and not counts, because this side of a split sees a part of the rows.
                let bad = format!(
                    "SELECT a.k0 AS k0 FROM ({}) AS a JOIN (SELECT {day} AS k0, \
                     CAST(count(*) AS double precision) AS n, \
                     CAST(count({y}) AS double precision) AS m FROM {name} AS f \
                     WHERE {} IS NOT NULL GROUP BY {day}) AS p ON p.k0 = a.k0 \
                     WHERE a.l > 0 AND a.z / a.l - (p.n - p.m) / p.n > 0.05",
                    loads(&also),
                    self.sql(time)
                );
                self.repair(FB, "nulls", table, &without(&bad));
            }
        }
        if let Some(landed) = self.landing(time, outcome) {
            let (t, o) = (self.seconds(time), format!("date_part('epoch', {landed})"));
            // The newest moment that any outcome has reached, minus the time that 95% need.
            let body = format!(
                "SELECT {columns} FROM {name} AS f JOIN (SELECT max(w.o) - \
                 max(CASE WHEN w.r <= 0.95 THEN w.o - w.t END) AS cut \
                 FROM (SELECT {o} AS o, {t} AS t, percent_rank() OVER (ORDER BY {o} - {t}) AS r \
                 FROM {name} AS f WHERE {landed} IS NOT NULL AND {} IS NOT NULL) AS w) AS h \
                 ON {t} <= h.cut",
                self.sql(time)
            );
            self.repair(FB, "mature", table, &body);
        }
        if self.ordered(outcome) {
            let y = format!("CAST({} AS double precision)", self.sql(outcome));
            let size = format!("CASE WHEN {y} <> 0 THEN ln(abs({y})) / ln(10.0) END");
            // The median without `percentile_cont`, which has no equal in every engine.
            let median = format!(
                "SELECT max(CASE WHEN w.r <= 0.5 THEN w.s END) AS s FROM (SELECT v.s AS s, \
                 percent_rank() OVER (ORDER BY v.s) AS r FROM (SELECT {size} AS s FROM {name} AS f \
                 WHERE {y} <> 0) AS v) AS w"
            );
            let side = |limit: &str, value: &str| {
                format!("CAST(sum(CASE WHEN {limit} THEN {value} ELSE 0 END) AS double precision)")
            };
            let (low, high) = (format!("s.s < -{OFF_SCALE}"), format!("s.s > {OFF_SCALE}"));
            let usual = format!("abs(s.s) <= {OFF_SCALE}");
            let mut sums = Vec::new();
            for (name, limit) in [("usual", &usual), ("low", &low), ("high", &high)] {
                for (sum, value) in [("n", "1"), ("s", "s.s"), ("s2", "s.s * s.s")] {
                    sums.push(format!("{} AS {sum}_{name}", side(limit, value)));
                }
            }
            self.add(
                FB,
                "fb1.scale.day",
                &format!(
                    "SELECT s.bucket AS bucket, {} FROM (SELECT {day} AS bucket, {size} - m.s AS s \
                     FROM {name} AS f JOIN ({median}) AS m ON {y} <> 0 \
                     WHERE {} IS NOT NULL) AS s GROUP BY s.bucket ORDER BY s.bucket",
                    sums.join(", "),
                    self.sql(time)
                ),
            );
            if let Some(reference) = self.reference(outcome) {
                self.add(
                    FB,
                    REFERENCE_KEY,
                    &self.referenced(&y, &size, &median, &reference, &day, time),
                );
            }
            // Only values on the side of the break, and only on its days: a real price a hundred
            // times the usual one stays where no other row is off the scale.
            for (side, limit) in [
                ("low", format!("< -{OFF_SCALE}")),
                ("high", format!("> {OFF_SCALE}")),
            ] {
                let off = format!("CASE WHEN {size} - m.s {limit} THEN 1 ELSE 0 END");
                let days = format!(
                    "SELECT w.k0 AS k0 FROM (SELECT d.k0 AS k0, d.c AS c, d.n AS n, \
                     sum(d.c) OVER () AS cs, sum(d.n) OVER () AS ns FROM (SELECT {day} AS k0, \
                     CAST(sum({off}) AS double precision) AS c, \
                     CAST(count(*) AS double precision) AS n FROM {name} AS f JOIN ({median}) AS m \
                     ON {y} <> 0 WHERE {} IS NOT NULL GROUP BY {day}) AS d) AS w \
                     WHERE w.c >= {INCIDENT_ROWS:.1} AND w.c * w.ns > {INCIDENT_SHARE} * w.cs * w.n",
                    self.sql(time)
                );
                let body = format!(
                    "SELECT {columns} FROM {name} AS f JOIN ({median}) AS m ON 1 = 1 \
                     LEFT JOIN ({days}) AS bad ON bad.k0 = {day} \
                     WHERE bad.k0 IS NULL OR {off} = 0"
                );
                self.repair(FB, &format!("scaled_{side}"), table, &body);
            }
        }
    }

    /// A number that a parent row holds in the unit of the outcome, like the `list_price_cents`
    /// of the product of an order for its `amount_cents` (P5-C2a-fix4 #6). Both names declare
    /// the unit. A value in another unit is a power of ten off its own reference; a real premium
    /// purchase is a purchase of a premium product, and agrees with it. The first one, by source
    /// and by name, if there are several.
    fn reference(&self, outcome: &Column<'a>) -> Option<Column<'a>> {
        let unit = unit_of(&outcome.column.name)?;
        self.sources
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, source)| source.reach == Reach::One && !source.joins.is_empty())
            .flat_map(|(at, source)| {
                let mut columns: Vec<&VisibleColumn> = source
                    .table
                    .columns
                    .iter()
                    .filter(|c| is_numeric(&c.logical_type) && !source.key.contains(&c.name))
                    .filter(|c| unit_of(&c.name) == Some(unit))
                    .collect();
                columns.sort_by(|a, b| a.name.cmp(&b.name));
                columns.into_iter().map(move |c| Column::new(at, c))
            })
            .next()
    }

    /// [`REFERENCE_KEY`]: per day, the rows off the usual scale of the outcome on each side, and
    /// how many of them are off their own reference on the same side, by the same rule. The
    /// usual rows also give the spread of the outcome and of its ratio to the reference, which
    /// says whether the reference explains the outcome at all.
    fn referenced(
        &self,
        y: &str,
        size: &str,
        median: &str,
        reference: &Column<'_>,
        day: &str,
        time: &Column<'_>,
    ) -> String {
        let r = format!("CAST({} AS double precision)", self.sql(reference));
        let ratio = format!("{size} - CASE WHEN {r} <> 0 THEN ln(abs({r})) / ln(10.0) END");
        let from = self.from(&[reference]);
        let middle = format!(
            "SELECT max(CASE WHEN w.r <= 0.5 THEN w.s END) AS s FROM (SELECT v.s AS s, \
             percent_rank() OVER (ORDER BY v.s) AS r FROM (SELECT {ratio} AS s FROM {from} \
             WHERE {y} <> 0 AND {r} <> 0) AS v) AS w"
        );
        let count = |condition: &str, value: &str| {
            format!("CAST(sum(CASE WHEN {condition} THEN {value} ELSE 0 END) AS double precision)")
        };
        let usual = format!("abs(s.s) <= {OFF_SCALE}");
        let (low, high) = (format!("s.s < -{OFF_SCALE}"), format!("s.s > {OFF_SCALE}"));
        let columns = [
            ("n_usual", count(&usual, "1")),
            ("s_usual", count(&usual, "s.s")),
            ("s2_usual", count(&usual, "s.s * s.s")),
            ("q_usual", count(&usual, "s.q")),
            ("q2_usual", count(&usual, "s.q * s.q")),
            ("n_low", count(&low, "1")),
            (
                "r_low",
                count(&format!("{low} AND s.q < -{OFF_SCALE}"), "1"),
            ),
            ("n_high", count(&high, "1")),
            (
                "r_high",
                count(&format!("{high} AND s.q > {OFF_SCALE}"), "1"),
            ),
        ];
        let columns: Vec<String> = columns
            .iter()
            .map(|(name, sum)| format!("{sum} AS {name}"))
            .collect();
        format!(
            "SELECT s.bucket AS bucket, {} FROM (SELECT {day} AS bucket, {size} - m.s AS s, \
             ({ratio}) - c.s AS q FROM {from} JOIN ({median}) AS m ON 1 = 1 \
             JOIN ({middle}) AS c ON 1 = 1 WHERE {} IS NOT NULL AND {y} <> 0 AND {r} <> 0) AS s \
             GROUP BY s.bucket ORDER BY s.bucket",
            columns.join(", "),
            self.sql(time)
        )
    }

    /// A time column named after the outcome: `refunded_at` for `refunded`. It says when an
    /// outcome became known, and is null while there is none.
    fn landing(&self, time: &Column<'_>, outcome: &Column<'_>) -> Option<String> {
        let prefix = format!("{}_", outcome.column.name);
        self.sources[0]
            .table
            .columns
            .iter()
            .find(|c| {
                is_time(&c.logical_type)
                    && c.name.starts_with(&prefix)
                    && c.name != time.column.name
            })
            .map(|c| format!("f.{}", quoted(&c.name)))
    }

    /// Row counts of another event table that shares a key with the claim's table.
    fn sibling(
        &self,
        bucket: &dyn Fn(&str) -> String,
        filter: &dyn Fn(&str) -> String,
    ) -> Option<String> {
        let own = &self.claim.lineage.entity;
        let parents: BTreeSet<&TableRef> = self
            .ontology
            .relations
            .iter()
            .filter(|r| r.from == *own)
            .map(|r| &r.to)
            .collect();
        let related = |table: &TableRef| {
            self.ontology.relations.iter().any(|r| {
                (r.from == *table && (r.to == *own || parents.contains(&r.to)))
                    || (r.from == *own && r.to == *table)
            })
        };
        let entity = self
            .ontology
            .entities
            .iter()
            .filter(|e| e.table != *own && related(&e.table))
            .filter(|e| names::table(self.schema, &e.table).is_some())
            .filter(|e| e.event_time.is_some())
            .min_by(|a, b| a.table.cmp(&b.table))?;
        let time = format!(
            "date_part('epoch', g.{})",
            quoted(entity.event_time.as_ref()?)
        );
        Some(format!(
            "SELECT s.bucket AS bucket, CAST(count(*) AS bigint) AS n_rows \
             FROM (SELECT {} AS bucket FROM {} AS g WHERE {}) AS s \
             GROUP BY s.bucket ORDER BY s.bucket",
            bucket(&time),
            table_name(&entity.table),
            filter(&time)
        ))
    }

    /// A load audit: a table with expected and loaded row counts per partition.
    fn manifest(
        &self,
        bucket: &dyn Fn(&str) -> String,
        filter: &dyn Fn(&str) -> String,
    ) -> Option<String> {
        let Audit { table, day, .. } = self.audit()?;
        let name = &self.claim.lineage.entity.name;
        let time = format!("date_part('epoch', g.{})", quoted(&day));
        Some(format!(
            "SELECT s.bucket AS bucket, CAST(sum(s.e) AS double precision) AS expected, \
             CAST(sum(s.l) AS double precision) AS loaded \
             FROM (SELECT {} AS bucket, g.\"expected_rows\" AS e, g.\"loaded_rows\" AS l \
             FROM {} AS g WHERE g.\"table_name\" = '{name}' AND {}) AS s \
             GROUP BY s.bucket ORDER BY s.bucket",
            bucket(&time),
            table_name(&table.table),
            filter(&time)
        ))
    }

    fn audit(&self) -> Option<Audit<'a>> {
        let table = self.schema.tables.iter().find(|t| {
            ["expected_rows", "loaded_rows", "table_name"]
                .iter()
                .all(|name| t.columns.iter().any(|c| c.name == *name))
        })?;
        let day = table
            .columns
            .iter()
            .find(|c| is_time(&c.logical_type) && c.name.starts_with("partition"))?;
        // The only text literal. A catalog name with a quote or a backslash is not worth the risk.
        if self.claim.lineage.entity.name.contains(['\'', '\\']) {
            return None;
        }
        let nulls = table
            .columns
            .iter()
            .find(|c| is_numeric(&c.logical_type) && c.name.starts_with("null_"));
        Some(Audit {
            table,
            day: day.name.clone(),
            nulls: nulls.map(|c| c.name.clone()),
        })
    }

    // ------------------------------------------------------------ FB-2 and FB-5

    /// Rows with an exposure and an outcome, or `None` if the lineage names no exposure.
    fn exposed_rows(
        &self,
        outcome: &Column<'a>,
        exposures: &[Column<'a>],
        time: Option<&Column<'a>>,
    ) -> Option<Rows<'a>> {
        let window = self.claim.lineage.window.map(|(a, b)| (a.0, b.0));
        let mut filter = vec![format!("{} IS NOT NULL", self.sql(outcome))];
        let mut needs = vec![outcome.clone()];
        needs.extend(time.cloned());
        let (x1, x2) = if exposures.is_empty() {
            let ((a, b), time) = (window?, time?);
            filter.push(self.between(time, a.saturating_sub(BASELINE_MS), b));
            let inside = self.between(time, a, b);
            (
                format!("CASE WHEN {inside} THEN '=inside' ELSE '=outside' END"),
                "''".to_owned(),
            )
        } else {
            if let (Some((a, b)), Some(time)) = (window, time) {
                filter.push(self.between(time, a, b));
            }
            for exposure in exposures {
                if self.is_single(exposure) {
                    filter.push(format!("{} IS NOT NULL", self.sql(exposure)));
                }
                needs.push(exposure.clone());
            }
            (
                self.level(&exposures[0], 10),
                exposures
                    .get(1)
                    .map_or("''".to_owned(), |c| self.level(c, 10)),
            )
        };
        Some(Rows {
            x1,
            x2,
            y: self.outcome(outcome),
            filter: filter.join(" AND "),
            needs,
            with: String::new(),
            table: String::new(),
            join: String::new(),
        })
    }

    /// FB-2's rows: those that the claim's sealed SQL measures, each with the group that the SQL
    /// gives it, the value it measures and the columns of its entity row (P5-C2a-fix3 #4). If an
    /// inner `GROUP BY` lost a column, the rows are joined to the entity table by its primary key.
    ///
    /// The lineage names the columns of a contrast but not its condition: `kind = 'phone' AND
    /// agent = 'ann'` of one child row is not "a phone call and a call by Ann", and the strongest
    /// of all the conditions the lineage allows is not the one the claim tested. The SQL says
    /// both. `None`, and FB-2 is unresolved, where it cannot be followed: a shape without two
    /// groups, a transform, rows that the guard could not follow back, or rows that lost a column
    /// and have no primary key to be found by.
    fn cohort(&self) -> Option<Rows<'a>> {
        let measurement = &self.claim.measurement;
        if measurement.transform.is_some() || is_volume(self.claim) {
            return None;
        }
        let form = |name: &str| {
            let mut outputs = self.sealed.roles.outputs.iter();
            outputs.find(|output| output.name == name).map(|o| o.form)
        };
        // The value of each row as the claim's statistic takes it, and the rows it takes.
        let (value, kept) = match measurement.shape {
            SampleShape::GroupedMoments => (
                "CAST(m.\"mean\" AS double precision)",
                "m.\"n\" IS NOT NULL AND m.\"mean\" IS NOT NULL",
            ),
            // `n` counts the row, and a row without a value adds nothing to `sum`.
            SampleShape::GroupedCounts if form("successes")? == OutputForm::Count => (
                "CASE WHEN m.\"successes\" IS NULL THEN 0.0 ELSE 1.0 END",
                "m.\"n\" IS NOT NULL",
            ),
            SampleShape::GroupedCounts => (
                "coalesce(CAST(m.\"successes\" AS double precision), 0.0)",
                "m.\"n\" IS NOT NULL",
            ),
            SampleShape::GroupedValues => (
                "CAST(m.\"value\" AS double precision)",
                "m.\"value\" IS NOT NULL",
            ),
            _ => return None,
        };
        let parts = self.sealed.parts.as_ref()?;
        let entity = &self.claim.lineage.entity;
        let rows = parts.measured.iter().find(|rows| rows.table == *entity)?;
        // Names of the `WITH` clause, which a table or a column of that name would shadow.
        let taken = |name: &str| {
            [COHORT, COHORT_GROUP, COHORT_VALUE]
                .iter()
                .any(|own| name.eq_ignore_ascii_case(own))
        };
        let visible = &self.sources[0].table;
        let shadowed = self.schema.tables.iter().any(|t| taken(&t.table.name))
            || visible.columns.iter().any(|c| taken(&c.name));
        if shadowed {
            return None;
        }
        let definitions = definitions(parts, self.schema, None)?;
        let place = |column: &str| rows.columns.iter().position(|kept| kept == column);
        let selected = format!(
            "CAST(m.\"grp\" AS text) AS {COHORT_GROUP}, {value} AS {COHORT_VALUE} FROM ({}) AS m \
             WHERE m.\"grp\" IS NOT NULL AND {kept}",
            rows.sql.get()
        );
        let (x1, y) = (
            format!("'=' || f.{COHORT_GROUP}"),
            format!("f.{COHORT_VALUE}"),
        );
        let filter = format!("f.{COHORT_GROUP} IS NOT NULL AND f.{COHORT_VALUE} IS NOT NULL");
        // Each measured row with every column of its entity row: these rows are `f`, and a key
        // is not needed (TrapBench and file sources declare none). Copies of a row stay copies.
        let every: Option<Vec<String>> = visible
            .columns
            .iter()
            .map(|c| place(&c.name).map(|at| format!("m.unit_key_{at} AS {}", quoted(&c.name))))
            .collect();
        if let Some(columns) = every.filter(|columns| !columns.is_empty()) {
            return Some(Rows {
                x1,
                x2: "''".to_owned(),
                y,
                filter,
                needs: Vec::new(),
                with: format!(
                    "WITH {definitions}, \"{COHORT}\" AS (SELECT {}, {selected}) ",
                    columns.join(", ")
                ),
                table: format!("\"{COHORT}\""),
                join: String::new(),
            });
        }
        // An inner `GROUP BY` lost a column: the rows are found again by the primary key.
        let key = &visible.primary_key;
        if key.is_empty() {
            return None;
        }
        let places = key
            .iter()
            .map(|column| place(column))
            .collect::<Option<Vec<usize>>>()?;
        let keys: Vec<String> = places
            .iter()
            .enumerate()
            .map(|(i, at)| format!("m.unit_key_{at} AS k{i}"))
            .collect();
        let on: Vec<String> = key
            .iter()
            .enumerate()
            .map(|(i, column)| format!("r.k{i} = f.{}", quoted(column)))
            .collect();
        Some(Rows {
            x1: format!("'=' || r.{COHORT_GROUP}"),
            x2: "''".to_owned(),
            y: format!("r.{COHORT_VALUE}"),
            filter: format!("r.{COHORT_GROUP} IS NOT NULL AND r.{COHORT_VALUE} IS NOT NULL"),
            needs: Vec::new(),
            with: format!(
                "WITH {definitions}, \"{COHORT}\" AS (SELECT {}, {selected}) ",
                keys.join(", ")
            ),
            table: String::new(),
            join: format!(" JOIN \"{COHORT}\" AS r ON {}", on.join(" AND ")),
        })
    }

    fn strata(
        &mut self,
        rows: &Rows<'a>,
        outcome: &Column<'a>,
        features: &[Column<'a>],
        time: Option<&Column<'a>>,
        proposals: &[CheckSpec],
    ) {
        const FB: FalsifierKind = FalsifierKind::SimpsonParadox;
        let same =
            |a: &Column<'_>, b: &Column<'_>| a.source == b.source && a.column.name == b.column.name;
        let excluded = |planner: &Self, c: &Column<'a>| {
            let own = planner.sources[c.source].table;
            let (name, levels) = (&c.column.name, c.column.distinct_estimate);
            // What the claim calls its key hides nothing but a real identifier: a column with few
            // levels is a group, and may be the confounder (P2-C1).
            let clusters = c.source == 0
                && planner.claim.lineage.entity_key.contains(name)
                && levels.is_none_or(|levels| levels > MAX_LEVELS);
            features
                .iter()
                .chain([outcome])
                .chain(time)
                .any(|used| same(used, c))
                || planner.tagged(c, "determined_after_exposure")
                || names::is_own_key(name, own, planner.schema, planner.ontology)
                || clusters
        };
        // Proposals first, so that the limit never drops them.
        let mut candidates: Vec<Column<'a>> = Vec::new();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for proposal in proposals.iter().filter(|p| p.falsifier == FB) {
            let found: Vec<Column<'a>> = proposal
                .strata
                .iter()
                .filter_map(|name| self.proposed(name))
                .filter(|c| !excluded(self, c))
                .collect();
            if found.len() != proposal.strata.len() || found.len() > 2 {
                continue;
            }
            let mut positions = Vec::new();
            for column in found {
                let known = candidates.iter().position(|c| same(c, &column));
                positions.push(known.unwrap_or(candidates.len()));
                if known.is_none() {
                    candidates.push(column);
                }
            }
            if let [a, b] = positions[..]
                && a != b
            {
                pairs.push((a.min(b), a.max(b)));
            }
        }
        // Rows of a child table may be a consequence of the exposure or of the outcome, and nothing
        // says which. Only a Skeptic may ask for them.
        let parents = self.sources.iter().enumerate();
        for (source, joined) in parents.filter(|(_, s)| s.reach == Reach::One) {
            for column in &joined.table.columns {
                let column = Column::new(source, column);
                if is_stratum(column.column)
                    && !excluded(self, &column)
                    && !candidates.iter().any(|c| same(c, &column))
                {
                    candidates.push(column);
                }
            }
        }
        candidates.truncate(MAX_STRATA);
        for a in 0..candidates.len().min(PAIR_STRATA) {
            for b in a + 1..candidates.len().min(PAIR_STRATA) {
                if !pairs.contains(&(a, b)) {
                    pairs.push((a, b));
                }
            }
        }
        let base = self.base(rows);
        self.add(FB, "fb2.base", &base);
        let grouped = |planner: &Self, columns: &[&Column<'a>]| {
            let z: Vec<String> = columns.iter().map(|c| planner.level(c, 5)).collect();
            format!(
                "{}SELECT s.x1 AS x1, s.x2 AS x2, s.z AS z, CAST(count(*) AS bigint) AS n, \
                 CAST(sum(s.y) AS double precision) AS sum_y, \
                 CAST(sum(s.y * s.y) AS double precision) AS sum_y2 \
                 FROM (SELECT {} AS x1, {} AS x2, {} AS y, {} AS z FROM {} WHERE {}) AS s \
                 GROUP BY s.x1, s.x2, s.z ORDER BY s.x1, s.x2, s.z",
                rows.with,
                rows.x1,
                rows.x2,
                rows.y,
                z.join(" || '|' || "),
                planner.rows_from(rows, columns),
                rows.filter
            )
        };
        let label = |planner: &Self, c: &Column<'_>| {
            format!(
                "{}.{}",
                planner.sources[c.source].table.table.name, c.column.name
            )
        };
        for (i, column) in candidates.iter().enumerate() {
            let sql = grouped(self, &[column]);
            let key = format!("fb2.z.{i:02}:{}", label(self, column));
            self.add(FB, key, &sql);
        }
        for (a, b) in pairs {
            let (x, y) = (&candidates[a], &candidates[b]);
            let sql = grouped(self, &[x, y]);
            let key = format!(
                "fb2.pair.{a:02}.{b:02}:{},{}",
                label(self, x),
                label(self, y)
            );
            self.add(FB, key, &sql);
        }
    }

    fn entity_key(&self) -> Option<String> {
        let keys = &self.claim.lineage.entity_key;
        let keys = if keys.is_empty() {
            &self.sources[0].table.primary_key
        } else {
            keys
        };
        row_key(keys)
    }

    /// Totals per exposure level, and the unweighted mean of entity means next to them. `cohort`
    /// says that the levels are the claim's own groups ([`Planner::cohort`]).
    fn base(&self, rows: &Rows<'_>) -> String {
        let key = self.entity_key().unwrap_or_else(|| "0".to_owned());
        format!(
            "{}SELECT e.x1 AS x1, e.x2 AS x2, CAST(sum(e.n) AS bigint) AS n, \
             CAST({} AS bigint) AS cohort, \
             CAST(sum(e.s) AS double precision) AS sum_y, \
             CAST(sum(e.q) AS double precision) AS sum_y2, CAST(count(*) AS bigint) AS entities, \
             CAST(sum(e.s / e.n) AS double precision) AS sum_rate, \
             CAST(sum(e.s / e.n * e.s / e.n) AS double precision) AS sum_rate2 \
             FROM (SELECT s.x1 AS x1, s.x2 AS x2, s.k AS k, count(*) AS n, sum(s.y) AS s, \
             sum(s.y * s.y) AS q \
             FROM (SELECT {} AS x1, {} AS x2, {} AS y, {key} AS k FROM {} WHERE {}) AS s \
             GROUP BY s.x1, s.x2, s.k) AS e \
             GROUP BY e.x1, e.x2 ORDER BY e.x1, e.x2",
            rows.with,
            u8::from(!rows.with.is_empty()),
            rows.x1,
            rows.x2,
            rows.y,
            self.rows_from(rows, &[]),
            rows.filter
        )
    }

    /// FB-5: totals with the most influential 1% of entities kept apart.
    fn entities(&mut self, rows: &Rows<'_>) {
        let Some(key) = self.entity_key() else {
            return;
        };
        let sql = format!(
            "{}SELECT r.x1 AS x1, r.x2 AS x2, CASE WHEN r.place <= ceil(0.01 * r.entities) THEN 1 \
             ELSE 0 END AS is_top, CAST(count(*) AS bigint) AS entities, \
             CAST(sum(r.n) AS bigint) AS n, CAST(sum(r.s) AS double precision) AS sum_y, \
             CAST(sum(r.q) AS double precision) AS sum_y2 \
             FROM (SELECT i.x1 AS x1, i.x2 AS x2, i.n AS n, i.s AS s, i.q AS q, \
             row_number() OVER (ORDER BY abs(i.s - i.n * i.m) DESC, i.k, i.x1, i.x2) AS place, \
             count(*) OVER () AS entities \
             FROM (SELECT e.x1 AS x1, e.x2 AS x2, e.k AS k, e.n AS n, e.s AS s, e.q AS q, \
             sum(e.s) OVER (PARTITION BY e.x1, e.x2) / sum(e.n) OVER (PARTITION BY e.x1, e.x2) AS m \
             FROM (SELECT s.x1 AS x1, s.x2 AS x2, s.k AS k, count(*) AS n, sum(s.y) AS s, \
             sum(s.y * s.y) AS q \
             FROM (SELECT {} AS x1, {} AS x2, {} AS y, {key} AS k FROM {} WHERE {}) AS s \
             GROUP BY s.x1, s.x2, s.k) AS e) AS i) AS r \
             GROUP BY r.x1, r.x2, CASE WHEN r.place <= ceil(0.01 * r.entities) THEN 1 ELSE 0 END \
             ORDER BY r.x1, r.x2, is_top",
            rows.with,
            rows.x1,
            rows.x2,
            rows.y,
            self.rows_from(rows, &[]),
            rows.filter
        );
        self.add(FalsifierKind::Fragility, "fb5.entities", &sql);
    }

    // ------------------------------------------------------------ FB-3

    fn leakage(
        &mut self,
        outcome: &Column<'a>,
        features: &[Column<'a>],
        time: Option<&Column<'a>>,
    ) {
        const FB: FalsifierKind = FalsifierKind::Leakage;
        let y = self.outcome(outcome);
        self.copies(time);
        for (i, feature) in features.iter().enumerate() {
            let schema_time = self.child_time(feature);
            let name = format!("{i:02}:{}", feature.column.name);
            let x = self.sql(feature);
            let from = self.from(&[outcome, feature]);
            let known = format!("{} IS NOT NULL", self.sql(outcome));
            self.add(
                FB,
                format!("fb3.null.{name}"),
                &format!(
                    "SELECT CAST(count(*) AS bigint) AS n, CAST(sum(s.y) AS double precision) AS sum_y, \
                     CAST(sum(s.y * s.y) AS double precision) AS sum_y2, \
                     CAST(sum(s.missing) AS double precision) AS n_null, \
                     CAST(sum(s.missing * s.y) AS double precision) AS sum_y_null \
                     FROM (SELECT {y} AS y, CASE WHEN {x} IS NULL THEN 1.0 ELSE 0.0 END AS missing \
                     FROM {from} WHERE {known}) AS s"
                ),
            );
            if let Some(time) = time {
                self.availability(&name, feature, time);
                self.late_children(schema_time.as_deref(), &name, feature, time);
            }
            self.snapshot(&name, feature);
            self.fit(&name, outcome, feature);
            let keys = &self.sources[feature.source].table.primary_key;
            if self.is_single(feature) && is_identifier(feature.column, keys) {
                self.add(
                    FB,
                    format!("fb3.identity.{name}"),
                    &format!(
                        "SELECT CAST(count({x}) AS bigint) AS n, CAST(count(DISTINCT {x}) AS bigint) AS n_distinct \
                         FROM {from} WHERE {known}"
                    ),
                );
            }
            if self.tagged(feature, "confirmed_legitimate") {
                continue;
            }
            if self.ordered(feature) {
                // Midranks, so that ties count one half.
                self.add(
                    FB,
                    format!("fb3.power.{name}"),
                    &format!(
                        "SELECT CAST(count(*) AS bigint) AS n, CAST(sum(s.y) AS double precision) AS sum_y, \
                         CAST(sum(s.y * s.y) AS double precision) AS sum_y2, \
                         CAST(sum(s.y * s.rx) AS double precision) AS rank_sum, \
                         CAST(corr(s.rx, s.ry) AS double precision) AS rho, \
                         CAST(corr(s.x, s.y) AS double precision) AS r \
                         FROM (SELECT t.x AS x, t.y AS y, \
                         rank() OVER (ORDER BY t.x) + (count(*) OVER (PARTITION BY t.x) - 1) / 2.0 AS rx, \
                         rank() OVER (ORDER BY t.y) + (count(*) OVER (PARTITION BY t.y) - 1) / 2.0 AS ry \
                         FROM (SELECT CAST({x} AS double precision) AS x, {y} AS y FROM {from} \
                         WHERE {known} AND {x} IS NOT NULL) AS t) AS s"
                    ),
                );
            } else if self.level_count(feature) <= 5_000 {
                self.add(
                    FB,
                    format!("fb3.levels.{name}"),
                    &format!(
                        "SELECT s.x AS x, CAST(count(*) AS bigint) AS n, \
                         CAST(sum(s.y) AS double precision) AS sum_y, \
                         CAST(sum(s.y * s.y) AS double precision) AS sum_y2 \
                         FROM (SELECT CAST({x} AS text) AS x, {y} AS y FROM {from} \
                         WHERE {known} AND {x} IS NOT NULL) AS s GROUP BY s.x ORDER BY s.x"
                    ),
                );
            }
        }
        self.linear(outcome, features);
        self.overlap();
    }

    /// When a child row happened, as a column name.
    fn child_time(&self, feature: &Column<'_>) -> Option<String> {
        if !self.is_child(feature) {
            return None;
        }
        let table = &self.sources[feature.source].table.table;
        let entity = self.ontology.entities.iter().find(|e| e.table == *table)?;
        entity.event_time.clone()
    }

    /// Children that happened after a row they belong to, like a coupon that was sent because of
    /// a refund. A claim may already leave them out, so it is measured again without them.
    ///
    /// Availability is a matter of each row and its own time. Rows of the entity table may share
    /// a key, like the orders of one customer: a coupon of day 5 is late for the order of day 1
    /// and known to the order of day 10. What a row knows depends only on its key and its time:
    /// the children of that key at or before it (P5-C2a-fix4 #5). Two times of a key know the
    /// same children exactly when the same number of distinct child times lie at or before
    /// them, so the times of a key fall into states, counted once per key and time, however many
    /// rows share them. The claim is measured once per state, the `j`-th of every key together,
    /// each row of the entity table in the part of its own key and time, with the children that
    /// state knew. The parts are added up, and every row sees exactly its own children. A key
    /// with more than [`FACT_PARTS`] states cannot be measured that way, and `inexact` says so.
    ///
    /// A row without a time is not known to be late for any child, and keeps all of them, in a
    /// state of its own. A row whose key is missing has no children and is measured in part 1.
    /// The states are one grouped query over the two tables, with no row numbers, so a part reads
    /// its tables at most two subqueries deep.
    fn late_children(
        &mut self,
        when: Option<&str>,
        name: &str,
        feature: &Column<'a>,
        time: &Column<'a>,
    ) {
        const FB: FalsifierKind = FalsifierKind::Leakage;
        let source = &self.sources[feature.source];
        let (Some(when), Reach::Many { foreign, own }, 0) = (when, &source.reach, time.source)
        else {
            return;
        };
        let (foreign, own) = (foreign.clone(), own.clone());
        let (child, entity) = (source.table, self.sources[0].table);
        // The key of the entity table, and the same key named `k0`, `k1`, ... in the states.
        let own_keys: Vec<String> = own.iter().map(|key| format!("f.{}", quoted(key))).collect();
        let own_named: Vec<String> = own
            .iter()
            .enumerate()
            .map(|(i, key)| format!("f.{} AS k{i}", quoted(key)))
            .collect();
        let state_keys: Vec<String> = (0..own.len()).map(|i| format!("p.k{i}")).collect();
        let state_named: Vec<String> = (0..own.len()).map(|i| format!("p.k{i} AS k{i}")).collect();
        // A child and the row it belongs to, a row and its state, a child and the state of its key.
        let child_row: Vec<String> = foreign
            .iter()
            .zip(&own)
            .map(|(fk, key)| format!("g.{} = f.{}", quoted(fk), quoted(key)))
            .collect();
        let state_row: Vec<String> = own
            .iter()
            .enumerate()
            .map(|(i, key)| format!("p.k{i} = f.{}", quoted(key)))
            .collect();
        let state_child: Vec<String> = foreign
            .iter()
            .enumerate()
            .map(|(i, fk)| format!("o.k{i} = g.{}", quoted(fk)))
            .collect();
        let t = self.seconds(time);
        let when = format!("date_part('epoch', g.{})", quoted(when));
        // One row per key and time of the entity table: its state, the rank of the children it
        // knew among those of its key, a time without a value in a state of its own.
        let rank = format!(
            "dense_rank() OVER (PARTITION BY {} ORDER BY count(DISTINCT {when}), \
             CASE WHEN {t} IS NULL THEN 1 ELSE 0 END)",
            own_keys.join(", ")
        );
        let states = format!(
            "SELECT {}, {t} AS \"{FACT_TIME}\", {rank} AS \"{FACT_STATE}\", \
             least({rank}, {FACT_PARTS}) AS \"{FACT_PART}\" FROM {} AS f LEFT JOIN {} AS g \
             ON {} AND ({when} <= {t} OR {t} IS NULL) GROUP BY {}, {t}",
            own_named.join(", "),
            table_name(&entity.table),
            table_name(&child.table),
            child_row.join(" AND "),
            own_keys.join(", "),
        );
        // Pairs of a row and a child with its key, and whether a key has too many states.
        let counts = format!(
            "SELECT a.n AS n, a.late AS late, b.inexact AS inexact FROM (SELECT \
             CAST(count(*) AS bigint) AS n, \
             CAST(sum(CASE WHEN {when} > {t} THEN 1 ELSE 0 END) AS bigint) AS late \
             FROM {} AS g JOIN {} AS f ON {} WHERE {t} IS NOT NULL AND g.{} IS NOT NULL) AS a \
             JOIN (SELECT CAST(coalesce(max(CASE WHEN s.\"{FACT_STATE}\" > {FACT_PARTS} THEN 1 \
             ELSE 0 END), 0) AS bigint) AS inexact FROM ({states}) AS s) AS b ON 1 = 1",
            table_name(&child.table),
            table_name(&entity.table),
            child_row.join(" AND "),
            quoted(&feature.column.name)
        );
        self.add(FB, format!("fb3.children.{name}"), &counts);
        let parts: Vec<Vec<(&TableRef, String)>> = (1..=FACT_PARTS)
            .map(|part| {
                // Every row in the part of its key and time; a row without a key in part 1.
                let facts = format!(
                    "SELECT {} FROM {} AS f LEFT JOIN ({states}) AS p ON {} AND ({t} = \
                     p.\"{FACT_TIME}\" OR ({t} IS NULL AND p.\"{FACT_TIME}\" IS NULL)) \
                     WHERE coalesce(p.\"{FACT_PART}\", 1) = {part}",
                    all_columns(entity, "f"),
                    table_name(&entity.table),
                    state_row.join(" AND "),
                );
                // The children that this state knew: those at or before its times. The times of
                // one state know the same ones, so the earliest says which.
                let known = format!(
                    "SELECT {} FROM {} AS g LEFT JOIN (SELECT {}, min(p.\"{FACT_TIME}\") AS a \
                     FROM ({states}) AS p WHERE p.\"{FACT_PART}\" = {part} GROUP BY {}) AS o \
                     ON {} WHERE o.a IS NULL OR {when} <= o.a",
                    all_columns(child, "g"),
                    table_name(&child.table),
                    state_named.join(", "),
                    state_keys.join(", "),
                    state_child.join(" AND "),
                );
                vec![(&entity.table, facts), (&child.table, known)]
            })
            .collect();
        let (Some(raw), Some(sql)) = (self.remeasured(None), self.measured_in_parts(&parts)) else {
            return;
        };
        self.add(FB, format!("fb3.claim.known.{name}"), &sql);
        self.add(FB, "fb3.claim.raw", &raw);
    }

    /// D-5: a column of a joined table that holds the latest state of something, with nothing that
    /// says since when. It may have been written because of the outcome.
    fn snapshot(&mut self, name: &str, feature: &Column<'a>) {
        let source = &self.sources[feature.source];
        let own = &feature.column.name;
        let stamped = source.table.columns.iter().any(|c| {
            let names = ["available_at", "updated_at"];
            let known = names
                .iter()
                .any(|n| c.name == *n || c.name == format!("{own}_{n}"));
            known && is_time(&c.logical_type)
        });
        if feature.source == 0
            || !self.is_single(feature)
            || stamped
            || !is_state(own)
            || self.tagged(feature, "confirmed_legitimate")
        {
            return;
        }
        let sql = format!(
            "SELECT CAST(count({0}) AS bigint) AS n FROM {1}",
            self.sql(feature),
            self.from(&[feature])
        );
        self.add(FalsifierKind::Leakage, format!("fb3.snapshot.{name}"), &sql);
    }

    /// How well a number that belongs to a group, like the rating of a store, fits the mean
    /// outcome of that group. A number that was computed from the same outcomes fits better than
    /// chance allows.
    fn fit(&mut self, name: &str, outcome: &Column<'a>, feature: &Column<'a>) {
        let source = &self.sources[feature.source];
        let groups = feature.source != 0 && self.is_single(feature) && outcome.source == 0;
        if !groups || !is_ordered(feature.column) || self.tagged(feature, "confirmed_legitimate") {
            return;
        }
        let keys: Vec<String> = source
            .key
            .iter()
            .map(|key| format!("{}.{}", source.alias, quoted(key)))
            .collect();
        let (x, y) = (self.sql(feature), self.outcome(outcome));
        let sql = format!(
            "SELECT CAST(count(*) AS bigint) AS n_groups, CAST(sum(g.n) AS bigint) AS n, \
             CAST(sum(g.s) AS double precision) AS sum_y, \
             CAST(sum(g.q) AS double precision) AS sum_y2, \
             CAST(sum(g.s * g.s / g.n) AS double precision) AS between_y, \
             CAST(sum(g.n * g.x) AS double precision) AS sum_x, \
             CAST(sum(g.n * g.x * g.x) AS double precision) AS sum_x2, \
             CAST(sum(g.s * g.x) AS double precision) AS sum_xy \
             FROM (SELECT CAST(count(*) AS double precision) AS n, sum(r.y) AS s, \
             sum(r.y * r.y) AS q, max(r.x) AS x \
             FROM (SELECT {}, {y} AS y, CAST({x} AS double precision) AS x FROM {} \
             WHERE {} IS NOT NULL AND {x} IS NOT NULL) AS r GROUP BY {}) AS g",
            keys.iter()
                .enumerate()
                .map(|(i, key)| format!("{key} AS k{i}"))
                .collect::<Vec<_>>()
                .join(", "),
            self.from(&[outcome, feature]),
            self.sql(outcome),
            (0..keys.len())
                .map(|i| format!("r.k{i}"))
                .collect::<Vec<_>>()
                .join(", "),
        );
        self.add(FalsifierKind::Leakage, format!("fb3.fit.{name}"), &sql);
    }

    /// The claim with one row out of each group of near-copies: rows of different entities that
    /// agree in every label, on the same day, and whose entities agree in every label and in the
    /// day of every date as well. Two people can order the same thing on the same day. They do not
    /// also sign up on the same day, at the same place and with the same plan, over and over.
    fn copies(&mut self, time: Option<&Column<'a>>) {
        const FB: FalsifierKind = FalsifierKind::Leakage;
        let keys = &self.claim.lineage.entity_key;
        let Some(time) = time.filter(|time| time.source == 0) else {
            return;
        };
        let owner = self.sources.iter().enumerate().find(|(_, s)| {
            s.reach == Reach::One
                && s.joins.len() == 1
                && self.ontology.relations.iter().any(|r| {
                    r.from == self.claim.lineage.entity
                        && r.to == s.table.table
                        && r.from_columns == *keys
                })
        });
        let (Some((owner, _)), Some(order)) = (owner, row_key(&identity(self.sources[0].table)))
        else {
            return;
        };
        let mut same = vec![day_of(&self.sql(time))];
        let mut dated = false;
        for source in [0, owner] {
            let table = self.sources[source].table;
            let names = identity(table);
            for column in &table.columns {
                let column = Column::new(source, column);
                let name = &column.column.name;
                if names.contains(name) || (source == 0 && keys.contains(name)) {
                    continue;
                }
                if is_time(&column.column.logical_type) {
                    if source != 0 {
                        dated = true;
                        same.push(day_of(&self.sql(&column)));
                    }
                } else if !matches!(column.column.logical_type, LogicalType::Float)
                    && (!is_ordered(column.column) || name.ends_with("_id"))
                {
                    same.push(self.sql(&column));
                }
            }
        }
        // Labels alone repeat by chance.
        if !dated || same.len() < 6 {
            return;
        }
        let entity = self.sources[0].table;
        let any = Column::new(owner, &self.sources[owner].table.columns[0]);
        let body = format!(
            "SELECT {} FROM (SELECT {}, row_number() OVER (PARTITION BY {} ORDER BY {order}) \
             AS place_of_copy FROM {}) AS f WHERE f.place_of_copy = 1",
            all_columns(entity, "f"),
            all_columns(entity, "f"),
            same.join(", "),
            self.from(&[&any])
        );
        let table = entity.table.clone();
        self.repair(FB, "single", &table, &body);
    }

    /// Compares when a feature was known with when the row happened.
    fn availability(&mut self, name: &str, feature: &Column<'a>, time: &Column<'a>) {
        const FB: FalsifierKind = FalsifierKind::Leakage;
        if !self.is_single(feature) {
            return;
        }
        let table = self.sources[feature.source].table;
        let stamp = |names: [String; 2]| {
            names.iter().find_map(|name| {
                table
                    .columns
                    .iter()
                    .find(|c| c.name == *name && is_time(&c.logical_type))
            })
        };
        let own = &feature.column.name;
        let available = stamp([format!("{own}_available_at"), "available_at".to_owned()])
            .or_else(|| stamp([format!("{own}_updated_at"), "updated_at".to_owned()]));
        let window_end = stamp([format!("{own}_window_end"), "window_end".to_owned()]);
        let t = self.seconds(time);
        for (check, stamp) in [("time", available), ("window", window_end)] {
            let Some(column) = stamp else {
                continue;
            };
            let stamp = Column::new(feature.source, column);
            let sql = format!(
                "SELECT CAST(count(*) AS bigint) AS n, \
                 CAST(sum(CASE WHEN {} > {t} THEN 1 ELSE 0 END) AS bigint) AS late \
                 FROM {} WHERE {t} IS NOT NULL AND {} IS NOT NULL",
                self.seconds(&stamp),
                self.from(&[&stamp, time]),
                self.sql(feature),
            );
            self.add(FB, format!("fb3.{check}.{name}"), &sql);
        }
    }

    /// Correlations between the outcome (0) and the numeric features (1..), for an exact linear fit.
    fn linear(&mut self, outcome: &Column<'a>, features: &[Column<'a>]) {
        let numeric: Vec<&Column<'a>> = features
            .iter()
            // A set of levels is a number only in its encoding.
            .filter(|c| self.is_single(c) || self.ordered(c))
            .filter(|c| is_numeric(&c.column.logical_type))
            .take(6)
            .collect();
        if numeric.is_empty() {
            return;
        }
        let mut needs = vec![outcome];
        needs.extend(&numeric);
        let known: Vec<String> = needs
            .iter()
            .map(|c| format!("{} IS NOT NULL", self.sql(c)))
            .collect();
        let mut inner = vec![format!("{} AS v0", self.outcome(outcome))];
        let mut outer = Vec::new();
        for (j, column) in numeric.iter().enumerate() {
            let j = j + 1;
            inner.push(format!(
                "CAST({} AS double precision) AS v{j}",
                self.sql(column)
            ));
            outer
                .extend((0..j).map(|i| {
                    format!("CAST(corr(s.v{i}, s.v{j}) AS double precision) AS c{i}_{j}")
                }));
        }
        let sql = format!(
            "SELECT CAST(count(*) AS bigint) AS n, CAST(sum(s.v0) AS double precision) AS sum_y, \
             CAST(sum(s.v0 * s.v0) AS double precision) AS sum_y2, {} \
             FROM (SELECT {} FROM {} WHERE {}) AS s",
            outer.join(", "),
            inner.join(", "),
            self.from(&needs),
            known.join(" AND ")
        );
        self.add(
            FalsifierKind::Leakage,
            format!("fb3.linear.{}", numeric.len()),
            &sql,
        );
    }

    /// Entities on both sides of a split column, if the table has one.
    fn overlap(&mut self) {
        let split = self.sources[0]
            .table
            .columns
            .iter()
            .find(|c| ["split", "fold", "data_split", "is_train"].contains(&c.name.as_str()));
        let key = &self.claim.lineage.entity_key;
        let (Some(split), Some(key)) = (split, row_key(key)) else {
            return;
        };
        let sql = format!(
            "SELECT CAST(count(*) AS bigint) AS n, \
             CAST(sum(CASE WHEN s.sides > 1 THEN 1 ELSE 0 END) AS bigint) AS shared \
             FROM (SELECT {key} AS k, count(DISTINCT f.{}) AS sides FROM {} GROUP BY {key}) AS s",
            quoted(&split.name),
            self.from(&[])
        );
        self.add(FalsifierKind::Leakage, "fb3.overlap", &sql);
    }
}

/// A load audit, one row per source table and partition.
struct Audit<'a> {
    table: &'a VisibleTable,
    day: String,
    /// Outcomes that were null at the source.
    nulls: Option<String>,
}

struct Rows<'a> {
    x1: String,
    x2: String,
    y: String,
    filter: String,
    needs: Vec<Column<'a>>,
    /// A `WITH` clause that the query starts with, or nothing.
    with: String,
    /// What `f` is, if not the entity table: a relation of the `WITH` clause with its columns.
    table: String,
    /// A join to `f` that comes before all others, or nothing.
    join: String,
}

/// Visible columns of a table, as `alias."name"` and with their own names.
fn all_columns(table: &VisibleTable, alias: &str) -> String {
    let columns: Vec<String> = table
        .columns
        .iter()
        .map(|c| format!("{alias}.{0} AS {0}", quoted(&c.name)))
        .collect();
    columns.join(", ")
}

/// The body of a `WITH` clause that defines the names of [`QueryParts`]: each table as it is, or
/// `repaired`. `None` if a table is not visible or not read, or if the name of a table could be
/// taken for one of those names.
fn definitions(
    parts: &QueryParts,
    schema: &VisibleSchema,
    repaired: Option<(&TableRef, &str)>,
) -> Option<String> {
    let repaired: Vec<(&TableRef, &str)> = repaired.into_iter().collect();
    definitions_with(parts, schema, &repaired)
}

/// [`definitions`] with any number of repaired tables.
fn definitions_with(
    parts: &QueryParts,
    schema: &VisibleSchema,
    repaired: &[(&TableRef, &str)],
) -> Option<String> {
    if repaired
        .iter()
        .any(|(table, _)| !parts.tables.contains(table))
    {
        return None;
    }
    let mut definitions = Vec::with_capacity(parts.tables.len());
    for (i, reference) in parts.tables.iter().enumerate() {
        let shadowed = reference.schema.is_none()
            && (reference.name.strip_prefix(['b', 'B']))
                .is_some_and(|rest| rest.bytes().all(|byte| byte.is_ascii_digit()));
        if shadowed {
            return None;
        }
        let table = names::table(schema, reference)?;
        let body = match repaired.iter().find(|(table, _)| *table == reference) {
            Some((_, body)) => (*body).to_owned(),
            None => format!(
                "SELECT {} FROM {} AS f",
                all_columns(table, "f"),
                table_name(reference)
            ),
        };
        definitions.push(format!("\"b{i}\" AS ({body})"));
    }
    Some(definitions.join(", "))
}

/// Key of the times of [`Planner::blocks`].
pub(super) const BLOCKS_KEY: &str = "fb1.blocks";

/// Key of the scale of the outcome against a reference in its unit ([`Planner::referenced`]).
pub(super) const REFERENCE_KEY: &str = "fb1.scale.reference";

/// Units that a column name may end in, after its last `_`: `amount_cents`, `latency_ms`.
const UNITS: [&str; 34] = [
    "cents", "pence", "usd", "eur", "gbp", "jpy", "inr", "cny", "chf", "cad", "aud", "dollars",
    "euros", "ms", "seconds", "secs", "minutes", "mins", "hours", "hrs", "bytes", "kb", "mb", "gb",
    "kib", "mib", "gib", "grams", "kg", "lbs", "km", "miles", "liters", "kwh",
];

/// The unit that a column's name declares.
fn unit_of(name: &str) -> Option<&'static str> {
    let (_, last) = name.rsplit_once('_')?;
    let last = last.to_ascii_lowercase();
    UNITS.iter().find(|unit| **unit == last).copied()
}

/// Key of the counts of [`Planner::domain`].
pub(super) const DOMAIN_KEY: &str = "fb1.domain";

/// Key of the rows and distinct entities of [`independence`].
pub(crate) const INDEPENDENCE_KEY: &str = "fb1.independence";

/// ST-21 (`05` section 2.9, P2-H3): the rows that the claim's own SQL measures, after its
/// filters, joins, inner aggregation and missing values, and the distinct entities among them by
/// the entity key of the ontology.
///
/// | Column | What it holds |
/// | :--- | :--- |
/// | `n` | Rows with a label and a value |
/// | `entities` | Their distinct keys. All rows without a key count as one entity |
/// | `crowded` | The largest number of rows per entity in one group |
/// | `claimed` | The sum of the `n` that the claim reports |
/// | `other` | Successes that are not 0 or 1 |
///
/// `None` if there is nothing to compare: no key and no `n`.
pub(crate) fn independence(
    claim: &Claim,
    sealed: &QueryFingerprint,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
) -> Result<Option<EvidenceQuery>, VerifyError> {
    let lost = || VerifyError::ClaimRoles {
        reason: "the rows that the SQL measures cannot be followed back to the claim's table"
            .to_owned(),
    };
    let entity = &claim.lineage.entity;
    let parts = sealed.parts.as_ref().ok_or_else(lost)?;
    let mut measured = parts.measured.iter();
    let rows = measured
        .find(|rows| rows.table == *entity)
        .ok_or_else(lost)?;
    let volume = is_volume(claim);
    let shape = claim.measurement.shape;
    // A key that an inner aggregation lost is one that every row of the table has for itself
    // (the role check refuses any other), so there is one entity per row.
    let key = names::unit_key(entity, schema, ontology).and_then(|key| {
        let places: Option<Vec<String>> = key
            .iter()
            .map(|column| {
                let at = rows.columns.iter().position(|kept| kept == column)?;
                Some(format!("m.unit_key_{at}"))
            })
            .collect();
        composite(&places?)
    });
    // A row count has no value that could be missing, and its `n` counts buckets.
    let (present, label, counted): (&[&str], &str, bool) = match shape {
        SampleShape::GroupedMoments if volume => (&["grp"], "grp", false),
        SampleShape::GroupedMoments => (&["grp", "n", "mean"], "grp", true),
        SampleShape::GroupedCounts => (&["grp", "n"], "grp", true),
        SampleShape::Contingency => (&["row_label", "col_label"], "row_label", true),
        SampleShape::GroupedValues => (&["grp", "value"], "grp", false),
        SampleShape::Pairs => (&["x", "y"], "", false),
        SampleShape::Design => (&["y"], "", false),
        // The ticket drops a row without its block, as one without an outcome or a prediction.
        SampleShape::PairedLosses => (&["block", "outcome", "prediction"], "block", false),
    };
    if key.is_none() && !counted {
        return Ok(None);
    }
    // P5-C2a-fix3 #3: the test sees complete cases only. A regression drops every row with a
    // missing regressor, so they are counted here neither as rows nor as entities: twenty
    // patients with ten complete rows each are not independent because a thousand others have a
    // row without `x1`.
    let regressors: Vec<&str> = match shape {
        SampleShape::Design => sealed
            .roles
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .filter(|name| *name != "y")
            .collect(),
        _ => Vec::new(),
    };
    let summed = shape == SampleShape::GroupedCounts
        && sealed
            .roles
            .outputs
            .iter()
            .any(|output| output.name == "successes" && output.form == OutputForm::Sum);
    let mut filter: Vec<String> = present
        .iter()
        .chain(&regressors)
        .map(|column| format!("m.{} IS NOT NULL", quoted(column)))
        .collect();
    if summed {
        filter.push("m.\"successes\" IS NOT NULL".to_owned());
    }
    let label = match label {
        "" => "0".to_owned(),
        label => format!("m.{}", quoted(label)),
    };
    let other = if summed {
        "CASE WHEN m.\"successes\" = 0 OR m.\"successes\" = 1 THEN 0 ELSE 1 END"
    } else {
        "0"
    };
    let entities = |alias: &str| {
        if key.is_some() {
            format!(
                "count(DISTINCT {alias}.k) + coalesce(max(CASE WHEN {alias}.k IS NULL THEN 1 \
                 ELSE 0 END), 0)"
            )
        } else {
            "count(*)".to_owned()
        }
    };
    let claimed = if counted {
        format!(
            "SELECT CAST(coalesce(sum(c.\"n\"), 0) AS bigint) AS n FROM ({}) AS c WHERE {}",
            parts.body.get(),
            match shape {
                SampleShape::Contingency =>
                    "c.\"row_label\" IS NOT NULL AND c.\"col_label\" IS NOT NULL",
                _ => "c.\"grp\" IS NOT NULL",
            }
        )
    } else {
        "SELECT CAST(0 AS bigint) AS n".to_owned()
    };
    let sql = format!(
        "WITH {}, \"units\" AS (SELECT {} AS k, {label} AS g, {other} AS o FROM ({}) AS m \
         WHERE {}) \
         SELECT a.n AS n, a.entities AS entities, b.crowded AS crowded, c.n AS claimed, \
         a.other AS other \
         FROM (SELECT CAST(count(*) AS bigint) AS n, CAST({} AS bigint) AS entities, \
         CAST(coalesce(sum(u.o), 0) AS bigint) AS other FROM \"units\" AS u) AS a \
         JOIN (SELECT coalesce(max(CAST(w.n AS double precision) / w.entities), 0.0) AS crowded \
         FROM (SELECT count(*) AS n, {} AS entities FROM \"units\" AS u GROUP BY u.g) AS w) AS b \
         ON 1 = 1 JOIN ({claimed}) AS c ON 1 = 1",
        definitions(parts, schema, None).ok_or_else(lost)?,
        key.as_deref().unwrap_or("0"),
        rows.sql.get(),
        filter.join(" AND "),
        entities("u"),
        entities("u"),
    );
    Ok(Some(EvidenceQuery {
        key: INDEPENDENCE_KEY.to_owned(),
        falsifier: FalsifierKind::EtlOutage,
        sql: Redacted::text(&Template, &sql),
    }))
}

/// One text value for the key of a row `f`.
fn row_key(keys: &[String]) -> Option<String> {
    let columns: Vec<String> = keys
        .iter()
        .map(|key| format!("f.{}", quoted(key)))
        .collect();
    composite(&columns)
}

/// One text value for several, null if one of them is. Each part has its length in front, because
/// with a separator alone `(a|b, c)` and `(a, b|c)` are the same text.
fn composite(columns: &[String]) -> Option<String> {
    let text = |column: &String| format!("CAST({column} AS text)");
    match columns {
        [] => None,
        [one] => Some(text(one)),
        several => {
            let parts: Vec<String> = several
                .iter()
                .map(text)
                .map(|part| format!("CAST(char_length({part}) AS text) || ':' || {part}"))
                .collect();
            Some(parts.join(" || "))
        }
    }
}

/// Columns that name a row: the declared key, or the one that would be unique if no row had been
/// loaded twice. Values of an identifier repeat for other reasons too, so four out of five rows
/// must have their own.
fn identity(table: &VisibleTable) -> Vec<String> {
    if !table.primary_key.is_empty() {
        return table.primary_key.clone();
    }
    let distinct = |c: &&VisibleColumn| c.distinct_estimate.unwrap_or(0);
    let named = |c: &&VisibleColumn| c.name == "id" || c.name.ends_with("_id");
    table
        .columns
        .iter()
        .filter(|c| named(c) && distinct(c).saturating_mul(5) >= table.discovery_rows * 4)
        .filter(|c| distinct(c) > 0)
        // The first of equals.
        .rev()
        .max_by_key(distinct)
        .map(|c| vec![c.name.clone()])
        .unwrap_or_default()
}

/// Days since 1970 of a time column.
fn day_of(column: &str) -> String {
    format!("CAST(floor(date_part('epoch', {column}) / 86400) AS bigint)")
}

/// The sum of the bits `b` of the distinct ranks `r` of `s`, or [`TOO_MANY_LEVELS`] if a rank does
/// not have a bit of its own.
fn set_or_overflow(s: &str) -> String {
    format!(
        "CASE WHEN max({s}.r) > {MAX_SET} THEN CAST({TOO_MANY_LEVELS} AS bigint) \
         ELSE CAST(sum({s}.b) AS bigint) END"
    )
}

fn power_of_two(exponent: &str) -> String {
    format!("power(CAST(2 AS double precision), CAST({exponent} AS double precision))")
}

/// Milliseconds as a decimal number of seconds.
fn decimal_seconds(ms: i64) -> String {
    let sign = if ms < 0 { "-" } else { "" };
    let ms = ms.unsigned_abs();
    format!("{sign}{}.{:03}", ms / 1000, ms % 1000)
}

fn is_time(kind: &LogicalType) -> bool {
    matches!(kind, LogicalType::Date | LogicalType::Timestamp { .. })
}

fn is_numeric(kind: &LogicalType) -> bool {
    matches!(
        kind,
        LogicalType::Int | LogicalType::Float | LogicalType::Decimal { .. }
    )
}

/// Cut by rank and not listed value by value.
fn is_ordered(column: &VisibleColumn) -> bool {
    let unknown_is_many = !matches!(column.logical_type, LogicalType::Int);
    is_numeric(&column.logical_type)
        && column
            .distinct_estimate
            .map_or(unknown_is_many, |distinct| distinct > 20)
}

fn level_count(column: &VisibleColumn) -> u64 {
    if is_ordered(column) {
        11
    } else {
        // Plus one for null.
        column.distinct_estimate.unwrap_or(20).max(1) + 1
    }
}

/// FB-2, step 1: 2 to 50 levels, or numeric.
fn is_stratum(column: &VisibleColumn) -> bool {
    if is_ordered(column) {
        return true;
    }
    let categorical = matches!(
        column.logical_type,
        LogicalType::Bool | LogicalType::Text | LogicalType::Int
    ) || is_numeric(&column.logical_type);
    categorical
        && column
            .distinct_estimate
            .is_none_or(|distinct| (2..=MAX_LEVELS).contains(&distinct))
}

/// The name says that the column holds the latest state. `tier`, `segment` and `level` are left to
/// the operator: as often as not they are fixed when the row is made.
fn is_state(name: &str) -> bool {
    let lower = name.to_lowercase();
    let mut words = lower.split(|c: char| !c.is_alphanumeric());
    let state = [
        "status",
        "stage",
        "lifecycle",
        "lifetime",
        "current",
        "latest",
        "last",
        "balance",
        "cumulative",
    ];
    words.any(|word| state.contains(&word))
}

/// A name for a row and not a property of it. Measured quantities are often distinct as well.
fn is_identifier(column: &VisibleColumn, primary_key: &[String]) -> bool {
    let name = column.name.as_str();
    match column.logical_type {
        LogicalType::Uuid | LogicalType::Text => true,
        LogicalType::Int => {
            primary_key.contains(&column.name) || name == "id" || name.ends_with("_id")
        }
        _ => false,
    }
}
