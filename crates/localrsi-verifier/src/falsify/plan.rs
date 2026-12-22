//! Writes the evidence queries.
//!
//! Every query keeps to the allowlist of `04` section 2.6 and works on Postgres and DataFusion.
//! Times are compared as Unix seconds, which does not depend on a session time zone. All results
//! are aggregates below the default limit of 10,000 rows.

use std::{borrow::Cow, collections::BTreeSet};

use localrsi_types::{
    data::{
        Cardinality, LogicalType, OntologyGraph, TableRef, VisibleColumn, VisibleSchema,
        VisibleTable,
    },
    error::{LocalRsiError, RedactError, VerifyError},
    redact::{Redacted, RedactionReport, RedactionStream, Redactor},
    verify::*,
};

use super::{is_predictive, is_volume};
use crate::{math::invalid, multiplicity::claim_hash};

const DAY_MS: i64 = 86_400_000;
/// Baseline of FB-1.
const BASELINE_MS: i64 = 56 * DAY_MS;
/// Candidate strata per claim. FB-2 keeps the best 20 of them.
const MAX_STRATA: usize = 40;
/// Pairs are planned before the ranking is known, so all pairs of this many candidates are asked.
const PAIR_STRATA: usize = 8;
const MAX_GROUPS: u64 = 9_000;

/// Wraps SQL that this module wrote. Its parts are fixed text, integers, and identifiers of the
/// visible schema, which holds no secrets and no data values. Agent text never passes through.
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

/// A table that a row of the entity table reaches through many-to-one joins.
struct Joined<'a> {
    table: &'a VisibleTable,
    alias: String,
    /// `LEFT JOIN` clauses from `f` to this table.
    joins: Vec<String>,
}

#[derive(Clone)]
struct Column<'a> {
    source: usize,
    column: &'a VisibleColumn,
}

struct Planner<'a> {
    claim: &'a Claim,
    ontology: &'a OntologyGraph,
    sources: Vec<Joined<'a>>,
    queries: Vec<EvidenceQuery>,
}

/// Queries for all five batteries plus the Skeptics' proposals, sorted by key.
pub(crate) fn plan(
    claim: &Claim,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
    proposals: &[CheckSpec],
) -> Result<EvidencePlan, VerifyError> {
    let find = |table: &TableRef| schema.tables.iter().find(|t| t.table == *table);
    let entity = find(&claim.lineage.entity)
        .ok_or_else(|| invalid("the claim's table is not in the visible schema"))?;
    let mut sources = vec![Joined {
        table: entity,
        alias: "f".to_owned(),
        joins: Vec::new(),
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
                });
            }
        }
        next += 1;
    }
    let mut planner = Planner {
        claim,
        ontology,
        sources,
        queries: Vec::new(),
    };
    planner.write(schema, proposals)?;
    let mut queries = planner.queries;
    queries.sort_by(|a, b| a.key.cmp(&b.key));
    queries.dedup_by(|a, b| a.key == b.key);
    Ok(EvidencePlan {
        claim_hash: claim_hash(claim)?,
        queries,
    })
}

impl<'a> Planner<'a> {
    fn add(&mut self, falsifier: FalsifierKind, key: impl Into<String>, sql: &str) {
        self.queries.push(EvidenceQuery {
            key: key.into(),
            falsifier,
            sql: Redacted::text(&Template, sql),
        });
    }

    /// `name` or `table.name`. The entity table wins, then the nearest joined table.
    fn resolve(&self, name: &str) -> Option<Column<'a>> {
        self.sources.iter().enumerate().find_map(|(source, s)| {
            let bare = name
                .strip_prefix(s.table.table.name.as_str())
                .and_then(|rest| rest.strip_prefix('.'));
            s.table
                .columns
                .iter()
                .find(|c| c.name == name || bare == Some(c.name.as_str()))
                .map(|column| Column { source, column })
        })
    }

    fn required(&self, name: &str) -> Result<Column<'a>, VerifyError> {
        self.resolve(name)
            .ok_or_else(|| invalid(format!("column `{name}` is not reachable from the entity")))
    }

    fn sql(&self, column: &Column<'_>) -> String {
        format!(
            "{}.{}",
            self.sources[column.source].alias,
            quoted(&column.column.name)
        )
    }

    /// `FROM` with the joins that `columns` need.
    fn from(&self, columns: &[&Column<'_>]) -> String {
        let mut joins: Vec<&String> = Vec::new();
        for column in columns {
            for join in &self.sources[column.source].joins {
                if !joins.contains(&join) {
                    joins.push(join);
                }
            }
        }
        let mut from = format!("{} AS f", table_name(&self.sources[0].table.table));
        for join in joins {
            from.push_str(join);
        }
        from
    }

    fn seconds(&self, column: &Column<'_>) -> String {
        format!("date_part('epoch', {})", self.sql(column))
    }

    /// `y` as a double. A boolean becomes 0 or 1.
    fn outcome(&self, column: &Column<'_>) -> String {
        let y = self.sql(column);
        if column.column.logical_type == LogicalType::Bool {
            format!("CASE WHEN {y} THEN 1.0 WHEN NOT {y} THEN 0.0 END")
        } else {
            format!("CAST({y} AS double precision)")
        }
    }

    /// Text level of a column: its value, or one of `bins` equal parts of its range of ranks.
    /// Equal values always share a level.
    fn level(&self, column: &Column<'_>, bins: u32) -> String {
        let c = self.sql(column);
        let level = if is_ordered(column.column) {
            format!(
                "'#' || CAST(CAST(floor(least(percent_rank() OVER (ORDER BY {c}) * {bins}, {})) AS bigint) + 10 AS text)",
                bins - 1
            )
        } else {
            format!("'=' || CAST({c} AS text)")
        };
        format!("CASE WHEN {c} IS NULL THEN '!' ELSE {level} END")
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

    fn write(
        &mut self,
        schema: &VisibleSchema,
        proposals: &[CheckSpec],
    ) -> Result<(), VerifyError> {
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
            Some(self.required(&lineage.measure)?)
        };
        if let Some(time) = &time {
            self.series(schema, time, outcome.as_ref(), &features);
        }
        if let Some(outcome) = &outcome {
            if let Some(rows) = self.exposed_rows(outcome, &features, time.as_ref()) {
                self.strata(&rows, outcome, &features, time.as_ref(), proposals);
                self.entities(&rows);
            }
            self.leakage(outcome, &features, time.as_ref());
        }
        if is_predictive(self.claim) {
            // Already redacted, and sealed again like any other query.
            self.queries.push(EvidenceQuery {
                key: "fb4.losses".to_owned(),
                falsifier: FalsifierKind::NaiveBaseline,
                sql: self.claim.measurement.sql.clone(),
            });
        }
        Ok(())
    }

    // ------------------------------------------------------------ FB-1

    fn series(
        &mut self,
        schema: &VisibleSchema,
        time: &Column<'a>,
        outcome: Option<&Column<'a>>,
        features: &[Column<'a>],
    ) {
        const FB: FalsifierKind = FalsifierKind::EtlOutage;
        let window = self.claim.lineage.window.map(|(a, b)| (a.0, b.0));
        // Exposure levels, as far as one partition per level fits the row limit.
        let days = window.map_or(400, |(a, b)| {
            b.saturating_sub(a).saturating_add(BASELINE_MS) / DAY_MS + 2
        });
        let days = u64::try_from(days).unwrap_or(1).max(1);
        let mut used: Vec<&Column<'a>> = features.iter().take(2).collect();
        let groups = |used: &[&Column<'a>]| {
            used.iter()
                .map(|c| level_count(c.column))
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
        let nulls = if features.is_empty() {
            "0".to_owned()
        } else {
            let any: Vec<String> = features
                .iter()
                .map(|c| format!("{} IS NULL", self.sql(c)))
                .collect();
            format!("CASE WHEN {} THEN 1 ELSE 0 END", any.join(" OR "))
        };
        // The row key, for duplicates. Without a declared key none can be recognized.
        let key = row_key(&self.sources[0].table.primary_key);
        let keys = if key.is_some() {
            "count(DISTINCT s.k)"
        } else {
            "count(*)"
        };
        let mut columns: Vec<&Column<'_>> = features.iter().collect();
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
        if let Some(sql) = self.sibling(schema, &bucket, &filter) {
            self.add(FB, format!("fb1.sibling.{unit}"), &sql);
        }
        if let Some(sql) = self.manifest(schema, &bucket, &filter) {
            self.add(FB, format!("fb1.manifest.{unit}"), &sql);
        }
    }

    /// Row counts of another event table that shares a key with the claim's table.
    fn sibling(
        &self,
        schema: &VisibleSchema,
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
            .filter(|e| schema.tables.iter().any(|t| t.table == e.table))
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
        schema: &VisibleSchema,
        bucket: &dyn Fn(&str) -> String,
        filter: &dyn Fn(&str) -> String,
    ) -> Option<String> {
        let table = schema.tables.iter().find(|t| {
            ["expected_rows", "loaded_rows", "table_name"]
                .iter()
                .all(|name| t.columns.iter().any(|c| c.name == *name))
        })?;
        let day = table
            .columns
            .iter()
            .find(|c| is_time(&c.logical_type) && c.name.starts_with("partition"))?;
        let name = &self.claim.lineage.entity.name;
        // The only text literal. A catalog name with a quote or a backslash is not worth the risk.
        if name.contains(['\'', '\\']) {
            return None;
        }
        let time = format!("date_part('epoch', g.{})", quoted(&day.name));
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

    // ------------------------------------------------------------ FB-2 and FB-5

    /// Rows with an exposure and an outcome, or `None` if the lineage names no exposure.
    fn exposed_rows(
        &self,
        outcome: &Column<'a>,
        features: &[Column<'a>],
        time: Option<&Column<'a>>,
    ) -> Option<Rows<'a>> {
        let window = self.claim.lineage.window.map(|(a, b)| (a.0, b.0));
        let mut filter = vec![format!("{} IS NOT NULL", self.sql(outcome))];
        let mut needs = vec![outcome.clone()];
        needs.extend(time.cloned());
        let (x1, x2) = if features.is_empty() {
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
            for feature in features.iter().take(2) {
                filter.push(format!("{} IS NOT NULL", self.sql(feature)));
                needs.push(feature.clone());
            }
            (
                self.level(&features[0], 10),
                features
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
            let keys = &planner.sources[c.source].table.primary_key;
            features
                .iter()
                .chain([outcome])
                .chain(time)
                .any(|used| same(used, c))
                || planner.tagged(c, "determined_after_exposure")
                || keys.contains(&c.column.name)
                || planner.claim.lineage.entity_key.contains(&c.column.name)
        };
        // Proposals first, so that the limit never drops them.
        let mut candidates: Vec<Column<'a>> = Vec::new();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for proposal in proposals.iter().filter(|p| p.falsifier == FB) {
            let found: Vec<Column<'a>> = proposal
                .strata
                .iter()
                .filter_map(|name| self.resolve(name))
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
        for (source, joined) in self.sources.iter().enumerate() {
            for column in &joined.table.columns {
                let column = Column { source, column };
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
            let mut needs: Vec<&Column<'_>> = rows.needs.iter().collect();
            needs.extend(columns);
            format!(
                "SELECT s.x1 AS x1, s.x2 AS x2, s.z AS z, CAST(count(*) AS bigint) AS n, \
                 CAST(sum(s.y) AS double precision) AS sum_y, \
                 CAST(sum(s.y * s.y) AS double precision) AS sum_y2 \
                 FROM (SELECT {} AS x1, {} AS x2, {} AS y, {} AS z FROM {} WHERE {}) AS s \
                 GROUP BY s.x1, s.x2, s.z ORDER BY s.x1, s.x2, s.z",
                rows.x1,
                rows.x2,
                rows.y,
                z.join(" || '|' || "),
                planner.from(&needs),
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

    /// Totals per exposure level, and the unweighted mean of entity means next to them.
    fn base(&self, rows: &Rows<'_>) -> String {
        let needs: Vec<&Column<'_>> = rows.needs.iter().collect();
        let key = self.entity_key().unwrap_or_else(|| "0".to_owned());
        format!(
            "SELECT e.x1 AS x1, e.x2 AS x2, CAST(sum(e.n) AS bigint) AS n, \
             CAST(sum(e.s) AS double precision) AS sum_y, \
             CAST(sum(e.q) AS double precision) AS sum_y2, CAST(count(*) AS bigint) AS entities, \
             CAST(sum(e.s / e.n) AS double precision) AS sum_rate, \
             CAST(sum(e.s / e.n * e.s / e.n) AS double precision) AS sum_rate2 \
             FROM (SELECT s.x1 AS x1, s.x2 AS x2, s.k AS k, count(*) AS n, sum(s.y) AS s, \
             sum(s.y * s.y) AS q \
             FROM (SELECT {} AS x1, {} AS x2, {} AS y, {key} AS k FROM {} WHERE {}) AS s \
             GROUP BY s.x1, s.x2, s.k) AS e \
             GROUP BY e.x1, e.x2 ORDER BY e.x1, e.x2",
            rows.x1,
            rows.x2,
            rows.y,
            self.from(&needs),
            rows.filter
        )
    }

    /// FB-5: totals with the most influential 1% of entities kept apart.
    fn entities(&mut self, rows: &Rows<'_>) {
        let Some(key) = self.entity_key() else {
            return;
        };
        let needs: Vec<&Column<'_>> = rows.needs.iter().collect();
        let sql = format!(
            "SELECT r.x1 AS x1, r.x2 AS x2, CASE WHEN r.place <= ceil(0.01 * r.entities) THEN 1 \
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
            rows.x1,
            rows.x2,
            rows.y,
            self.from(&needs),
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
        for (i, feature) in features.iter().enumerate() {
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
            }
            if is_identifier(
                feature.column,
                &self.sources[feature.source].table.primary_key,
            ) {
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
            if is_ordered(feature.column) {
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
            } else if level_count(feature.column) <= 5_000 {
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

    /// Compares when a feature was known with when the row happened.
    fn availability(&mut self, name: &str, feature: &Column<'a>, time: &Column<'a>) {
        const FB: FalsifierKind = FalsifierKind::Leakage;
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
            let stamp = Column {
                source: feature.source,
                column,
            };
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

struct Rows<'a> {
    x1: String,
    x2: String,
    y: String,
    filter: String,
    needs: Vec<Column<'a>>,
}

/// One text value for a possibly composite key.
fn row_key(keys: &[String]) -> Option<String> {
    let parts: Vec<String> = keys
        .iter()
        .map(|key| format!("CAST(f.{} AS text)", quoted(key)))
        .collect();
    (!parts.is_empty()).then(|| parts.join(" || '|' || "))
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
            .is_none_or(|distinct| (2..=50).contains(&distinct))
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
