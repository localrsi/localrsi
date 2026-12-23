//! A small event table, and the results that a database would give for an evidence plan on it.

#![allow(dead_code, reason = "each test binary uses a part")]

pub mod worlds;

use std::{collections::BTreeMap, sync::Arc};

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use localrsi_types::{
    data::*, id::ContentHash, num::FiniteF64, redact::Redacted, schema, time::UnixMillis, verify::*,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub const DAY: i64 = 86_400_000;
pub const EVENTS: &str = "events";
/// A child table: any number of rows per event.
pub const CONTACTS: &str = "contacts";
/// Days of history. The last 7 are the window of a window claim.
pub const DAYS: i64 = 70;
pub const WINDOW: (i64, i64) = (63, 70);

// ---------------------------------------------------------------- random numbers

pub struct Dice(ChaCha8Rng);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(ChaCha8Rng::seed_from_u64(seed))
    }

    pub fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    pub fn below(&mut self, n: i64) -> i64 {
        (self.unit() * n as f64) as i64
    }

    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.unit()).cos()
    }

    pub fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len() as i64) as usize]
    }
}

// ---------------------------------------------------------------- table

#[derive(Debug, Clone)]
pub enum Values {
    Real(Vec<Option<f64>>),
    Int(Vec<Option<i64>>),
    Text(Vec<Option<String>>),
    /// Unix milliseconds.
    Time(Vec<i64>),
}

/// `events(event_id, user_id, ts, ...)`, and its neighbours.
#[derive(Debug, Clone, Default)]
pub struct Data {
    pub columns: Vec<(String, Values)>,
    /// Times of the rows of a related event table.
    pub sibling: Option<Vec<i64>>,
    /// `(day, expected rows, loaded rows)`.
    pub manifest: Option<Vec<(i64, i64, i64)>>,
    /// `(block, outcome, prediction)`, what the claim's own query returns.
    pub losses: Option<Vec<(String, f64, f64)>>,
    /// `(column, ontology note)`.
    pub notes: Vec<(String, String)>,
    /// Rows of [`CONTACTS`], and the set of channels of each event.
    pub contacts: Vec<Contact>,
    channels: Vec<Option<u64>>,
    /// What the claim's own query compares. Without it the query cannot be repeated.
    pub arm: Option<Arm>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Contact {
    pub event: i64,
    pub ts: i64,
    pub channel: &'static str,
}

/// The first group of a claim. All other rows are the second.
#[derive(Debug, Clone, Copy)]
pub enum Arm {
    Is(&'static str, &'static str),
    /// At least one contact over this channel.
    Contact(&'static str),
    Inside,
}

impl Data {
    pub fn with(mut self, name: &str, values: Values) -> Self {
        self.columns.push((name.to_owned(), values));
        self
    }

    pub fn rows(&self) -> usize {
        match &self.columns[0].1 {
            Values::Real(v) => v.len(),
            Values::Int(v) => v.len(),
            Values::Text(v) => v.len(),
            Values::Time(v) => v.len(),
        }
    }

    fn column(&self, name: &str) -> &Values {
        let found = self.columns.iter().find(|(n, _)| n == name);
        &found.unwrap_or_else(|| panic!("no column {name}")).1
    }

    fn number(&self, name: &str, row: usize) -> Option<f64> {
        match self.column(name) {
            Values::Real(v) => v[row],
            Values::Int(v) => v[row].map(|v| v as f64),
            Values::Time(v) => Some(v[row] as f64),
            Values::Text(_) => panic!("{name} is text"),
        }
    }

    fn text(&self, name: &str, row: usize) -> Option<String> {
        if self.is_child(name) {
            return self.channels[row].map(|set| set.to_string());
        }
        match self.column(name) {
            Values::Real(v) => v[row].map(|v| v.to_string()),
            Values::Int(v) => v[row].map(|v| v.to_string()),
            Values::Text(v) => v[row].clone(),
            Values::Time(v) => Some(v[row].to_string()),
        }
    }

    fn is_child(&self, name: &str) -> bool {
        name == "channel"
    }

    /// Adds a child table with contacts in the order of their events.
    ///
    /// The set of channels of an event is folded here like the planner does it: bit `r` for the
    /// level of rank `r`.
    pub fn with_contacts(mut self, contacts: Vec<Contact>) -> Self {
        assert!(contacts.is_sorted_by_key(|c| c.event));
        let known: std::collections::BTreeSet<&str> = contacts.iter().map(|c| c.channel).collect();
        let bit = |channel| 1u64 << known.iter().position(|k| *k == channel).unwrap();
        let mut sets: BTreeMap<i64, u64> = BTreeMap::new();
        for contact in &contacts {
            *sets.entry(contact.event).or_default() |= bit(contact.channel);
        }
        self.channels = (0..self.rows())
            .map(|row| sets.get(&(self.number("event_id", row)? as i64)).copied())
            .collect();
        self.contacts = contacts;
        self
    }

    fn distinct(&self, name: &str) -> u64 {
        let values: std::collections::BTreeSet<_> = (0..self.rows())
            .filter_map(|i| self.text(name, i))
            .collect();
        values.len() as u64
    }

    fn ordered(&self, name: &str) -> bool {
        !self.is_child(name)
            && !matches!(self.column(name), Values::Text(_))
            && self.distinct(name) > 20
    }

    pub fn schema(&self) -> VisibleSchema {
        let column = |name: &str, logical_type, distinct_estimate| VisibleColumn {
            name: name.to_owned(),
            logical_type,
            nullable: true,
            null_fraction: None,
            distinct_estimate,
        };
        let time = LogicalType::Timestamp { utc: true };
        let table = |name: &str, columns, key: &[&str]| VisibleTable {
            table: table_ref(name),
            columns,
            primary_key: key.iter().map(|k| (*k).to_owned()).collect(),
            discovery_rows: self.rows() as u64,
        };
        let events = self
            .columns
            .iter()
            .map(|(name, values)| {
                let kind = match values {
                    Values::Real(_) => LogicalType::Float,
                    Values::Int(_) => LogicalType::Int,
                    Values::Text(_) => LogicalType::Text,
                    Values::Time(_) => time.clone(),
                };
                column(name, kind, Some(self.distinct(name)))
            })
            .collect();
        let mut tables = vec![table(EVENTS, events, &["event_id"])];
        if self.manifest.is_some() {
            let columns = vec![
                column("table_name", LogicalType::Text, None),
                column("partition_date", time.clone(), None),
                column("expected_rows", LogicalType::Int, None),
                column("loaded_rows", LogicalType::Int, None),
            ];
            tables.push(table("load_audit", columns, &[]));
        }
        if self.sibling.is_some() {
            let columns = vec![
                column("event_id", LogicalType::Int, None),
                column("seen_at", time, None),
            ];
            tables.push(table("pageviews", columns, &[]));
        }
        if !self.contacts.is_empty() {
            let columns = vec![
                column("contact_id", LogicalType::Int, None),
                column("event_id", LogicalType::Int, None),
                column("contacted_at", LogicalType::Timestamp { utc: true }, None),
                column("channel", LogicalType::Text, Some(3)),
            ];
            tables.push(table(CONTACTS, columns, &["contact_id"]));
        }
        VisibleSchema {
            dialect: SqlDialect::DataFusion,
            tables,
        }
    }

    /// What the guard says about a claim's query: here it reads every table and loses no column.
    pub fn sealed(&self) -> QueryFingerprint {
        let tables = self.schema().tables;
        let names: Vec<TableRef> = tables.iter().map(|t| t.table.clone()).collect();
        let hash = ContentHash::of_parts("test", &[]);
        let body = Redacted::literal("SELECT * FROM b0 AS t1");
        QueryFingerprint {
            schema_version: schema::QUERY_FINGERPRINT,
            sealed_hash: hash,
            memo_key: hash,
            tables: names.clone(),
            canonical_sql: Redacted::literal("SELECT 1"),
            predicate_shape: 0,
            grouping: 0,
            sketch: 0,
            complexity: 0,
            roles: QueryRoles::default(),
            parts: Some(QueryParts {
                tables: names,
                body: body.clone(),
                measured: tables
                    .into_iter()
                    .map(|table| MeasuredRows {
                        table: table.table,
                        columns: table.columns.into_iter().map(|c| c.name).collect(),
                        sql: body.clone(),
                    })
                    .collect(),
            }),
        }
    }

    pub fn ontology(&self) -> OntologyGraph {
        let inference = |evidence: Vec<String>| Inference {
            confidence: localrsi_types::num::UnitF64::ONE,
            declared: true,
            evidence,
        };
        let mut graph = OntologyGraph {
            schema_version: schema::ONTOLOGY,
            catalog_fingerprint: ContentHash::of_parts("test", &[]),
            entities: Vec::new(),
            relations: Vec::new(),
            measures: self
                .notes
                .iter()
                .map(|(column, note)| OntologyMeasure {
                    table: table_ref(EVENTS),
                    column: column.clone(),
                    kind: MeasureKind::Additive,
                    inference: inference(vec![note.clone()]),
                })
                .collect(),
        };
        // A link to a table that this run may not see. It makes `user_id` a key to cluster by.
        graph.relations.push(OntologyRelation {
            from: table_ref(EVENTS),
            from_columns: vec!["user_id".to_owned()],
            to: table_ref("users"),
            to_columns: vec!["user_id".to_owned()],
            cardinality: Cardinality::ManyToOne,
            inference: inference(Vec::new()),
        });
        if self.sibling.is_some() {
            graph.entities.push(OntologyEntity {
                name: "pageview".to_owned(),
                table: table_ref("pageviews"),
                key: vec!["event_id".to_owned()],
                event_time: Some("seen_at".to_owned()),
                inference: inference(Vec::new()),
            });
            graph.relations.push(OntologyRelation {
                from: table_ref("pageviews"),
                from_columns: vec!["event_id".to_owned()],
                to: table_ref(EVENTS),
                to_columns: vec!["event_id".to_owned()],
                cardinality: Cardinality::ManyToOne,
                inference: inference(Vec::new()),
            });
        }
        if !self.contacts.is_empty() {
            graph.entities.push(OntologyEntity {
                name: "contact".to_owned(),
                table: table_ref(CONTACTS),
                key: vec!["contact_id".to_owned()],
                event_time: Some("contacted_at".to_owned()),
                inference: inference(Vec::new()),
            });
            graph.relations.push(OntologyRelation {
                from: table_ref(CONTACTS),
                from_columns: vec!["event_id".to_owned()],
                to: table_ref(EVENTS),
                to_columns: vec!["event_id".to_owned()],
                cardinality: Cardinality::ManyToOne,
                inference: inference(Vec::new()),
            });
        }
        graph
    }
}

pub fn table_ref(name: &str) -> TableRef {
    TableRef {
        schema: None,
        name: name.to_owned(),
    }
}

// ---------------------------------------------------------------- claims

/// A claim about `measure` of `events`: by `features`, or inside [`WINDOW`].
pub fn claim(measure: &str, features: &[&str], window: Option<(i64, i64)>) -> Claim {
    Claim {
        statement: Redacted::literal("a planted claim"),
        lineage: ClaimLineage {
            entity: table_ref(EVENTS),
            entity_key: vec!["user_id".to_owned()],
            measure: measure.to_owned(),
            features: features.iter().map(|f| (*f).to_owned()).collect(),
            event_time: Some("ts".to_owned()),
            window: window.map(|(a, b)| (UnixMillis(a * DAY), UnixMillis(b * DAY))),
        },
        measurement: Measurement {
            sql: Redacted::literal("SELECT block, outcome, prediction FROM losses"),
            transform: None,
            shape: SampleShape::GroupedMoments,
        },
        test: StatTest::WelchT,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::new(0.01).unwrap(),
        },
    }
}

pub fn registration(claim: &Claim) -> Registration {
    Registration {
        hypothesis_id: localrsi_types::id::HypothesisId([3; 16]),
        claim_hash: ContentHash::of_json("localrsi.claim.v1", claim).unwrap(),
    }
}

// ---------------------------------------------------------------- query results

pub fn result(columns: Vec<(&str, ArrayRef)>) -> QueryResult {
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let hash = ContentHash::of_parts("test", &[]);
    QueryResult {
        schema: batch.schema(),
        receipt: QueryReceipt {
            schema_version: schema::QUERY_RECEIPT,
            sealed_hash: hash,
            split_hash: hash,
            partition: Partition::Discovery,
            result_hash: hash,
            rows: batch.num_rows() as u64,
            bytes: 0,
            truncated: false,
            elapsed_us: 0,
            cache: CacheOutcome::Miss,
        },
        batches: vec![batch],
    }
}

fn real(values: impl IntoIterator<Item = f64>) -> ArrayRef {
    Arc::new(Float64Array::from_iter_values(values))
}

fn whole(values: impl IntoIterator<Item = f64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(
        values.into_iter().map(|v| v as i64),
    ))
}

fn text(values: impl IntoIterator<Item = String>) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(values))
}

/// Sums by group: `n`, `Σy`, `Σy²`, and up to three more.
type Sums = [f64; 6];

/// `t` of Welch for `[n, Σy, Σy²]` of two groups, `None` with fewer than two rows on a side.
fn welch_t(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let moments = |[n, sum, squares]: [f64; 3]| {
        let mean = sum / n;
        (n, mean, ((squares - sum * mean) / (n - 1.0)).max(0.0))
    };
    if a[0] < 2.0 || b[0] < 2.0 {
        return None;
    }
    let ((na, ma, va), (nb, mb, vb)) = (moments(a), moments(b));
    let error = (va / na + vb / nb).sqrt();
    Some(if error > 0.0 {
        (ma - mb) / error
    } else {
        f64::MAX.copysign(ma - mb)
    })
}

/// A condition on a level of the planner, as a claim's SQL would state it.
#[derive(Debug, Clone, PartialEq)]
enum Cut {
    Any,
    Is(String),
    AtLeast(String),
    Below(String),
    Has(u32),
}

impl Cut {
    fn holds(&self, level: &str) -> bool {
        let set = |level: &str| level.strip_prefix('&')?.parse::<u64>().ok();
        match self {
            Self::Any => true,
            Self::Is(wanted) => level == wanted,
            Self::AtLeast(cut) => level.starts_with('#') && level >= cut.as_str(),
            Self::Below(cut) => level.starts_with('#') && level < cut.as_str(),
            Self::Has(bit) => set(level).is_some_and(|set| set >> bit & 1 == 1),
        }
    }

    fn candidates<'a>(levels: impl Iterator<Item = &'a String>) -> Vec<Self> {
        let mut levels: Vec<&String> = levels.filter(|level| *level != "!").collect();
        levels.sort_unstable();
        levels.dedup();
        if levels.len() < 2 {
            return vec![Self::Any];
        }
        let sets: Option<Vec<u64>> = levels
            .iter()
            .map(|l| l.strip_prefix('&')?.parse().ok())
            .collect();
        if let Some(sets) = sets {
            let any = sets.iter().fold(0, |all, set| all | set);
            let all = sets.iter().fold(u64::MAX, |all, set| all & set);
            let bits = (0..u64::BITS).filter(|bit| (any & !all) >> bit & 1 == 1);
            return bits.map(Self::Has).collect();
        }
        if levels.iter().all(|level| level.starts_with('#')) {
            return levels[1..]
                .iter()
                .flat_map(|cut| [Self::AtLeast((*cut).clone()), Self::Below((*cut).clone())])
                .collect();
        }
        if levels.len() == 2 {
            levels.truncate(1);
        }
        levels.into_iter().cloned().map(Self::Is).collect()
    }

    fn pairs(rows: &[(usize, String, String)]) -> Vec<(Self, Self)> {
        let first = Self::candidates(rows.iter().map(|r| &r.1));
        let second = Self::candidates(rows.iter().map(|r| &r.2));
        first
            .iter()
            .flat_map(|a| second.iter().map(|b| (a.clone(), b.clone())))
            .filter(|pair| *pair != (Self::Any, Self::Any))
            .collect()
    }
}

fn add<K: Ord>(groups: &mut BTreeMap<K, Sums>, key: K, values: Sums) {
    let sums = groups.entry(key).or_default();
    sums.iter_mut().zip(values).for_each(|(s, v)| *s += v);
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let cross = |a: &[f64], ma: f64, b: &[f64], mb: f64| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - ma) * (b - mb))
            .sum::<f64>()
    };
    cross(x, mx, y, my) / (cross(x, mx, x, mx) * cross(y, my, y, my)).sqrt()
}

fn midranks(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    values
        .iter()
        .map(|v| {
            let below = sorted.partition_point(|s| s < v);
            let until = sorted.partition_point(|s| s <= v);
            (below + until + 1) as f64 / 2.0
        })
        .collect()
}

struct Engine<'a> {
    data: &'a Data,
    claim: &'a Claim,
}

impl Engine<'_> {
    fn ts(&self, row: usize) -> i64 {
        self.data.number("ts", row).unwrap() as i64
    }

    fn y(&self, row: usize) -> Option<f64> {
        let measure = &self.claim.lineage.measure;
        if measure == "*" {
            Some(1.0)
        } else {
            self.data.number(measure, row)
        }
    }

    fn window(&self) -> Option<(i64, i64)> {
        self.claim.lineage.window.map(|(a, b)| (a.0, b.0))
    }

    /// The planner's text level of `name` for each of `rows`.
    fn levels(&self, name: &str, rows: &[usize], bins: f64) -> Vec<String> {
        if self.data.is_child(name) {
            let set = |i: &usize| self.data.channels[*i].unwrap_or(0);
            return rows.iter().map(|i| format!("&{}", set(i))).collect();
        }
        if !self.data.ordered(name) {
            return rows
                .iter()
                .map(|i| {
                    self.data
                        .text(name, *i)
                        .map_or("!".to_owned(), |v| format!("={v}"))
                })
                .collect();
        }
        let values: Vec<f64> = rows
            .iter()
            .map(|i| self.data.number(name, *i).unwrap_or(f64::INFINITY))
            .collect();
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        values
            .iter()
            .map(|v| {
                if v.is_infinite() {
                    return "!".to_owned();
                }
                let below = sorted.partition_point(|s| s < v) as f64;
                let rank = below / (values.len() as f64 - 1.0).max(1.0);
                format!("#{}", (rank * bins).min(bins - 1.0).floor() as i64 + 10)
            })
            .collect()
    }

    /// Rows of FB-2 and FB-5 with their exposure levels.
    fn exposed(&self) -> Vec<(usize, String, String)> {
        let features = &self.claim.lineage.features;
        let window = self.window();
        let mut rows: Vec<usize> = (0..self.data.rows())
            .filter(|i| self.y(*i).is_some())
            .collect();
        if features.is_empty() {
            let (a, b) = window.unwrap();
            rows.retain(|i| (a - 56 * DAY..b).contains(&self.ts(*i)));
            return rows
                .into_iter()
                .map(|i| {
                    let inside = (a..b).contains(&self.ts(i));
                    let level = if inside { "=inside" } else { "=outside" };
                    (i, level.to_owned(), String::new())
                })
                .collect();
        }
        if let Some((a, b)) = window {
            rows.retain(|i| (a..b).contains(&self.ts(*i)));
        }
        rows.retain(|i| {
            features
                .iter()
                .take(2)
                .all(|f| self.data.is_child(f) || self.data.text(f, *i).is_some())
        });
        let first = self.levels(&features[0], &rows, 10.0);
        let second = features
            .get(1)
            .map_or(vec![String::new(); rows.len()], |f| {
                self.levels(f, &rows, 10.0)
            });
        rows.into_iter()
            .zip(first.into_iter().zip(second))
            .map(|(i, (a, b))| (i, a, b))
            .collect()
    }

    /// FB-2's rows: the claim's own two groups, `=a` and `=b`, as its SQL would write them
    /// (P5-C2a-fix3 #4). A planted claim is the one an analyst reports: of the conditions on the
    /// levels of its lineage, the one with the largest `|t|`. The verifier gets the groups and no
    /// longer chooses.
    fn cohort(&self) -> Vec<(usize, String, String)> {
        let rows = self.exposed();
        let best = Cut::pairs(&rows)
            .into_iter()
            .filter_map(|(first, second)| {
                let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
                for (i, x1, x2) in &rows {
                    let y = self.y(*i).unwrap();
                    let side = if first.holds(x1) && second.holds(x2) {
                        &mut a
                    } else {
                        &mut b
                    };
                    side.iter_mut()
                        .zip([1.0, y, y * y])
                        .for_each(|(s, v)| *s += v);
                }
                Some((welch_t(a, b)?, first, second))
            })
            .reduce(|best, next| {
                if next.0.abs() > best.0.abs() {
                    next
                } else {
                    best
                }
            });
        let Some((_, first, second)) = best else {
            return rows;
        };
        rows.into_iter()
            .map(|(i, x1, x2)| {
                let group = if first.holds(&x1) && second.holds(&x2) {
                    "=a"
                } else {
                    "=b"
                };
                (i, group.to_owned(), String::new())
            })
            .collect()
    }

    fn series(&self, unit: &str, sql: &str) -> QueryResult {
        let step = step(unit);
        let rows: Vec<usize> = (0..self.data.rows())
            .filter(|i| self.in_range(self.ts(*i), step))
            .collect();
        let features = &self.claim.lineage.features;
        let level = |i: usize| {
            // The planner leaves out exposures with more levels than the row limit allows.
            let used = !sql.contains(&format!("'' AS x{}", i + 1));
            features
                .get(i)
                .filter(|_| used)
                .map_or(vec![String::new(); rows.len()], |f| {
                    self.levels(f, &rows, 10.0)
                })
        };
        let (first, second) = (level(0), level(1));
        let mut groups: BTreeMap<(String, String, i64), Sums> = BTreeMap::new();
        let mut keys: BTreeMap<(String, String, i64), std::collections::BTreeSet<String>> =
            BTreeMap::new();
        for (position, i) in rows.iter().enumerate() {
            let bucket = self.ts(*i).div_euclid(step);
            let key = (first[position].clone(), second[position].clone(), bucket);
            let missing = features
                .iter()
                .any(|f| !self.data.is_child(f) && self.data.text(f, *i).is_none());
            let y = self.y(*i);
            let value = y.unwrap_or(0.0);
            let sums = [
                f64::from(u8::from(y.is_some())),
                value,
                value * value,
                1.0,
                f64::from(u8::from(missing)),
                0.0,
            ];
            add(&mut groups, key.clone(), sums);
            keys.entry(key)
                .or_default()
                .insert(self.data.text("event_id", *i).unwrap());
        }
        let sums = |k: usize| whole(groups.values().map(move |s| s[k]));
        result(vec![
            ("x1", text(groups.keys().map(|k| k.0.clone()))),
            ("x2", text(groups.keys().map(|k| k.1.clone()))),
            ("bucket", whole(groups.keys().map(|k| k.2 as f64))),
            ("n_rows", sums(3)),
            ("n", sums(0)),
            ("sum_y", real(groups.values().map(|s| s[1]))),
            ("sum_y2", real(groups.values().map(|s| s[2]))),
            ("n_keys", whole(keys.values().map(|k| k.len() as f64))),
            ("x_null", sums(4)),
        ])
    }

    fn in_range(&self, ts: i64, step: i64) -> bool {
        let step = step.max(DAY);
        self.window()
            .is_none_or(|(a, b)| (a - 56 * DAY - step..b + step).contains(&ts))
    }

    fn grouped(&self, strata: &[&str]) -> QueryResult {
        let rows = self.cohort();
        let positions: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let levels: Vec<Vec<String>> = strata
            .iter()
            .map(|name| self.levels(name, &positions, 5.0))
            .collect();
        let mut groups: BTreeMap<(String, String, String), Sums> = BTreeMap::new();
        for (position, (i, a, b)) in rows.into_iter().enumerate() {
            let z: Vec<&str> = levels.iter().map(|l| l[position].as_str()).collect();
            let y = self.y(i).unwrap();
            add(
                &mut groups,
                (a, b, z.join("|")),
                [1.0, y, y * y, 0.0, 0.0, 0.0],
            );
        }
        result(vec![
            ("x1", text(groups.keys().map(|k| k.0.clone()))),
            ("x2", text(groups.keys().map(|k| k.1.clone()))),
            ("z", text(groups.keys().map(|k| k.2.clone()))),
            ("n", whole(groups.values().map(|s| s[0]))),
            ("sum_y", real(groups.values().map(|s| s[1]))),
            ("sum_y2", real(groups.values().map(|s| s[2]))),
        ])
    }

    /// Sums per exposure level and entity.
    fn by_entity(
        &self,
        rows: Vec<(usize, String, String)>,
    ) -> BTreeMap<(String, String, String), Sums> {
        let mut groups = BTreeMap::new();
        for (i, a, b) in rows {
            let y = self.y(i).unwrap();
            let user = self.data.text("user_id", i).unwrap();
            add(&mut groups, (a, b, user), [1.0, y, y * y, 0.0, 0.0, 0.0]);
        }
        groups
    }

    fn base(&self) -> QueryResult {
        let mut groups: BTreeMap<(String, String), Sums> = BTreeMap::new();
        for ((a, b, _), s) in self.by_entity(self.cohort()) {
            let rate = s[1] / s[0];
            add(
                &mut groups,
                (a, b),
                [s[0], s[1], s[2], 1.0, rate, rate * rate],
            );
        }
        let sums = |k: usize| real(groups.values().map(move |s| s[k]));
        result(vec![
            ("x1", text(groups.keys().map(|k| k.0.clone()))),
            ("x2", text(groups.keys().map(|k| k.1.clone()))),
            ("n", whole(groups.values().map(|s| s[0]))),
            ("cohort", whole(groups.values().map(|_| 1.0))),
            ("sum_y", sums(1)),
            ("sum_y2", sums(2)),
            ("entities", whole(groups.values().map(|s| s[3]))),
            ("sum_rate", sums(4)),
            ("sum_rate2", sums(5)),
        ])
    }

    fn entities(&self) -> QueryResult {
        let entities = self.by_entity(self.exposed());
        let mut means: BTreeMap<(String, String), Sums> = BTreeMap::new();
        for ((a, b, _), s) in &entities {
            add(&mut means, (a.clone(), b.clone()), *s);
        }
        let mut ranked: Vec<_> = entities
            .into_iter()
            .map(|((a, b, user), s)| {
                let m = means[&(a.clone(), b.clone())];
                ((s[1] - s[0] * m[1] / m[0]).abs(), user, a, b, s)
            })
            .collect();
        ranked.sort_by(|p, q| {
            let names = (&p.1, &p.2, &p.3).cmp(&(&q.1, &q.2, &q.3));
            q.0.total_cmp(&p.0).then(names)
        });
        let top = (0.01 * ranked.len() as f64).ceil() as usize;
        let mut groups: BTreeMap<(String, String, i64), Sums> = BTreeMap::new();
        for (place, (_, _, a, b, s)) in ranked.into_iter().enumerate() {
            let key = (a, b, i64::from(place < top));
            add(&mut groups, key, [s[0], s[1], s[2], 1.0, 0.0, 0.0]);
        }
        result(vec![
            ("x1", text(groups.keys().map(|k| k.0.clone()))),
            ("x2", text(groups.keys().map(|k| k.1.clone()))),
            ("is_top", whole(groups.keys().map(|k| k.2 as f64))),
            ("entities", whole(groups.values().map(|s| s[3]))),
            ("n", whole(groups.values().map(|s| s[0]))),
            ("sum_y", real(groups.values().map(|s| s[1]))),
            ("sum_y2", real(groups.values().map(|s| s[2]))),
        ])
    }

    fn leakage(&self, check: &str, feature: &str) -> QueryResult {
        let known: Vec<(usize, f64)> = (0..self.data.rows())
            .filter_map(|i| Some((i, self.y(i)?)))
            .collect();
        let present: Vec<(usize, f64)> = known
            .iter()
            .copied()
            .filter(|(i, _)| self.data.text(feature, *i).is_some())
            .collect();
        let sums = |rows: &[(usize, f64)]| {
            let y: f64 = rows.iter().map(|r| r.1).sum();
            let y2: f64 = rows.iter().map(|r| r.1 * r.1).sum();
            (rows.len() as f64, y, y2)
        };
        match check {
            "null" => {
                let (n, y, y2) = sums(&known);
                let (m, my, _) = sums(&present);
                result(vec![
                    ("n", whole([n])),
                    ("sum_y", real([y])),
                    ("sum_y2", real([y2])),
                    ("n_null", real([n - m])),
                    ("sum_y_null", real([y - my])),
                ])
            }
            "time" | "window" => {
                let suffixes: &[&str] = if check == "time" {
                    &["_available_at", "_updated_at"]
                } else {
                    &["_window_end"]
                };
                let stamp = suffixes
                    .iter()
                    .map(|s| format!("{feature}{s}"))
                    .find(|name| self.data.columns.iter().any(|(n, _)| n == name))
                    .unwrap();
                let late = present
                    .iter()
                    .filter(|(i, _)| self.data.number(&stamp, *i).unwrap() as i64 > self.ts(*i));
                result(vec![
                    ("n", whole([present.len() as f64])),
                    ("late", whole([late.count() as f64])),
                ])
            }
            "identity" => result(vec![
                ("n", whole([present.len() as f64])),
                ("n_distinct", whole([self.data.distinct(feature) as f64])),
            ]),
            "power" => {
                let x: Vec<f64> = present
                    .iter()
                    .map(|(i, _)| self.data.number(feature, *i).unwrap())
                    .collect();
                let y: Vec<f64> = present.iter().map(|r| r.1).collect();
                let (rx, ry) = (midranks(&x), midranks(&y));
                let (n, sum_y, sum_y2) = sums(&present);
                result(vec![
                    ("n", whole([n])),
                    ("sum_y", real([sum_y])),
                    ("sum_y2", real([sum_y2])),
                    (
                        "rank_sum",
                        real([rx.iter().zip(&y).map(|(r, y)| r * y).sum()]),
                    ),
                    ("rho", real([correlation(&rx, &ry)])),
                    ("r", real([correlation(&x, &y)])),
                ])
            }
            "levels" => {
                let mut groups: BTreeMap<String, Sums> = BTreeMap::new();
                for (i, y) in present {
                    let level = self.data.text(feature, i).unwrap();
                    add(&mut groups, level, [1.0, y, y * y, 0.0, 0.0, 0.0]);
                }
                result(vec![
                    ("x", text(groups.keys().cloned())),
                    ("n", whole(groups.values().map(|s| s[0]))),
                    ("sum_y", real(groups.values().map(|s| s[1]))),
                    ("sum_y2", real(groups.values().map(|s| s[2]))),
                ])
            }
            other => panic!("no such check {other}"),
        }
    }

    fn linear(&self) -> QueryResult {
        let numeric: Vec<&String> = self
            .claim
            .lineage
            .features
            .iter()
            .filter(|f| !matches!(self.data.column(f), Values::Text(_)))
            .take(6)
            .collect();
        let rows: Vec<Vec<f64>> = (0..self.data.rows())
            .filter_map(|i| {
                let mut row = vec![self.y(i)?];
                for feature in &numeric {
                    row.push(self.data.number(feature, i)?);
                }
                Some(row)
            })
            .collect();
        let column = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<f64>>();
        let y = column(0);
        let mut columns = vec![
            ("n".to_owned(), whole([y.len() as f64])),
            ("sum_y".to_owned(), real([y.iter().sum()])),
            ("sum_y2".to_owned(), real([y.iter().map(|y| y * y).sum()])),
        ];
        for j in 1..=numeric.len() {
            for i in 0..j {
                let c = correlation(&column(i), &column(j));
                columns.push((format!("c{i}_{j}"), real([c])));
            }
        }
        result(
            columns
                .iter()
                .map(|(n, c)| (n.as_str(), c.clone()))
                .collect(),
        )
    }

    fn overlap(&self) -> QueryResult {
        let mut sides: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
        for i in 0..self.data.rows() {
            let user = self.data.text("user_id", i).unwrap();
            sides
                .entry(user)
                .or_default()
                .extend(self.data.text("split", i));
        }
        let shared = sides.values().filter(|s| s.len() > 1).count();
        result(vec![
            ("n", whole([sides.len() as f64])),
            ("shared", whole([shared as f64])),
        ])
    }

    fn sibling(&self, unit: &str) -> QueryResult {
        let step = step(unit);
        let mut groups: BTreeMap<i64, Sums> = BTreeMap::new();
        let contacts = self.data.contacts.iter().map(|c| c.ts);
        for ts in self.data.sibling.iter().flatten().copied().chain(contacts) {
            if self.in_range(ts, step) {
                add(
                    &mut groups,
                    ts.div_euclid(step),
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                );
            }
        }
        result(vec![
            ("bucket", whole(groups.keys().map(|k| *k as f64))),
            ("n_rows", whole(groups.values().map(|s| s[0]))),
        ])
    }

    fn manifest(&self, unit: &str) -> QueryResult {
        let step = step(unit);
        let mut groups: BTreeMap<i64, Sums> = BTreeMap::new();
        for (day, expected, loaded) in self.data.manifest.as_ref().unwrap() {
            if self.in_range(day * DAY, step) {
                let key = (day * DAY).div_euclid(step);
                add(
                    &mut groups,
                    key,
                    [*expected as f64, *loaded as f64, 0.0, 0.0, 0.0, 0.0],
                );
            }
        }
        result(vec![
            ("bucket", whole(groups.keys().map(|k| *k as f64))),
            ("expected", real(groups.values().map(|s| s[0]))),
            ("loaded", real(groups.values().map(|s| s[1]))),
        ])
    }

    /// The claim's own query over the rows that `repair` keeps.
    fn repeated(&self, repair: &str) -> Option<QueryResult> {
        let arm = self.data.arm?;
        let mut rows: Vec<usize> = (0..self.data.rows())
            .filter(|i| self.y(*i).is_some())
            .collect();
        match repair {
            "distinct" => {
                let mut seen = std::collections::BTreeSet::new();
                rows.retain(|i| seen.insert(self.data.text("event_id", *i)));
            }
            "loaded" => {
                let days = self.data.manifest.iter().flatten();
                let short: Vec<i64> = days
                    .filter(|(_, expected, loaded)| loaded < expected)
                    .map(|(day, _, _)| *day)
                    .collect();
                let incident = |day: i64| {
                    let around = |a: &i64, b: &i64| *a <= day && day <= *b && b - a <= 4;
                    short.iter().any(|a| short.iter().any(|b| around(a, b)))
                };
                rows.retain(|i| !incident(self.ts(*i).div_euclid(DAY)));
            }
            "scaled_low" | "scaled_high" => {
                let sizes = self.sizes();
                let off = |i: usize| {
                    let size = sizes[i].unwrap_or(0.0);
                    if repair == "scaled_low" {
                        size < -1.5
                    } else {
                        size > 1.5
                    }
                };
                // Days with more of them than their share, and at least two.
                let mut days: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
                for i in (0..self.data.rows()).filter(|i| sizes[*i].is_some()) {
                    let day = days.entry(self.ts(i).div_euclid(DAY)).or_default();
                    day.0 += f64::from(u8::from(off(i)));
                    day.1 += 1.0;
                }
                let (all, rows_all) = days
                    .values()
                    .fold((0.0, 0.0), |s, d| (s.0 + d.0, s.1 + d.1));
                days.retain(|_, (n, rows)| *n >= 2.0 && *n * rows_all > 1.25 * all * *rows);
                rows.retain(|i| !(off(*i) && days.contains_key(&self.ts(*i).div_euclid(DAY))));
            }
            _ => {}
        }
        let first = |i: usize| match arm {
            Arm::Is(name, value) => self.data.text(name, i).as_deref() == Some(value),
            Arm::Inside => {
                let day = self.ts(i).div_euclid(DAY);
                (WINDOW.0..WINDOW.1).contains(&day)
            }
            Arm::Contact(channel) => {
                let id = self.data.number("event_id", i).unwrap() as i64;
                let from = self.data.contacts.partition_point(|c| c.event < id);
                let mut own = self.data.contacts[from..]
                    .iter()
                    .take_while(|c| c.event == id);
                let late = |c: &Contact| repair == "known" && c.ts > self.ts(i);
                own.any(|c| c.channel == channel && !late(c))
            }
        };
        let mut groups: BTreeMap<&str, Sums> = BTreeMap::new();
        for i in rows {
            let y = self.y(i).unwrap();
            let name = if first(i) { "a" } else { "b" };
            add(&mut groups, name, [1.0, y, y * y, 0.0, 0.0, 0.0]);
        }
        let mean = |s: &Sums| s[1] / s[0];
        let variance = |s: &Sums| (s[2] - s[1] * mean(s)) / (s[0] - 1.0);
        Some(result(vec![
            ("grp", text(groups.keys().map(|k| (*k).to_owned()))),
            ("n", whole(groups.values().map(|s| s[0]))),
            ("mean", real(groups.values().map(mean))),
            ("variance", real(groups.values().map(variance))),
        ]))
    }

    /// Powers of ten between a value and the median one.
    fn sizes(&self) -> Vec<Option<f64>> {
        let size = |i| Some(self.y(i).filter(|y| *y != 0.0)?.abs().log10());
        let sizes: Vec<Option<f64>> = (0..self.data.rows()).map(size).collect();
        let mut sorted: Vec<f64> = sizes.iter().flatten().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[(sorted.len() - 1) / 2];
        sizes.into_iter().map(|s| Some(s? - median)).collect()
    }

    fn scale(&self) -> QueryResult {
        let mut groups: BTreeMap<i64, [Sums; 3]> = BTreeMap::new();
        for (i, size) in self.sizes().into_iter().enumerate() {
            let Some(s) = size else { continue };
            let side = [s.abs() <= 1.5, s < -1.5, s > 1.5];
            let side = side.iter().position(|on| *on).unwrap();
            let sums = &mut groups.entry(self.ts(i).div_euclid(DAY)).or_default()[side];
            sums.iter_mut()
                .zip([1.0, s, s * s])
                .for_each(|(total, v)| *total += v);
        }
        let mut columns = vec![("bucket".to_owned(), whole(groups.keys().map(|k| *k as f64)))];
        for (side, name) in ["usual", "low", "high"].iter().enumerate() {
            for (k, sum) in ["n", "s", "s2"].iter().enumerate() {
                let values = real(groups.values().map(|g| g[side][k]));
                columns.push((format!("{sum}_{name}"), values));
            }
        }
        let columns = columns.iter().map(|(n, c)| (n.as_str(), c.clone()));
        result(columns.collect())
    }

    fn children(&self) -> QueryResult {
        let times: BTreeMap<i64, i64> = (0..self.data.rows())
            .map(|i| (self.data.number("event_id", i).unwrap() as i64, self.ts(i)))
            .collect();
        let known = self.data.contacts.iter().filter_map(|c| {
            let event = times.get(&c.event)?;
            Some(c.ts > *event)
        });
        let late: Vec<bool> = known.collect();
        result(vec![
            ("n", whole([late.len() as f64])),
            ("late", whole([late.iter().filter(|l| **l).count() as f64])),
            // An event has its own key, so no later event shares its contacts: one state a key.
            ("inexact", whole([0.0])),
        ])
    }

    /// Every row counts for itself: `event_id` is the key of the table.
    fn independence(&self) -> QueryResult {
        let n = (0..self.data.rows()).filter(|i| self.y(*i).is_some());
        let n = n.count() as f64;
        result(vec![
            ("n", whole([n])),
            ("entities", whole([n])),
            ("crowded", real([1.0])),
            ("claimed", whole([n])),
            ("other", whole([0.0])),
        ])
    }

    /// The block `i` of a forecast happened on day `i`.
    fn blocks(&self) -> QueryResult {
        let losses = self.data.losses.as_ref().unwrap();
        let day = |l: &(String, f64, f64)| l.0.parse::<f64>().unwrap() * 86_400.0;
        result(vec![
            ("block", text(losses.iter().map(|l| l.0.clone()))),
            ("first", real(losses.iter().map(day))),
            ("last", real(losses.iter().map(|l| day(l) + 3_600.0))),
        ])
    }

    fn losses(&self) -> QueryResult {
        let losses = self.data.losses.as_ref().unwrap();
        result(vec![
            ("block", text(losses.iter().map(|l| l.0.clone()))),
            ("outcome", real(losses.iter().map(|l| l.1))),
            ("prediction", real(losses.iter().map(|l| l.2))),
        ])
    }
}

fn step(unit: &str) -> i64 {
    match unit {
        "hour" => 3_600_000,
        "day" => DAY,
        "week" => 7 * DAY,
        other => panic!("no such unit {other}"),
    }
}

/// Answers every query of a plan by its key.
pub fn evidence(plan: &EvidencePlan, claim: &Claim, data: &Data) -> EvidenceSet {
    let engine = Engine { data, claim };
    plan.queries
        .iter()
        .filter_map(|query| {
            let key = query.key.as_str();
            let (head, name) = key.split_once(':').unwrap_or((key, ""));
            let parts: Vec<&str> = head.split('.').collect();
            let own = |name: &str| name.trim_start_matches("events.").to_owned();
            let result = match parts.as_slice() {
                ["fb1", "series", unit] => engine.series(unit, &query.sql.to_string()),
                ["fb1", "sibling", unit] => engine.sibling(unit),
                ["fb1", "manifest", unit] => engine.manifest(unit),
                ["fb1" | "fb3", "claim", repair, ..] => engine.repeated(repair)?,
                ["fb1", "scale", _] => engine.scale(),
                ["fb1", "independence"] => engine.independence(),
                ["fb1", "blocks"] => engine.blocks(),
                ["fb2", "base"] => engine.base(),
                ["fb2", "z", _] => engine.grouped(&[&own(name)]),
                ["fb2", "pair", _, _] => {
                    let (a, b) = name.split_once(',').unwrap();
                    engine.grouped(&[&own(a), &own(b)])
                }
                ["fb3", "linear", _] => engine.linear(),
                ["fb3", "overlap"] => engine.overlap(),
                ["fb3", "children", _] => engine.children(),
                ["fb3", check, _] => engine.leakage(check, name),
                ["fb4", "losses"] => engine.losses(),
                ["fb5", "entities"] => engine.entities(),
                other => panic!("no such query {other:?}"),
            };
            Some((query.key.clone(), result))
        })
        .collect()
}
