//! Which rows a source holds, whatever columns it has (`11f`, H-2).
//!
//! The lineage of VLT-51 is made of column names, so one more column would start M and the looks
//! again. The sketch of a table has a sample of its rows for each column that can name them: the 128
//! values that a fixed order puts first, and a hash of the attributes of each. The order depends on
//! the value only, so a table with more rows, fewer rows or other columns gives mostly the same
//! sample.
//!
//! Two tables hold the same rows if an attribute has the same values for the same keys. Keys alone
//! say nothing, because every shop has an order 17, unless they are one of a kind. If a shared key
//! has other values in every attribute that could agree, the rows are others. If there is nothing to
//! compare, for example because every informative column was replaced, nobody can tell. The ledger
//! then counts what it has rather than nothing ([`Population::NotExcluded`]), whatever the tables are
//! called.
//!
//! The sample is taken from both sides of the split. It never leaves the ledger: agents see
//! neither it nor what it was compared with.

use std::{
    cmp::Reverse,
    collections::{BTreeSet, HashMap},
};

use datafusion::arrow::compute::cast;
use localrsi_sql_vault::ENTITY_BUCKET_FUNCTION;
use localrsi_types::{
    data::{
        ColumnAccess, LogicalType, QueryLimits, SchemaCatalog, SqlDialect, TableClass,
        VaultSplitSpec,
    },
    error::{DataError, QueryFailure},
};

use crate::{
    backend::Backend,
    names, plan, sql,
    survey::{Survey, Surveyed},
};

/// Rows in a sample.
const KEYS: usize = 128;
/// Attributes that a sample keeps. All are read, and the ones that say the most are kept.
const COLUMNS: usize = 24;
/// Columns of a table that are sampled as its key. The split's own comes first. A new column may be
/// the better key, and must not push out the one that an earlier sketch has.
const HANDLES: usize = 6;
/// Names of columns that a sketch keeps.
const NAMES: usize = 256;
/// Attributes per statement, and fewer if there was too little memory for that.
const AT_ONCE: [usize; 2] = [128, 16];
/// Characters of an attribute that count.
const PREFIX: usize = 256;
/// Fewer common keys prove nothing.
const COMMON: usize = 8;
/// How surprising the agreement of two attributes has to be, in bits. Any two may be compared, so
/// that a new name changes nothing, and then it takes as much as 40 equal tosses of a coin. Two of the
/// same name are one comparison and not hundreds.
const ANY_NAME: f64 = 40.0;
const SAME_NAME: f64 = 16.0;
/// Shares of values that were changed since, to try.
const CHANGED: [f64; 5] = [1.0 / 64.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0];
/// A key is one of a kind, as a UUID or an address, if it is long and its characters are not
/// predictable. An order number with leading zeros is long as well.
const UNIQUE_LENGTH: usize = 16;
const UNIQUE_BITS: f64 = 48.0;

/// First byte of a sketch. 1 is one key of a table, without any names. The ledger has a sketch that
/// is only a 0 for a lineage that was charged before there were sketches.
const NAMELESS: u8 = 1;
const VERSION: u8 = 2;
/// Of the comparison. The ledger keeps it with every link. Up to 2, a table with another name had
/// other rows unless they were shown to be the same.
pub const POPULATION_VERSION: u32 = 3;

const LIMITS: QueryLimits = QueryLimits {
    max_rows: KEYS as u32,
    max_result_bytes: 16 * 1024 * 1024,
    timeout_ms: 3_600_000,
};

/// What two sketches say about the rows behind them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Population {
    /// The same rows.
    Same,
    /// Tables that look like one, but nothing that both have can show it. A charge on one of them
    /// counts for the other.
    NotExcluded,
    /// Other rows.
    Other,
}

#[derive(Debug, Clone, PartialEq)]
struct Attribute {
    name: u32,
    /// One value per key. 0 is `NULL`.
    cells: Vec<u32>,
}

/// The sample by one key.
#[derive(Debug, Clone, PartialEq, Default)]
struct Sample {
    name: u32,
    /// Nobody else has its values.
    unique: bool,
    /// A value can be in several rows. Its attributes are then the smallest ones of these, and
    /// change if there are more rows.
    repeats: bool,
    /// Ascending. Empty if there was too little memory to find them.
    keys: Vec<u64>,
    attributes: Vec<Attribute>,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Sketch {
    table: u32,
    /// Of all columns, ascending.
    names: Vec<u32>,
    samples: Vec<Sample>,
}

fn digest(text: &str) -> u64 {
    let hash = blake3::hash(text.as_bytes());
    let head = hash.as_bytes().iter().take(8);
    head.fold(0, |value, byte| value << 8 | u64::from(*byte))
}

fn cell(text: &str) -> u32 {
    (digest(text) as u32).max(1)
}

/// What the samples by one key say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Finding {
    Same,
    /// The keys are shared and an attribute that could agree does not.
    Refuted,
    /// The keys are shared, and no attribute says enough.
    Open,
    /// One of them could not be read.
    Missing,
    /// Other keys.
    Disjoint,
}

/// `OrderID` and `order_id` are one name.
fn named(name: &str) -> u32 {
    cell(&names::words(name).join("_"))
}

fn frequencies<T: std::hash::Hash + Eq>(values: impl Iterator<Item = T>) -> (HashMap<T, f64>, f64) {
    let (mut seen, mut all) = (HashMap::<T, f64>::new(), 0.0);
    for value in values {
        *seen.entry(value).or_default() += 1.0;
        all += 1.0;
    }
    (seen, all)
}

/// Bits per value.
fn entropy<T: std::hash::Hash + Eq>(values: impl Iterator<Item = T>) -> f64 {
    let (seen, all) = frequencies(values);
    seen.values().map(|n| n / all * (all / n).log2()).sum()
}

/// Whether nobody else can have these keys by accident.
fn is_unique(keys: &[&str]) -> bool {
    let letter = |at: usize| entropy(keys.iter().map(move |key| key.as_bytes().get(at)));
    let bits: f64 = (0..PREFIX).map(letter).sum();
    keys.iter().all(|key| key.len() >= UNIQUE_LENGTH) && bits >= UNIQUE_BITS
}

impl Sample {
    /// `rows` are the keys with one cell per name.
    fn of(
        (name, repeats): (u32, bool),
        names: &[u32],
        mut rows: Vec<(String, Vec<Option<String>>)>,
    ) -> Self {
        rows.sort_by_cached_key(|(key, _)| digest(key));
        rows.dedup_by_key(|(key, _)| digest(key));
        let column = |at: usize| rows.iter().map(move |(_, cells)| cells.get(at)?.as_deref());
        // An attribute that has the key in it is the key again. A constant says nothing, however
        // many there are of them, and must not take the place of one that does.
        let number = |text: &str| text.trim_start_matches('0').to_owned();
        let is_key = |at: usize| {
            let mut pairs = rows.iter().zip(column(at));
            pairs.all(|((key, _), text)| {
                text.is_none_or(|text| text.contains(key.as_str()) || number(text) == number(key))
            })
        };
        let mut attributes: Vec<(f64, Attribute)> = names
            .iter()
            .enumerate()
            .filter(|(at, _)| !is_key(*at))
            .map(|(at, name)| {
                let cells: Vec<u32> = column(at).map(|text| text.map_or(0, cell)).collect();
                let bits = entropy(cells.iter());
                (bits, Attribute { name: *name, cells })
            })
            .filter(|(bits, _)| *bits > 0.0)
            .collect();
        attributes.sort_by(|(a, one), (b, other)| b.total_cmp(a).then(one.name.cmp(&other.name)));
        attributes.truncate(COLUMNS);
        let keys: Vec<&str> = rows.iter().map(|(key, _)| key.as_str()).collect();
        Self {
            name,
            unique: is_unique(&keys),
            repeats,
            keys: keys.iter().map(|key| digest(key)).collect(),
            attributes: attributes.into_iter().map(|(_, a)| a).collect(),
        }
    }

    fn compare(&self, other: &Self) -> Finding {
        if self.keys.is_empty() || other.keys.is_empty() {
            return Finding::Missing;
        }
        let common = self.keys.iter().enumerate();
        let common = common.filter_map(|(at, key)| Some((at, other.keys.binary_search(key).ok()?)));
        let common: Vec<(usize, usize)> = common.collect();
        if common.len() < COMMON {
            return Finding::Disjoint;
        }
        if self.unique && other.unique {
            return Finding::Same;
        }
        let mut found = Finding::Open;
        for mine in &self.attributes {
            for theirs in &other.attributes {
                let same_name = mine.name == theirs.name && mine.name != 0;
                let needed = if same_name { SAME_NAME } else { ANY_NAME };
                let (mine, theirs) = (&mine.cells, &theirs.cells);
                if evidence(mine, theirs, &common) >= needed {
                    return Finding::Same;
                }
                // It could have agreed if each of them says enough about itself.
                if same_name
                    && evidence(mine, mine, &twice(common.iter().map(|(at, _)| *at))) >= needed
                    && evidence(theirs, theirs, &twice(common.iter().map(|(_, at)| *at))) >= needed
                {
                    found = Finding::Refuted;
                }
            }
        }
        found
    }
}

fn twice(rows: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    rows.map(|at| (at, at)).collect()
}

/// How much better the values for the common keys fit to one column, of which a share was changed,
/// than to two columns that have nothing to do with each other, in bits. A rare value says more than
/// a frequent one, and a constant says nothing.
fn evidence(mine: &[u32], theirs: &[u32], common: &[(usize, usize)]) -> f64 {
    let (seen, all) = frequencies(mine.iter().chain(theirs));
    let (mut equal, mut unequal) = (Vec::with_capacity(common.len()), 0.0);
    for (left, right) in common {
        match (mine.get(*left), theirs.get(*right)) {
            (Some(left), Some(right)) if left == right => {
                equal.push(all / seen.get(left).copied().unwrap_or(all));
            }
            _ => unequal += 1.0,
        }
    }
    let fit = |changed: f64| {
        let kept = equal
            .iter()
            .map(|rarity| ((1.0 - changed) * rarity + changed).log2());
        kept.sum::<f64>() + unequal * changed.log2()
    };
    CHANGED.map(fit).into_iter().fold(0.0, f64::max)
}

/// Reads what [`Sketch::encode`] wrote.
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }

    fn byte(&mut self) -> Option<usize> {
        self.take().map(|[byte]| usize::from(byte))
    }

    fn word(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }

    fn words(&mut self, count: usize) -> Option<Vec<u32>> {
        (0..count).map(|_| self.word()).collect()
    }

    fn longs(&mut self, count: usize) -> Option<Vec<u64>> {
        let long = |_| self.take().map(u64::from_le_bytes);
        (0..count).map(long).collect()
    }
}

impl Sketch {
    /// Little endian: the version, the table, its columns, and per sample the key, whether it is
    /// unique (1) and repeats (2), the numbers of keys and attributes, the keys, and the attributes with their names.
    fn encode(&self) -> Vec<u8> {
        let mut bytes = vec![VERSION];
        bytes.extend(self.table.to_le_bytes());
        bytes.extend((self.names.len() as u16).to_le_bytes());
        for name in &self.names {
            bytes.extend(name.to_le_bytes());
        }
        bytes.push(self.samples.len() as u8);
        for sample in &self.samples {
            bytes.extend(sample.name.to_le_bytes());
            let counts = [sample.keys.len() as u8, sample.attributes.len() as u8];
            bytes.push(u8::from(sample.unique) | u8::from(sample.repeats) << 1);
            bytes.extend(counts);
            for key in &sample.keys {
                bytes.extend(key.to_le_bytes());
            }
            for attribute in &sample.attributes {
                bytes.extend(attribute.name.to_le_bytes());
                for cell in &attribute.cells {
                    bytes.extend(cell.to_le_bytes());
                }
            }
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut bytes = Bytes(bytes);
        let sketch = match bytes.take::<1>()? {
            [NAMELESS] => {
                let (count, columns) = (bytes.byte()?, bytes.byte()?);
                let keys = bytes.longs(count)?;
                let cells = (0..columns).map(|_| bytes.words(count));
                let attribute = |cells| {
                    Some(Attribute {
                        name: 0,
                        cells: cells?,
                    })
                };
                let attributes = cells.map(attribute).collect::<Option<_>>()?;
                let sample = Sample {
                    keys,
                    attributes,
                    ..Sample::default()
                };
                Self {
                    samples: vec![sample],
                    ..Self::default()
                }
            }
            [VERSION] => {
                let table = bytes.word()?;
                let names = u16::from_le_bytes(bytes.take()?);
                let names = bytes.words(usize::from(names))?;
                let samples = (0..bytes.byte()?).map(|_| {
                    let (name, flags) = (bytes.word()?, bytes.byte()?);
                    let (count, attributes) = (bytes.byte()?, bytes.byte()?);
                    let keys = bytes.longs(count)?;
                    let attributes = (0..attributes).map(|_| {
                        Some(Attribute {
                            name: bytes.word()?,
                            cells: bytes.words(count)?,
                        })
                    });
                    Some(Sample {
                        name,
                        unique: flags & 1 > 0,
                        repeats: flags & 2 > 0,
                        keys,
                        attributes: attributes.collect::<Option<_>>()?,
                    })
                });
                let samples = samples.collect::<Option<_>>()?;
                Self {
                    table,
                    names,
                    samples,
                }
            }
            _ => return None,
        };
        bytes.0.is_empty().then_some(sketch)
    }

    /// Whether the table has a column of this name. Of more names than it keeps, a sketch has the
    /// smallest ones, and a larger one may have been left out.
    fn may_have(&self, name: u32) -> bool {
        let left_out = self.names.len() == NAMES && self.names.last() < Some(&name);
        left_out
            || self.names.binary_search(&name).is_ok()
            || self.samples.iter().any(|sample| sample.name == name)
    }

    /// Whether more than half of the columns of the smaller one are in the other one too. When only
    /// one sketch hit the [`NAMES`] ceiling, columns of the smaller sketch that could have been
    /// truncated out of the larger one are treated conservatively via [`Self::may_have`].
    fn shares_columns(&self, other: &Self) -> bool {
        let overlap = |smaller: &[u32], larger: &Self| {
            smaller.is_empty()
                || smaller
                    .iter()
                    .filter(|name| larger.may_have(**name))
                    .count()
                    * 2
                    > smaller.len()
        };
        if self.names.len() < NAMES && other.names.len() == NAMES {
            return overlap(&self.names, other);
        }
        if other.names.len() < NAMES && self.names.len() == NAMES {
            return overlap(&other.names, self);
        }
        let kept = |names: &[u32], by: &[u32]| {
            let all = by.len() < NAMES;
            names
                .iter()
                .filter(|name| all || Some(*name) <= by.last())
                .count()
        };
        let shared = self.names.iter();
        let shared = shared.filter(|name| other.names.binary_search(name).is_ok());
        let least = kept(&self.names, &other.names).min(kept(&other.names, &self.names));
        least == 0 || shared.count() * 2 > least
    }

    /// Whether a column that names the rows of this table is in the other one, sampled there or not:
    /// better keys may have taken its place. One that names several rows counts if there is no other.
    fn has_a_key_of(&self, other: &Self) -> bool {
        let exact = other.samples.iter().any(|sample| !sample.repeats);
        let mut keys = other.samples.iter().filter(|s| !(exact && s.repeats));
        other.samples.is_empty() || keys.any(|key| self.may_have(key.name))
    }

    fn compare(&self, other: &Self) -> Population {
        let nameless = self.table == 0 || other.table == 0;
        // Findings by the same key, first of keys that name one row.
        let (mut exact, mut rough) = (Vec::new(), Vec::new());
        // The rows have the same keys in columns of different names, and nothing speaks against it.
        let (mut renamed, mut renamed_rough) = (false, false);
        for mine in &self.samples {
            for theirs in &other.samples {
                let finding = mine.compare(theirs);
                if finding == Finding::Same {
                    return Population::Same;
                }
                let repeats = mine.repeats || theirs.repeats;
                if nameless || mine.name == theirs.name {
                    let findings = if repeats { &mut rough } else { &mut exact };
                    findings.push(finding);
                } else if finding == Finding::Open {
                    if repeats {
                        renamed_rough = true;
                    } else {
                        renamed = true;
                    }
                }
            }
        }
        // The name of a table is the name of a file, which anybody can change. So another one alone
        // excludes nothing: the columns have to differ, or what names the rows (`11f`, H-2).
        let kin = || {
            let named_alike = self.table == other.table;
            let open_key = exact.contains(&Finding::Open) || rough.contains(&Finding::Open);
            let keyed_alike = || self.has_a_key_of(other) || other.has_a_key_of(self);
            self.shares_columns(other)
                && (named_alike || renamed || renamed_rough || open_key || keyed_alike())
        };
        if !nameless && !kin() {
            return Population::Other;
        }
        if renamed && exact.is_empty() {
            return Population::NotExcluded;
        }
        for findings in [&exact, &rough] {
            if findings.contains(&Finding::Refuted) {
                return Population::Other;
            }
            if findings.contains(&Finding::Open) {
                return Population::NotExcluded;
            }
        }
        let mut all = exact.iter().chain(&rough).peekable();
        if !renamed
            && !renamed_rough
            && all.peek().is_some()
            && all.all(|finding| *finding == Finding::Disjoint)
        {
            Population::Other
        } else {
            Population::NotExcluded
        }
    }
}

/// Whether two sketches of [`crate::SealedSource::populations`] were taken from the same rows. The
/// store of the Vault ledger compares with it (VLT-51). A sketch that this version cannot read
/// excludes nothing.
#[must_use]
pub fn compare_populations(one: &[u8], other: &[u8]) -> Population {
    match (Sketch::decode(one), Sketch::decode(other)) {
        (Some(one), Some(other)) => one.compare(&other),
        _ => Population::NotExcluded,
    }
}

const fn is_scalar(logical_type: &LogicalType) -> bool {
    !matches!(
        logical_type,
        LogicalType::Bytes | LogicalType::Json | LogicalType::Other { .. }
    )
}

/// The columns that name a row, the best first, and whether a value of theirs can come twice: the
/// key of the split, which the operator has reviewed, the primary key, every other one, and the time.
fn handles<'a>(table: &'a Surveyed, class: &'a TableClass) -> Vec<(&'a str, bool)> {
    let reviewed = match class {
        TableClass::Entity { column } => Some(column.as_str()),
        TableClass::Inherits { columns, .. } => match columns.as_slice() {
            [column] => Some(column.as_str()),
            _ => None,
        },
        TableClass::Temporal { .. } | TableClass::Static { .. } => None,
    };
    let keys = table.keys.iter();
    let mut keys: Vec<_> = keys
        .filter(|(_, facts)| facts.distinct >= COMMON as u64)
        .map(|(name, facts)| (name.as_str(), facts))
        .collect();
    keys.sort_by_key(|(name, facts)| {
        let first = (Some(*name) != reviewed, Some(*name) != table.single_key());
        (first, Reverse(facts.distinct), *name)
    });
    let time = match class {
        TableClass::Temporal { column } => Some(column.as_str()),
        _ => table.event_time.as_deref(),
    };
    // A time names a row badly, but it is there also when all keys are new.
    let time = time.filter(|time| keys.iter().all(|(name, _)| name != time));
    keys.truncate(HANDLES - usize::from(time.is_some()));
    let keys = keys.into_iter();
    keys.map(|(name, facts)| (name, facts.distinct < facts.non_null))
        .chain(time.map(|time| (time, true)))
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

/// The sampled values of one key, each with the smallest text of every attribute.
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

/// One sketch per table that the split divides. A table with reference data is left out: two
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
        let known = catalog.tables.iter().find(|t| t.table == entry.table);
        let surveyed = survey.position(&entry.table).map(|at| &survey.tables[at]);
        // A table without a sample has a sketch too, which says that nothing is known.
        let mut sketch = Sketch {
            table: named(&entry.table.name),
            ..Sketch::default()
        };
        if let (Some(known), Some(surveyed)) = (known, surveyed) {
            let names = known.columns.iter().map(|column| named(&column.name));
            let names: BTreeSet<u32> = names.collect();
            sketch.names = names.into_iter().take(NAMES).collect();
            // A withheld column names rows, by its hash, and says nothing about them.
            let attributes = known.columns.iter().filter(|column| {
                column.access == ColumnAccess::Clear && is_scalar(&column.logical_type)
            });
            let attributes: Vec<&str> = attributes.map(|c| c.name.as_str()).collect();
            let relation = sql::relation(&entry.table);
            for handle in handles(surveyed, &entry.class) {
                let sample = by_key(source, &relation, handle, &attributes).await?;
                if sample.is_none() {
                    tracing::warn!(
                        table = %entry.table,
                        "too little memory to sample the rows by one of the keys; another table that \
                         looks like this one counts as the same data in the Vault ledger"
                    );
                }
                let sample = sample.unwrap_or_else(|| Sample {
                    name: named(handle.0),
                    repeats: handle.1,
                    ..Sample::default()
                });
                // A key with few values names no row.
                if sample.keys.is_empty() || sample.keys.len() >= COMMON {
                    sketch.samples.push(sample);
                }
            }
        }
        sketches.push(sketch.encode());
    }
    Ok(sketches)
}

/// `None` if there is too little memory, however few attributes are read at once.
async fn by_key(
    source: &Backend,
    relation: &str,
    handle: (&str, bool),
    attributes: &[&str],
) -> Result<Option<Sample>, DataError> {
    let attributes = attributes.iter().copied().filter(|name| *name != handle.0);
    let attributes: Vec<&str> = attributes.collect();
    'narrower: for at_once in AT_ONCE {
        let mut rows = HashMap::<String, Vec<Option<String>>>::new();
        let mut parts: Vec<&[&str]> = attributes.chunks(at_once).collect();
        if parts.is_empty() {
            parts.push(&[]);
        }
        let mut read = 0;
        for part in parts {
            let statement = statement(relation, source.dialect(), handle, part);
            let batch = match source.fetch(&statement, LIMITS.max_rows, &LIMITS).await {
                Ok(fetched) => fetched.batch,
                Err(DataError::Execute {
                    kind: QueryFailure::ResourceLimit,
                }) => continue 'narrower,
                Err(error) => return Err(error),
            };
            for (key, cells) in cells(&batch)? {
                let row = rows.entry(key).or_default();
                row.resize(read, None);
                row.extend(cells);
            }
            read += part.len();
        }
        let names: Vec<u32> = attributes.iter().map(|name| named(name)).collect();
        let rows = rows.into_iter().collect();
        return Ok(Some(Sample::of((named(handle.0), handle.1), &names, rows)));
    }
    Ok(None)
}

type Row = (String, Vec<Option<String>>);

/// The keys of a batch, each with its attributes.
fn cells(batch: &arrow_array::RecordBatch) -> Result<Vec<Row>, DataError> {
    use arrow_array::{Array as _, cast::AsArray as _};
    let broken = || crate::reason::connect("a sample of the keys cannot be read");
    let text = batch
        .columns()
        .iter()
        .map(|column| cast(column, &arrow_schema::DataType::Utf8).map_err(|_| broken()));
    let text = text.collect::<Result<Vec<_>, _>>()?;
    let columns: Vec<_> = text
        .iter()
        .filter_map(|c| c.as_string_opt::<i32>())
        .collect();
    let [keys, attributes @ ..] = columns.as_slice() else {
        return Err(broken());
    };
    let value = |column: &arrow_array::StringArray, row: usize| {
        column.is_valid(row).then(|| column.value(row).to_owned())
    };
    let rows = (0..keys.len()).filter_map(|row| {
        let cells = attributes.iter().map(|column| value(column, row));
        Some((value(keys, row)?, cells.collect()))
    });
    Ok(rows.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed function of its arguments that looks random.
    fn draw(seed: u64, row: &str, below: u64) -> String {
        (digest(&format!("{seed}/{row}")) % below).to_string()
    }

    type Column<'a> = (&'a str, &'a dyn Fn(&str) -> String);

    /// What [`by_key`] reads of a table with these rows. The first name is the key.
    fn by(ids: &[String], key: &str, columns: &[Column<'_>]) -> Sample {
        let mut ids = ids.to_vec();
        ids.sort_by_cached_key(|id| digest(&format!("order {id}")));
        ids.truncate(KEYS);
        let rows = ids.into_iter().map(|id| {
            let cells = columns.iter().map(|(_, value)| Some(value(&id)));
            let cells = cells.collect();
            (id, cells)
        });
        let names: Vec<u32> = columns.iter().map(|(name, _)| named(name)).collect();
        Sample::of((named(key), false), &names, rows.collect())
    }

    fn table(name: &str, columns: &[&str], samples: Vec<Sample>) -> Vec<u8> {
        let names: BTreeSet<u32> = columns.iter().map(|name| named(name)).collect();
        let sketch = Sketch {
            table: named(name),
            names: names.into_iter().take(NAMES).collect(),
            samples,
        };
        sketch.encode()
    }

    fn orders(ids: &[String], columns: &[Column<'_>]) -> Vec<u8> {
        let mut names = vec!["order_id"];
        names.extend(columns.iter().map(|(name, _)| *name));
        table("orders", &names, vec![by(ids, "order_id", columns)])
    }

    fn numbers(n: u64) -> Vec<String> {
        (1..=n).map(|id| id.to_string()).collect()
    }

    fn verdict(one: &[u8], other: &[u8]) -> Population {
        let there = compare_populations(one, other);
        assert_eq!(there, compare_populations(other, one));
        there
    }

    #[test]
    fn h2_other_columns_and_more_rows_are_the_same_population() {
        let sold = |id: &str| draw(1, id, 2);
        let age = |id: &str| draw(2, id, 90);
        let weather = |id: &str| draw(3, id, 5);
        let (some, twice, third) = (numbers(3_000), numbers(6_000), numbers(1_000));
        let first = orders(&some, &[("sold", &sold), ("age", &age)]);
        let cases: [(&str, &[String], &[Column<'_>]); 6] = [
            (
                "one more",
                &some,
                &[("sold", &sold), ("age", &age), ("w", &weather)],
            ),
            ("one less", &some, &[("sold", &sold)]),
            ("another order", &some, &[("w", &weather), ("age", &age)]),
            ("a new name", &some, &[("years", &age), ("w", &weather)]),
            ("twice the rows", &twice, &[("w", &weather), ("age", &age)]),
            ("a third of them", &third, &[("w", &weather), ("age", &age)]),
        ];
        for (what, ids, columns) in cases {
            assert_eq!(
                verdict(&first, &orders(ids, columns)),
                Population::Same,
                "{what}"
            );
        }
    }

    /// `11f`, H-2: constants say nothing. 31 or 32 of them, or 300, do not hide what does.
    #[test]
    fn h2_constant_columns_change_nothing() {
        let age = |id: &str| draw(2, id, 90);
        let constant = |_: &str| "EUR".to_owned();
        let names: Vec<String> = (0..300).map(|at| format!("a{at:03}")).collect();
        let wide = |constants: usize| {
            let constants = names.iter().take(constants);
            let mut columns: Vec<Column<'_>> = constants
                .map(|name| (name.as_str(), &constant as _))
                .collect();
            columns.push(("zz_age", &age));
            orders(&numbers(500), &columns)
        };
        for (one, other) in [(31, 32), (0, 300), (127, 128)] {
            assert_eq!(verdict(&wide(one), &wide(other)), Population::Same);
        }
    }

    /// `11f`, H-2: 128 short keys and one attribute that is almost always the same.
    #[test]
    fn h2_three_rare_values_are_enough() {
        let ids = numbers(KEYS as u64);
        let rare = |id: &str| u8::from(["17", "60", "101"].contains(&id)).to_string();
        let constant = |_: &str| "1".to_owned();
        let first = orders(&ids, &[("rare", &rare)]);
        let later = orders(&ids, &[("rare", &rare), ("version", &constant)]);
        assert_eq!(verdict(&first, &later), Population::Same);
        // One rare value proves nothing, but nothing speaks against it either.
        let once = |id: &str| u8::from(id == "17").to_string();
        let first = orders(&ids, &[("rare", &once)]);
        let later = orders(&ids, &[("rare", &once), ("version", &constant)]);
        assert_eq!(verdict(&first, &later), Population::NotExcluded);
        // And if there is only the key.
        let later = orders(&ids, &[("version", &constant)]);
        assert_eq!(verdict(&orders(&ids, &[]), &later), Population::NotExcluded);
    }

    /// `11f`, H-2: long keys are not one of a kind if anybody would count like that.
    #[test]
    fn h2_padded_numbers_with_other_measurements_are_other_rows() {
        let ids: Vec<String> = (1..=5_000).map(|id| format!("{id:016}")).collect();
        let shop = |seed: u64| {
            let amount = move |id: &str| draw(seed, id, 5_000);
            let region = move |id: &str| draw(seed + 1, id, 6);
            let number = |id: &str| id.trim_start_matches('0').to_owned();
            let columns: [Column<'_>; 3] = [
                ("amount", &amount),
                ("region", &region),
                ("number", &number),
            ];
            orders(&ids, &columns)
        };
        assert_eq!(verdict(&shop(1), &shop(1)), Population::Same);
        assert_eq!(verdict(&shop(1), &shop(7)), Population::Other);
        // Other things were measured, so no column can agree.
        let (heat, wind) = (|id: &str| draw(8, id, 40), |id: &str| draw(9, id, 12));
        let weather = orders(&ids, &[("temperature", &heat), ("wind", &wind)]);
        assert_eq!(verdict(&shop(1), &weather), Population::Other);
        assert!(!by(&ids, "order_id", &[]).unique);
    }

    /// Unrelated tables have the IDs 1 to n as well, and attributes with few values.
    #[test]
    fn h2_the_same_keys_are_not_the_same_population() {
        let ids = numbers(2_000);
        for seed in 0..200 {
            let shop = |shop: u64| {
                let coin = move |id: &str| draw(seed * 10 + shop, id, 2);
                let rare =
                    move |id: &str| u8::from(draw(seed * 10 + shop + 2, id, 12) == "0").to_string();
                let age = move |id: &str| draw(seed * 10 + shop + 4, id, 90);
                let same = |_: &str| "EUR".to_owned();
                let copy = str::to_owned;
                let columns: [Column<'_>; 5] = [
                    ("coin", &coin),
                    ("rare", &rare),
                    ("age", &age),
                    ("currency", &same),
                    ("copy", &copy),
                ];
                orders(&ids, &columns)
            };
            assert_eq!(verdict(&shop(0), &shop(1)), Population::Other, "{seed}");
        }
    }

    /// The same identifiers are the same entities, whatever was measured, if nobody else has them.
    #[test]
    fn h2_a_key_that_is_one_of_a_kind_is_enough() {
        let long = |ids: std::ops::Range<u64>| -> Vec<String> {
            ids.map(|id| format!("{:016x}", digest(&id.to_string())))
                .collect()
        };
        let (one, two) = (|id: &str| draw(1, id, 9), |id: &str| draw(2, id, 9));
        let first = orders(&long(0..500), &[("a", &one)]);
        let same = orders(&long(0..500), &[("a", &two)]);
        assert_eq!(verdict(&first, &same), Population::Same);
        let other = orders(&long(500..1_000), &[("a", &one)]);
        assert_eq!(verdict(&first, &other), Population::Other);
    }

    /// `11f`, H-2: a new column may be the better key. The one of the earlier sketch is still there.
    #[test]
    fn h2_a_new_key_does_not_displace_the_old_one() {
        let ids = numbers(1_000);
        let age = |id: &str| draw(2, id, 90);
        let columns: [Column<'_>; 1] = [("age", &age)];
        let names = ["order_id", "age", "scan_id"];
        let scans: Vec<String> = ids.iter().map(|id| draw(5, id, 1 << 40)).collect();
        let new = by(&scans, "scan_id", &[]);
        let first = table("orders", &names[..2], vec![by(&ids, "order_id", &columns)]);
        let both = vec![new.clone(), by(&ids, "order_id", &columns)];
        assert_eq!(
            verdict(&first, &table("orders", &names, both)),
            Population::Same
        );
        // Only the new one was sampled: the names say that it can be the same table.
        let only = table("orders", &names, vec![new]);
        assert_eq!(verdict(&first, &only), Population::NotExcluded);
        // Also under another name, because the old key is still a column.
        let elsewhere = table("scans", &names, vec![by(&scans, "scan_id", &[])]);
        assert_eq!(verdict(&first, &elsewhere), Population::NotExcluded);
        // Without it, and with as few common columns, it is another table.
        let names = ["scan_id", "age", "lane"];
        let elsewhere = table("scans", &names, vec![by(&scans, "scan_id", &[])]);
        assert_eq!(verdict(&first, &elsewhere), Population::Other);
    }

    /// `11f` round 3, H-2: another file name says nothing about the rows. If they cannot be told
    /// apart, the count goes on, whatever else has another name and however many constants were added.
    #[test]
    fn h2_a_new_table_name_excludes_nothing() {
        let ids = numbers(1_000);
        let rare = |id: &str| u8::from(id == "17").to_string();
        let region = |id: &str| if id == "101" { "east" } else { "west" }.to_owned();
        let constant = |_: &str| "1".to_owned();
        let weak: [Column<'_>; 2] = [("region", &region), ("refunded", &rare)];
        let sketch = |name: &str, key: &str, ids: &[String], columns: &[Column<'_>]| {
            let mut names = vec![key];
            names.extend(columns.iter().map(|(name, _)| *name));
            table(name, &names, vec![by(ids, key, columns)])
        };
        let first = sketch("orders", "order_id", &ids, &weak);
        let extra: Vec<String> = (0..300).map(|at| format!("v{at:03}")).collect();
        for constants in [0, 1, 40, 300] {
            let mut wider = weak.to_vec();
            wider.extend(
                extra[..constants]
                    .iter()
                    .map(|n| (n.as_str(), &constant as _)),
            );
            for (name, key) in [
                ("orders", "order_id"),
                ("exports", "order_id"),
                ("exports", "id"),
            ] {
                let later = sketch(name, key, &ids, &wider);
                let found = verdict(&first, &later);
                assert_eq!(found, Population::NotExcluded, "{name} {key} {constants}");
            }
        }

        // Rows that can be told apart are others under any name: they have other keys, or the same
        // keys and other values.
        let later: Vec<String> = (5_001..6_000).map(|id| id.to_string()).collect();
        let age = |id: &str| draw(1, id, 90);
        let other_age = |id: &str| draw(2, id, 90);
        let known = sketch("people", "id", &ids, &[("age", &age), ("gone", &rare)]);
        for name in ["orders", "exports"] {
            let others = sketch(name, "order_id", &later, &weak);
            assert_eq!(verdict(&first, &others), Population::Other, "{name}");
            let others = sketch(name, "id", &ids, &[("age", &other_age), ("gone", &rare)]);
            assert_eq!(verdict(&known, &others), Population::Other, "{name}");
        }
        // So are small tables of two shops that have nothing in common but the numbers of their rows,
        // or a few general columns.
        let few = numbers(40);
        let stores = sketch("stores", "store_id", &few, &weak);
        let wards = sketch("wards", "ward_id", &few, &[("floor", &rare)]);
        assert_eq!(verdict(&stores, &wards), Population::Other);
        let many: Vec<String> = numbers(5_000).split_off(100);
        let customers = sketch("customers", "customer_id", &many, &weak);
        assert_eq!(verdict(&stores, &customers), Population::Other);
    }

    /// `11f` round 4, H-2: a renamed table whose entity key was also renamed and now repeats
    /// (e.g. one duplicate row or a repeating split key) still preserves uncertainty instead of
    /// silently resetting the ledger. Disjoint populations remain `Other`.
    #[test]
    fn h2_renamed_repeated_key_and_wide_truncation_exclude_nothing() {
        let ids = numbers(1_000);
        let rare = |id: &str| u8::from(id == "17").to_string();
        let region = |id: &str| if id == "101" { "east" } else { "west" }.to_owned();
        let constant = |_: &str| "1".to_owned();
        let weak: [Column<'_>; 2] = [("region", &region), ("refunded", &rare)];

        // 1. Unique key -> renamed repeating key on a renamed table.
        let first = table(
            "orders",
            &["order_id", "region", "refunded"],
            vec![by(&ids, "order_id", &weak)],
        );
        let mut repeated = by(&ids, "purchase_id", &weak);
        repeated.repeats = true;
        let second = table(
            "exports",
            &["purchase_id", "region", "refunded", "version"],
            vec![repeated.clone()],
        );
        assert_eq!(verdict(&first, &second), Population::NotExcluded);

        // 2. Repeating key on both sides, renamed table and renamed key.
        let mut first_rep = by(&ids, "order_id", &weak);
        first_rep.repeats = true;
        let first_repeating = table(
            "orders",
            &["order_id", "region", "refunded"],
            vec![first_rep],
        );
        assert_eq!(verdict(&first_repeating, &second), Population::NotExcluded);

        // 3. Multi-key table retaining repeating split key while replacing surrogate key.
        let surrogates: Vec<String> = (50_000..51_000).map(|n| n.to_string()).collect();
        let mut cust_a = by(&ids, "customer_id", &weak);
        cust_a.repeats = true;
        let mut cust_b = by(&ids, "customer_id", &weak);
        cust_b.repeats = true;
        let multi_old = table(
            "orders",
            &["order_id", "customer_id", "region", "refunded"],
            vec![by(&ids, "order_id", &weak), cust_a],
        );
        let multi_new = table(
            "exports",
            &["export_id", "customer_id", "region", "refunded"],
            vec![by(&surrogates, "export_id", &weak), cust_b],
        );
        assert_eq!(verdict(&multi_old, &multi_new), Population::NotExcluded);

        // 4. Wide table (> NAMES=256 columns) + renamed table + renamed key.
        let extra: Vec<String> = (0..500).map(|at| format!("const_col_{at:03}")).collect();
        let mut cols: Vec<&str> = vec!["purchase_id", "region", "refunded"];
        cols.extend(extra.iter().map(String::as_str));
        let mut attrs: Vec<Column<'_>> = weak.to_vec();
        attrs.extend(extra.iter().map(|n| (n.as_str(), &constant as _)));
        let mut wide_rep = by(&ids, "purchase_id", &attrs);
        wide_rep.repeats = true;
        let wide_renamed = table("exports", &cols, vec![wide_rep]);
        assert_eq!(verdict(&first, &wide_renamed), Population::NotExcluded);

        // 5. Surrogate reusing the original key name while original IDs survive under a new name
        //    (both unique and repeating renamed handles).
        let disjoint_ids: Vec<String> = (5_001..6_000).map(|n| n.to_string()).collect();
        for repeats in [false, true] {
            let mut kept_old = by(&ids, "purchase_id", &weak);
            kept_old.repeats = repeats;
            let reused = table(
                "exports",
                &["order_id", "purchase_id", "region", "refunded"],
                vec![by(&disjoint_ids, "order_id", &weak), kept_old],
            );
            assert_eq!(verdict(&first, &reused), Population::NotExcluded);
        }

        // 6. Negative checks: disjoint keys or refuted attributes remain Other even when repeating.
        let mut disjoint_rep = by(&disjoint_ids, "purchase_id", &weak);
        disjoint_rep.repeats = true;
        let disjoint = table(
            "exports",
            &["purchase_id", "region", "refunded"],
            vec![disjoint_rep],
        );
        assert_eq!(verdict(&first, &disjoint), Population::Other);
    }

    /// `11f`, H-2: without a sample nobody can tell, and that is no reason to start again.
    #[test]
    fn h2_a_key_that_could_not_be_read_excludes_nothing() {
        let ids = numbers(1_000);
        let (age, other) = (|id: &str| draw(2, id, 90), |id: &str| draw(3, id, 90));
        let missing = Sample {
            name: named("order_id"),
            ..Sample::default()
        };
        let read = orders(&ids, &[("age", &age)]);
        let missed = table("orders", &["order_id", "age", "x"], vec![missing.clone()]);
        assert_eq!(verdict(&read, &missed), Population::NotExcluded);
        assert_eq!(verdict(&missed, &missed), Population::NotExcluded);
        // A new name of the table does not say more.
        let renamed = table("exports", &["order_id", "age", "x"], vec![missing.clone()]);
        assert_eq!(verdict(&read, &renamed), Population::NotExcluded);
        let patients = table("patients", &["patient_id", "age"], vec![missing]);
        assert_eq!(verdict(&read, &patients), Population::Other);
        // An empty table has no sample at all.
        let empty = table("orders", &["order_id", "age"], Vec::new());
        assert_eq!(verdict(&read, &empty), Population::NotExcluded);
        // The smallest attributes of a value that repeats change with more rows. A key that names
        // one row decides.
        let mut by_day = by(&ids, "day", &[("age", &other)]);
        by_day.repeats = true;
        let days = |sample: Sample, by_day: Sample| {
            table("orders", &["order_id", "age", "day"], vec![sample, by_day])
        };
        let first = days(by(&ids, "order_id", &[]), by(&ids, "day", &[("age", &age)]));
        let grown = days(by(&ids, "order_id", &[]), by_day);
        assert_eq!(verdict(&first, &grown), Population::NotExcluded);
    }

    #[test]
    fn a_sketch_survives_the_ledger_and_a_broken_one_excludes_nothing() {
        let age = |id: &str| draw(1, id, 50);
        let bytes = orders(&numbers(300), &[("age", &age)]);
        assert_eq!(Sketch::decode(&bytes).unwrap().encode(), bytes);
        for broken in [
            &bytes[1..],
            &bytes[..bytes.len() - 1],
            &[],
            &[0],
            &[9, 0, 0],
        ] {
            assert_eq!(verdict(broken, &bytes), Population::NotExcluded);
        }
    }

    /// What the first version wrote: the keys and attributes of one key column, without names.
    #[test]
    fn a_sketch_without_names_is_still_compared() {
        let nameless = |bytes: &[u8]| {
            let sample = Sketch::decode(bytes).unwrap().samples.remove(0);
            let counts = [sample.keys.len() as u8, sample.attributes.len() as u8];
            let mut old = vec![NAMELESS, counts[0], counts[1]];
            old.extend(sample.keys.iter().flat_map(|key| key.to_le_bytes()));
            let cells = sample.attributes.iter().flat_map(|a| &a.cells);
            old.extend(cells.flat_map(|cell| cell.to_le_bytes()));
            old
        };
        let (age, coin) = (|id: &str| draw(1, id, 50), |id: &str| draw(2, id, 2));
        let new = orders(&numbers(300), &[("age", &age), ("coin", &coin)]);
        let old = nameless(&new);
        assert_eq!(verdict(&old, &new), Population::Same);
        assert_eq!(verdict(&old, &old), Population::Same);
        let other = orders(&numbers(300), &[("coin", &|id: &str| draw(3, id, 2))]);
        assert_eq!(verdict(&old, &other), Population::NotExcluded);
        let letters: Vec<String> = numbers(300).iter().map(|id| format!("x{id}")).collect();
        let other = orders(&letters, &[("age", &age)]);
        assert_eq!(verdict(&old, &other), Population::Other);
    }
}
