//! Query results as plain values.
//!
//! This crate has no Arrow dependency of its own. It reads batches through the methods of the
//! types that `localrsi-types` hands out, and tells column types apart by their printed names.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use async_trait::async_trait;
use localrsi_types::{
    data::QueryResult,
    error::{SandboxError, VerifyError},
    num::FiniteF64,
    sandbox::{SandboxExecutor, SandboxLimits, TransformSpec},
    verify::{Moments, SampleShape, TestSample},
};

/// INJ-03.
const SHOWN_ROWS: usize = 50;
const SHOWN_BYTES: usize = 8 * 1_024;
const SHOWN_CHARS: usize = 256;
/// INJ-02.
const NAME_BYTES: usize = 63;
/// Levels of a contingency table. More is a key, not a category.
const MAX_LEVELS: usize = 1_000;
const MAX_REGRESSORS: usize = 32;
/// Rows of a forecast claim that may lack an outcome or a prediction, as in FB-4 (P2-H4).
const MAX_MISSING_LOSS_PERCENT: u64 = 5;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Cell {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// Also dates and times, in ISO form.
    Text(Box<str>),
    /// A type that nothing here can use.
    Other,
}

impl Cell {
    fn number(&self) -> Option<f64> {
        match self {
            Self::Int(value) => Some(*value as f64),
            Self::Float(value) => Some(*value),
            Self::Bool(value) => Some(f64::from(u8::from(*value))),
            _ => None,
        }
    }

    fn count(&self) -> Option<u64> {
        match self {
            Self::Int(value) => u64::try_from(*value).ok(),
            // `SUM` over integers is a decimal in Postgres.
            Self::Float(value) if value.fract() == 0.0 && (0.0..9e15).contains(value) => {
                Some(*value as u64)
            }
            _ => None,
        }
    }

    /// Labels of groups may have any type that has one spelling.
    fn label(&self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text.to_string()),
            Self::Int(value) => Some(value.to_string()),
            Self::Bool(value) => Some(value.to_string()),
            _ => None,
        }
    }

    fn json(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(value) => (*value).into(),
            Self::Int(value) => (*value).into(),
            Self::Float(value) if value.is_finite() => (*value).into(),
            Self::Float(value) => value.to_string().into(),
            Self::Text(text) => clean(text, SHOWN_CHARS).into(),
            Self::Other => "[binary]".into(),
        }
    }
}

/// Column by column.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Frame {
    pub(crate) names: Vec<String>,
    pub(crate) columns: Vec<Vec<Cell>>,
    pub(crate) rows: usize,
}

/// Everything that touches a batch. This crate cannot name Arrow's types, so tests implement this
/// and answer from memory.
#[async_trait]
pub(crate) trait Batches: Send + Sync {
    /// Computation. Called on a thread for that.
    fn read(&self, result: &QueryResult) -> Frame;

    /// Runs in a worker process, never here (SBX-01). `None` if the input is not one batch: the
    /// contract takes one, and this crate has no way to join several.
    async fn transform(
        &self,
        spec: &TransformSpec,
        limits: &SandboxLimits,
        input: &QueryResult,
    ) -> Option<Result<QueryResult, SandboxError>>;
}

pub(crate) struct ArrowBatches(pub(crate) Arc<dyn SandboxExecutor>);

#[async_trait]
impl Batches for ArrowBatches {
    fn read(&self, result: &QueryResult) -> Frame {
        Frame::read(result)
    }

    async fn transform(
        &self,
        spec: &TransformSpec,
        limits: &SandboxLimits,
        input: &QueryResult,
    ) -> Option<Result<QueryResult, SandboxError>> {
        let [batch] = &input.batches[..] else {
            return None;
        };
        let output = self.0.execute(spec, limits, batch.clone()).await;
        Some(output.map(|output| QueryResult {
            schema: output.batch.schema(),
            batches: vec![output.batch],
            receipt: input.receipt.clone(),
        }))
    }
}

/// All cells of one buffer of fixed-size values.
macro_rules! fixed {
    ($data:expr, $type:ty, $cell:expr) => {{
        let values = $data.buffer::<$type>(0);
        let cell = |(row, value): (usize, &$type)| {
            if $data.is_null(row) {
                Cell::Null
            } else {
                $cell(*value)
            }
        };
        values
            .iter()
            .take($data.len())
            .enumerate()
            .map(cell)
            .collect::<Vec<Cell>>()
    }};
}

/// All cells of an array of texts with offsets.
macro_rules! texts {
    ($data:expr, $offset:ty) => {{
        let (ends, bytes) = ($data.buffer::<$offset>(0), $data.buffers()[1].as_slice());
        let cell = |row: usize| match (ends[row] as usize, ends[row + 1] as usize) {
            _ if $data.is_null(row) => Cell::Null,
            (from, until) => text(bytes.get(from..until)),
        };
        (0..$data.len()).map(cell).collect::<Vec<Cell>>()
    }};
}

macro_rules! integers {
    ($data:expr, $kind:expr) => {
        match $kind {
            "Int8" => fixed!($data, i8, |value| Cell::Int(i64::from(value))),
            "Int16" => fixed!($data, i16, |value| Cell::Int(i64::from(value))),
            "Int32" => fixed!($data, i32, |value| Cell::Int(i64::from(value))),
            "Int64" => fixed!($data, i64, Cell::Int),
            "UInt8" => fixed!($data, u8, |value| Cell::Int(i64::from(value))),
            "UInt16" => fixed!($data, u16, |value| Cell::Int(i64::from(value))),
            "UInt32" => fixed!($data, u32, |value| Cell::Int(i64::from(value))),
            "UInt64" => fixed!($data, u64, |value| i64::try_from(value)
                .map_or(Cell::Float(value as f64), Cell::Int)),
            _ => vec![Cell::Other; $data.len()],
        }
    };
}

fn text(bytes: Option<&[u8]>) -> Cell {
    bytes
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .map_or(Cell::Other, |text| Cell::Text(text.into()))
}

/// The part between the first pair of parentheses, split at commas.
fn arguments(kind: &str) -> impl Iterator<Item = &str> {
    let inner = kind
        .split_once('(')
        .map_or("", |(_, rest)| rest.trim_end_matches(')'));
    inner.split(',').map(str::trim)
}

fn timestamp(value: i64, unit: &str) -> Cell {
    let time = match unit {
        "s" => jiff::Timestamp::from_second(value),
        "ms" => jiff::Timestamp::from_millisecond(value),
        "ns" => Ok(jiff::Timestamp::from_nanosecond(i128::from(value)).unwrap_or_default()),
        _ => jiff::Timestamp::from_microsecond(value),
    };
    time.map_or(Cell::Other, |time| Cell::Text(time.to_string().into()))
}

fn day(value: i64) -> Cell {
    match timestamp(value.saturating_mul(86_400), "s") {
        Cell::Text(time) => Cell::Text(time.split('T').next().unwrap_or_default().into()),
        other => other,
    }
}

fn column(result: &QueryResult, batch: usize, column: usize) -> Vec<Cell> {
    let mut data = result.batches[batch].column(column).to_data();
    if data.is_empty() {
        return Vec::new();
    }
    let mut kind = data.data_type().to_string();
    let mut keys = None;
    if kind.starts_with("Dictionary(") {
        keys = Some(integers!(data, arguments(&kind).next().unwrap_or_default()));
        data = data.child_data()[0].clone();
        kind = data.data_type().to_string();
    }
    let decimal = |digits: f64| {
        let scale: i32 = arguments(&kind)
            .nth(1)
            .and_then(|scale| scale.parse().ok())
            .unwrap_or(0);
        Cell::Float(digits / 10f64.powi(scale))
    };
    let base = kind.split('(').next().unwrap_or_default();
    let cells = match base {
        "Null" => vec![Cell::Null; data.len()],
        "Boolean" => {
            let bits = data.buffers()[0].as_slice();
            let bit = |row: usize| {
                let place = data.offset() + row;
                if data.is_null(row) {
                    Cell::Null
                } else {
                    Cell::Bool(bits[place / 8] >> (place % 8) & 1 == 1)
                }
            };
            (0..data.len()).map(bit).collect()
        }
        "Float32" => fixed!(data, f32, |value| Cell::Float(f64::from(value))),
        "Float64" => fixed!(data, f64, Cell::Float),
        "Decimal32" => fixed!(data, i32, |value| decimal(f64::from(value))),
        "Decimal64" => fixed!(data, i64, |value| decimal(value as f64)),
        "Decimal128" => fixed!(data, i128, |value| decimal(value as f64)),
        "Date32" => fixed!(data, i32, |value| day(i64::from(value))),
        "Date64" => fixed!(data, i64, |value: i64| day(value.div_euclid(86_400_000))),
        "Timestamp" => {
            let unit = arguments(&kind).next().unwrap_or_default();
            fixed!(data, i64, |value| timestamp(value, unit))
        }
        "Utf8" => texts!(data, i32),
        "LargeUtf8" => texts!(data, i64),
        "Utf8View" => {
            let views = data.buffer::<u128>(0);
            let view = |row: usize| {
                let bytes = views[row].to_le_bytes();
                let word = |at: usize| {
                    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                        as usize
                };
                let length = word(0);
                if data.is_null(row) {
                    Cell::Null
                } else if length <= 12 {
                    text(bytes.get(4..4 + length))
                } else {
                    text(
                        data.buffers()
                            .get(1 + word(8))
                            .and_then(|buffer| buffer.as_slice().get(word(12)..word(12) + length)),
                    )
                }
            };
            (0..data.len()).map(view).collect()
        }
        kind => integers!(data, kind),
    };
    match keys {
        None => cells,
        Some(keys) => {
            let value = |key: Cell| match key {
                Cell::Int(key) => usize::try_from(key)
                    .ok()
                    .and_then(|key| cells.get(key).cloned())
                    .unwrap_or(Cell::Other),
                other => other,
            };
            keys.into_iter().map(value).collect()
        }
    }
}

impl Frame {
    /// CPU-bound. A result has at most 16 MiB.
    pub(crate) fn read(result: &QueryResult) -> Self {
        let names: Vec<String> = result
            .schema
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect();
        let rows = result.batches.iter().map(|batch| batch.num_rows()).sum();
        let columns = (0..names.len())
            .map(|index| {
                (0..result.batches.len())
                    .flat_map(|batch| column(result, batch, index))
                    .collect()
            })
            .collect();
        Self {
            names,
            columns,
            rows,
        }
    }

    /// The first row's value of a column.
    pub(crate) fn single(&self, name: &str) -> Option<f64> {
        let index = self.names.iter().position(|known| known == name)?;
        self.columns.get(index)?.first()?.number()
    }

    /// Finite values of a column.
    pub(crate) fn numbers(&self, name: &str) -> Option<Vec<f64>> {
        let index = self.names.iter().position(|known| known == name)?;
        let cells = self.columns.get(index)?;
        Some(
            cells
                .iter()
                .filter_map(Cell::number)
                .filter(|value| value.is_finite())
                .collect(),
        )
    }

    /// JSON rows for a prompt: at most 50 rows, 8 KiB, and 256 characters per text (INJ-03).
    pub(crate) fn render(&self, truncated: bool) -> String {
        let names: Vec<String> = self
            .names
            .iter()
            .enumerate()
            .map(|(index, name)| shown_name(name, index))
            .collect();
        let mut out = serde_json::Value::from(names).to_string();
        let mut shown = 0;
        for row in 0..self.rows.min(SHOWN_ROWS) {
            let cells: Vec<serde_json::Value> = self
                .columns
                .iter()
                .map(|column| column.get(row).map_or(serde_json::Value::Null, Cell::json))
                .collect();
            let line = serde_json::Value::from(cells).to_string();
            if out.len() + line.len() + 1 > SHOWN_BYTES {
                break;
            }
            out.push('\n');
            out.push_str(&line);
            shown += 1;
        }
        let more = if truncated { " or more" } else { "" };
        out.push_str(&format!("\n{shown} of {}{more} rows shown", self.rows));
        out
    }

    /// Reads the exact columns of a shape (spec `03`, `SampleShape`). Rows with a null are dropped
    /// and counted (NUM-07). Rows are sorted, so the order of the database has no effect (NUM-05).
    pub(crate) fn sample(&self, shape: SampleShape) -> Result<(TestSample, u64), VerifyError> {
        let names: Vec<&str> = self.names.iter().map(String::as_str).collect();
        let expected: &[&str] = match shape {
            SampleShape::GroupedMoments => &["grp", "n", "mean", "variance"],
            SampleShape::GroupedCounts => &["grp", "n", "successes"],
            SampleShape::Contingency => &["row_label", "col_label", "n"],
            SampleShape::GroupedValues => &["grp", "value"],
            SampleShape::Pairs => &["x", "y"],
            SampleShape::PairedLosses => &["block", "outcome", "prediction"],
            SampleShape::Design => &["y"],
        };
        let regressors = names.len().saturating_sub(1);
        let fits = match shape {
            SampleShape::Design => {
                (1..=MAX_REGRESSORS).contains(&regressors)
                    && names[0] == "y"
                    && names[1..]
                        .iter()
                        .enumerate()
                        .all(|(index, name)| *name == format!("x{}", index + 1))
            }
            _ => names == expected,
        };
        if !fits {
            return Err(insufficient(shape, expected.len(), names.len()));
        }
        let whole = |row: &usize| {
            self.columns
                .iter()
                .all(|column| !matches!(column.get(*row), None | Some(Cell::Null)))
        };
        let rows: Vec<usize> = (0..self.rows).filter(whole).collect();
        let dropped = (self.rows - rows.len()) as u64;
        let bad = || insufficient(shape, self.rows, 0);
        let number = |column: usize, row: usize| -> Result<FiniteF64, VerifyError> {
            Ok(FiniteF64::new(
                self.columns[column][row].number().ok_or_else(bad)?,
            )?)
        };
        let count = |column: usize, row: usize| self.columns[column][row].count().ok_or_else(bad);
        let label = |column: usize, row: usize| self.columns[column][row].label().ok_or_else(bad);
        let sample = match shape {
            SampleShape::GroupedMoments | SampleShape::GroupedCounts => {
                let mut groups = BTreeMap::new();
                for row in &rows {
                    groups.insert(label(0, *row)?, *row);
                }
                let pair: Vec<usize> = groups.into_values().collect();
                let [a, b] = pair[..] else {
                    return Err(insufficient(shape, 2, pair.len()));
                };
                if rows.len() != 2 {
                    return Err(insufficient(shape, 2, rows.len()));
                }
                if shape == SampleShape::GroupedCounts {
                    TestSample::Counts {
                        a: (count(1, a)?, count(2, a)?),
                        b: (count(1, b)?, count(2, b)?),
                    }
                } else {
                    let moments = |row| -> Result<Moments, VerifyError> {
                        Ok(Moments {
                            n: count(1, row)?,
                            mean: number(2, row)?,
                            variance: number(3, row)?,
                        })
                    };
                    TestSample::Moments {
                        a: moments(a)?,
                        b: moments(b)?,
                    }
                }
            }
            SampleShape::Contingency => {
                let mut cells: BTreeMap<(String, String), u64> = BTreeMap::new();
                for row in &rows {
                    *cells.entry((label(0, *row)?, label(1, *row)?)).or_default() +=
                        count(2, *row)?;
                }
                let levels = |side: fn(&(String, String)) -> &String| -> BTreeSet<String> {
                    cells.keys().map(side).cloned().collect()
                };
                let (down, across) = (levels(|key| &key.0), levels(|key| &key.1));
                if down.len() < 2 || across.len() < 2 || down.len() * across.len() > MAX_LEVELS {
                    return Err(insufficient(shape, 2, down.len().min(across.len())));
                }
                let mut counts = Vec::with_capacity(down.len() * across.len());
                for one in &down {
                    counts.extend(across.iter().map(|other| {
                        cells
                            .get(&(one.clone(), other.clone()))
                            .copied()
                            .unwrap_or(0)
                    }));
                }
                TestSample::Contingency {
                    rows: down.len() as u32,
                    cols: across.len() as u32,
                    counts,
                }
            }
            SampleShape::GroupedValues => {
                let mut groups: BTreeMap<String, Vec<FiniteF64>> = BTreeMap::new();
                for row in &rows {
                    groups
                        .entry(label(0, *row)?)
                        .or_default()
                        .push(number(1, *row)?);
                }
                let mut groups: Vec<Vec<FiniteF64>> = groups.into_values().collect();
                for group in &mut groups {
                    group.sort_by(|x, y| x.get().total_cmp(&y.get()));
                }
                let found = groups.len();
                let Ok([a, b]) = <[Vec<FiniteF64>; 2]>::try_from(groups) else {
                    return Err(insufficient(shape, 2, found));
                };
                TestSample::Values { a, b }
            }
            SampleShape::Pairs | SampleShape::Design => {
                let mut table = Vec::with_capacity(rows.len());
                for row in &rows {
                    table.push(
                        (0..names.len())
                            .map(|column| number(column, *row))
                            .collect::<Result<Vec<_>, _>>()?,
                    );
                }
                table.sort_by(|a, b| {
                    let order = a.iter().zip(b).map(|(x, y)| x.get().total_cmp(&y.get()));
                    order.fold(std::cmp::Ordering::Equal, std::cmp::Ordering::then)
                });
                let column = |index: usize| -> Vec<FiniteF64> {
                    table.iter().map(|row| row[index]).collect()
                };
                if shape == SampleShape::Pairs {
                    TestSample::Pairs {
                        x: column(0),
                        y: column(1),
                    }
                } else {
                    TestSample::Design {
                        y: column(0),
                        regressors: (1..names.len()).map(column).collect(),
                    }
                }
            }
            SampleShape::PairedLosses => {
                // P2-H4: a row without an outcome or a prediction is not a perfect one. A few are
                // dropped and counted; more say nothing about the rows that are left.
                if dropped * 100 > self.rows as u64 * MAX_MISSING_LOSS_PERCENT {
                    return Err(insufficient(shape, self.rows, rows.len()));
                }
                // Blocks are numbered in the byte order of their labels, which is time order.
                let mut blocks: BTreeMap<String, Vec<(FiniteF64, FiniteF64)>> = BTreeMap::new();
                for row in &rows {
                    blocks
                        .entry(label(0, *row)?)
                        .or_default()
                        .push((number(1, *row)?, number(2, *row)?));
                }
                let (mut block, mut outcome, mut prediction) = (vec![], vec![], vec![]);
                for (index, mut pairs) in blocks.into_values().enumerate() {
                    pairs.sort_by(|a, b| {
                        a.0.get()
                            .total_cmp(&b.0.get())
                            .then(a.1.get().total_cmp(&b.1.get()))
                    });
                    for (y, p) in pairs {
                        block.push(index as u32);
                        outcome.push(y);
                        prediction.push(p);
                    }
                }
                TestSample::PairedLosses {
                    block,
                    outcome,
                    prediction,
                }
            }
        };
        Ok((sample, dropped))
    }
}

fn insufficient(shape: SampleShape, needed: usize, found: usize) -> VerifyError {
    VerifyError::InsufficientData {
        test: format!("{shape:?}"),
        needed: needed as u64,
        found: found as u64,
    }
}

pub(crate) fn shown_name(name: &str, index: usize) -> String {
    let odd = name.len() > NAME_BYTES || name.chars().any(is_hidden);
    if odd {
        format!("col_{index}")
    } else {
        name.to_owned()
    }
}

/// C0 and C1 controls, bidirectional overrides and zero-width characters.
fn is_hidden(char: char) -> bool {
    char.is_control()
        || matches!(char, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}' | '\u{00AD}' | '\u{061C}')
}

/// Text from outside, made safe to show: no hidden characters, at most `limit` characters.
pub(crate) fn clean(text: &str, limit: usize) -> String {
    let mut kept = text
        .chars()
        .map(|char| {
            if matches!(char, '\n' | '\t') {
                ' '
            } else {
                char
            }
        })
        .filter(|char| !is_hidden(*char));
    let mut out: String = kept.by_ref().take(limit).collect();
    if kept.next().is_some() {
        out.push('…');
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn frame(names: &[&str], rows: &[&[Cell]]) -> Frame {
        Frame {
            names: names.iter().map(|name| (*name).to_owned()).collect(),
            columns: (0..names.len())
                .map(|column| rows.iter().map(|row| row[column].clone()).collect())
                .collect(),
            rows: rows.len(),
        }
    }

    pub(crate) fn words(text: &str) -> Cell {
        Cell::Text(text.into())
    }

    fn finite(values: &[f64]) -> Vec<FiniteF64> {
        values
            .iter()
            .map(|value| FiniteF64::new(*value).unwrap())
            .collect()
    }

    #[test]
    fn groups_are_ordered_and_nulls_are_counted() {
        let rows: &[&[Cell]] = &[
            &[words("b"), Cell::Float(3.0)],
            &[words("a"), Cell::Int(2)],
            &[words("a"), Cell::Null],
            &[words("a"), Cell::Float(-1.0)],
        ];
        let (sample, dropped) = frame(&["grp", "value"], rows)
            .sample(SampleShape::GroupedValues)
            .unwrap();
        assert!(
            sample
                == TestSample::Values {
                    a: finite(&[-1.0, 2.0]),
                    b: finite(&[3.0])
                }
        );
        assert_eq!(dropped, 1);
        let shuffled: Vec<&[Cell]> = rows.iter().rev().copied().collect();
        assert!(
            frame(&["grp", "value"], &shuffled)
                .sample(SampleShape::GroupedValues)
                .unwrap()
                .0
                == sample
        );
    }

    #[test]
    fn other_columns_or_groups_are_refused() {
        let row: &[Cell] = &[words("a"), Cell::Int(3), Cell::Float(1.0), Cell::Float(1.0)];
        let names = ["grp", "n", "mean", "variance"];
        assert!(
            frame(&names, &[row])
                .sample(SampleShape::GroupedMoments)
                .is_err()
        );
        assert!(
            frame(&names, &[row, row])
                .sample(SampleShape::GroupedMoments)
                .is_err()
        );
        assert!(
            frame(&["grp", "n", "avg", "variance"], &[row, row])
                .sample(SampleShape::GroupedMoments)
                .is_err()
        );
        let nan: &[Cell] = &[Cell::Float(f64::NAN), Cell::Float(1.0)];
        assert!(
            frame(&["x", "y"], &[nan])
                .sample(SampleShape::Pairs)
                .is_err()
        );
        assert!(
            frame(&["y"], &[&[Cell::Int(1)]])
                .sample(SampleShape::Design)
                .is_err()
        );
    }

    #[test]
    fn a_contingency_table_is_filled_with_zeros() {
        let cell = |row: &str, column: &str, n: i64| [words(row), words(column), Cell::Int(n)];
        let rows = [
            cell("x", "no", 4),
            cell("w", "yes", 2),
            cell("x", "yes", 1),
            cell("x", "yes", 6),
        ];
        let rows: Vec<&[Cell]> = rows.iter().map(|row| &row[..]).collect();
        let (sample, _) = frame(&["row_label", "col_label", "n"], &rows)
            .sample(SampleShape::Contingency)
            .unwrap();
        assert!(
            sample
                == TestSample::Contingency {
                    rows: 2,
                    cols: 2,
                    counts: vec![0, 2, 4, 7]
                }
        );
    }

    #[test]
    fn inj_03_bounds_what_is_shown() {
        let long = "x".repeat(400);
        let rows: Vec<[Cell; 1]> = (0..200).map(|_| [words(&long)]).collect();
        let rows: Vec<&[Cell]> = rows.iter().map(|row| &row[..]).collect();
        let shown = frame(&["note\u{202E}"], &rows).render(true);
        assert!(shown.len() < SHOWN_BYTES + 64);
        assert!(
            shown.starts_with("[\"col_0\"]\n") && shown.ends_with(" of 200 or more rows shown")
        );
        let odd = frame(
            &["note"],
            &[
                &[words("a\u{200B}\u{7}b\nc")],
                &[Cell::Float(f64::INFINITY)],
            ],
        )
        .render(false);
        assert_eq!(odd, "[\"note\"]\n[\"ab c\"]\n[\"inf\"]\n2 of 2 rows shown");
    }
}
