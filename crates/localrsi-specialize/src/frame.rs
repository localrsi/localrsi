//! A labelled dataset as plain columns, read once from Arrow.

use std::collections::{BTreeMap, HashMap};

use arrow_array::{
    Array, ArrayRef, Float64Array, RecordBatch, StringArray,
    cast::AsArray,
    types::{
        Date32Type, Date64Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type,
        Int32Type, Int64Type, TimestampMicrosecondType, TimestampMillisecondType,
        TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type,
        UInt64Type,
    },
};
use arrow_schema::{DataType, TimeUnit};
use localrsi_types::{error::SwarmError, id::ContentHash};
use std::sync::Arc;

use crate::math::config;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Integer,
    Float,
    Bool,
    /// Milliseconds since the epoch.
    Time,
    Text,
}

#[derive(Debug, Clone)]
pub(crate) enum Cells {
    Numbers(Vec<Option<f64>>),
    Texts(Vec<Option<String>>),
}

#[derive(Debug, Clone)]
pub(crate) struct Column {
    pub name: String,
    pub kind: Kind,
    pub cells: Cells,
    /// NaN and infinities, read as null.
    pub non_finite: u64,
}

impl Column {
    pub fn is_null(&self, row: usize) -> bool {
        match &self.cells {
            Cells::Numbers(values) => values.get(row).is_none_or(Option::is_none),
            Cells::Texts(values) => values.get(row).is_none_or(Option::is_none),
        }
    }

    pub fn number(&self, row: usize) -> Option<f64> {
        match &self.cells {
            Cells::Numbers(values) => values.get(row).copied().flatten(),
            Cells::Texts(_) => None,
        }
    }

    pub fn text(&self, row: usize) -> Option<&str> {
        match &self.cells {
            Cells::Texts(values) => values.get(row)?.as_deref(),
            Cells::Numbers(_) => None,
        }
    }

    pub fn is_text(&self) -> bool {
        self.kind == Kind::Text
    }

    /// Display form of one cell. Integers and booleans have no decimal point.
    pub fn render(&self, row: usize) -> Option<String> {
        match &self.cells {
            Cells::Texts(values) => values.get(row)?.clone(),
            Cells::Numbers(values) => {
                let value = values.get(row).copied().flatten()?;
                Some(match self.kind {
                    Kind::Bool => (value != 0.0).to_string(),
                    Kind::Integer | Kind::Time => format!("{value:.0}"),
                    Kind::Float | Kind::Text => value.to_string(),
                })
            }
        }
    }

    /// Unambiguous bytes of one cell: null, a number and a text never collide. `-0.0` is `0.0`.
    pub fn key(&self, row: usize, out: &mut Vec<u8>) {
        match &self.cells {
            Cells::Numbers(values) => match values.get(row).copied().flatten() {
                Some(value) => {
                    out.push(1);
                    out.extend((if value == 0.0 { 0.0 } else { value }).to_le_bytes());
                }
                None => out.push(0),
            },
            Cells::Texts(values) => match values.get(row).and_then(Option::as_deref) {
                Some(text) => {
                    out.push(2);
                    out.extend((text.len() as u64).to_le_bytes());
                    out.extend(text.as_bytes());
                }
                None => out.push(0),
            },
        }
    }

    /// Codes in order of first appearance. Null has no code.
    pub fn codes(&self) -> (Vec<Option<u32>>, usize) {
        let mut seen: HashMap<Vec<u8>, u32> = HashMap::new();
        let rows = self.len();
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            if self.is_null(row) {
                out.push(None);
                continue;
            }
            let mut key = Vec::new();
            self.key(row, &mut key);
            let next = seen.len() as u32;
            out.push(Some(*seen.entry(key).or_insert(next)));
        }
        (out, seen.len())
    }

    pub fn len(&self) -> usize {
        match &self.cells {
            Cells::Numbers(values) => values.len(),
            Cells::Texts(values) => values.len(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Frame {
    pub rows: usize,
    pub columns: Vec<Column>,
}

fn numbers<T>(array: &ArrayRef, convert: impl Fn(T::Native) -> f64) -> Vec<Option<f64>>
where
    T: arrow_array::ArrowPrimitiveType,
{
    array
        .as_primitive::<T>()
        .iter()
        .map(|v| v.map(&convert))
        .collect()
}

fn read(array: &ArrayRef) -> Option<(Kind, Cells)> {
    use Cells::{Numbers, Texts};
    let owned = |v: Option<&str>| v.map(str::to_owned);
    Some(match array.data_type() {
        DataType::Int8 => (
            Kind::Integer,
            Numbers(numbers::<Int8Type>(array, f64::from)),
        ),
        DataType::Int16 => (
            Kind::Integer,
            Numbers(numbers::<Int16Type>(array, f64::from)),
        ),
        DataType::Int32 => (
            Kind::Integer,
            Numbers(numbers::<Int32Type>(array, f64::from)),
        ),
        DataType::Int64 => (
            Kind::Integer,
            Numbers(numbers::<Int64Type>(array, |v| v as f64)),
        ),
        DataType::UInt8 => (
            Kind::Integer,
            Numbers(numbers::<UInt8Type>(array, f64::from)),
        ),
        DataType::UInt16 => (
            Kind::Integer,
            Numbers(numbers::<UInt16Type>(array, f64::from)),
        ),
        DataType::UInt32 => (
            Kind::Integer,
            Numbers(numbers::<UInt32Type>(array, f64::from)),
        ),
        DataType::UInt64 => (
            Kind::Integer,
            Numbers(numbers::<UInt64Type>(array, |v| v as f64)),
        ),
        DataType::Float32 => (
            Kind::Float,
            Numbers(numbers::<Float32Type>(array, f64::from)),
        ),
        DataType::Float64 => (Kind::Float, Numbers(numbers::<Float64Type>(array, |v| v))),
        DataType::Decimal128(_, scale) => {
            let divisor = 10f64.powi(i32::from(*scale));
            (
                Kind::Float,
                Numbers(numbers::<Decimal128Type>(array, |v| v as f64 / divisor)),
            )
        }
        DataType::Date32 => (
            Kind::Time,
            Numbers(numbers::<Date32Type>(array, |v| {
                f64::from(v) * 86_400_000.0
            })),
        ),
        DataType::Date64 => (
            Kind::Time,
            Numbers(numbers::<Date64Type>(array, |v| v as f64)),
        ),
        DataType::Timestamp(unit, _) => (
            Kind::Time,
            Numbers(match unit {
                TimeUnit::Second => numbers::<TimestampSecondType>(array, |v| v as f64 * 1e3),
                TimeUnit::Millisecond => numbers::<TimestampMillisecondType>(array, |v| v as f64),
                TimeUnit::Microsecond => {
                    numbers::<TimestampMicrosecondType>(array, |v| v as f64 / 1e3)
                }
                TimeUnit::Nanosecond => {
                    numbers::<TimestampNanosecondType>(array, |v| v as f64 / 1e6)
                }
            }),
        ),
        DataType::Boolean => (
            Kind::Bool,
            Numbers(
                array
                    .as_boolean()
                    .iter()
                    .map(|v| v.map(|v| if v { 1.0 } else { 0.0 }))
                    .collect(),
            ),
        ),
        DataType::Utf8 => (
            Kind::Text,
            Texts(array.as_string::<i32>().iter().map(owned).collect()),
        ),
        DataType::LargeUtf8 => (
            Kind::Text,
            Texts(array.as_string::<i64>().iter().map(owned).collect()),
        ),
        DataType::Utf8View => (
            Kind::Text,
            Texts(array.as_string_view().iter().map(owned).collect()),
        ),
        DataType::Null => (Kind::Text, Texts(vec![None; array.len()])),
        DataType::Dictionary(..) => {
            let dictionary = array.as_any_dictionary();
            let (kind, values) = read(dictionary.values())?;
            let keys = dictionary.normalized_keys();
            let pick = |row: usize| {
                (!array.is_null(row))
                    .then(|| keys.get(row).copied())
                    .flatten()
            };
            let rows = 0..array.len();
            let cells = match values {
                Numbers(v) => Numbers(rows.map(|r| v.get(pick(r)?).copied()?).collect()),
                Texts(v) => Texts(rows.map(|r| v.get(pick(r)?).cloned()?).collect()),
            };
            (kind, cells)
        }
        _ => return None,
    })
}

impl Frame {
    /// Refuses nested and binary columns by name: a check that skipped one in silence would be a
    /// false "clean".
    pub fn read(batches: &[RecordBatch]) -> Result<Self, SwarmError> {
        let Some(first) = batches.first() else {
            return Ok(Self::default());
        };
        let schema = first.schema();
        let mut columns: Vec<Column> = Vec::with_capacity(schema.fields().len());
        for (index, field) in schema.fields().iter().enumerate() {
            if columns.iter().any(|column| column.name == *field.name()) {
                return Err(config(format!("column `{}` appears twice", field.name())));
            }
            let mut merged: Option<(Kind, Cells)> = None;
            for batch in batches {
                if batch.schema().fields() != schema.fields() {
                    return Err(config("the batches have different schemas"));
                }
                let (kind, cells) = read(batch.column(index)).ok_or_else(|| {
                    config(format!(
                        "column `{}` has the unsupported type {}; drop it or convert it to text",
                        field.name(),
                        field.data_type()
                    ))
                })?;
                match (&mut merged, cells) {
                    (None, cells) => merged = Some((kind, cells)),
                    (Some((_, Cells::Numbers(all))), Cells::Numbers(more)) => all.extend(more),
                    (Some((_, Cells::Texts(all))), Cells::Texts(more)) => all.extend(more),
                    _ => return Err(config("the batches have different schemas")),
                }
            }
            let Some((kind, mut cells)) = merged else {
                continue;
            };
            let mut non_finite = 0;
            if let Cells::Numbers(values) = &mut cells {
                for value in values.iter_mut() {
                    if value.is_some_and(|v| !v.is_finite()) {
                        *value = None;
                        non_finite += 1;
                    }
                }
            }
            columns.push(Column {
                name: field.name().clone(),
                kind,
                cells,
                non_finite,
            });
        }
        Ok(Self {
            rows: batches.iter().map(RecordBatch::num_rows).sum(),
            columns,
        })
    }

    pub fn column(&self, name: &str) -> Result<&Column, SwarmError> {
        self.columns
            .iter()
            .find(|column| column.name == name)
            .ok_or_else(|| config(format!("the data has no column `{name}`")))
    }

    /// Hash of names, types and cells. Independent of how the rows are cut into batches.
    pub fn hash(&self) -> ContentHash {
        let columns: Vec<ContentHash> = self
            .columns
            .iter()
            .map(|column| {
                let mut bytes = Vec::with_capacity(self.rows * 9);
                for row in 0..self.rows {
                    column.key(row, &mut bytes);
                }
                ContentHash::of_parts(
                    "localrsi.dataset_column.v1",
                    &[
                        column.name.as_bytes(),
                        format!("{:?}", column.kind).as_bytes(),
                        &bytes,
                    ],
                )
            })
            .collect();
        let parts: Vec<&[u8]> = columns.iter().map(|hash| hash.0.as_slice()).collect();
        ContentHash::of_parts("localrsi.dataset.v1", &parts)
    }

    pub fn take(&self, rows: &[usize]) -> Self {
        Self {
            rows: rows.len(),
            columns: self
                .columns
                .iter()
                .map(|column| Column {
                    name: column.name.clone(),
                    kind: column.kind,
                    non_finite: column.non_finite,
                    cells: match &column.cells {
                        Cells::Numbers(v) => {
                            Cells::Numbers(rows.iter().map(|r| v.get(*r).copied()?).collect())
                        }
                        Cells::Texts(v) => {
                            Cells::Texts(rows.iter().map(|r| v.get(*r).cloned()?).collect())
                        }
                    },
                })
                .collect(),
        }
    }

    /// Numbers as `Float64`, everything else as `Utf8`: the form the tabular worker reads.
    pub fn to_batch(&self) -> Result<RecordBatch, SwarmError> {
        let columns: BTreeMap<usize, (String, ArrayRef)> = self
            .columns
            .iter()
            .enumerate()
            .map(|(index, column)| {
                let array: ArrayRef = match &column.cells {
                    Cells::Numbers(v) => Arc::new(Float64Array::from(v.clone())),
                    Cells::Texts(v) => Arc::new(StringArray::from(v.clone())),
                };
                (index, (column.name.clone(), array))
            })
            .collect();
        RecordBatch::try_from_iter_with_nullable(
            columns
                .into_values()
                .map(|(name, array)| (name, array, true)),
        )
        .map_err(|error| SwarmError::Data(error.into()))
    }
}

/// `YYYY-MM-DD`, optionally with `[T ]HH:MM[:SS]`, as milliseconds. UTC unless it says otherwise,
/// and other offsets are refused, not guessed.
pub(crate) fn parse_time(text: &str) -> Option<f64> {
    let text = text.trim();
    let text = text.strip_suffix('Z').unwrap_or(text);
    let (date, clock) = match text.split_once(['T', ' ']) {
        Some((date, clock)) => (date, Some(clock)),
        None => (text, None),
    };
    let mut parts = date.split('-');
    let mut next = |digits: usize| {
        parts
            .next()
            .filter(|p| p.len() == digits && p.bytes().all(|b| b.is_ascii_digit()))?
            .parse::<i64>()
            .ok()
    };
    let (year, month, day) = (next(4)?, next(2)?, next(2)?);
    if parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Howard Hinnant's days_from_civil.
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    let mut seconds = days * 86_400;
    if let Some(clock) = clock {
        let mut scale = 3_600;
        let whole = clock.split_once('.').map_or(clock, |(whole, _)| whole);
        let fields: Vec<&str> = whole.split(':').collect();
        if !(2..=3).contains(&fields.len()) {
            return None;
        }
        for field in fields {
            let value = field.parse::<i64>().ok().filter(|v| (0..=60).contains(v))?;
            seconds += value * scale;
            scale /= 60;
        }
    }
    Some(seconds as f64 * 1e3)
}

/// Milliseconds per row, for a time, number or ISO text column.
pub(crate) fn times(column: &Column) -> Vec<Option<f64>> {
    (0..column.len())
        .map(|row| match column.kind {
            Kind::Text => column.text(row).and_then(parse_time),
            _ => column.number(row),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use arrow_array::{BooleanArray, DictionaryArray, Int64Array, types::Int32Type};

    use super::*;

    fn batch(rows: std::ops::Range<i64>) -> RecordBatch {
        let words: DictionaryArray<Int32Type> = rows
            .clone()
            .map(|i| if i % 2 == 0 { "a" } else { "b" })
            .collect();
        RecordBatch::try_from_iter([
            (
                "n",
                Arc::new(Int64Array::from_iter_values(rows.clone())) as ArrayRef,
            ),
            ("w", Arc::new(words) as ArrayRef),
            (
                "b",
                Arc::new(BooleanArray::from_iter(
                    rows.clone().map(|i| Some(i % 3 == 0)),
                )) as ArrayRef,
            ),
            (
                "f",
                Arc::new(Float64Array::from_iter_values(
                    rows.map(|i| if i == 1 { f64::NAN } else { i as f64 / 2.0 }),
                )) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    #[test]
    fn hash_ignores_batch_boundaries_and_sees_every_cell() {
        let whole = Frame::read(&[batch(0..10)]).unwrap();
        let parts = Frame::read(&[batch(0..3), batch(3..10)]).unwrap();
        assert_eq!(whole.hash(), parts.hash());
        assert_ne!(whole.hash(), Frame::read(&[batch(1..11)]).unwrap().hash());
        assert_eq!(whole.columns[3].non_finite, 1);
        assert_eq!(whole.columns[1].render(3).as_deref(), Some("b"));
        assert_eq!(whole.columns[0].render(3).as_deref(), Some("3"));
        assert_eq!(whole.columns[2].render(3).as_deref(), Some("true"));
    }

    #[test]
    fn dates_parse_exactly() {
        assert_eq!(parse_time("1970-01-02"), Some(86_400_000.0));
        assert_eq!(
            parse_time("2024-02-29T12:30:05Z"),
            Some(1_709_209_805_000.0)
        );
        assert_eq!(parse_time("1969-12-31 23:59"), Some(-60_000.0));
        for bad in [
            "2024-13-01",
            "24-01-01",
            "2024-01-01T10:00+02:00",
            "soon",
            "2024-01-01-02",
        ] {
            assert_eq!(parse_time(bad), None, "{bad}");
        }
    }
}
