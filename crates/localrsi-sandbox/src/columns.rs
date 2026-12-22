//! Arrow columns as Python lists, and back.
//!
//! | Logical type | Python | Arrow output |
//! | :--- | :--- | :--- |
//! | `Bool`, `Int`, `Float` | `bool`, `int`, `float` | `Boolean`, `Int64`, `Float64` |
//! | `Decimal` | `decimal.Decimal` | `Decimal128` with the declared precision and scale |
//! | `Text`, `Json` | `str` | `Utf8` |
//! | `Uuid` | `str`, lowercase with hyphens | `Utf8` |
//! | `Bytes` | `bytes` | `Binary` |
//! | `Date` | `datetime.date` | `Date32` |
//! | `Timestamp` | `datetime.datetime`, aware in UTC or naive | microseconds |
//!
//! Null is `None`. Error texts name columns, rows and types, never a value.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array,
    Decimal128Array, Decimal256Array, FixedSizeBinaryArray, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch,
    StringArray, StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use localrsi_types::{data::LogicalType, sandbox::TransformColumn};
use monty_types::{
    MontyDate, MontyDateTime, MontyObject, ObjectRef,
    unstable::{MontyGraph, MontyNode, NodeId, node, object_from_graph},
};

const DAY_MICROS: i64 = 86_400_000_000;
/// The decimal digits of `Decimal128`.
const MAX_DIGITS: u8 = 38;

/// The Arrow type that a declared output column gets. `None` if it cannot be an output.
pub(crate) fn data_type(kind: &LogicalType) -> Option<DataType> {
    Some(match kind {
        LogicalType::Bool => DataType::Boolean,
        LogicalType::Int => DataType::Int64,
        LogicalType::Float => DataType::Float64,
        LogicalType::Decimal { precision, scale } => {
            let fits = (1..=MAX_DIGITS).contains(precision) && scale.unsigned_abs() <= *precision;
            return fits.then_some(DataType::Decimal128(*precision, *scale));
        }
        LogicalType::Text | LogicalType::Json | LogicalType::Uuid => DataType::Utf8,
        LogicalType::Bytes => DataType::Binary,
        LogicalType::Date => DataType::Date32,
        LogicalType::Timestamp { utc } => {
            DataType::Timestamp(TimeUnit::Microsecond, utc.then(|| "UTC".into()))
        }
        LogicalType::Other { .. } => return None,
    })
}

/// Whether a column of `found` can be read as `kind`.
pub(crate) fn is_readable(kind: &LogicalType, found: &DataType) -> bool {
    use DataType as D;
    match kind {
        LogicalType::Bool => matches!(found, D::Boolean),
        LogicalType::Int => found.is_integer(),
        LogicalType::Float => matches!(found, D::Float32 | D::Float64),
        LogicalType::Decimal { .. } => matches!(found, D::Decimal128(..) | D::Decimal256(..)),
        LogicalType::Text | LogicalType::Json => {
            matches!(found, D::Utf8 | D::LargeUtf8 | D::Utf8View)
        }
        LogicalType::Uuid => matches!(
            found,
            D::Utf8 | D::LargeUtf8 | D::Utf8View | D::FixedSizeBinary(16)
        ),
        LogicalType::Bytes => matches!(
            found,
            D::Binary | D::LargeBinary | D::BinaryView | D::FixedSizeBinary(_)
        ),
        LogicalType::Date => matches!(found, D::Date32 | D::Date64),
        LogicalType::Timestamp { utc } => {
            matches!(found, D::Timestamp(_, zone) if zone.is_some() == *utc)
        }
        LogicalType::Other { .. } => false,
    }
}

/// The schema of a transform's output, or the first column that cannot be one.
pub(crate) fn output_schema(columns: &[TransformColumn]) -> Result<SchemaRef, String> {
    let mut fields: Vec<Field> = Vec::with_capacity(columns.len());
    for column in columns {
        let name = &column.name;
        let kind = data_type(&column.logical_type)
            .ok_or_else(|| format!("column `{name}` is declared with a type no output can have"))?;
        if fields.iter().any(|field| field.name() == name) {
            return Err(format!("column `{name}` is declared twice"));
        }
        fields.push(Field::new(name, kind, column.nullable));
    }
    Ok(Arc::new(Schema::new(fields)))
}

// ---------------------------------------------------------------- Arrow to Python

/// Collects batches into one `dict[str, list]`.
pub(crate) struct Lists {
    graph: MontyGraph,
    none: NodeId,
    lists: Vec<Vec<NodeId>>,
}

impl Lists {
    pub(crate) fn new(columns: usize, rows: usize) -> Self {
        let mut graph = MontyGraph::new();
        let none = graph.push(MontyNode::None);
        Self {
            graph,
            none,
            lists: (0..columns).map(|_| Vec::with_capacity(rows)).collect(),
        }
    }

    /// `batch` has one column for each of `columns`, in the same order.
    pub(crate) fn push(
        &mut self,
        batch: &RecordBatch,
        columns: &[TransformColumn],
    ) -> Result<(), String> {
        let columns = columns.iter().zip(batch.columns()).zip(&mut self.lists);
        for ((column, array), list) in columns {
            let mut sink = Sink {
                graph: &mut self.graph,
                none: self.none,
                list,
            };
            sink.column(array.as_ref(), &column.logical_type)
                .map_err(|problem| format!("column `{}` {problem}", column.name))?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self, columns: &[TransformColumn]) -> Result<MontyObject, String> {
        let pairs = columns
            .iter()
            .zip(self.lists)
            .map(|(column, list)| {
                let name = self.graph.push(MontyNode::String(column.name.clone()));
                (name, self.graph.push(MontyNode::List(list)))
            })
            .collect();
        let root = self.graph.push(MontyNode::Dict(pairs));
        object_from_graph(self.graph, root).map_err(|_| "the input is not a value".to_owned())
    }
}

struct Sink<'a> {
    graph: &'a mut MontyGraph,
    none: NodeId,
    list: &'a mut Vec<NodeId>,
}

impl Sink<'_> {
    fn each<A: Array + 'static>(
        &mut self,
        array: &dyn Array,
        value: impl Fn(&A, usize) -> Option<MontyNode>,
    ) -> Result<(), &'static str> {
        let array = array
            .as_any()
            .downcast_ref::<A>()
            .ok_or("has another type than declared")?;
        for i in 0..array.len() {
            let id = if array.is_null(i) {
                self.none
            } else {
                let value = value(array, i).ok_or("has a value outside the range of Python")?;
                self.graph.push(value)
            };
            self.list.push(id);
        }
        Ok(())
    }

    fn column(&mut self, array: &dyn Array, kind: &LogicalType) -> Result<(), &'static str> {
        macro_rules! each {
            ($array:ty, $value:expr) => {
                self.each::<$array>(array, $value)
            };
        }
        let int = MontyNode::Int;
        let text = |v: &str| Some(MontyNode::String(v.to_owned()));
        let bytes = |v: &[u8]| Some(MontyNode::Bytes(v.to_vec()));
        let date = |days: i64| Some(MontyNode::Date(date_of(days)?));
        match array.data_type() {
            DataType::Boolean => each!(BooleanArray, |a, i| Some(MontyNode::Bool(a.value(i)))),
            DataType::Int8 => each!(Int8Array, |a, i| Some(int(a.value(i).into()))),
            DataType::Int16 => each!(Int16Array, |a, i| Some(int(a.value(i).into()))),
            DataType::Int32 => each!(Int32Array, |a, i| Some(int(a.value(i).into()))),
            DataType::Int64 => each!(Int64Array, |a, i| Some(int(a.value(i)))),
            DataType::UInt8 => each!(UInt8Array, |a, i| Some(int(a.value(i).into()))),
            DataType::UInt16 => each!(UInt16Array, |a, i| Some(int(a.value(i).into()))),
            DataType::UInt32 => each!(UInt32Array, |a, i| Some(int(a.value(i).into()))),
            DataType::UInt64 => {
                each!(UInt64Array, |a, i| i64::try_from(a.value(i)).ok().map(int))
            }
            DataType::Float32 => {
                each!(Float32Array, |a, i| Some(MontyNode::Float(
                    a.value(i).into()
                )))
            }
            DataType::Float64 => each!(Float64Array, |a, i| Some(MontyNode::Float(a.value(i)))),
            DataType::Decimal128(..) => {
                each!(Decimal128Array, |a, i| Some(MontyNode::Decimal(
                    a.value_as_string(i)
                )))
            }
            DataType::Decimal256(..) => {
                each!(Decimal256Array, |a, i| Some(MontyNode::Decimal(
                    a.value_as_string(i)
                )))
            }
            DataType::Utf8 => each!(StringArray, |a, i| text(a.value(i))),
            DataType::LargeUtf8 => each!(LargeStringArray, |a, i| text(a.value(i))),
            DataType::Utf8View => each!(StringViewArray, |a, i| text(a.value(i))),
            DataType::FixedSizeBinary(16) if *kind == LogicalType::Uuid => {
                each!(FixedSizeBinaryArray, |a, i| Some(MontyNode::String(
                    uuid_text(a.value(i))
                )))
            }
            DataType::FixedSizeBinary(_) => {
                each!(FixedSizeBinaryArray, |a, i| bytes(a.value(i)))
            }
            DataType::Binary => each!(BinaryArray, |a, i| bytes(a.value(i))),
            DataType::LargeBinary => each!(LargeBinaryArray, |a, i| bytes(a.value(i))),
            DataType::BinaryView => each!(BinaryViewArray, |a, i| bytes(a.value(i))),
            DataType::Date32 => each!(Date32Array, |a, i| date(a.value(i).into())),
            DataType::Date64 => {
                each!(Date64Array, |a, i| date(a.value(i).div_euclid(86_400_000)))
            }
            DataType::Timestamp(unit, zone) => {
                let utc = zone.is_some();
                let time = move |micros: Option<i64>| {
                    Some(MontyNode::DateTime(datetime_of(micros?, utc)?))
                };
                match unit {
                    TimeUnit::Second => each!(TimestampSecondArray, |a, i| time(
                        a.value(i).checked_mul(1_000_000)
                    )),
                    TimeUnit::Millisecond => each!(TimestampMillisecondArray, |a, i| time(
                        a.value(i).checked_mul(1_000)
                    )),
                    TimeUnit::Microsecond => {
                        each!(TimestampMicrosecondArray, |a, i| time(Some(a.value(i))))
                    }
                    TimeUnit::Nanosecond => each!(TimestampNanosecondArray, |a, i| time(Some(
                        a.value(i).div_euclid(1_000)
                    ))),
                }
            }
            _ => Err("has a type no transform can read"),
        }
    }
}

// ---------------------------------------------------------------- Python to Arrow

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Mismatch {
    /// More bytes than the output limit.
    TooLarge,
    Reason(String),
}

/// Reads the value that a transform returned. `schema` comes from [`output_schema`].
pub(crate) fn output(
    value: ObjectRef<'_>,
    columns: &[TransformColumn],
    schema: SchemaRef,
    rows: usize,
    max_bytes: u64,
) -> Result<RecordBatch, Mismatch> {
    let reason = |text: String| Err(Mismatch::Reason(text));
    let MontyNode::Dict(_) = node(value) else {
        return reason(format!("it is a `{}` and not a `dict`", value.type_name()));
    };
    let pairs = value.pairs().unwrap_or_default();
    if pairs.len() != columns.len() {
        let (found, declared) = (pairs.len(), columns.len());
        return reason(format!(
            "it has {found} columns and {declared} are declared"
        ));
    }
    let mut left = max_bytes;
    let mut arrays = Vec::with_capacity(columns.len());
    for column in columns {
        let name = &column.name;
        let list = pairs.iter().find(|(key, _)| key.as_str() == Some(name));
        let Some((_, list)) = list else {
            return reason(format!("column `{name}` is missing"));
        };
        let MontyNode::List(_) = node(*list) else {
            let found = list.type_name();
            return reason(format!("column `{name}` is a `{found}` and not a `list`"));
        };
        let items = list.items().unwrap_or_default();
        if items.len() != rows {
            let found = items.len();
            return reason(format!(
                "column `{name}` has {found} rows and the input has {rows}"
            ));
        }
        let array = Items {
            column,
            items: &items,
            left: &mut left,
        };
        arrays.push(array.read()?);
    }
    let options = arrow_array::RecordBatchOptions::new().with_row_count(Some(rows));
    RecordBatch::try_new_with_options(schema, arrays, &options)
        .or_else(|_| reason("it does not form a table".to_owned()))
}

struct Items<'a, 'v> {
    column: &'a TransformColumn,
    items: &'a [ObjectRef<'v>],
    left: &'a mut u64,
}

impl<'v> Items<'_, 'v> {
    fn charge(&mut self, bytes: usize) -> Result<(), Mismatch> {
        *self.left = self
            .left
            .checked_sub(bytes as u64)
            .ok_or(Mismatch::TooLarge)?;
        Ok(())
    }

    /// The values, with `width` bytes for each row and what `value` adds.
    fn each<T>(
        &mut self,
        width: usize,
        value: impl Fn(&'v MontyNode) -> Result<(T, usize), &'static str>,
    ) -> Result<Vec<Option<T>>, Mismatch> {
        self.charge(width.saturating_mul(self.items.len()))?;
        let mut values = Vec::with_capacity(self.items.len());
        for (row, item) in self.items.iter().enumerate() {
            let problem = match node(*item) {
                MontyNode::None if self.column.nullable => {
                    values.push(None);
                    continue;
                }
                MontyNode::None => "is `None`, and the column is not nullable".to_owned(),
                found => match value(found) {
                    Ok((value, bytes)) => {
                        self.charge(bytes)?;
                        values.push(Some(value));
                        continue;
                    }
                    Err("") => format!("is a `{}`", item.type_name()),
                    Err(problem) => problem.to_owned(),
                },
            };
            let name = &self.column.name;
            return Err(Mismatch::Reason(format!(
                "row {row} of column `{name}` {problem}"
            )));
        }
        Ok(values)
    }

    fn text(
        &mut self,
        check: impl Fn(&str) -> Result<(), &'static str>,
    ) -> Result<ArrayRef, Mismatch> {
        let values = self.each(4, |v| match v {
            MontyNode::String(text) => check(text).map(|()| (text.as_str(), text.len())),
            _ => Err(""),
        })?;
        Ok(Arc::new(StringArray::from(values)))
    }

    /// An empty problem is one of type.
    fn read(mut self) -> Result<ArrayRef, Mismatch> {
        Ok(match self.column.logical_type.clone() {
            LogicalType::Bool => Arc::new(BooleanArray::from(self.each(1, |v| match v {
                MontyNode::Bool(v) => Ok((*v, 0)),
                _ => Err(""),
            })?)),
            LogicalType::Int => Arc::new(Int64Array::from(self.each(8, |v| match v {
                MontyNode::Int(v) => Ok((*v, 0)),
                MontyNode::BigInt(_) => Err("does not fit in 64 bits"),
                _ => Err(""),
            })?)),
            LogicalType::Float => Arc::new(Float64Array::from(self.each(8, |v| match v {
                MontyNode::Float(v) if v.is_finite() => Ok((*v, 0)),
                MontyNode::Float(_) => Err("is not a finite number"),
                MontyNode::Int(v) => Ok((*v as f64, 0)),
                _ => Err(""),
            })?)),
            LogicalType::Decimal { precision, scale } => {
                let values = self.each(16, |v| {
                    let digits = match v {
                        MontyNode::Decimal(text) => decimal(text, precision, scale),
                        MontyNode::Int(v) => decimal(&v.to_string(), precision, scale),
                        _ => return Err(""),
                    };
                    let digits = digits.ok_or("does not fit the declared precision and scale")?;
                    Ok((digits, 0))
                })?;
                let array =
                    Decimal128Array::from(values).with_precision_and_scale(precision, scale);
                let array = array.map_err(|_| {
                    Mismatch::Reason("the declared precision and scale are invalid".to_owned())
                })?;
                Arc::new(array)
            }
            LogicalType::Text | LogicalType::Json => self.text(|_| Ok(()))?,
            LogicalType::Uuid => self.text(|text| {
                if is_uuid(text) {
                    Ok(())
                } else {
                    Err("is not a lowercase UUID with hyphens")
                }
            })?,
            LogicalType::Bytes => {
                let values = self.each(4, |v| match v {
                    MontyNode::Bytes(bytes) => Ok((bytes.as_slice(), bytes.len())),
                    _ => Err(""),
                })?;
                Arc::new(BinaryArray::from(values))
            }
            LogicalType::Date => Arc::new(Date32Array::from(self.each(4, |v| match v {
                MontyNode::Date(date) => {
                    let days = days_from_civil(date.year, date.month, date.day);
                    Ok((i32::try_from(days).map_err(|_| "is out of range")?, 0))
                }
                _ => Err(""),
            })?)),
            LogicalType::Timestamp { utc } => {
                let values = self.each(8, |v| match v {
                    MontyNode::DateTime(time) if time.offset_seconds.is_some() == utc => {
                        Ok((micros_of(time), 0))
                    }
                    MontyNode::DateTime(_) if utc => Err("has no time zone"),
                    MontyNode::DateTime(_) => Err("has a time zone, and none is declared"),
                    _ => Err(""),
                })?;
                let array = TimestampMicrosecondArray::from(values);
                Arc::new(if utc {
                    array.with_timezone("UTC")
                } else {
                    array
                })
            }
            LogicalType::Other { .. } => {
                return Err(Mismatch::Reason("a column has no known type".to_owned()));
            }
        })
    }
}

// ---------------------------------------------------------------- single values

/// `text` times `10^scale`, if that is an integer of at most `precision` digits.
fn decimal(text: &str, precision: u8, scale: i8) -> Option<i128> {
    let (negative, text) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    let (mantissa, exponent) = match text.split_once(['E', 'e']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i64>().ok()?),
        None => (text, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    let digits = whole.bytes().chain(fraction.bytes());
    let mut value = 0i128;
    let mut shift = exponent
        .checked_add(scale.into())?
        .checked_sub(i64::try_from(fraction.len()).ok()?)?;
    // Digits past the limit are allowed only if they are zeros that the scale removes.
    let mut dropped = 0i64;
    for digit in digits {
        if !digit.is_ascii_digit() {
            return None;
        }
        let digit = i128::from(digit - b'0');
        match value.checked_mul(10).and_then(|v| v.checked_add(digit)) {
            Some(next) if dropped == 0 => value = next,
            _ if digit == 0 => dropped += 1,
            _ => return None,
        }
    }
    shift = shift.checked_add(dropped)?;
    if value != 0 {
        while shift < 0 {
            if value % 10 != 0 {
                return None;
            }
            value /= 10;
            shift += 1;
        }
        if shift > i64::from(MAX_DIGITS) {
            return None;
        }
        for _ in 0..shift {
            value = value.checked_mul(10)?;
        }
    }
    let limit = 10i128.checked_pow(precision.into())?;
    (value < limit).then_some(if negative { -value } else { value })
}

fn uuid_text(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(36);
    for (i, byte) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        // Writing to a string does not fail.
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn is_uuid(text: &str) -> bool {
    text.len() == 36
        && text.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => matches!(b, b'0'..=b'9' | b'a'..=b'f'),
        })
}

/// Days since 1970-01-01 of a date in the Gregorian calendar.
fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let (month, day) = (i64::from(month), i64::from(day));
    // The year starts in March, so that a leap day is its last day.
    let year = i64::from(year) - i64::from(month <= 2);
    let (era, year_of_era) = (year.div_euclid(400), year.rem_euclid(400));
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    era * 146_097 + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year - 719_468
}

/// The inverse of [`days_from_civil`]. `None` outside Python's years 1 to 9999.
fn date_of(days: i64) -> Option<MontyDate> {
    let days = days.checked_add(719_468)?;
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1_460 + day / 36_524 - day / 146_096) / 365;
    let day_of_year = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    let year = era
        .checked_mul(400)?
        .checked_add(year + i64::from(month <= 2))?;
    (1..=9999).contains(&year).then_some(())?;
    Some(MontyDate {
        year: i32::try_from(year).ok()?,
        month: u8::try_from(month).ok()?,
        day: u8::try_from(day).ok()?,
    })
}

fn datetime_of(micros: i64, utc: bool) -> Option<MontyDateTime> {
    let date = date_of(micros.div_euclid(DAY_MICROS))?;
    let rest = micros.rem_euclid(DAY_MICROS);
    let part = |unit: i64, count: i64| u8::try_from(rest / unit % count).ok();
    Some(MontyDateTime {
        year: date.year,
        month: date.month,
        day: date.day,
        hour: part(3_600_000_000, 24)?,
        minute: part(60_000_000, 60)?,
        second: part(1_000_000, 60)?,
        microsecond: u32::try_from(rest % 1_000_000).ok()?,
        offset_seconds: utc.then_some(0),
        timezone_name: utc.then(|| "UTC".to_owned()),
    })
}

/// Microseconds since the epoch, in UTC if the value has an offset. A year has four digits, so
/// this does not overflow.
fn micros_of(time: &MontyDateTime) -> i64 {
    let seconds =
        i64::from(time.hour) * 3_600 + i64::from(time.minute) * 60 + i64::from(time.second)
            - i64::from(time.offset_seconds.unwrap_or(0));
    days_from_civil(time.year, time.month, time.day) * DAY_MICROS
        + seconds * 1_000_000
        + i64::from(time.microsecond)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn column(name: &str, logical_type: LogicalType, nullable: bool) -> TransformColumn {
        TransformColumn {
            name: name.to_owned(),
            logical_type,
            nullable,
        }
    }

    fn table(array: ArrayRef) -> RecordBatch {
        RecordBatch::try_from_iter_with_nullable([("x", array, true)]).unwrap()
    }

    /// `array` as a Python list and back.
    fn round_trip(array: ArrayRef, kind: LogicalType) -> Result<ArrayRef, String> {
        assert!(is_readable(&kind, array.data_type()));
        let columns = [column("x", kind, true)];
        let batch = table(array);
        let mut lists = Lists::new(1, batch.num_rows());
        // Two batches, as a long input arrives.
        let half = batch.num_rows() / 2;
        lists.push(&batch.slice(0, half), &columns)?;
        lists.push(&batch.slice(half, batch.num_rows() - half), &columns)?;
        let value = lists.finish(&columns)?;
        let schema = output_schema(&columns)?;
        let rows = batch.num_rows();
        match output(value.as_ref(), &columns, schema, rows, u64::MAX) {
            Ok(batch) => Ok(batch.column(0).clone()),
            Err(Mismatch::Reason(reason)) => Err(reason),
            Err(Mismatch::TooLarge) => Err("too large".to_owned()),
        }
    }

    fn same(array: impl Array + 'static, kind: LogicalType) {
        let array: ArrayRef = Arc::new(array);
        assert_eq!(&round_trip(array.clone(), kind).unwrap(), &array);
    }

    #[test]
    fn values_of_every_type_survive() {
        same(
            BooleanArray::from(vec![Some(true), None, Some(false)]),
            LogicalType::Bool,
        );
        same(
            Int64Array::from(vec![Some(i64::MIN), None, Some(i64::MAX)]),
            LogicalType::Int,
        );
        same(
            Float64Array::from(vec![Some(-0.0), None, Some(1e308), Some(5e-324)]),
            LogicalType::Float,
        );
        let kind = LogicalType::Decimal {
            precision: 10,
            scale: 2,
        };
        let decimals = Decimal128Array::from(vec![Some(-1), None, Some(9_999_999_999), Some(0)]);
        same(decimals.with_precision_and_scale(10, 2).unwrap(), kind);
        same(
            StringArray::from(vec![Some(""), None, Some("é'\"\n\0")]),
            LogicalType::Text,
        );
        same(
            BinaryArray::from(vec![Some(&b""[..]), None, Some(&b"\0\xff"[..])]),
            LogicalType::Bytes,
        );
        same(
            Date32Array::from(vec![Some(-719_162), None, Some(0), Some(2_932_896)]),
            LogicalType::Date,
        );
        let times =
            || TimestampMicrosecondArray::from(vec![Some(-1), None, Some(1_700_000_000_123_456)]);
        same(times(), LogicalType::Timestamp { utc: false });
        same(
            times().with_timezone("UTC"),
            LogicalType::Timestamp { utc: true },
        );
    }

    #[test]
    fn other_encodings_are_read() {
        let check = |array: ArrayRef, kind, expected: ArrayRef| {
            assert_eq!(&round_trip(array, kind).unwrap(), &expected);
        };
        let ints: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        check(
            Arc::new(UInt64Array::from(vec![1, 2])),
            LogicalType::Int,
            ints.clone(),
        );
        check(
            Arc::new(Int8Array::from(vec![1, 2])),
            LogicalType::Int,
            ints,
        );
        check(
            Arc::new(StringViewArray::from(vec!["a", "a long string of text"])),
            LogicalType::Json,
            Arc::new(StringArray::from(vec!["a", "a long string of text"])),
        );
        let bytes = [
            0x12u8, 0x3e, 0x45, 0x67, 0xe8, 0x9b, 0x12, 0xd3, 0xa4, 0x56, 0x42, 0x66, 0x14, 0x17,
            0x40, 0,
        ];
        check(
            Arc::new(FixedSizeBinaryArray::try_from_iter([bytes].iter()).unwrap()),
            LogicalType::Uuid,
            Arc::new(StringArray::from(vec![
                "123e4567-e89b-12d3-a456-426614174000",
            ])),
        );
        // Whole microseconds before the epoch, not after it.
        check(
            Arc::new(TimestampNanosecondArray::from(vec![-1])),
            LogicalType::Timestamp { utc: false },
            Arc::new(TimestampMicrosecondArray::from(vec![-1])),
        );
    }

    #[test]
    fn values_python_cannot_hold_are_refused() {
        for (array, kind) in [
            (
                Arc::new(UInt64Array::from(vec![u64::MAX])) as ArrayRef,
                LogicalType::Int,
            ),
            (
                Arc::new(Date32Array::from(vec![i32::MAX])),
                LogicalType::Date,
            ),
            (
                Arc::new(TimestampSecondArray::from(vec![i64::MAX])),
                LogicalType::Timestamp { utc: false },
            ),
        ] {
            let problem = round_trip(array, kind).unwrap_err();
            assert_eq!(
                problem,
                "column `x` has a value outside the range of Python"
            );
        }
        let nan = round_trip(
            Arc::new(Float64Array::from(vec![f64::NAN])),
            LogicalType::Float,
        );
        assert_eq!(
            nan.unwrap_err(),
            "row 0 of column `x` is not a finite number"
        );
    }

    #[test]
    fn outputs_must_fit_their_declaration() {
        let list = |items: Vec<MontyObject>| MontyObject::list(items);
        let dict = |name: &str, value| MontyObject::dict([(MontyObject::string(name), value)]);
        let check = |value: MontyObject, kind: LogicalType, nullable, max| {
            let columns = [column("x", kind, nullable)];
            let schema = output_schema(&columns).unwrap();
            output(value.as_ref(), &columns, schema, 2, max)
        };
        let refused = |value: MontyObject, kind: LogicalType, expected: &str| {
            let found = check(value, kind, false, u64::MAX).unwrap_err();
            assert_eq!(found, Mismatch::Reason(expected.to_owned()));
        };
        let int = MontyObject::int;
        let two = || list(vec![int(1), int(2)]);
        assert!(check(dict("x", two()), LogicalType::Int, false, 16).is_ok());
        assert_eq!(
            check(dict("x", two()), LogicalType::Int, false, 15),
            Err(Mismatch::TooLarge)
        );
        refused(two(), LogicalType::Int, "it is a `list` and not a `dict`");
        refused(dict("y", two()), LogicalType::Int, "column `x` is missing");
        refused(
            dict("x", int(1)),
            LogicalType::Int,
            "column `x` is a `int` and not a `list`",
        );
        refused(
            dict("x", list(vec![int(1)])),
            LogicalType::Int,
            "column `x` has 1 rows and the input has 2",
        );
        refused(
            dict("x", list(vec![int(1), MontyObject::none()])),
            LogicalType::Int,
            "row 1 of column `x` is `None`, and the column is not nullable",
        );
        // The value itself is never quoted.
        refused(
            dict("x", list(vec![int(1), MontyObject::string("secret")])),
            LogicalType::Int,
            "row 1 of column `x` is a `str`",
        );
        refused(
            dict("x", list(vec![MontyObject::bool(true), int(1)])),
            LogicalType::Int,
            "row 0 of column `x` is a `bool`",
        );
        refused(
            dict("x", list(vec![MontyObject::string("A"), int(1)])),
            LogicalType::Uuid,
            "row 0 of column `x` is not a lowercase UUID with hyphens",
        );
        let long = || MontyObject::string("a".repeat(100));
        let texts = dict("x", list(vec![long(), long()]));
        assert_eq!(
            check(texts, LogicalType::Text, false, 200),
            Err(Mismatch::TooLarge)
        );
    }

    #[test]
    fn declarations_are_checked() {
        let text = || column("a", LogicalType::Text, false);
        assert!(output_schema(&[text()]).is_ok());
        assert!(output_schema(&[text(), text()]).is_err());
        let other = LogicalType::Other {
            name: "point".to_owned(),
        };
        assert!(output_schema(&[column("a", other, true)]).is_err());
        let wide = LogicalType::Decimal {
            precision: 39,
            scale: 0,
        };
        assert!(output_schema(&[column("a", wide, true)]).is_err());
        assert!(!is_readable(
            &LogicalType::Timestamp { utc: true },
            &DataType::Timestamp(TimeUnit::Second, None)
        ));
    }

    #[test]
    fn decimals_are_exact_or_refused() {
        for (text, precision, scale, expected) in [
            ("1.20", 5, 2, Some(120)),
            ("1.200", 5, 2, Some(120)),
            ("1.201", 5, 2, None),
            ("-0.5", 3, 2, Some(-50)),
            ("1E+3", 5, 0, Some(1000)),
            ("1e-3", 5, 3, Some(1)),
            ("1200", 5, -2, Some(12)),
            ("999.99", 5, 2, Some(99_999)),
            ("1000", 5, 2, None),
            ("0E+999999999", 5, 2, Some(0)),
            ("1E+999999999", 5, 2, None),
            ("NaN", 5, 2, None),
            ("Infinity", 5, 2, None),
            ("", 5, 2, None),
            (".", 5, 2, None),
            ("-", 5, 2, None),
        ] {
            assert_eq!(decimal(text, precision, scale), expected, "{text}");
        }
        let zeros = format!("1.{}", "0".repeat(100));
        assert_eq!(decimal(&zeros, 5, 2), Some(100));
        let nines = "9".repeat(38);
        assert_eq!(decimal(&nines, 38, 0), Some(10i128.pow(38) - 1));
        assert_eq!(decimal(&(nines + "9"), 38, 0), None);
    }

    proptest! {
        #[test]
        fn dates_round_trip(days in -719_162i64..=2_932_896) {
            let date = date_of(days).unwrap();
            prop_assert_eq!(days_from_civil(date.year, date.month, date.day), days);
        }

        #[test]
        fn times_round_trip(micros in -62_135_596_800_000_000i64..253_402_300_800_000_000) {
            prop_assert_eq!(micros_of(&datetime_of(micros, true).unwrap()), micros);
        }

        #[test]
        fn decimals_round_trip(value in -(10i128.pow(38) - 1)..10i128.pow(38), scale in 0i8..=38) {
            let array = Decimal128Array::from(vec![value]).with_precision_and_scale(38, scale).unwrap();
            prop_assert_eq!(decimal(&array.value_as_string(0), 38, scale), Some(value));
        }

        #[test]
        fn floats_round_trip(values in prop::collection::vec(prop::option::of(prop::num::f64::NORMAL | prop::num::f64::SUBNORMAL | prop::num::f64::ZERO), 0..40)) {
            same(Float64Array::from(values), LogicalType::Float);
        }

        #[test]
        fn texts_round_trip(values in prop::collection::vec(prop::option::of(".*"), 0..20)) {
            same(StringArray::from(values), LogicalType::Text);
        }
    }
}
