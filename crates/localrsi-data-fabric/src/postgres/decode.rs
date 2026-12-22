//! Binary values of the PostgreSQL protocol to Arrow.
//!
//! Integers become `Int64`. Values that Arrow cannot hold (`infinity`, `NaN` of `numeric`,
//! dates outside its range) become `NULL`, never an error: an error would depend on the data.

use std::sync::Arc;

use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchOptions,
    builder::{
        BinaryBuilder, BooleanBuilder, Date32Builder, Decimal128Builder, Float32Builder,
        Float64Builder, Int64Builder, IntervalMonthDayNanoBuilder, StringBuilder,
        Time64MicrosecondBuilder, TimestampMicrosecondBuilder,
    },
    types::IntervalMonthDayNano,
};
use arrow_schema::{DataType, Field, IntervalUnit, Schema, SchemaRef, TimeUnit};
use localrsi_types::{
    data::{ColumnSchema, LogicalType},
    error::{DataError, QueryFailure},
};
use sqlx::{
    Column as _, Row, TypeInfo, ValueRef,
    postgres::{PgColumn, PgRow, PgTypeInfo, PgTypeKind},
};

use crate::{files::JSON_MARKER, reason::execute};

/// Days and microseconds from 1970-01-01 to 2000-01-01.
const EPOCH_DAYS: i64 = 10_957;
const EPOCH_MICROS: i64 = EPOCH_DAYS * 86_400_000_000;
const MAX_DIGITS: u32 = 38;

/// Type of a value on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wire {
    Bool,
    Int,
    Float4,
    Float8,
    Numeric,
    Text,
    /// Text with a leading version byte.
    Jsonb,
    Json,
    /// `char(n)`: padding is not part of the value.
    Padded,
    Bytes,
    Date,
    Time,
    Timestamp {
        utc: bool,
    },
    Interval,
    Uuid,
}

/// By object identifier, which is fixed for built-in types.
pub(crate) const fn wire_of(oid: u32) -> Option<Wire> {
    Some(match oid {
        16 => Wire::Bool,
        17 => Wire::Bytes,
        20 | 21 | 23 => Wire::Int,
        19 | 25 | 705 | 1043 => Wire::Text,
        114 => Wire::Json,
        700 => Wire::Float4,
        701 => Wire::Float8,
        1042 => Wire::Padded,
        1082 => Wire::Date,
        1083 => Wire::Time,
        1114 => Wire::Timestamp { utc: false },
        1184 => Wire::Timestamp { utc: true },
        1186 => Wire::Interval,
        1700 => Wire::Numeric,
        2950 => Wire::Uuid,
        3802 => Wire::Jsonb,
        _ => return None,
    })
}

fn wire(info: &PgTypeInfo) -> Option<Wire> {
    if matches!(info.kind(), PgTypeKind::Enum(_)) {
        return Some(Wire::Text);
    }
    wire_of(info.oid()?.0).or_else(|| (info.name() == "UNKNOWN").then_some(Wire::Text))
}

/// An exact decimal, or its nearest float when it needs more than 38 digits.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Number {
    Exact { unscaled: i128, scale: u32 },
    Wide(f64),
}

/// `None` for `NaN` and the infinities.
fn numeric(raw: &[u8]) -> Result<Option<Number>, DataError> {
    let mut words = raw
        .chunks_exact(2)
        .map(|pair| u16::from_be_bytes([pair[0], pair[1]]));
    let mut word = || words.next().ok_or_else(malformed);
    let count = usize::from(word()?);
    let weight = i32::from(word()?.cast_signed());
    let sign = word()?;
    let scale = u32::from(word()?);
    let digits = (0..count).map(|_| word()).collect::<Result<Vec<_>, _>>()?;
    let negative = match sign {
        0 => false,
        0x4000 => true,
        _ => return Ok(None),
    };
    // The value is the sum of `digit * 10000^(weight - position)`.
    let exact = || {
        let mut unscaled = 0i128;
        for (position, digit) in digits.iter().enumerate() {
            let power = (weight - i32::try_from(position).ok()?) * 4 + i32::try_from(scale).ok()?;
            let digit = i128::from(*digit);
            let part = if power >= 0 {
                digit.checked_mul(10i128.checked_pow(power.unsigned_abs())?)?
            } else {
                // Digits below the scale are zero, because the server rounded to the scale.
                digit / 10i128.checked_pow(power.unsigned_abs())?
            };
            unscaled = unscaled.checked_add(part)?;
        }
        (scale <= MAX_DIGITS && unscaled < 10i128.pow(MAX_DIGITS)).then_some(Number::Exact {
            unscaled: if negative { -unscaled } else { unscaled },
            scale,
        })
    };
    if let Some(number) = exact() {
        return Ok(Some(number));
    }
    // Through text, because `std` rounds correctly.
    let mut text = String::from(if negative { "-0." } else { "0." });
    for digit in &digits {
        text.push_str(&format!("{digit:04}"));
    }
    text.push_str(&format!("e{}", (weight + 1) * 4));
    let value = text.parse::<f64>().map_err(|_| malformed())?;
    Ok(value.is_finite().then_some(Number::Wide(value)))
}

fn malformed() -> DataError {
    execute(QueryFailure::EngineRejected)
}

fn array<const N: usize>(raw: &[u8]) -> Result<[u8; N], DataError> {
    raw.try_into().map_err(|_| malformed())
}

fn text(raw: &[u8]) -> Result<&str, DataError> {
    std::str::from_utf8(raw).map_err(|_| malformed())
}

fn rescale(unscaled: i128, from: u32, to: u32) -> Option<i128> {
    let value = if to >= from {
        unscaled.checked_mul(10i128.checked_pow(to - from)?)?
    } else {
        let divisor = 10i128.checked_pow(from - to)?;
        (unscaled % divisor == 0).then_some(unscaled / divisor)?
    };
    (value.unsigned_abs() < 10u128.pow(MAX_DIGITS)).then_some(value)
}

enum Values {
    Bool(BooleanBuilder),
    Int(Int64Builder),
    Float4(Float32Builder),
    Float8(Float64Builder),
    /// Scale from the catalog.
    Decimal(Decimal128Builder, u8, i8),
    /// `numeric` as a float, by decision of the catalog.
    Rounded(Float64Builder),
    /// Scale known only after the last row.
    Numbers(Vec<Option<Number>>),
    Text(StringBuilder),
    Bytes(BinaryBuilder),
    Date(Date32Builder),
    Time(Time64MicrosecondBuilder),
    Timestamp(TimestampMicrosecondBuilder, bool),
    Interval(IntervalMonthDayNanoBuilder),
}

struct Output {
    name: String,
    wire: Wire,
    values: Values,
}

impl Values {
    fn new(wire: Wire, decimal: Option<&LogicalType>) -> Self {
        match (wire, decimal) {
            (Wire::Bool, _) => Self::Bool(BooleanBuilder::new()),
            (Wire::Int, _) => Self::Int(Int64Builder::new()),
            (Wire::Float4, _) => Self::Float4(Float32Builder::new()),
            (Wire::Float8, _) => Self::Float8(Float64Builder::new()),
            (Wire::Numeric, Some(LogicalType::Decimal { precision, scale })) => {
                Self::Decimal(Decimal128Builder::new(), *precision, *scale)
            }
            (Wire::Numeric, Some(_)) => Self::Rounded(Float64Builder::new()),
            (Wire::Numeric, None) => Self::Numbers(Vec::new()),
            (Wire::Text | Wire::Json | Wire::Jsonb | Wire::Padded | Wire::Uuid, _) => {
                Self::Text(StringBuilder::new())
            }
            (Wire::Bytes, _) => Self::Bytes(BinaryBuilder::new()),
            (Wire::Date, _) => Self::Date(Date32Builder::new()),
            (Wire::Time, _) => Self::Time(Time64MicrosecondBuilder::new()),
            (Wire::Timestamp { utc }, _) => {
                Self::Timestamp(TimestampMicrosecondBuilder::new(), utc)
            }
            (Wire::Interval, _) => Self::Interval(IntervalMonthDayNanoBuilder::new()),
        }
    }

    fn data_type(&self) -> DataType {
        match self {
            Self::Bool(_) => DataType::Boolean,
            Self::Int(_) => DataType::Int64,
            Self::Float4(_) => DataType::Float32,
            Self::Float8(_) | Self::Rounded(_) | Self::Numbers(_) => DataType::Float64,
            Self::Decimal(_, precision, scale) => DataType::Decimal128(*precision, *scale),
            Self::Text(_) => DataType::Utf8,
            Self::Bytes(_) => DataType::Binary,
            Self::Date(_) => DataType::Date32,
            Self::Time(_) => DataType::Time64(TimeUnit::Microsecond),
            Self::Timestamp(_, utc) => {
                DataType::Timestamp(TimeUnit::Microsecond, utc.then(|| "UTC".into()))
            }
            Self::Interval(_) => DataType::Interval(IntervalUnit::MonthDayNano),
        }
    }

    fn push(&mut self, wire: Wire, raw: Option<&[u8]>) -> Result<(), DataError> {
        match self {
            Self::Bool(out) => {
                out.append_option(raw.map(array::<1>).transpose()?.map(|b| b[0] != 0))
            }
            Self::Int(out) => out.append_option(match raw {
                None => None,
                Some(raw) if raw.len() == 2 => Some(i64::from(i16::from_be_bytes(array(raw)?))),
                Some(raw) if raw.len() == 4 => Some(i64::from(i32::from_be_bytes(array(raw)?))),
                Some(raw) => Some(i64::from_be_bytes(array(raw)?)),
            }),
            Self::Float4(out) => {
                out.append_option(raw.map(array).transpose()?.map(f32::from_be_bytes));
            }
            Self::Float8(out) => {
                out.append_option(raw.map(array).transpose()?.map(f64::from_be_bytes));
            }
            Self::Decimal(out, _, scale) => {
                let number = raw.map(numeric).transpose()?.flatten();
                let scale = u32::try_from(*scale).unwrap_or(0);
                out.append_option(number.and_then(|number| match number {
                    Number::Exact {
                        unscaled,
                        scale: from,
                    } => rescale(unscaled, from, scale),
                    Number::Wide(_) => None,
                }));
            }
            Self::Rounded(out) => {
                let number = raw.map(numeric).transpose()?.flatten();
                out.append_option(number.map(Number::float));
            }
            Self::Numbers(out) => out.push(raw.map(numeric).transpose()?.flatten()),
            Self::Text(out) => match (wire, raw) {
                (_, None) => out.append_null(),
                (Wire::Uuid, Some(raw)) => out.append_value(uuid(array(raw)?)),
                (Wire::Padded, Some(raw)) => out.append_value(text(raw)?.trim_end_matches(' ')),
                (Wire::Jsonb, Some([1, raw @ ..])) => out.append_value(text(raw)?),
                (Wire::Jsonb, Some(_)) => return Err(malformed()),
                (_, Some(raw)) => out.append_value(text(raw)?),
            },
            Self::Bytes(out) => out.append_option(raw),
            Self::Date(out) => {
                let days = raw.map(array).transpose()?.map(i32::from_be_bytes);
                let finite = days.filter(|days| !matches!(*days, i32::MIN | i32::MAX));
                let shifted = finite.and_then(|days| days.checked_add(10_957));
                out.append_option(shifted);
            }
            Self::Time(out) => {
                out.append_option(raw.map(array).transpose()?.map(i64::from_be_bytes));
            }
            Self::Timestamp(out, _) => {
                let micros = raw.map(array).transpose()?.map(i64::from_be_bytes);
                let finite = micros.filter(|micros| !matches!(*micros, i64::MIN | i64::MAX));
                out.append_option(finite.and_then(|micros| micros.checked_add(EPOCH_MICROS)));
            }
            Self::Interval(out) => out.append_option(match raw {
                None => None,
                Some(raw) => {
                    let raw = array::<16>(raw)?;
                    let [micros @ .., d0, d1, d2, d3, m0, m1, m2, m3] = raw;
                    let nanos = i64::from_be_bytes(micros).checked_mul(1_000);
                    let days = i32::from_be_bytes([d0, d1, d2, d3]);
                    let months = i32::from_be_bytes([m0, m1, m2, m3]);
                    nanos.map(|nanos| IntervalMonthDayNano::new(months, days, nanos))
                }
            }),
        }
        Ok(())
    }

    /// The values so far. The builder starts again.
    fn take(&mut self) -> Result<ArrayRef, DataError> {
        Ok(match self {
            Self::Bool(out) => Arc::new(out.finish()),
            Self::Int(out) => Arc::new(out.finish()),
            Self::Float4(out) => Arc::new(out.finish()),
            Self::Float8(out) | Self::Rounded(out) => Arc::new(out.finish()),
            Self::Decimal(out, precision, scale) => {
                Arc::new(out.finish().with_precision_and_scale(*precision, *scale)?)
            }
            Self::Numbers(numbers) => decimals(&std::mem::take(numbers))?,
            Self::Text(out) => Arc::new(out.finish()),
            Self::Bytes(out) => Arc::new(out.finish()),
            Self::Date(out) => Arc::new(out.finish()),
            Self::Time(out) => Arc::new(out.finish()),
            Self::Timestamp(out, utc) => {
                let zone = utc.then_some("UTC");
                Arc::new(out.finish().with_timezone_opt(zone))
            }
            Self::Interval(out) => Arc::new(out.finish()),
        })
    }
}

impl Number {
    fn float(self) -> f64 {
        match self {
            Self::Wide(value) => value,
            // Correctly rounded, unlike a division of two floats.
            Self::Exact { unscaled, scale } => {
                format!("{unscaled}e-{scale}").parse().unwrap_or(f64::NAN)
            }
        }
    }
}

/// All values with the largest scale among them, or floats if that needs too many digits.
fn decimals(numbers: &[Option<Number>]) -> Result<ArrayRef, DataError> {
    let mut scale = numbers.iter().flatten().map(|number| match number {
        Number::Exact { scale, .. } => Some(*scale),
        Number::Wide(_) => None,
    });
    let scale = scale.try_fold(0, |most, scale| scale.map(|scale| most.max(scale)));
    let exact = scale.and_then(|scale| {
        let mut values = Decimal128Builder::with_capacity(numbers.len());
        for number in numbers {
            values.append_option(match number {
                Some(Number::Exact {
                    unscaled,
                    scale: from,
                }) => Some(rescale(*unscaled, *from, scale)?),
                _ => None,
            });
        }
        Some((values.finish(), i8::try_from(scale).ok()?))
    });
    Ok(match exact {
        Some((values, scale)) => Arc::new(values.with_precision_and_scale(38, scale)?),
        None => {
            let floats = numbers.iter().map(|number| number.map(Number::float));
            Arc::new(floats.collect::<arrow_array::Float64Array>())
        }
    })
}

fn uuid(raw: [u8; 16]) -> String {
    let mut text = String::with_capacity(36);
    for (at, byte) in raw.iter().enumerate() {
        if matches!(at, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// Collects rows into batches.
pub(super) struct Decoder {
    outputs: Vec<Output>,
    rows: usize,
}

impl Decoder {
    /// For a query result, which ends before its types must be known.
    pub(super) fn of_result(columns: &[PgColumn]) -> Result<Self, DataError> {
        Self::new(columns, |_| None)
    }

    pub(super) fn of_table(
        columns: &[PgColumn],
        catalog: &[ColumnSchema],
    ) -> Result<Self, DataError> {
        Self::new(columns, |name| {
            let column = catalog.iter().find(|column| column.name == name);
            Some(column.map_or(&LogicalType::Float, |column| &column.logical_type))
        })
    }

    fn new<'c>(
        columns: &[PgColumn],
        logical: impl Fn(&str) -> Option<&'c LogicalType>,
    ) -> Result<Self, DataError> {
        let outputs = columns.iter().map(|column| {
            let wire = wire(column.type_info());
            let wire = wire.ok_or_else(|| execute(QueryFailure::TypeMismatch))?;
            Ok(Output {
                name: column.name().to_owned(),
                wire,
                values: Values::new(wire, logical(column.name())),
            })
        });
        Ok(Self {
            outputs: outputs.collect::<Result<_, DataError>>()?,
            rows: 0,
        })
    }

    /// For tables, whose types do not depend on their rows.
    pub(super) fn schema(&self) -> SchemaRef {
        self.schema_of(self.outputs.iter().map(|output| output.values.data_type()))
    }

    fn schema_of(&self, types: impl Iterator<Item = DataType>) -> SchemaRef {
        let fields = self.outputs.iter().zip(types).map(|(output, data_type)| {
            let field = Field::new(&output.name, data_type, true);
            match output.wire {
                Wire::Json | Wire::Jsonb => {
                    field.with_metadata(std::collections::HashMap::from([(
                        JSON_MARKER.to_owned(),
                        "true".to_owned(),
                    )]))
                }
                _ => field,
            }
        });
        Arc::new(Schema::new(fields.collect::<Vec<_>>()))
    }

    /// Returns the bytes received for this row.
    pub(super) fn push(&mut self, row: &PgRow) -> Result<u64, DataError> {
        let mut bytes = 0;
        for (at, output) in self.outputs.iter_mut().enumerate() {
            let value = row.try_get_raw(at).map_err(|_| malformed())?;
            let raw = if value.is_null() {
                None
            } else {
                Some(value.as_bytes().map_err(|_| malformed())?)
            };
            // Never less than what Arrow needs for a fixed-width value.
            bytes += raw.map_or(8, |raw| raw.len().max(8)) as u64;
            output.values.push(output.wire, raw)?;
        }
        self.rows += 1;
        Ok(bytes)
    }

    pub(super) fn finish(&mut self) -> Result<RecordBatch, DataError> {
        let rows = std::mem::take(&mut self.rows);
        let arrays = self
            .outputs
            .iter_mut()
            .map(|output| output.values.take())
            .collect::<Result<Vec<_>, _>>()?;
        let schema = self.schema_of(arrays.iter().map(|array| array.data_type().clone()));
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(RecordBatch::try_new_with_options(schema, arrays, &options)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire_numeric(weight: i16, sign: u16, scale: u16, digits: &[u16]) -> Vec<u8> {
        let count = u16::try_from(digits.len()).unwrap();
        let head = [count, weight.cast_unsigned(), sign, scale];
        let words = head.iter().chain(digits);
        words.flat_map(|word| word.to_be_bytes()).collect()
    }

    #[test]
    fn numeric_values_are_exact() {
        for (raw, unscaled, scale) in [
            (wire_numeric(0, 0, 0, &[]), 0, 0),
            (wire_numeric(1, 0, 2, &[1, 2345, 6700]), 1_234_567, 2),
            (wire_numeric(0, 0x4000, 4, &[1, 5]), -10_005, 4),
            (wire_numeric(-1, 0, 6, &[1, 2300]), 123, 6),
            (wire_numeric(2, 0, 0, &[1]), 100_000_000, 0),
        ] {
            let number = numeric(&raw).unwrap().unwrap();
            assert_eq!(number, Number::Exact { unscaled, scale });
        }
        assert_eq!(numeric(&wire_numeric(0, 0xC000, 0, &[])).unwrap(), None);
        assert_eq!(numeric(&wire_numeric(0, 0xD000, 0, &[])).unwrap(), None);
        assert!(numeric(&[0, 1]).is_err());
        let wide = numeric(&wire_numeric(12, 0, 0, &[1])).unwrap().unwrap();
        assert_eq!(wide, Number::Wide(1e48));
    }

    #[test]
    fn mixed_scales_share_one_type() {
        let numbers = [
            Some(Number::Exact {
                unscaled: 15,
                scale: 1,
            }),
            None,
            Some(Number::Exact {
                unscaled: 2,
                scale: 0,
            }),
        ];
        let array = decimals(&numbers).unwrap();
        assert_eq!(*array.data_type(), DataType::Decimal128(38, 1));
        let wide = [
            Some(Number::Wide(1e48)),
            Some(Number::Exact {
                unscaled: 1,
                scale: 1,
            }),
        ];
        assert_eq!(*decimals(&wide).unwrap().data_type(), DataType::Float64);
    }

    #[test]
    fn uuids_are_lowercase_and_hyphenated() {
        let raw = 0x0123_4567_89AB_CDEF_0011_2233_4455_6677u128.to_be_bytes();
        assert_eq!(uuid(raw), "01234567-89ab-cdef-0011-223344556677");
    }
}
