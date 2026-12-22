//! CSV, TSV and JSON Lines, read record by record and written as typed Parquet.
//!
//! A record that cannot be read is counted, never silently dropped (FR-007). Types are inferred
//! from every record, not from a sample, so a late odd value cannot make a query fail in the
//! middle of a run.

use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufRead, BufReader},
    path::Path,
    sync::Arc,
};

use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use serde_json::Value;

/// Rows per Arrow batch.
const BATCH_ROWS: usize = 8_192;
/// A record above this is malformed, usually because of a quote that never closes.
const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;
const MAX_COLUMNS: usize = 4_096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextFormat {
    Delimited(u8),
    JsonLines,
}

/// One cell. `quoted` marks a JSON string, which is text even if it looks like a number.
#[derive(Debug, Clone, PartialEq)]
struct Cell {
    text: String,
    quoted: bool,
    nested: bool,
}

/// `None` is a malformed record.
type Record = Option<Vec<Option<Cell>>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bool,
    Int,
    Float,
    Date,
    Timestamp { utc: bool },
    Text,
    Json,
}

/// What a column can still be after the values seen so far.
#[derive(Debug, Clone)]
struct Candidates {
    seen: bool,
    bool: bool,
    int: bool,
    float: bool,
    date: bool,
    local_time: bool,
    utc_time: bool,
    json: bool,
}

impl Default for Candidates {
    fn default() -> Self {
        Self {
            seen: false,
            bool: true,
            int: true,
            float: true,
            date: true,
            local_time: true,
            utc_time: true,
            json: true,
        }
    }
}

impl Candidates {
    fn observe(&mut self, cell: &Cell) {
        self.seen = true;
        self.json &= cell.nested;
        let text = cell.text.as_str();
        let number = !cell.quoted && !cell.nested;
        self.bool = self.bool && number && parse_bool(text).is_some();
        self.int = self.int && number && parse_int(text).is_some();
        self.float = self.float && number && (is_nan(text) || parse_float(text).is_some());
        if self.date || self.local_time || self.utc_time {
            let time = parse_time(text);
            self.date &= matches!(time, Some(Time::Date(_)));
            self.local_time &= matches!(time, Some(Time::Local(_)));
            self.utc_time &= matches!(time, Some(Time::Utc(_)));
        }
    }

    fn kind(&self) -> Kind {
        match self {
            Self { seen: false, .. } => Kind::Text,
            Self { bool: true, .. } => Kind::Bool,
            Self { int: true, .. } => Kind::Int,
            Self { float: true, .. } => Kind::Float,
            Self { date: true, .. } => Kind::Date,
            Self {
                local_time: true, ..
            } => Kind::Timestamp { utc: false },
            Self { utc_time: true, .. } => Kind::Timestamp { utc: true },
            Self { json: true, .. } => Kind::Json,
            _ => Kind::Text,
        }
    }
}

fn parse_bool(text: &str) -> Option<bool> {
    if text.eq_ignore_ascii_case("true") {
        Some(true)
    } else if text.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

/// Digits with an optional minus sign. `007` is a code and `+7` a phone prefix, not a number.
fn parse_int(text: &str) -> Option<i64> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let plain = digits.bytes().all(|byte| byte.is_ascii_digit());
    let canonical = digits == "0" || !digits.starts_with('0');
    if plain && canonical && text != "-0" {
        text.parse().ok()
    } else {
        None
    }
}

fn is_nan(text: &str) -> bool {
    text.eq_ignore_ascii_case("nan")
}

/// Finite decimal or scientific notation. A long digit string is an identifier: as a float it
/// would lose digits.
fn parse_float(text: &str) -> Option<f64> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let shape =
        |byte: u8| byte.is_ascii_digit() || matches!(byte, b'.' | b'e' | b'E' | b'+' | b'-');
    let starts = digits
        .bytes()
        .next()
        .is_some_and(|byte| byte.is_ascii_digit() || byte == b'.');
    let whole = digits.bytes().take_while(u8::is_ascii_digit).count();
    let code = whole == digits.len() && (whole > 18 || (whole > 1 && digits.starts_with('0')));
    if !starts || code || !digits.bytes().all(shape) {
        return None;
    }
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Time {
    /// Days since 1970-01-01.
    Date(i32),
    /// Microseconds since the epoch, without a zone.
    Local(i64),
    Utc(i64),
}

/// Days since 1970-01-01 of a proleptic Gregorian date.
pub(crate) fn days_from_civil(year: i64, month: i64, day: i64) -> Option<i64> {
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let length = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if !(1..=length).contains(&day) || !(1..=9_999).contains(&year) {
        return None;
    }
    let shifted = if month <= 2 { year - 1 } else { year };
    let era = shifted.div_euclid(400);
    let of_era = shifted.rem_euclid(400);
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    Some(era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468)
}

/// ISO 8601 only. `03/04/2026` means two different days, so it stays text.
fn parse_time(text: &str) -> Option<Time> {
    let bytes = text.as_bytes();
    if !(10..=40).contains(&bytes.len()) || !text.is_ascii() {
        return None;
    }
    let number = |from: usize, to: usize| {
        let digits = text.get(from..to)?;
        let plain = digits.bytes().all(|byte| byte.is_ascii_digit());
        plain.then(|| digits.parse::<i64>().ok()).flatten()
    };
    if bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let days = days_from_civil(number(0, 4)?, number(5, 7)?, number(8, 10)?)?;
    if bytes.len() == 10 {
        return i32::try_from(days).ok().map(Time::Date);
    }
    if !matches!(bytes[10], b' ' | b'T') || bytes.get(13) != Some(&b':') {
        return None;
    }
    let (hour, minute) = (number(11, 13)?, number(14, 16)?);
    let (mut second, mut micros, mut at) = (0, 0, 16);
    if bytes.get(at) == Some(&b':') {
        second = number(17, 19)?;
        at = 19;
        if bytes.get(at) == Some(&b'.') {
            let digits = text.get(at + 1..)?;
            let digits = digits.len()
                - digits
                    .trim_start_matches(|c: char| c.is_ascii_digit())
                    .len();
            if !(1..=9).contains(&digits) {
                return None;
            }
            // Below a microsecond, digits are cut.
            let kept = digits.min(6);
            micros = number(at + 1, at + 1 + kept)? * 10i64.pow(6 - u32::try_from(kept).ok()?);
            at += 1 + digits;
        }
    }
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let local = ((days * 24 + hour) * 60 + minute) * 60 + second;
    let zone = text.get(at..)?.trim_start_matches(' ');
    let offset = match zone.as_bytes() {
        [] => return Some(Time::Local(local * 1_000_000 + micros)),
        b"Z" | b"UTC" => 0,
        [sign @ (b'+' | b'-'), digits @ ..] => {
            let digits = digits.iter().filter(|byte| **byte != b':');
            let digits = digits.map(|byte| char::from(*byte)).collect::<String>();
            let plain = digits.bytes().all(|byte| byte.is_ascii_digit());
            if !plain || !matches!(digits.len(), 2 | 4) {
                return None;
            }
            let hours = digits.get(..2)?.parse::<i64>().ok()?;
            let minutes = digits.get(2..)?.parse::<i64>().unwrap_or(0);
            if hours > 15 || minutes > 59 {
                return None;
            }
            let seconds = (hours * 60 + minutes) * 60;
            if *sign == b'-' { -seconds } else { seconds }
        }
        _ => return None,
    };
    Some(Time::Utc((local - offset) * 1_000_000 + micros))
}

/// Position in a delimited record. A quote opens a field only at its start, so `5" pipe` is text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Start,
    Plain,
    Quoted,
    /// After a quote inside a quoted field: the end, or half of a doubled quote.
    Closing,
}

impl At {
    fn after(self, byte: u8, delimiter: u8) -> Self {
        match (self, byte) {
            (Self::Quoted, b'"') => Self::Closing,
            (Self::Quoted, _) | (Self::Closing | Self::Start, b'"') => Self::Quoted,
            _ if byte == delimiter => Self::Start,
            _ => Self::Plain,
        }
    }
}

/// RFC 4180 records.
struct DelimitedReader<R> {
    input: R,
    delimiter: u8,
}

impl<R: BufRead> DelimitedReader<R> {
    /// Returns the fields of the next record, or `None` at the end. An inner `None` is a record
    /// that is not valid.
    #[allow(clippy::type_complexity)]
    fn next(&mut self) -> io::Result<Option<Option<Vec<Option<Cell>>>>> {
        let mut raw = Vec::new();
        loop {
            let mut at = At::Start;
            raw.clear();
            // A line break inside quotes belongs to the field.
            loop {
                let before = raw.len();
                if self.input.read_until(b'\n', &mut raw)? == 0 {
                    break;
                }
                let line = raw[before..].iter();
                at = line.fold(at, |at, byte| at.after(*byte, self.delimiter));
                if at != At::Quoted || raw.len() > MAX_RECORD_BYTES {
                    break;
                }
            }
            if raw.is_empty() {
                return Ok(None);
            }
            if raw.last() == Some(&b'\n') {
                raw.pop();
            }
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            if raw.is_empty() {
                continue; // a blank line
            }
            if at == At::Quoted || raw.len() > MAX_RECORD_BYTES {
                return Ok(Some(None));
            }
            return Ok(Some(self.fields(&raw)));
        }
    }

    fn fields(&self, raw: &[u8]) -> Option<Vec<Option<Cell>>> {
        let mut fields = Vec::new();
        let mut rest = raw;
        loop {
            let (value, was_quoted, after);
            if let Some(body) = rest.strip_prefix(b"\"") {
                let mut text = Vec::new();
                let mut at = 0;
                loop {
                    match (body.get(at)?, body.get(at + 1)) {
                        (b'"', Some(b'"')) => {
                            text.push(b'"');
                            at += 2;
                        }
                        (b'"', _) => break,
                        (byte, _) => {
                            text.push(*byte);
                            at += 1;
                        }
                    }
                }
                (value, was_quoted, after) = (text, true, &body[at + 1..]);
            } else {
                let end = rest.iter().position(|byte| *byte == self.delimiter);
                let end = end.unwrap_or(rest.len());
                (value, was_quoted, after) = (rest[..end].to_vec(), false, &rest[end..]);
            }
            let text = String::from_utf8(value).ok()?;
            let missing =
                text.is_empty() || (!was_quoted && matches!(text.as_str(), "\\N" | "NULL"));
            fields.push((!missing).then_some(Cell {
                text,
                quoted: false,
                nested: false,
            }));
            match after.split_first() {
                None => return Some(fields),
                Some((byte, next)) if *byte == self.delimiter => rest = next,
                // Text after a closing quote.
                Some(_) => return None,
            }
        }
    }
}

/// Objects, one per line. Columns appear in the order in which they are first seen.
struct JsonReader<R> {
    input: R,
    columns: Vec<String>,
    index: HashMap<String, usize>,
}

impl<R: BufRead> JsonReader<R> {
    fn next(&mut self) -> io::Result<Option<Record>> {
        let mut raw = Vec::new();
        loop {
            raw.clear();
            if self.input.read_until(b'\n', &mut raw)? == 0 {
                return Ok(None);
            }
            if raw.trim_ascii().is_empty() {
                continue;
            }
            return Ok(Some(self.record(raw.trim_ascii())));
        }
    }

    fn record(&mut self, raw: &[u8]) -> Record {
        if raw.len() > MAX_RECORD_BYTES {
            return None;
        }
        // The parser stops at 128 levels, so a hostile line is malformed and not a crash.
        let Ok(Value::Object(object)) = serde_json::from_slice::<Value>(raw) else {
            return None;
        };
        let mut cells = vec![None; self.columns.len()];
        for (name, value) in object {
            let at = match self.index.get(&name) {
                Some(at) => *at,
                None if self.columns.len() >= MAX_COLUMNS => return None,
                None => {
                    self.columns.push(name.clone());
                    self.index.insert(name, self.columns.len() - 1);
                    cells.push(None);
                    self.columns.len() - 1
                }
            };
            cells[at] = match value {
                Value::Null => None,
                Value::String(text) => Some(Cell {
                    text,
                    quoted: true,
                    nested: false,
                }),
                nested @ (Value::Array(_) | Value::Object(_)) => Some(Cell {
                    text: nested.to_string(),
                    quoted: true,
                    nested: true,
                }),
                scalar => Some(Cell {
                    text: scalar.to_string(),
                    quoted: false,
                    nested: false,
                }),
            };
        }
        Some(cells)
    }
}

enum Reader {
    Delimited(DelimitedReader<BufReader<File>>),
    Json(JsonReader<BufReader<File>>),
}

impl Reader {
    fn open(path: &Path, format: TextFormat) -> io::Result<Self> {
        let mut input = BufReader::with_capacity(256 * 1024, File::open(path)?);
        if input.fill_buf()?.starts_with(b"\xef\xbb\xbf") {
            input.consume(3);
        }
        Ok(match format {
            TextFormat::Delimited(delimiter) => {
                Self::Delimited(DelimitedReader { input, delimiter })
            }
            TextFormat::JsonLines => Self::Json(JsonReader {
                input,
                columns: Vec::new(),
                index: HashMap::new(),
            }),
        })
    }

    fn next(&mut self) -> io::Result<Option<Record>> {
        match self {
            Self::Delimited(reader) => reader.next(),
            Self::Json(reader) => reader.next(),
        }
    }
}

/// Result of the first pass over a file.
pub(crate) struct TextTable {
    format: TextFormat,
    kinds: Vec<Kind>,
    pub(crate) schema: SchemaRef,
    pub(crate) rows: u64,
    /// Records that are not in the table: wrong number of fields, bad quoting, invalid UTF-8 or
    /// invalid JSON.
    pub(crate) malformed: u64,
}

/// Empty names get a number, repeated ones a suffix. The guard refuses a table that has either.
fn usable_names(names: Vec<String>) -> Vec<String> {
    let mut used = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(names.len());
    for (at, name) in names.into_iter().enumerate() {
        let name = name.trim().replace('\0', "");
        let base = if name.is_empty() {
            format!("column_{}", at + 1)
        } else {
            name
        };
        let mut unique = base.clone();
        let mut suffix = 2;
        while !used.insert(unique.clone()) {
            unique = format!("{base}_{suffix}");
            suffix += 1;
        }
        out.push(unique);
    }
    out
}

fn invalid(text: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, text)
}

impl TextTable {
    /// First pass: names, types and counts. Blocking.
    pub(crate) fn scan(path: &Path, format: TextFormat) -> io::Result<Self> {
        let mut reader = Reader::open(path, format)?;
        let mut header = None;
        if matches!(format, TextFormat::Delimited(_)) {
            let cells = reader
                .next()?
                .flatten()
                .ok_or_else(|| invalid("no header"))?;
            if cells.len() > MAX_COLUMNS {
                return Err(invalid("too many columns"));
            }
            let names = cells
                .into_iter()
                .map(|cell| cell.map_or_else(String::new, |cell| cell.text));
            header = Some(names.collect::<Vec<_>>());
        }
        let mut columns = vec![Candidates::default(); header.as_ref().map_or(0, Vec::len)];
        let (mut rows, mut malformed) = (0, 0);
        while let Some(record) = reader.next()? {
            let fits = |cells: &Vec<Option<Cell>>| header.is_none() || cells.len() == columns.len();
            let Some(cells) = record.filter(fits) else {
                malformed += 1;
                continue;
            };
            rows += 1;
            columns.resize_with(columns.len().max(cells.len()), Candidates::default);
            for (column, cell) in columns.iter_mut().zip(&cells) {
                if let Some(cell) = cell {
                    column.observe(cell);
                }
            }
        }
        let names = match (header, reader) {
            (Some(names), _) => names,
            (None, Reader::Json(reader)) => reader.columns,
            (None, Reader::Delimited(_)) => Vec::new(),
        };
        let kinds = columns.iter().map(Candidates::kind).collect::<Vec<_>>();
        let fields = usable_names(names)
            .into_iter()
            .zip(&kinds)
            .map(|(name, kind)| {
                let field = Field::new(name, data_type(*kind), true);
                match kind {
                    Kind::Json => field.with_metadata(HashMap::from([(
                        super::JSON_MARKER.to_owned(),
                        "true".to_owned(),
                    )])),
                    _ => field,
                }
            });
        let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        Ok(Self {
            format,
            kinds,
            schema,
            rows,
            malformed,
        })
    }

    /// Second pass: typed batches. Blocking.
    pub(crate) fn convert(
        &self,
        path: &Path,
        mut sink: impl FnMut(RecordBatch) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut reader = Reader::open(path, self.format)?;
        let delimited = matches!(self.format, TextFormat::Delimited(_));
        if delimited {
            reader.next()?;
        }
        let mut pending: Vec<Vec<Option<Cell>>> = vec![Vec::new(); self.kinds.len()];
        let (mut waiting, mut rows) = (0, 0);
        while let Some(record) = reader.next()? {
            let Some(cells) = record.filter(|cells| !delimited || cells.len() == pending.len())
            else {
                continue;
            };
            let mut cells = cells.into_iter();
            for column in &mut pending {
                column.push(cells.next().flatten());
            }
            waiting += 1;
            rows += 1;
            if waiting == BATCH_ROWS {
                sink(self.batch(&mut pending)?)?;
                waiting = 0;
            }
        }
        if waiting > 0 {
            sink(self.batch(&mut pending)?)?;
        }
        if rows == self.rows {
            Ok(())
        } else {
            Err(invalid("the file changed while it was read"))
        }
    }

    fn batch(&self, pending: &mut [Vec<Option<Cell>>]) -> io::Result<RecordBatch> {
        let columns = pending.iter_mut().zip(&self.kinds);
        let columns = columns.map(|(cells, kind)| build(*kind, std::mem::take(cells)));
        let columns = columns.collect::<Result<Vec<_>, _>>()?;
        let options = arrow_array::RecordBatchOptions::new();
        let rows = columns.first().map(|column| column.len());
        RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &options.with_row_count(rows),
        )
        .map_err(|_| invalid("columns differ in length"))
    }
}

fn data_type(kind: Kind) -> DataType {
    match kind {
        Kind::Bool => DataType::Boolean,
        Kind::Int => DataType::Int64,
        Kind::Float => DataType::Float64,
        Kind::Date => DataType::Date32,
        Kind::Timestamp { utc } => {
            DataType::Timestamp(TimeUnit::Microsecond, utc.then(|| "UTC".into()))
        }
        Kind::Text | Kind::Json => DataType::Utf8,
    }
}

/// The first pass has accepted every value, so a failure means that the file has changed.
fn typed<T>(
    cells: Vec<Option<Cell>>,
    parse: impl Fn(&str) -> Option<T>,
) -> io::Result<Vec<Option<T>>> {
    cells
        .into_iter()
        .map(|cell| match cell {
            None => Ok(None),
            Some(cell) => parse(&cell.text)
                .map(Some)
                .ok_or_else(|| invalid("the file changed while it was read")),
        })
        .collect()
}

fn build(kind: Kind, cells: Vec<Option<Cell>>) -> io::Result<ArrayRef> {
    Ok(match kind {
        Kind::Bool => Arc::new(BooleanArray::from(typed(cells, parse_bool)?)),
        Kind::Int => Arc::new(Int64Array::from(typed(cells, parse_int)?)),
        Kind::Float => {
            let parse = |text: &str| {
                if is_nan(text) {
                    Some(None)
                } else {
                    parse_float(text).map(Some)
                }
            };
            let values = typed(cells, parse)?.into_iter().map(Option::flatten);
            Arc::new(values.collect::<Float64Array>())
        }
        Kind::Date => Arc::new(Date32Array::from(typed(cells, |text| {
            match parse_time(text) {
                Some(Time::Date(days)) => Some(days),
                _ => None,
            }
        })?)),
        Kind::Timestamp { utc } => {
            let micros = typed(cells, |text| match parse_time(text) {
                Some(Time::Local(at)) if !utc => Some(at),
                Some(Time::Utc(at)) if utc => Some(at),
                _ => None,
            })?;
            let array = TimestampMicrosecondArray::from(micros);
            Arc::new(array.with_timezone_opt(utc.then_some("UTC")))
        }
        Kind::Text | Kind::Json => {
            let texts = cells.into_iter().map(|cell| cell.map(|cell| cell.text));
            Arc::new(texts.collect::<StringArray>())
        }
    })
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, cast::AsArray, types::Int64Type};
    use proptest::prelude::*;

    use super::*;

    fn read(text: &[u8], format: TextFormat) -> (TextTable, Vec<RecordBatch>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t");
        std::fs::write(&path, text).unwrap();
        let table = TextTable::scan(&path, format).unwrap();
        let mut batches = Vec::new();
        table
            .convert(&path, |batch| {
                batches.push(batch);
                Ok(())
            })
            .unwrap();
        (table, batches)
    }

    fn types(table: &TextTable) -> Vec<(String, DataType)> {
        let fields = table.schema.fields().iter();
        fields
            .map(|field| (field.name().clone(), field.data_type().clone()))
            .collect()
    }

    #[test]
    fn fr_007_csv_types_nulls_and_malformed_rows() {
        let csv = b"\xef\xbb\xbfid,zip,price,day,at,seen,ok,note,note,\r\n\
            1,007,1.5,2026-01-02,2026-01-02 03:04:05,2026-01-02T03:04:05.25+02:00,true,\"a,\"\"b\"\"\nc\",x,\r\n\
            \r\n\
            2,08,NaN,\\N,,2026-01-02 03:04Z,FALSE,\"\",NULL,\r\n\
            3,too,few\r\n\
            4,1,1,2026-01-02,2026-01-02 00:00,2026-01-02 00:00Z,true,\"open\"x,y,\r\n\
            5,1,1,2026-01-02,2026-01-02 00:00,2026-01-02 00:00Z,true,\xff,y,\r\n";
        let (table, batches) = read(csv, TextFormat::Delimited(b','));
        assert_eq!((table.rows, table.malformed), (2, 3));
        let time =
            |zone: Option<&str>| DataType::Timestamp(TimeUnit::Microsecond, zone.map(Into::into));
        let expected = [
            ("id", DataType::Int64),
            ("zip", DataType::Utf8),
            ("price", DataType::Float64),
            ("day", DataType::Date32),
            ("at", time(None)),
            ("seen", time(Some("UTC"))),
            ("ok", DataType::Boolean),
            ("note", DataType::Utf8),
            ("note_2", DataType::Utf8),
            ("column_10", DataType::Utf8),
        ];
        assert_eq!(
            types(&table),
            expected.map(|(name, kind)| (name.to_owned(), kind))
        );
        let batch = &batches[0];
        let note = batch.column(7).as_string::<i32>();
        assert_eq!((note.value(0), note.is_null(1)), ("a,\"b\"\nc", true));
        assert!(
            batch.column(2).is_null(1),
            "NaN in a number column is missing"
        );
        let seen = batch
            .column(5)
            .as_primitive::<arrow_array::types::TimestampMicrosecondType>();
        let day = days_from_civil(2026, 1, 2).unwrap() * 86_400;
        assert_eq!(
            seen.value(0),
            (day + 3_600 + 4 * 60 + 5) * 1_000_000 + 250_000
        );
    }

    #[test]
    fn json_lines_keep_strings_as_text_and_nested_values_as_json() {
        let json = b"{\"a\":1,\"code\":\"12\",\"n\":{\"x\":[1]}}\n\nnot json\n[1]\n\
            {\"b\":2.5,\"a\":2,\"code\":\"13\",\"when\":\"2026-02-28\"}\n";
        let (table, batches) = read(json, TextFormat::JsonLines);
        assert_eq!((table.rows, table.malformed), (2, 2));
        let find = |name: &str| table.schema.field_with_name(name).unwrap().clone();
        assert_eq!(find("a").data_type(), &DataType::Int64);
        assert_eq!(find("b").data_type(), &DataType::Float64);
        assert_eq!(find("code").data_type(), &DataType::Utf8);
        assert_eq!(find("when").data_type(), &DataType::Date32);
        assert!(find("n").metadata().contains_key(super::super::JSON_MARKER));
        let a = batches[0].column_by_name("a").unwrap();
        assert_eq!(a.as_primitive::<Int64Type>().values(), &[1, 2]);
        assert!(batches[0].column_by_name("b").unwrap().is_null(0));
    }

    #[test]
    fn a_late_value_changes_the_type_of_its_column() {
        let mut csv = String::from("x\n");
        for n in 0..20_000 {
            csv.push_str(&format!("{n}\n"));
        }
        csv.push_str("oops\n");
        let (table, batches) = read(csv.as_bytes(), TextFormat::Delimited(b','));
        assert_eq!(types(&table)[0].1, DataType::Utf8);
        let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        assert_eq!((rows as u64, batches.len()), (table.rows, 3));
    }

    #[test]
    fn dates_are_checked() {
        for text in [
            "2026-02-29",
            "2026-13-01",
            "0000-01-01",
            "2026-01-01 24:00",
            "2026-01-01 1:00",
            "2026-01-01T00:00+1",
            "2026-01-01T00:00:00.",
            "2026-01-01 00:00:60",
            "20260101",
            "01/02/2026",
        ] {
            assert_eq!(parse_time(text), None, "{text}");
        }
        assert_eq!(parse_time("1970-01-01"), Some(Time::Date(0)));
        assert_eq!(parse_time("2000-02-29"), Some(Time::Date(11_016)));
        assert_eq!(
            parse_time("1970-01-01 00:00:01.123456789"),
            Some(Time::Local(1_123_456))
        );
        assert_eq!(
            parse_time("1970-01-01 00:00:00-0130"),
            Some(Time::Utc(5_400_000_000))
        );
    }

    #[test]
    fn long_digit_strings_stay_text() {
        assert_eq!(parse_int("9223372036854775808"), None);
        assert_eq!(parse_float("9223372036854775808"), None);
        assert_eq!(parse_float("1e400"), None);
        assert_eq!(parse_float("inf"), None);
        assert_eq!(parse_float("-0.5e-3"), Some(-0.5e-3));
    }

    proptest! {
        #[test]
        fn quoted_fields_round_trip(rows in prop::collection::vec(
            prop::collection::vec("[^\0]{1,12}", 3), 1..20)) {
            let mut csv = String::from("a,b,c\n");
            for row in &rows {
                let cells = row.iter().map(|cell| format!("\"{}\"", cell.replace('"', "\"\"")));
                csv.push_str(&cells.collect::<Vec<_>>().join(","));
                csv.push('\n');
            }
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("t");
            std::fs::write(&path, &csv).unwrap();
            let mut reader = Reader::open(&path, TextFormat::Delimited(b',')).unwrap();
            reader.next().unwrap();
            for row in &rows {
                let cells = reader.next().unwrap().unwrap().unwrap();
                let texts = cells.into_iter().map(|cell| cell.unwrap().text).collect::<Vec<_>>();
                prop_assert_eq!(&texts, row);
            }
            prop_assert!(reader.next().unwrap().is_none());
        }

        #[test]
        fn any_bytes_are_read_without_a_panic(bytes: Vec<u8>, json: bool) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("t");
            std::fs::write(&path, &bytes).unwrap();
            let format = if json { TextFormat::JsonLines } else { TextFormat::Delimited(b',') };
            if let Ok(table) = TextTable::scan(&path, format) {
                table.convert(&path, |_| Ok(())).unwrap();
            }
        }
    }
}
