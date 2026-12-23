//! What a model may ask for (FR-034, INJ-04): a closed set of typed actions.
//!
//! None of them holds a URL, a path, a command or a connection string. Text that is not one valid
//! action is an `invalid_action`, never a panic.

use localrsi_types::{
    data::{LogicalType, TableRef, VisibleSchema, VisibleTable},
    error::SqlRejection,
    id::ContentHash,
    num::FiniteF64,
    redact::{Redacted, Redactor},
    sandbox::{TransformColumn, TransformSpec},
    schema,
    time::UnixMillis,
    verify::{
        CheckSpec, Claim, ClaimLineage, Direction, FalsifierKind, Measurement, MinEffect,
        SampleShape, StatTest,
    },
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    core::{arena::Archetype, event::Method},
    search::island::ROW_COUNT,
};

/// The pin of the root manifest. A worker with another version refuses the transform.
pub(crate) const ENGINE: &str = "monty=1.5.0";
const RESAMPLES: u32 = 10_000;
const MAX_NAMES: usize = 32;
/// Of a name that does not exist, in the reason of a refusal.
const NAME_CHARS: usize = 128;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Action {
    Query {
        sql: Redacted<String>,
    },
    Transform {
        sql: Redacted<String>,
        spec: TransformSpec,
    },
    Claim(Box<Claim>),
    Check(CheckSpec),
    Answer,
}

/// Why the model's text was not one action that this agent may take.
///
/// The model learns [`Invalid::cause`], the operator's log and the report learn all of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Invalid {
    /// Not one JSON object with a known action.
    Form,
    /// Another kind of agent takes this action.
    Role,
    /// No visible table has this name.
    Table(String),
    /// Missing, or withheld. The visible schema does not say which, and neither does this (SQL-35).
    Column(String),
    /// A part of the action that contradicts itself or its test.
    Claim(&'static str),
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Form => f.write_str("not one JSON object with a known action"),
            Self::Role => f.write_str("another kind of agent takes this action"),
            Self::Table(name) => write!(f, "no visible table is called `{name}`"),
            Self::Column(name) => write!(f, "no visible column is called `{name}`"),
            Self::Claim(reason) => f.write_str(reason),
        }
    }
}

impl Invalid {
    /// The code for the event log and the agent. A name is left out, because the agent wrote it.
    pub(crate) const fn cause(&self) -> Option<SqlRejection> {
        match self {
            Self::Table(_) => Some(SqlRejection::UnknownRelation),
            Self::Column(_) => Some(SqlRejection::UnknownColumn),
            Self::Form | Self::Role | Self::Claim(_) => None,
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Raw {
    Query {
        sql: String,
    },
    Transform {
        sql: String,
        transform: RawTransform,
    },
    Claim {
        claim: Box<RawClaim>,
    },
    Check {
        check: CheckSpec,
    },
    Answer {
        #[serde(default, rename = "summary")]
        _summary: String,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTransform {
    source: String,
    inputs: Vec<RawColumn>,
    outputs: Vec<RawColumn>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawColumn {
    name: String,
    r#type: ColumnType,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ColumnType {
    Bool,
    Int,
    Float,
    Text,
    Date,
    Timestamp,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawClaim {
    statement: String,
    table: String,
    #[serde(default)]
    key: Vec<String>,
    measure: String,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default)]
    event_time: Option<String>,
    #[serde(default)]
    window: Option<(Time, Time)>,
    sql: String,
    /// Read to be refused with a reason.
    #[serde(default)]
    transform: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    shape: Option<SampleShape>,
    test: Method,
    #[serde(default)]
    direction: Option<Direction>,
    #[serde(default)]
    min_effect: Option<MinEffect>,
}

/// Epoch milliseconds, a date, or a date with a time.
#[derive(Deserialize)]
#[serde(untagged)]
enum Time {
    Millis(i64),
    Text(String),
}

impl Time {
    fn read(&self) -> Option<UnixMillis> {
        let text = match self {
            Self::Millis(value) => return Some(UnixMillis(*value)),
            Self::Text(text) => text.trim(),
        };
        let time = text.parse::<jiff::Timestamp>().ok().or_else(|| {
            let date = text.parse::<jiff::civil::DateTime>().ok()?;
            jiff::tz::TimeZone::UTC.to_timestamp(date).ok()
        });
        time.map(|time| UnixMillis(time.as_millisecond()))
    }
}

/// Reads one action. Text around the JSON object, and a missing end, are repaired. That makes at
/// most two repairs, and both are functions of the text alone.
pub(crate) fn parse(
    text: &str,
    archetype: Archetype,
    seed: u64,
    visible: &VisibleSchema,
    redactor: &dyn Redactor,
) -> Result<Action, Invalid> {
    let raw = serde_json::from_str::<Raw>(text.trim()).ok();
    let raw = raw.or_else(|| {
        let (found, closed) = object(text)?;
        serde_json::from_str(found)
            .ok()
            .or_else(|| serde_json::from_str(&closed).ok())
    });
    let redacted = |text: &str| Redacted::text(redactor, text);
    let action = match raw.ok_or(Invalid::Form)? {
        Raw::Query { sql } => Action::Query {
            sql: redacted(&sql),
        },
        Raw::Transform { sql, transform } => Action::Transform {
            sql: redacted(&sql),
            spec: spec(transform, redactor)?,
        },
        Raw::Claim { claim } => {
            Action::Claim(Box::new(check_claim(*claim, seed, visible, redactor)?))
        }
        Raw::Check { check } => {
            if check.strata.len() > 2 {
                return Err(Invalid::Claim("a check has more than two strata"));
            }
            if check.window.is_some_and(|(from, until)| from >= until) {
                return Err(Invalid::Claim("the window ends before it starts"));
            }
            known(&check.strata, |name| {
                visible.tables.iter().any(|table| has_column(table, name))
            })?;
            Action::Check(check)
        }
        Raw::Answer { .. } => Action::Answer,
    };
    // CP-43. The reducer checks this again from the kind of the action.
    let transforms = archetype == Archetype::FeatureEngineer;
    let allowed = match &action {
        Action::Transform { .. } => transforms,
        Action::Claim(_) => archetype != Archetype::Skeptic,
        Action::Check(_) => archetype == Archetype::Skeptic,
        Action::Query { .. } | Action::Answer => true,
    };
    if allowed {
        Ok(action)
    } else {
        Err(Invalid::Role)
    }
}

/// The first JSON object in the text, and a copy without trailing commas and with every open
/// string and bracket closed.
fn object(text: &str) -> Option<(&str, String)> {
    let start = text.find('{')?;
    let mut open: Vec<char> = Vec::new();
    let mut fixed = String::new();
    let (mut quoted, mut escaped) = (false, false);
    for (at, char) in text[start..].char_indices() {
        if quoted {
            fixed.push(char);
            quoted = escaped || char != '"';
            escaped = !escaped && char == '\\';
            continue;
        }
        match char {
            '"' => quoted = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' => {
                fixed.truncate(fixed.trim_end_matches([',', ' ', '\n', '\t', '\r']).len());
                if open.pop() != Some(char) {
                    return None;
                }
            }
            _ => {}
        }
        fixed.push(char);
        if open.is_empty() {
            return Some((&text[start..=start + at], fixed));
        }
    }
    if escaped {
        fixed.pop();
    }
    if quoted {
        fixed.push('"');
    }
    fixed.truncate(fixed.trim_end_matches([',', ' ', '\n', '\t', '\r']).len());
    fixed.extend(open.iter().rev());
    Some((&text[start..], fixed))
}

fn spec(raw: RawTransform, redactor: &dyn Redactor) -> Result<TransformSpec, Invalid> {
    let column = |raw: RawColumn| TransformColumn {
        name: raw.name,
        logical_type: match raw.r#type {
            ColumnType::Bool => LogicalType::Bool,
            ColumnType::Int => LogicalType::Int,
            ColumnType::Float => LogicalType::Float,
            ColumnType::Text => LogicalType::Text,
            ColumnType::Date => LogicalType::Date,
            ColumnType::Timestamp => LogicalType::Timestamp { utc: true },
        },
        nullable: true,
    };
    let fits = |columns: &[RawColumn]| (1..=MAX_NAMES).contains(&columns.len());
    if !fits(&raw.inputs) || !fits(&raw.outputs) {
        return Err(Invalid::Claim("a transform has no columns or too many"));
    }
    let source = Redacted::text(redactor, &raw.source);
    Ok(TransformSpec {
        schema_version: schema::TRANSFORM_SPEC,
        code_hash: ContentHash::of_parts(
            "localrsi.transform.v1",
            &[source.get().as_bytes(), ENGINE.as_bytes()],
        ),
        source,
        engine: ENGINE.to_owned(),
        inputs: raw.inputs.into_iter().map(column).collect(),
        outputs: raw.outputs.into_iter().map(column).collect(),
    })
}

fn has_column(table: &VisibleTable, name: &str) -> bool {
    table.columns.iter().any(|column| column.name == name)
}

/// The first name that `exists` does not know is the reason of the refusal.
fn known<'a>(
    names: impl IntoIterator<Item = &'a String>,
    exists: impl Fn(&String) -> bool,
) -> Result<(), Invalid> {
    match names.into_iter().find(|name| !exists(name)) {
        Some(name) => Err(Invalid::Column(crate::frame::clean(name, NAME_CHARS))),
        None => Ok(()),
    }
}

/// `schema.name`, or the bare name if only one table has it.
fn find_table<'a>(visible: &'a VisibleSchema, name: &str) -> Option<&'a VisibleTable> {
    let full = visible
        .tables
        .iter()
        .find(|table| table.table.to_string() == name);
    full.or_else(|| {
        let mut found = visible
            .tables
            .iter()
            .filter(|table| table.table.name == name);
        found.next().filter(|_| found.next().is_none())
    })
}

/// A withheld column is absent from the visible schema, so it fails like one that does not exist
/// (SQL-35).
fn check_claim(
    raw: RawClaim,
    seed: u64,
    visible: &VisibleSchema,
    redactor: &dyn Redactor,
) -> Result<Claim, Invalid> {
    if raw.transform.is_some() {
        // It could write the groups from the outcome, on Discovery and on the Vault alike.
        return Err(Invalid::Claim(
            "a claim takes no transform: compute the columns of its test in the SQL",
        ));
    }
    let table = find_table(visible, &raw.table)
        .ok_or_else(|| Invalid::Table(crate::frame::clean(&raw.table, NAME_CHARS)))?;
    if raw.key.len() > MAX_NAMES || raw.features.len() > MAX_NAMES {
        return Err(Invalid::Claim("a claim names too many columns"));
    }
    let own = |name: &String| has_column(table, name);
    // A bare name, or `table.column` for a column of another table.
    let anywhere = |name: &String| {
        visible.tables.iter().any(|table| {
            let full = table.table.to_string();
            let qualified = [full.as_str(), &table.table.name].iter().any(|prefix| {
                let rest = name.strip_prefix(prefix);
                let rest = rest.and_then(|rest| rest.strip_prefix('.'));
                rest.is_some_and(|column| has_column(table, column))
            });
            qualified || has_column(table, name)
        })
    };
    known(raw.key.iter().chain(&raw.event_time), own)?;
    known(&raw.features, anywhere)?;
    if raw.measure != ROW_COUNT {
        known([&raw.measure], anywhere)?;
    }
    let window = match &raw.window {
        None => None,
        Some((from, until)) => {
            const UNREADABLE: Invalid = Invalid::Claim("the window has a time that is not one");
            let from = from.read().ok_or(UNREADABLE)?;
            let until = until.read().ok_or(UNREADABLE)?;
            if from >= until {
                return Err(Invalid::Claim("the window ends before it starts"));
            }
            Some((from, until))
        }
    };
    let (test, usual) = test(raw.test, seed);
    let shape = raw.shape.unwrap_or(usual);
    let fits = shape == usual || (test == StatTest::WelchT && shape == SampleShape::GroupedValues);
    let min_effect = match raw.min_effect {
        Some(effect) => effect,
        None => {
            default_effect(raw.test).ok_or(Invalid::Claim("the test needs a minimum effect"))?
        }
    };
    let (MinEffect::Relative { value }
    | MinEffect::Standardized { value }
    | MinEffect::Absolute { value }) = min_effect;
    if !fits {
        return Err(Invalid::Claim(
            "the test does not take a sample of this shape",
        ));
    }
    if value.get() <= 0.0 || !has_unit(raw.test, &min_effect) {
        return Err(Invalid::Claim(
            "the minimum effect is not positive or has a unit that the test has not",
        ));
    }
    Ok(Claim {
        statement: Redacted::text(redactor, &crate::frame::clean(&raw.statement, 500)),
        lineage: ClaimLineage {
            entity: TableRef::clone(&table.table),
            entity_key: if raw.key.is_empty() {
                table.primary_key.clone()
            } else {
                raw.key
            },
            measure: raw.measure,
            features: raw.features,
            event_time: raw.event_time,
            window,
        },
        measurement: Measurement {
            sql: Redacted::text(redactor, &raw.sql),
            transform: None,
            shape,
        },
        test,
        direction: raw.direction.unwrap_or(Direction::TwoSided),
        min_effect,
    })
}

/// The seed of the run, so that equal claims stay equal tests.
fn test(method: Method, seed: u64) -> (StatTest, SampleShape) {
    match method {
        Method::WelchT => (StatTest::WelchT, SampleShape::GroupedMoments),
        Method::TwoProportionZ => (StatTest::TwoProportionZ, SampleShape::GroupedCounts),
        Method::ChiSquare => (StatTest::ChiSquare, SampleShape::Contingency),
        Method::FisherExact => (StatTest::FisherExact, SampleShape::Contingency),
        Method::MannWhitneyU => (StatTest::MannWhitneyU, SampleShape::GroupedValues),
        Method::Permutation => (
            StatTest::Permutation {
                resamples: RESAMPLES,
                seed,
            },
            SampleShape::GroupedValues,
        ),
        Method::Spearman => (StatTest::Spearman, SampleShape::Pairs),
        Method::Pearson => (StatTest::Pearson, SampleShape::Pairs),
        Method::OlsSlope => (StatTest::OlsSlope, SampleShape::Design),
        Method::PairedSkill => (
            StatTest::PairedSkill {
                resamples: RESAMPLES,
                seed,
            },
            SampleShape::PairedLosses,
        ),
    }
}

/// MT-10. Only a difference between groups has a baseline to be relative to. A slope has a unit
/// that nobody but its author knows, so its minimum must be given.
fn default_effect(method: Method) -> Option<MinEffect> {
    let number = |value| FiniteF64::new(value).ok();
    match method {
        Method::WelchT | Method::TwoProportionZ | Method::Permutation => {
            Some(MinEffect::Relative {
                value: number(0.01)?,
            })
        }
        Method::OlsSlope => None,
        _ => Some(MinEffect::Absolute {
            value: number(0.1)?,
        }),
    }
}

/// Whether the test's effect has a value in this unit.
fn has_unit(method: Method, min_effect: &MinEffect) -> bool {
    match min_effect {
        MinEffect::Relative { .. } => matches!(
            method,
            Method::WelchT | Method::TwoProportionZ | Method::Permutation
        ),
        MinEffect::Standardized { .. } => matches!(method, Method::WelchT | Method::Permutation),
        MinEffect::Absolute { .. } => true,
    }
}

/// JSON Schema of the actions of an archetype, for constrained decoding.
pub(crate) fn json_schema(archetype: Archetype) -> String {
    let object = |properties: Value, required: Value| json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false});
    let (text, names) = (
        json!({"type": "string"}),
        json!({"type": "array", "items": {"type": "string"}, "maxItems": MAX_NAMES}),
    );
    let named = |name: &str, mut properties: Value, required: &[&str]| {
        properties["action"] = json!({"const": name});
        let required: Vec<&str> = std::iter::once("action")
            .chain(required.iter().copied())
            .collect();
        object(properties, json!(required))
    };
    let types = json!({"enum": ["bool", "int", "float", "text", "date", "timestamp"]});
    let column = object(
        json!({"name": text, "type": types}),
        json!(["name", "type"]),
    );
    let columns = json!({"type": "array", "items": column, "minItems": 1, "maxItems": MAX_NAMES});
    let transform = object(
        json!({"source": text, "inputs": columns, "outputs": columns}),
        json!(["source", "inputs", "outputs"]),
    );
    let window = json!({"type": "array", "items": text, "minItems": 2, "maxItems": 2});
    let mut actions = vec![named("query", json!({"sql": text}), &["sql"])];
    if archetype == Archetype::Skeptic {
        let kinds: Vec<&str> = FalsifierKind::ALL
            .into_iter()
            .map(super::prompt::falsifier_name)
            .collect();
        let times =
            json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2});
        let strata = json!({"type": "array", "items": {"type": "string"}, "maxItems": 2});
        let check = object(
            json!({"falsifier": {"enum": kinds}, "strata": strata, "window": times}),
            json!(["falsifier"]),
        );
        actions.push(named("check", json!({"check": check}), &["check"]));
    } else {
        let methods: Vec<&str> = Method::ALL.into_iter().map(Method::tag).collect();
        let shapes = [
            "grouped_moments",
            "grouped_counts",
            "contingency",
            "grouped_values",
            "pairs",
            "design",
            "paired_losses",
        ];
        let effect = object(
            json!({"unit": {"enum": ["relative", "standardized", "absolute"]}, "value": {"type": "number", "exclusiveMinimum": 0}}),
            json!(["unit", "value"]),
        );
        let claim = json!({
            "statement": text, "table": text, "key": names, "measure": text, "features": names, "event_time": text,
            "window": window, "sql": text, "shape": {"enum": shapes}, "test": {"enum": methods},
            "direction": {"enum": ["less", "greater", "two_sided"]}, "min_effect": effect,
        });
        if archetype == Archetype::FeatureEngineer {
            actions.push(named(
                "transform",
                json!({"sql": text, "transform": transform}),
                &["sql", "transform"],
            ));
        }
        let claim = object(
            claim,
            json!(["statement", "table", "measure", "sql", "test"]),
        );
        actions.push(named("claim", json!({"claim": claim}), &["claim"]));
    }
    actions.push(named("answer", json!({"summary": text}), &["summary"]));
    json!({"anyOf": actions}).to_string()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::runtime::brief::tests as sample;

    fn read(text: &str, archetype: Archetype) -> Result<Action, Invalid> {
        parse(
            text,
            archetype,
            7,
            &sample::schema(&["orders", "stores"], 5),
            &localrsi_redact::ByteRedactor,
        )
    }

    fn claim(extra: &str) -> String {
        format!(
            r#"{{"action": "claim", "claim": {{"statement": "s", "table": "orders", "measure": "m2",
                "sql": "SELECT 1", "test": "welch_t"{extra}}}}}"#
        )
    }

    #[test]
    fn actions_are_read_and_repaired() {
        let query = Ok(Action::Query {
            sql: Redacted::literal("SELECT 1"),
        });
        for text in [
            r#"{"action":"query","sql":"SELECT 1"}"#,
            "I will look first.\n```json\n{\"action\":\"query\",\"sql\":\"SELECT 1\"}\n``` {}",
            r#"{"action":"query","sql":"SELECT 1",}"#,
            r#"{"action":"query","sql":"SELECT 1"#,
        ] {
            assert_eq!(read(text, Archetype::HypothesisScout), query, "{text}");
        }
        for text in [
            "",
            "{",
            "SELECT 1",
            r#"{"action":"shell","command":"ls"}"#,
            r#"{"action":"query","sql":"SELECT 1","url":"http://x"}"#,
        ] {
            let read = read(text, Archetype::HypothesisScout);
            assert_eq!(read, Err(Invalid::Form), "{text}");
        }
        let check = r#"{"action":"check","check":{"falsifier":"leakage"}}"#;
        let read = read(check, Archetype::HypothesisScout);
        assert_eq!(read, Err(Invalid::Role));
    }

    #[test]
    fn claims_are_checked_against_the_visible_schema() {
        let read = |extra: &str| read(&claim(extra), Archetype::HypothesisScout);
        let Ok(Action::Claim(plain)) = read("") else {
            panic!("refused")
        };
        assert_eq!(
            plain.lineage.entity_key,
            sample::schema(&["orders"], 5).tables[0].primary_key
        );
        assert_eq!(plain.measurement.shape, SampleShape::GroupedMoments);
        let Ok(Action::Claim(dated)) =
            read(r#", "window": ["2024-03-01", "2024-03-02T12:00:00Z"]"#)
        else {
            panic!("refused")
        };
        let (from, until) = dated.lineage.window.unwrap();
        assert_eq!((from.0, until.0 - from.0), (1_709_251_200_000, 129_600_000));
        let refused = |extra: &str| read(extra).unwrap_err();
        assert!(read(r#", "shape": "pairs""#).is_err());
        assert!(read(r#", "features": ["ssn"]"#).is_err());
        assert!(read(r#", "window": ["2024-03-02", "2024-03-01"]"#).is_err());
        assert!(read(r#", "min_effect": {"unit": "absolute", "value": -1}"#).is_err());
        // Another table's column, with its table or without.
        assert!(read(r#", "features": ["stores.m3", "m4"]"#).is_ok());
        assert!(read(r#", "features": ["stores.ssn"]"#).is_err());
        assert!(read(r#", "features": ["payroll.m3"]"#).is_err());
        // Every refusal has a reason, and the agent learns the code of an unknown name.
        for (extra, column) in [
            (r#", "features": ["ssn"]"#, "ssn"),
            (r#", "key": ["nobody"]"#, "nobody"),
            (r#", "event_time": "placed""#, "placed"),
        ] {
            let reason = refused(extra);
            assert_eq!(reason, Invalid::Column(column.to_owned()));
            assert_eq!(reason.cause(), Some(SqlRejection::UnknownColumn));
        }
        let unknown = |from: &str, to: &str| {
            let text = claim("").replace(from, to);
            parse(
                &text,
                Archetype::HypothesisScout,
                7,
                &sample::schema(&["orders", "stores"], 5),
                &localrsi_redact::ByteRedactor,
            )
        };
        let table = unknown(r#""table": "orders""#, r#""table": "payroll""#);
        assert_eq!(table, Err(Invalid::Table("payroll".to_owned())));
        // SQL-35: a withheld measure is not in the visible schema, so it fails like a typo.
        let measure = unknown(r#""measure": "m2""#, r#""measure": "churned""#);
        assert_eq!(measure, Err(Invalid::Column("churned".to_owned())));
        assert_eq!(refused(r#", "shape": "pairs""#).cause(), None);
    }

    #[test]
    fn only_feature_engineers_transform() {
        let columns = r#"[{"name": "x", "type": "float"}]"#;
        let text = format!(
            r#"{{"action":"transform","sql":"SELECT 1","transform":{{"source":"def transform(c): return c","inputs":{columns},"outputs":{columns}}}}}"#
        );
        assert!(matches!(
            read(&text, Archetype::FeatureEngineer),
            Ok(Action::Transform { .. })
        ));
        assert_eq!(read(&text, Archetype::AnomalyHunter), Err(Invalid::Role));
        assert_eq!(read(&text, Archetype::Skeptic), Err(Invalid::Role));
    }

    /// `11e`: with a transform between its query and its test, a claim could set `grp` from `y` on
    /// both sides of the split. No archetype may register one, and the schema does not offer it.
    #[test]
    fn a_claim_takes_no_transform() {
        let columns = r#"[{"name": "grp", "type": "text"}, {"name": "value", "type": "float"}]"#;
        let source = r#"def transform(c): return {'grp': ['a' if v > 0 else 'b' for v in c['value']], 'value': c['value']}"#;
        let extra = format!(
            r#", "transform": {{"source": "{source}", "inputs": {columns}, "outputs": {columns}}}"#
        );
        for archetype in [
            Archetype::FeatureEngineer,
            Archetype::HypothesisScout,
            Archetype::CausalProber,
        ] {
            let refused = read(&claim(&extra), archetype).unwrap_err();
            assert!(
                matches!(refused, Invalid::Claim(reason) if reason.contains("takes no transform")),
                "{refused:?}"
            );
            let schema: Value = serde_json::from_str(&json_schema(archetype)).unwrap();
            let actions = schema["anyOf"].as_array().unwrap();
            let claim = actions
                .iter()
                .find_map(|action| action["properties"].get("claim"));
            assert!(claim.unwrap()["properties"].get("transform").is_none());
        }
    }

    #[test]
    fn the_engine_is_the_pinned_one() {
        let manifest =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml"))
                .unwrap();
        let version = ENGINE.trim_start_matches("monty=");
        assert!(manifest.contains(&format!("monty = \"={version}\"")));
    }

    #[test]
    fn schemas_are_json() {
        for (archetype, actions) in [
            (Archetype::Skeptic, 3),
            (Archetype::FeatureEngineer, 4),
            (Archetype::CausalProber, 3),
        ] {
            let schema: Value = serde_json::from_str(&json_schema(archetype)).unwrap();
            assert_eq!(schema["anyOf"].as_array().unwrap().len(), actions);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2_000))]
        #[test]
        fn fr_034_invalid_action_never_panics(
            text in "[\\{\\}\\[\\]\",:\\\\a-c é\n]{0,60}",
            cut in 0usize..200,
        ) {
            let _ = read(&text, Archetype::HypothesisScout);
            let whole = claim("");
            let cut = (0..=cut.min(whole.len())).rev().find(|at| whole.is_char_boundary(*at)).unwrap();
            let _ = read(&whole[..cut], Archetype::HypothesisScout);
            let _ = read(&format!("{}{text}", &whole[..cut]), Archetype::HypothesisScout);
        }
    }
}
