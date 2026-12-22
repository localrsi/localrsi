//! The allowlists: functions, operators, cast types, literals and time fields (SQL-40 to SQL-43).
//! Anything that is not listed is rejected. Bump [`crate::ALLOWLIST_VERSION`] on every change.

use localrsi_types::error::{SqlGuardError, SqlRejection};
use sqlparser::ast::{
    BinaryOperator, CharacterLength, DataType, DateTimeField, ExactNumberInfo, TimezoneInfo, Value,
};

use crate::{reject, reject_name};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FunctionKind {
    Aggregate,
    /// Needs `WITHIN GROUP`.
    OrderedSet,
    Window,
    Scalar,
}

/// `FUNCTION_ALLOWLIST_V1`. `name` is lowercase.
pub(crate) fn function(name: &str) -> Option<FunctionKind> {
    Some(match name {
        "count" | "sum" | "avg" | "min" | "max" | "bool_and" | "bool_or" | "every"
        | "stddev_samp" | "stddev_pop" | "var_samp" | "var_pop" | "corr" | "covar_samp"
        | "covar_pop" | "regr_slope" | "regr_intercept" | "regr_r2" | "regr_count" => {
            FunctionKind::Aggregate
        }
        "percentile_cont" | "percentile_disc" | "mode" => FunctionKind::OrderedSet,
        "row_number" | "rank" | "dense_rank" | "percent_rank" | "cume_dist" | "ntile" | "lag"
        | "lead" | "first_value" | "last_value" | "nth_value" => FunctionKind::Window,
        "abs" | "ceil" | "floor" | "round" | "trunc" | "sign" | "sqrt" | "ln" | "log" | "exp"
        | "power" | "mod" | "greatest" | "least" | "width_bucket" | "coalesce" | "nullif"
        | "lower" | "upper" | "length" | "char_length" | "substr" | "substring" | "left"
        | "right" | "trim" | "ltrim" | "rtrim" | "btrim" | "position" | "strpos" | "split_part"
        | "starts_with" | "date_trunc" | "date_part" | "extract" | "to_char" | "age" => {
            FunctionKind::Scalar
        }
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OperatorKind {
    Logic,
    Comparison,
    Arithmetic,
}

/// SQL-41, with the name used in fingerprints.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "the wildcard rejects, so a new operator is never let through"
)]
pub(crate) fn operator(op: &BinaryOperator) -> Result<(OperatorKind, &'static str), SqlGuardError> {
    use BinaryOperator as B;
    use OperatorKind::{Arithmetic, Comparison, Logic};
    Ok(match op {
        B::And => (Logic, "and"),
        B::Or => (Logic, "or"),
        B::Eq => (Comparison, "="),
        B::NotEq => (Comparison, "<>"),
        B::Lt => (Comparison, "<"),
        B::LtEq => (Comparison, "<="),
        B::Gt => (Comparison, ">"),
        B::GtEq => (Comparison, ">="),
        B::Plus => (Arithmetic, "+"),
        B::Minus => (Arithmetic, "-"),
        B::Multiply => (Arithmetic, "*"),
        B::Divide => (Arithmetic, "/"),
        B::Modulo => (Arithmetic, "%"),
        B::StringConcat => (Arithmetic, "||"),
        other => return Err(reject_name(SqlRejection::Operator, other)),
    })
}

/// The same comparison read from the other side.
pub(crate) fn flip(op: &'static str) -> &'static str {
    match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        ">=" => "<=",
        same => same,
    }
}

/// SQL-42. Rewrites synonyms to one spelling and returns the name used in fingerprints.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "the wildcard rejects, so a new type is never let through"
)]
pub(crate) fn cast_type(data_type: &mut DataType) -> Result<&'static str, SqlGuardError> {
    use DataType as T;
    let (canonical, name) = match &*data_type {
        T::SmallInt(None) | T::Int2(None) => (T::SmallInt(None), "smallint"),
        T::Int(None) | T::Integer(None) | T::Int4(None) => (T::Int(None), "int"),
        T::BigInt(None) | T::Int8(None) => (T::BigInt(None), "bigint"),
        T::Real | T::Float4 => (T::Real, "real"),
        T::DoublePrecision | T::Float8 | T::Float(ExactNumberInfo::None) => {
            (T::DoublePrecision, "double")
        }
        T::Numeric(info) | T::Decimal(info) => (T::Numeric(*info), "numeric"),
        T::Text => (T::Text, "text"),
        T::Varchar(length) | T::CharacterVarying(length) if plain_length(length.as_ref()) => {
            (T::Varchar(*length), "varchar")
        }
        T::Boolean | T::Bool => (T::Boolean, "boolean"),
        T::Date => (T::Date, "date"),
        T::Time(precision, TimezoneInfo::None | TimezoneInfo::WithoutTimeZone) => {
            (T::Time(*precision, TimezoneInfo::None), "time")
        }
        T::Timestamp(precision, TimezoneInfo::None | TimezoneInfo::WithoutTimeZone) => {
            (T::Timestamp(*precision, TimezoneInfo::None), "timestamp")
        }
        T::Timestamp(precision, TimezoneInfo::Tz | TimezoneInfo::WithTimeZone) => {
            // `TIMESTAMPTZ(3)` does not survive a round trip, the long form does.
            let zone = if precision.is_some() {
                TimezoneInfo::WithTimeZone
            } else {
                TimezoneInfo::Tz
            };
            (T::Timestamp(*precision, zone), "timestamptz")
        }
        T::Interval {
            fields: None,
            precision: None,
        } => (
            T::Interval {
                fields: None,
                precision: None,
            },
            "interval",
        ),
        other => return Err(reject_name(SqlRejection::CastType, other)),
    };
    *data_type = canonical;
    Ok(name)
}

fn plain_length(length: Option<&CharacterLength>) -> bool {
    match length {
        None | Some(CharacterLength::IntegerLength { unit: None, .. }) => true,
        Some(CharacterLength::IntegerLength { unit: Some(_), .. } | CharacterLength::Max) => false,
    }
}

/// SQL-43. The offending literal is not echoed: it can be long, and it is never a name.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "the wildcard rejects, so a new literal is never let through"
)]
pub(crate) fn literal(value: &Value) -> Result<(), SqlGuardError> {
    let allowed = match value {
        // `1_000` is one number in PostgreSQL 16 and `1 AS _000` before.
        Value::Number(text, false) => !text.contains('_'),
        Value::SingleQuotedString(text) => !text.contains('\0'),
        Value::Boolean(_) | Value::Null => true,
        _ => false,
    };
    if allowed {
        Ok(())
    } else {
        Err(reject(SqlRejection::LiteralKind))
    }
}

/// Fields of `EXTRACT`. The time zone fields are constant, because sessions run in UTC.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "the wildcard rejects, so a new field is never let through"
)]
pub(crate) fn extract_field(field: &DateTimeField) -> Result<&'static str, SqlGuardError> {
    use DateTimeField as F;
    Ok(match field {
        F::Century => "century",
        F::Day => "day",
        F::Decade => "decade",
        F::Dow => "dow",
        F::Doy => "doy",
        F::Epoch => "epoch",
        F::Hour => "hour",
        F::Isodow => "isodow",
        F::Isoyear => "isoyear",
        F::Julian => "julian",
        F::Microseconds => "microseconds",
        F::Millennium => "millennium",
        F::Milliseconds => "milliseconds",
        F::Minute => "minute",
        F::Month => "month",
        F::Quarter => "quarter",
        F::Second => "second",
        F::Week(None) => "week",
        F::Year => "year",
        other => return Err(reject_name(SqlRejection::FunctionSyntax, other)),
    })
}

/// `INTERVAL '3' DAY`.
pub(crate) fn interval_field(field: &DateTimeField) -> bool {
    use DateTimeField as F;
    matches!(
        field,
        F::Year | F::Month | F::Day | F::Hour | F::Minute | F::Second
    )
}
