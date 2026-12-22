//! Maps engine errors to classes without reading their text (SQL-60, SQL-61).

use localrsi_types::error::{DataError, QueryFailure};

/// The error an agent may see for a SQLSTATE.
///
/// The parameter is the five-character code and nothing else. Message, detail, hint, context
/// and column names can quote a vault value or a withheld column, so there is no way to pass
/// them. A malformed code is `EngineRejected` and is not repeated.
#[must_use]
pub fn from_sqlstate(sqlstate: &str, timeout_ms: u64) -> DataError {
    let class = sqlstate.get(..2).unwrap_or_default();
    let kind = match (sqlstate, class) {
        _ if sqlstate.len() != 5 => QueryFailure::EngineRejected,
        ("57014", _) => return DataError::Timeout { timeout_ms },
        ("22012", _) => QueryFailure::DivisionByZero,
        ("22003", _) => QueryFailure::NumericOverflow,
        ("22P02" | "22007" | "22008", _) => QueryFailure::InvalidCast,
        ("42804" | "42883" | "42846", _) => QueryFailure::TypeMismatch,
        ("25006", _) => QueryFailure::WriteAttempt,
        (_, "53" | "54") => QueryFailure::ResourceLimit,
        (_, "08") => QueryFailure::SourceUnavailable,
        (code, "57") if code.starts_with("57P0") => QueryFailure::SourceUnavailable,
        // Includes `42703`: "column does not exist" would confirm a withheld name.
        _ => QueryFailure::EngineRejected,
    };
    DataError::Execute { kind }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sql_61_every_row_of_the_table() {
        use QueryFailure as F;
        for (state, kind) in [
            ("22012", F::DivisionByZero),
            ("22003", F::NumericOverflow),
            ("22P02", F::InvalidCast),
            ("22007", F::InvalidCast),
            ("22008", F::InvalidCast),
            ("42804", F::TypeMismatch),
            ("42883", F::TypeMismatch),
            ("42846", F::TypeMismatch),
            ("53200", F::ResourceLimit),
            ("54001", F::ResourceLimit),
            ("08006", F::SourceUnavailable),
            ("57P01", F::SourceUnavailable),
            ("25006", F::WriteAttempt),
            ("42703", F::EngineRejected),
            ("57000", F::EngineRejected),
            ("XX000", F::EngineRejected),
            ("", F::EngineRejected),
            ("22", F::EngineRejected),
            ("éé1", F::EngineRejected),
        ] {
            assert!(
                matches!(from_sqlstate(state, 1), DataError::Execute { kind: found } if found == kind),
                "{state}"
            );
        }
        assert!(matches!(
            from_sqlstate("57014", 30_000),
            DataError::Timeout { timeout_ms: 30_000 }
        ));
    }

    #[test]
    fn sql_60_no_input_text_is_repeated() {
        let leak = "42703: column \"email\" does not exist";
        let shown = format!("{0} {0:?}", from_sqlstate(leak, 1));
        assert!(!shown.contains("email") && !shown.contains("42703"));
        assert_eq!(
            from_sqlstate("42703", 1).to_string(),
            from_sqlstate("42P01", 1).to_string()
        );
    }
}
