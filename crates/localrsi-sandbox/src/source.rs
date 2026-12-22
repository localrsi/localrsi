//! What is checked about a transform before any worker sees it.

use localrsi_types::{
    error::{LocalRsiError, SandboxError, SandboxLimitKind},
    id::ContentHash,
    redact::Redacted,
    sandbox::TransformSpec,
    schema,
};

/// SBX-07.
const MAX_SOURCE: usize = 64 * 1024;
const MAX_NESTING: usize = 64;

/// The engine that this build hosts, as [`TransformSpec::engine`] names it.
#[must_use]
pub fn engine() -> String {
    format!("monty={}", monty_types::MONTY_VERSION)
}

/// [`TransformSpec::code_hash`] of a program for the hosted engine.
#[must_use]
pub fn code_hash(source: &str) -> ContentHash {
    let engine = engine();
    ContentHash::of_parts(
        "localrsi.transform.v1",
        &[source.as_bytes(), engine.as_bytes()],
    )
}

/// Checks everything about `spec` that needs no interpreter, and returns its source.
pub(crate) fn validate(spec: &TransformSpec) -> Result<String, SandboxError> {
    if spec.schema_version != schema::TRANSFORM_SPEC {
        return Err(LocalRsiError::NotImplemented {
            feature: "this version of the transform schema",
        }
        .into());
    }
    if spec.engine != engine() {
        return Err(LocalRsiError::NotImplemented {
            feature: "a transform engine other than the pinned one",
        }
        .into());
    }
    let source = spec.source.to_string();
    limit(&source)?;
    if code_hash(&source) != spec.code_hash {
        return Err(SandboxError::Syntax {
            message: Redacted::literal("the source does not match its code hash"),
        });
    }
    Ok(source)
}

/// SBX-07. The parser never sees a source that is too long or too deep.
pub(crate) fn limit(source: &str) -> Result<(), SandboxError> {
    if source.len() > MAX_SOURCE || nesting(source) > MAX_NESTING {
        return Err(SandboxError::Limit {
            limit: SandboxLimitKind::Source,
        });
    }
    Ok(())
}

/// Deepest nesting of brackets outside strings and comments, in one pass.
///
/// This is the limit of the specification. What keeps the parser's stack safe is `monty`'s own
/// scan, which the worker switches on for every source.
fn nesting(source: &str) -> usize {
    let bytes = source.as_bytes();
    let (mut depth, mut deepest, mut i) = (0usize, 0, 0);
    while let Some(byte) = bytes.get(i) {
        match byte {
            b'(' | b'[' | b'{' => {
                depth += 1;
                deepest = deepest.max(depth);
            }
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'#' => {
                let line = bytes[i..].iter().position(|b| *b == b'\n');
                i += line.unwrap_or(bytes.len() - i);
                continue;
            }
            quote @ (b'"' | b'\'') => {
                i = end_of_string(bytes, i, *quote);
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    deepest
}

/// The position after the string that starts at `start`.
fn end_of_string(bytes: &[u8], start: usize, quote: u8) -> usize {
    let triple = bytes[start..].starts_with(&[quote; 3]);
    let mut i = start + if triple { 3 } else { 1 };
    while let Some(byte) = bytes.get(i) {
        match byte {
            b'\\' => i += 2,
            b'\n' if !triple => return i,
            b if *b == quote && !triple => return i + 1,
            b if *b == quote && bytes[i..].starts_with(&[quote; 3]) => return i + 3,
            _ => i += 1,
        }
    }
    bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(source: &str) -> TransformSpec {
        TransformSpec {
            schema_version: schema::TRANSFORM_SPEC,
            source: Redacted::text(&crate::testing::Plain, source),
            code_hash: code_hash(source),
            engine: engine(),
            inputs: vec![],
            outputs: vec![],
        }
    }

    #[test]
    fn nesting_ignores_strings_and_comments() {
        assert_eq!(nesting("f([1, {2: (3)}])"), 4);
        assert_eq!(nesting("# ((((\nx = '((' + \"[[\" + '''(\n'(''' "), 0);
        assert_eq!(nesting(r"x = '\'((' + (1)"), 1);
        // An open string ends with its line, so what follows is counted.
        assert_eq!(nesting("x = '\n((1))"), 2);
        assert_eq!(nesting(")))(("), 2);
        assert_eq!(nesting("'\\"), 0);
    }

    #[test]
    fn sources_that_are_long_or_deep_are_refused() {
        let is_limit = |source: String| {
            matches!(
                limit(&source),
                Err(SandboxError::Limit {
                    limit: SandboxLimitKind::Source
                })
            )
        };
        assert!(!is_limit("#".repeat(MAX_SOURCE)));
        assert!(is_limit("#".repeat(MAX_SOURCE + 1)));
        let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert!(!is_limit(nested(MAX_NESTING)));
        assert!(is_limit(nested(MAX_NESTING + 1)));
    }

    #[test]
    fn a_spec_must_match_its_hash_and_engine() {
        let good = spec("def transform(columns):\n    return columns");
        assert!(validate(&good).is_ok());
        let mut other = good.clone();
        other.engine = "monty=1.4.0".to_owned();
        assert!(matches!(
            validate(&other),
            Err(SandboxError::NotImplemented(_))
        ));
        let mut other = good.clone();
        other.code_hash = code_hash("");
        assert!(matches!(validate(&other), Err(SandboxError::Syntax { .. })));
        let mut other = good;
        other.schema_version += 1;
        assert!(validate(&other).is_err());
    }
}
