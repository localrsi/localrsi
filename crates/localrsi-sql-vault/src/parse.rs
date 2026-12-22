//! Text to AST and back: size and shape checks, parsing, rendering, round-trip check.

use std::fmt::Write as _;

use localrsi_types::error::{SqlGuardError, SqlRejection};
use sqlparser::{
    ast::{Query, Statement},
    dialect::PostgreSqlDialect,
    keywords::Keyword,
    parser::{Parser, ParserError},
    tokenizer::{Token, TokenWithSpan, Tokenizer},
};

use crate::reject;

/// SQL-05.
const MAX_INPUT_BYTES: usize = 64 * 1024;
/// Upper bound on the depth of the tree the parser may build. `sqlparser` limits recursion, but
/// it reads `1+1+1+...` in a loop, and the resulting left-deep tree overflows the stack when it
/// is dropped. The sealer applies the real limits; this one only keeps the tree droppable.
const MAX_CHAIN: u32 = 1_024;
/// `a JOIN b JOIN c ... ON ... ON ...` recurses in the parser without its depth guard.
const MAX_JOINS: u32 = 64;
const MAX_SET_OPERATIONS: u32 = 256;

const DIALECT: PostgreSqlDialect = PostgreSqlDialect {};

/// Parses untrusted text into exactly one query (SQL-02, SQL-05, SQL-10).
pub(crate) fn parse(sql: &str) -> Result<Box<Query>, SqlGuardError> {
    if sql.len() > MAX_INPUT_BYTES {
        return Err(reject(SqlRejection::TooLong));
    }
    let tokens = tokenize(sql)?;
    check_shape(&tokens)?;
    let mut statements = statements(tokens)?;
    let Some(statement) = statements.pop() else {
        return Err(reject(SqlRejection::ParseError));
    };
    if !statements.is_empty() {
        return Err(reject(SqlRejection::MultiStatement));
    }
    match statement {
        Statement::Query(query) => Ok(query),
        _ => Err(reject(SqlRejection::NotAQuery)),
    }
}

fn tokenize(sql: &str) -> Result<Vec<TokenWithSpan>, SqlGuardError> {
    Tokenizer::new(&DIALECT, sql)
        .with_unescape(false)
        .tokenize_with_location()
        .map_err(|_| reject(SqlRejection::ParseError))
}

/// Parser messages quote the input, so only the kind of error is kept.
fn statements(tokens: Vec<TokenWithSpan>) -> Result<Vec<Statement>, SqlGuardError> {
    Parser::new(&DIALECT)
        .with_tokens_with_locations(tokens)
        .parse_statements()
        .map_err(|error| {
            reject(match error {
                ParserError::RecursionLimitExceeded => SqlRejection::Depth,
                ParserError::TokenizerError(_) | ParserError::ParserError(_) => {
                    SqlRejection::ParseError
                }
            })
        })
}

/// Bounds the depth of the tree before it exists. Each open bracket or `CASE` keeps a count of
/// the tokens that can deepen the current operand chain. Their sum bounds the depth from above.
fn check_shape(tokens: &[TokenWithSpan]) -> Result<(), SqlGuardError> {
    let mut open = Vec::with_capacity(16);
    let (mut current, mut total) = (0u32, 0u32);
    let (mut joins, mut set_operations) = (0u32, 0u32);
    for token in tokens {
        let deepens = match &token.token {
            Token::Whitespace(_)
            | Token::Number(..)
            | Token::SingleQuotedString(_)
            | Token::Period
            | Token::SemiColon
            | Token::EOF => false,
            Token::LParen => {
                open.push(current);
                current = 0;
                true
            }
            Token::RParen => {
                if let Some(outer) = open.pop() {
                    total -= current;
                    current = outer;
                }
                false
            }
            Token::Comma => {
                total -= current;
                current = 0;
                false
            }
            Token::Word(word) if word.quote_style.is_some() => false,
            Token::Word(word) => match word.keyword {
                Keyword::NoKeyword => false,
                Keyword::CASE => {
                    open.push(current);
                    current = 0;
                    true
                }
                Keyword::END => {
                    if let Some(outer) = open.pop() {
                        total -= current;
                        current = outer;
                    }
                    false
                }
                // Each of these starts a new expression. `FROM` and `GROUP` do not belong here:
                // `IS DISTINCT FROM` and `WITHIN GROUP` continue a chain.
                Keyword::SELECT
                | Keyword::WHERE
                | Keyword::HAVING
                | Keyword::ORDER
                | Keyword::LIMIT
                | Keyword::ON
                | Keyword::WHEN
                | Keyword::THEN
                | Keyword::ELSE => {
                    total -= current;
                    current = 0;
                    false
                }
                Keyword::JOIN => {
                    joins += 1;
                    false
                }
                Keyword::UNION | Keyword::INTERSECT | Keyword::EXCEPT | Keyword::MINUS => {
                    set_operations += 1;
                    false
                }
                _ => true,
            },
            _ => true,
        };
        if deepens {
            current += 1;
            total += 1;
        }
        if total > MAX_CHAIN || joins > MAX_JOINS || set_operations > MAX_SET_OPERATIONS {
            return Err(reject(SqlRejection::Depth));
        }
    }
    Ok(())
}

/// The only text an engine may receive (SQL-03).
pub(crate) fn render(query: &Query, capacity: usize) -> String {
    let mut out = String::with_capacity(capacity);
    // Writing to a `String` cannot fail. A partial text would fail the round-trip check.
    let _ = write!(out, "{query}");
    out
}

/// SQL-04: the engine will read the same tree that was checked.
pub(crate) fn verify_round_trip(rendered: &str, query: &Query) -> Result<(), SqlGuardError> {
    let failed = || reject(SqlRejection::RoundTripMismatch);
    let statements = tokenize(rendered)
        .and_then(statements)
        .map_err(|_| failed())?;
    match statements.as_slice() {
        [Statement::Query(parsed)] if **parsed == *query => Ok(()),
        _ => Err(failed()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(sql: &str) -> Option<SqlRejection> {
        parse(sql).err().map(|error| error.code)
    }

    #[test]
    fn sql_05_long_and_deep_input_is_rejected_without_a_crash() {
        assert_eq!(
            code(&format!("SELECT '{}'", "x".repeat(MAX_INPUT_BYTES))),
            Some(SqlRejection::TooLong)
        );
        let deep = [
            format!("SELECT 1{}", "+1".repeat(30_000)),
            format!("SELECT 1{}", "::int".repeat(12_000)),
            format!("SELECT 1{}", " IS NULL".repeat(8_000)),
            format!("SELECT a{}", " IS DISTINCT FROM a".repeat(3_000)),
            format!("SELECT 1{}", " UNION SELECT 1".repeat(4_000)),
            format!("SELECT * FROM a{}", " JOIN a".repeat(8_000)),
            format!("SELECT 1::int{}", "[]".repeat(30_000)),
            format!("SELECT {}1", "NOT ".repeat(10_000)),
            format!("SELECT {}1", "- ".repeat(30_000)),
            format!("SELECT {}1{}", "(".repeat(30_000), ")".repeat(30_000)),
            format!(
                "SELECT 1{}",
                "+mode() WITHIN GROUP (ORDER BY a)".repeat(1_900)
            ),
            format!("SELECT {}1", "CASE WHEN ".repeat(6_000)),
            format!("SELECT 1 {}1", "END + ".repeat(9_000)),
        ];
        for sql in deep {
            assert!(
                matches!(
                    code(&sql),
                    Some(SqlRejection::Depth | SqlRejection::ParseError)
                ),
                "{}",
                &sql[..40]
            );
        }
    }

    #[test]
    fn wide_input_is_not_deep() {
        let list = vec!["1"; 5_000].join(", ");
        assert_eq!(code(&format!("SELECT a FROM t WHERE a IN ({list})")), None);
        let whens = "WHEN a = 1 THEN 2 ".repeat(1_500);
        assert_eq!(code(&format!("SELECT CASE {whens} END FROM t")), None);
    }

    #[test]
    fn sql_04_a_changed_tree_fails_the_round_trip() {
        let query = parse("SELECT 'a''''b', \"x\"\"y\", 'q\\' FROM t").unwrap();
        let text = render(&query, 64);
        assert_eq!(text, "SELECT 'a''''b', \"x\"\"y\", 'q\\' FROM t");
        verify_round_trip(&text, &query).unwrap();
        for other in ["SELECT 1", "SELECT 1; SELECT 1", "SELECT", "'"] {
            assert_eq!(
                verify_round_trip(other, &query).unwrap_err().code,
                SqlRejection::RoundTripMismatch
            );
        }
    }
}
