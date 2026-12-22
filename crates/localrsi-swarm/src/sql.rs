//! What the swarm reads off SQL. Everything here works on tokens and trees of `sqlparser`.
//!
//! None of it is a check. Each query still goes through the guard behind its `DataSource`.

use std::collections::BTreeSet;

use localrsi_types::{
    error::{SqlGuardError, SqlRejection},
    time::UnixMillis,
};
use sqlparser::{
    ast::{Expr, GroupByExpr, JoinOperator, Select, SelectItem, SetExpr, Statement, TableFactor},
    dialect::PostgreSqlDialect,
    parser::Parser,
    tokenizer::{Token, Tokenizer},
};

const DIALECT: PostgreSqlDialect = PostgreSqlDialect {};
/// A tree is at most as deep as its text has tokens. More would overflow the stack.
const MAX_TOKENS: usize = 4_096;

const fn refused(code: SqlRejection) -> SqlGuardError {
    SqlGuardError { code, name: None }
}

fn tokens(sql: &str) -> Result<Vec<Token>, SqlGuardError> {
    let tokens = Tokenizer::new(&DIALECT, sql)
        .with_unescape(false)
        .tokenize();
    let tokens = tokens.map_err(|_| refused(SqlRejection::ParseError))?;
    if tokens.len() > MAX_TOKENS {
        Err(refused(SqlRejection::TooLong))
    } else {
        Ok(tokens)
    }
}

fn parse(tokens: Vec<Token>) -> Result<Statement, SqlGuardError> {
    let parsed = Parser::new(&DIALECT).with_tokens(tokens).parse_statements();
    // Parser messages quote the text, so only the fact is kept.
    let mut statements = parsed.map_err(|_| refused(SqlRejection::ParseError))?;
    match (statements.pop(), statements.is_empty()) {
        (Some(statement @ Statement::Query(_)), true) => Ok(statement),
        (Some(_), true) => Err(refused(SqlRejection::NotAQuery)),
        (Some(_), false) => Err(refused(SqlRejection::MultiStatement)),
        (None, _) => Err(refused(SqlRejection::ParseError)),
    }
}

/// How many rows a query without filters got from joining two tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinSize {
    /// One row per match.
    Rows,
    /// The only value is `COUNT(*)`.
    Counted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Outline {
    /// The result has one row per group (MT-04).
    pub(crate) grouped: bool,
    /// Set only if the size of the result is the size of the join.
    pub(crate) join: Option<JoinSize>,
}

/// Reads the canonical text of a sealed query. Text that does not parse has no outline.
pub(crate) fn outline(canonical: &str) -> Outline {
    let Ok(Statement::Query(query)) = tokens(canonical).and_then(parse) else {
        return Outline::default();
    };
    let SetExpr::Select(select) = &*query.body else {
        return Outline::default();
    };
    let grouped =
        !matches!(&select.group_by, GroupByExpr::Expressions(columns, _) if columns.is_empty());
    let limited = query.with.is_some() || query.limit_clause.is_some() || query.fetch.is_some();
    Outline {
        grouped,
        join: if grouped || limited {
            None
        } else {
            join_size(select)
        },
    }
}

fn join_size(select: &Select) -> Option<JoinSize> {
    let filtered = select.selection.is_some()
        || select.having.is_some()
        || select.distinct.is_some()
        || select.qualify.is_some();
    let [from] = &select.from[..] else {
        return None;
    };
    let [join] = &from.joins[..] else { return None };
    let table = |factor: &TableFactor| matches!(factor, TableFactor::Table { .. });
    let inner = matches!(
        join.join_operator,
        JoinOperator::Join(_) | JoinOperator::Inner(_)
    );
    if filtered || !inner || !table(&from.relation) || !table(&join.relation) {
        return None;
    }
    let expression = |item: &SelectItem| match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
            Some(expr.clone())
        }
        _ => None,
    };
    let shown: Vec<Expr> = select
        .projection
        .iter()
        .map(expression)
        .collect::<Option<_>>()?;
    match &shown[..] {
        [only] if only.to_string().eq_ignore_ascii_case("count(*)") => Some(JoinSize::Counted),
        columns
            if columns.iter().all(|column| {
                matches!(column, Expr::Identifier(_) | Expr::CompoundIdentifier(_))
            }) =>
        {
            Some(JoinSize::Rows)
        }
        _ => None,
    }
}

/// All names in a query as the database reads them: without quotes, or else in lower case.
pub(crate) fn words(sql: &str) -> Result<BTreeSet<String>, SqlGuardError> {
    let word = |token| match token {
        Token::Word(word) if word.quote_style.is_some() => Some(word.value),
        Token::Word(word) => Some(word.value.to_lowercase()),
        _ => None,
    };
    Ok(tokens(sql)?.into_iter().filter_map(word).collect())
}

/// Replaces `$as_of` and `$resolves_at` by integer literals and prints the resulting tree. Tokens
/// are exchanged one for one, so a value cannot change the structure of the query. A query
/// without them stays as it is.
pub(crate) fn at_times(
    sql: &str,
    as_of: UnixMillis,
    resolves_at: UnixMillis,
) -> Result<String, SqlGuardError> {
    let mut tokens = tokens(sql)?;
    let mut timed = false;
    for token in &mut tokens {
        if let Token::Placeholder(name) = token {
            timed = true;
            let time = match name.as_str() {
                "$as_of" => as_of,
                "$resolves_at" => resolves_at,
                _ => return Err(refused(SqlRejection::ParseError)),
            };
            *token = Token::Number(time.0.max(0).to_string(), false);
        }
    }
    let query = parse(tokens)?;
    Ok(if timed {
        query.to_string()
    } else {
        sql.to_owned()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outlines_tell_groups_and_joins() {
        let of = |sql: &str| {
            let outline = outline(sql);
            (outline.grouped, outline.join)
        };
        assert_eq!(
            of("SELECT region AS c1, avg(x) AS c2 FROM orders AS t1 GROUP BY region"),
            (true, None)
        );
        assert_eq!(
            of("SELECT count(*) AS c1 FROM a AS t1 JOIN b AS t2 ON t1.id = t2.id"),
            (false, Some(JoinSize::Counted))
        );
        assert_eq!(
            of("SELECT t1.id, t2.x FROM a AS t1 INNER JOIN b AS t2 ON t1.id = t2.id"),
            (false, Some(JoinSize::Rows))
        );
        for other in [
            "SELECT sum(t1.x) FROM a AS t1 JOIN b AS t2 ON t1.id = t2.id",
            "SELECT t1.id FROM a AS t1 JOIN b AS t2 ON t1.id = t2.id WHERE t1.x > 3",
            "SELECT t1.id FROM a AS t1 JOIN b AS t2 ON t1.id = t2.id LIMIT 5",
            "SELECT t1.id FROM a AS t1 LEFT JOIN b AS t2 ON t1.id = t2.id",
            "SELECT 1 UNION SELECT 2",
            "not sql",
        ] {
            assert_eq!(of(other), (false, None), "{other}");
        }
    }

    #[test]
    fn words_are_names_as_the_database_reads_them() {
        let words =
            words("SELECT Avg(o.Amount) FROM Orders o WHERE \"Kind\" = 'Region' -- note").unwrap();
        for known in ["avg", "o", "amount", "orders", "Kind"] {
            assert!(words.contains(known), "{known}");
        }
        assert!(!words.contains("Region") && !words.contains("note") && !words.contains("kind"));
    }

    #[test]
    fn times_are_literals() {
        let sql = "SELECT avg(x) AS actual FROM t WHERE ts >= $as_of AND ts < $resolves_at AND note <> '$as_of'";
        let (from, until) = (UnixMillis(5), UnixMillis(70));
        let filled = at_times(sql, from, until).unwrap();
        assert_eq!(
            filled,
            "SELECT avg(x) AS actual FROM t WHERE ts >= 5 AND ts < 70 AND note <> '$as_of'"
        );
        assert_eq!(at_times("SELECT  1 ", from, until).unwrap(), "SELECT  1 ");
        assert_eq!(
            at_times("SELECT $other", from, until).unwrap_err().code,
            SqlRejection::ParseError
        );
        assert_eq!(
            at_times("DELETE FROM t", from, until).unwrap_err().code,
            SqlRejection::NotAQuery
        );
        assert_eq!(
            at_times("SELECT 1; SELECT 2", from, until)
                .unwrap_err()
                .code,
            SqlRejection::MultiStatement
        );
        let deep = format!("SELECT 1{}", "+1".repeat(50_000));
        assert_eq!(
            at_times(&deep, from, until).unwrap_err().code,
            SqlRejection::TooLong
        );
    }
}
