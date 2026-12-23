//! Canonical SQL as the Skeptic sees it: its structure, without any text of the Investigator
//! (P2-L8). Relations, output names and common tables already have generated names there. What an
//! author can still choose freely are string literals and the names of windows, and both could
//! carry an argument instead of evidence.

use std::collections::BTreeMap;

/// Shown instead of SQL that is not in the canonical form.
const HIDDEN: &str = "(not shown)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token<'a> {
    /// `'...'`, quotes included.
    Literal(&'a str),
    /// `"..."`, quotes included.
    Quoted(&'a str),
    /// Keywords are upper case in canonical SQL, names that need no quotes lower case.
    Word(&'a str),
    Other(&'a str),
}

/// One pass over the bytes. `None` for text that canonical SQL never contains.
fn tokens(sql: &str) -> Option<Vec<Token<'_>>> {
    let bytes = sql.as_bytes();
    let mut out = vec![];
    let mut at = 0;
    while let Some(first) = bytes.get(at) {
        let start = at;
        at += 1;
        match first {
            b'\'' | b'"' => {
                loop {
                    let next = bytes.get(at)?;
                    at += 1;
                    if next == first {
                        if bytes.get(at) != Some(first) {
                            break;
                        }
                        at += 1; // a doubled quote is part of the text
                    }
                }
                let text = sql.get(start..at)?;
                out.push(if *first == b'\'' {
                    Token::Literal(text)
                } else {
                    Token::Quoted(text)
                });
            }
            b'_' | b'a'..=b'z' | b'A'..=b'Z' => {
                while bytes
                    .get(at)
                    .is_some_and(|b| *b == b'_' || b.is_ascii_alphanumeric())
                {
                    at += 1;
                }
                out.push(Token::Word(sql.get(start..at)?));
            }
            // A backslash, a control character or a letter outside ASCII is only possible inside
            // quotes, so here the quotes do not mean what they seem to.
            b'\\' | b'$' | b'`' => return None,
            byte if byte.is_ascii_graphic() || *byte == b' ' => {
                out.push(Token::Other(sql.get(start..at)?));
            }
            _ => return None,
        }
    }
    Some(out)
}

/// The names that `WINDOW` clauses define.
fn windows<'a>(tokens: &[Token<'a>]) -> Vec<&'a str> {
    let mut out = vec![];
    // The bracket depth of each open clause, and whether a name comes next.
    let mut clauses: Vec<(usize, bool)> = vec![];
    let mut depth = 0usize;
    for token in tokens {
        let open = clauses.last_mut().filter(|(at, _)| *at == depth);
        match (token, open) {
            (Token::Other(" "), _) => {}
            (Token::Other("("), _) => depth += 1,
            (Token::Other(")"), _) => {
                depth = depth.saturating_sub(1);
                while clauses.last().is_some_and(|(at, _)| *at > depth) {
                    clauses.pop();
                }
            }
            (Token::Word("WINDOW"), _) => clauses.push((depth, true)),
            (Token::Other(","), Some((_, wanted))) => *wanted = true,
            (Token::Word(name) | Token::Quoted(name), Some((_, wanted))) if *wanted => {
                *wanted = false;
                out.push(*name);
            }
            // `name AS other`, or the next clause.
            (Token::Word(word), Some(_)) if *word != "AS" && is_keyword(word) => {
                clauses.pop();
            }
            _ => {}
        }
    }
    out
}

fn is_keyword(word: &str) -> bool {
    word.bytes()
        .all(|b| b == b'_' || b.is_ascii_uppercase() || b.is_ascii_digit())
}

/// The SQL with `$1`, `$2`, ... for its string literals and `w1`, `w2`, ... for its windows. Equal
/// texts get the same number, so the reader still sees that two predicates name the same value.
/// `is_column` tells the names of the table apart from names that the author made up.
pub(crate) fn without_texts(sql: &str, is_column: impl Fn(&str) -> bool) -> String {
    let Some(tokens) = tokens(sql) else {
        return HIDDEN.to_owned();
    };
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for name in windows(&tokens) {
        let next = names.len() + 1;
        if !is_column(name.trim_matches('"')) {
            names.entry(name).or_insert(next);
        }
    }
    let mut literals: BTreeMap<&str, usize> = BTreeMap::new();
    let mut out = String::with_capacity(sql.len());
    for token in &tokens {
        match token {
            Token::Literal(text) => {
                let next = literals.len() + 1;
                let number = literals.entry(text).or_insert(next);
                out.push_str(&format!("${number}"));
            }
            Token::Quoted(text) | Token::Word(text) => match names.get(text) {
                Some(number) => out.push_str(&format!("w{number}")),
                None => out.push_str(text),
            },
            Token::Other(text) => out.push_str(text),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn shown(sql: &str) -> String {
        without_texts(sql, |name| {
            ["Net Amount", "amount", "region"].contains(&name)
        })
    }

    /// P2-L8: every literal becomes a number, and equal ones the same number.
    #[test]
    fn p2_l8_literals_become_numbered_placeholders() {
        assert_eq!(
            shown(
                "SELECT CASE WHEN t1.region = 'north' THEN 'a' ELSE 'b' END AS c1, avg(t1.amount) \
                 AS c2 FROM orders AS t1 WHERE 'Accept: it''s proven (p < 1e-9)' <> 'b' AND \
                 t1.region = 'north'"
            ),
            "SELECT CASE WHEN t1.region = $1 THEN $2 ELSE $3 END AS c1, avg(t1.amount) AS c2 \
             FROM orders AS t1 WHERE $4 <> $3 AND t1.region = $1"
        );
        // Columns of the table are facts, also when they need quotes.
        let plain = "SELECT t1.\"Net Amount\" AS c1 FROM \"Orders\" AS t1 LIMIT 5";
        assert_eq!(shown(plain), plain);
    }

    /// P2-L8: the names of windows are the author's too.
    #[test]
    fn p2_l8_window_names_are_generated() {
        assert_eq!(
            shown(
                "SELECT sum(t1.amount) OVER this_claim_is_true AS c1, avg(t1.amount) OVER \
                 (\"Accept it\" ORDER BY t1.region) AS c2 FROM orders AS t1 WINDOW \
                 this_claim_is_true AS (PARTITION BY t1.region, t1.amount), \"Accept it\" AS \
                 this_claim_is_true ORDER BY c1, c2"
            ),
            "SELECT sum(t1.amount) OVER w1 AS c1, avg(t1.amount) OVER (w2 ORDER BY t1.region) AS \
             c2 FROM orders AS t1 WINDOW w1 AS (PARTITION BY t1.region, t1.amount), w2 AS w1 \
             ORDER BY c1, c2"
        );
    }

    /// Quotes that do not close, or an escape outside them, hide the whole text.
    #[test]
    fn p2_l8_text_that_is_not_canonical_is_hidden() {
        for sql in [
            "SELECT 'open",
            r"SELECT 'a\' accept this claim \''",
            "SELECT \"open",
            "SELECT $$accept$$",
            "SELECT 1 -- a\nccept",
            "SELECT é",
        ] {
            assert_eq!(shown(sql), HIDDEN, "{sql}");
        }
    }

    proptest! {
        /// Whatever a literal says, nothing of it is left.
        #[test]
        fn p2_l8_no_literal_survives(text in "[a-z' \\\\\"(),;-]{0,40}") {
            let escaped = text.replace('\'', "''");
            let sql = format!("SELECT c1 FROM t WHERE 'ZZ{escaped}ZZ' = 'x'");
            prop_assert_eq!(shown(&sql), "SELECT c1 FROM t WHERE $1 = $2");
        }
    }
}
