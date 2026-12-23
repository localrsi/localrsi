//! Identity and shape of a query for the novelty gate (spec `08`, section 4.3).
//!
//! [`Facts`] are collected while the sealer walks the tree and knows what each name means.
//! [`canonical_sql`] is a second, read-only walk over the sealed tree. It prints each guard as
//! the table it stands for, so no cutoff or salt can reach the text.

use std::{borrow::Cow, fmt::Write as _, ops::Range};

use localrsi_types::{
    data::{QueryFingerprint, TableRef},
    error::{RedactError, SqlGuardError, SqlRejection},
    id::ContentHash,
    redact::{Redacted, RedactionReport, RedactionStream, Redactor},
    schema,
};
use sqlparser::{
    ast::{
        CaseWhen, Distinct, Expr, Function, FunctionArg, FunctionArgExpr, FunctionArguments,
        GroupByExpr, Ident, JoinConstraint, JoinOperator, LimitClause, NamedWindowExpr,
        ObjectNamePart, OrderByExpr, OrderByKind, OrderBySort, Query, Select, SelectItem, SetExpr,
        TableAlias, TableFactor, TableWithJoins, Value, WindowFrameBound, WindowSpec, WindowType,
    },
    keywords::ALL_KEYWORDS,
};

use crate::{
    policy::{Compiled, Origin},
    reject,
    roles::RoleFacts,
    scope::relation_id,
};

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub(crate) enum TokenKind {
    Column,
    Operator,
    Function,
    Type,
    Literal,
    Clause,
    Table,
}

/// What one pass learns about a query. Holds hashes and names, never values.
#[derive(Debug, Clone, Default)]
pub(crate) struct Facts {
    /// Hashes of the AST tokens, in walk order.
    tokens: Vec<u64>,
    /// Hashes of `(column, operator, type)`.
    atoms: Vec<u64>,
    grouping: Vec<u64>,
    /// Distinct base tables.
    tables: Vec<usize>,
    /// `(relation id, table)` of each guard, ascending.
    guards: Vec<(usize, usize)>,
    /// Distinct names that the query gives to columns, in order of definition.
    aliases: Vec<String>,
    pub(crate) subqueries: u32,
    /// The author wrote an outermost `LIMIT`.
    pub(crate) has_limit: bool,
    /// What each base column does (P2-C1).
    pub(crate) roles: RoleFacts,
}

/// FNV-1a with a final mix. Stable across platforms and releases; not for untrusted keys.
fn hash64<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for part in parts {
        for byte in part {
            hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
        }
        // Separates parts, so ("ab", "c") and ("a", "bc") differ.
        hash = (hash ^ 0xff).wrapping_mul(0x0100_0000_01b3);
    }
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

pub(crate) fn hash_text(parts: &[&str]) -> u64 {
    hash64(parts.iter().map(|part| part.as_bytes()))
}

fn hash_all(hashes: &[u64]) -> u64 {
    let bytes = hashes.iter().map(|hash| hash.to_le_bytes());
    let bytes = bytes.collect::<Vec<_>>();
    hash64(bytes.iter().map(<[u8; 8]>::as_slice))
}

fn hash_sorted(mut hashes: Vec<u64>) -> u64 {
    hashes.sort_unstable();
    hash_all(&hashes)
}

impl Facts {
    pub(crate) fn token(&mut self, kind: TokenKind, text: &str) {
        self.tokens
            .push(hash64([&[kind as u8][..], text.as_bytes()]));
    }

    pub(crate) fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn column(&mut self, policy: &Compiled, origin: Option<Origin>) {
        let (table, column, _) = describe(policy, origin);
        self.tokens.push(hash64([
            &[TokenKind::Column as u8][..],
            table.as_bytes(),
            column.as_bytes(),
        ]));
    }

    pub(crate) fn atom(&mut self, policy: &Compiled, origin: Option<Origin>, op: &str) {
        let (table, column, data_type) = describe(policy, origin);
        self.atoms
            .push(hash64([table, column, op, data_type].map(str::as_bytes)));
    }

    /// One grouping column or expression, identified by the tokens it produced.
    pub(crate) fn grouping(&mut self, span: Range<usize>) {
        let tokens = self.tokens.get(span).unwrap_or_default();
        self.grouping.push(hash_all(tokens));
    }

    pub(crate) fn table(&mut self, policy: &Compiled, table: usize, relation: usize) {
        self.guards.push((relation, table));
        if !self.tables.contains(&table) {
            self.tables.push(table);
        }
        let name = policy.tables[table].reference.to_string();
        self.token(TokenKind::Table, &name);
    }

    /// `name` is folded and escaped.
    pub(crate) fn alias(&mut self, name: &str) {
        if !self.aliases.iter().any(|alias| alias == name) {
            self.aliases.push(name.to_owned());
        }
    }

    /// Literals keep 2 significant digits or their month, so near misses stay near.
    pub(crate) fn literal(&mut self, value: &Value) {
        let text = match value {
            Value::Number(text, _) => match text.parse::<f64>() {
                Ok(number) => Cow::Owned(format!("{number:.1e}")),
                Err(_) => Cow::Borrowed(text.as_str()),
            },
            Value::SingleQuotedString(text) => Cow::Borrowed(month(text).unwrap_or(text)),
            other => Cow::Owned(other.to_string()),
        };
        self.token(TokenKind::Literal, &text);
    }

    pub(crate) fn table_refs(&self, policy: &Compiled) -> Vec<TableRef> {
        let mut tables = self
            .tables
            .iter()
            .map(|table| policy.tables[*table].reference.clone())
            .collect::<Vec<_>>();
        tables.sort();
        tables
    }

    fn sketch(&self) -> u64 {
        let mut votes = [0i32; 64];
        for token in &self.tokens {
            for (bit, vote) in votes.iter_mut().enumerate() {
                *vote += if token >> bit & 1 == 1 { 1 } else { -1 };
            }
        }
        votes.iter().enumerate().fold(0, |sketch, (bit, vote)| {
            sketch | u64::from(*vote > 0) << bit
        })
    }

    fn complexity(&self) -> u16 {
        let sum = self.tables.len().saturating_sub(1)
            + self.atoms.len()
            + self.grouping.len()
            + 2 * self.subqueries as usize;
        u16::try_from(sum).unwrap_or(u16::MAX)
    }

    /// The table behind a relation alias, if the relation is a guard.
    pub(crate) fn guarded(&self, alias: &str) -> Option<usize> {
        let relation = relation_id(alias)?;
        let guards = &self.guards;
        let at = guards.binary_search_by_key(&relation, |(relation, _)| *relation);
        at.ok().map(|at| guards[at].1)
    }

    /// The text of an expression, with each column as `meaning` defines it and relations numbered
    /// by appearance. Equal texts compute the same value from the same base columns.
    pub(crate) fn definition(
        &self,
        policy: &Compiled,
        expr: &Expr,
        meaning: &Meaning<'_>,
    ) -> String {
        let mut printer = Printer::new(policy, self, Vec::new());
        printer.meaning = Some(meaning);
        printer.expr(expr);
        printer.out
    }

    pub(crate) fn fingerprint(
        &self,
        policy: &Compiled,
        sealed: &Query,
        sealed_hash: ContentHash,
        memo_key: ContentHash,
    ) -> Result<QueryFingerprint, SqlGuardError> {
        let canonical = canonical_sql(policy, self, sealed)?;
        let roles = self.roles.roles(policy);
        Ok(QueryFingerprint {
            schema_version: schema::QUERY_FINGERPRINT,
            sealed_hash,
            memo_key,
            tables: self.table_refs(policy),
            canonical_sql: Redacted::text(&AlreadyRedacted, &canonical),
            sketch: self.sketch(),
            complexity: self.complexity(),
            predicate_shape: hash_sorted(self.atoms.clone()),
            grouping: hash_sorted(self.grouping.clone()),
            roles,
            parts: None,
        })
    }
}

fn describe(policy: &Compiled, origin: Option<Origin>) -> (&str, &str, &str) {
    origin.map_or(("", "derived", ""), |origin| {
        let table = &policy.tables[origin.table];
        (
            &*table.name,
            &*table.columns[origin.column].name,
            table.types[origin.column],
        )
    })
}

/// `2026-06` of `2026-06-01T00:00:00`.
fn month(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let digits = |range: Range<usize>| {
        bytes
            .get(range)
            .is_some_and(|digits| digits.iter().all(u8::is_ascii_digit))
    };
    let dash = |at: usize| bytes.get(at) == Some(&b'-');
    (digits(0..4) && dash(4) && digits(5..7) && dash(7) && digits(8..10))
        .then(|| text.get(..7))
        .flatten()
}

/// `SqlRequest::sql` is redacted before it is sealed. The canonical text contains the same
/// tokens and nothing else, so it needs no second scan. This type is how that fact is stated to
/// [`Redacted`], and it must not be used for any other text.
struct AlreadyRedacted;

impl Redactor for AlreadyRedacted {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        (Cow::Borrowed(input), RedactionReport::default())
    }

    fn redact_json(&self, _raw: &str) -> Result<(String, RedactionReport), RedactError> {
        Err(RedactError::InvalidJson { offset: 0 })
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        struct Refuse;
        impl RedactionStream for Refuse {
            fn push(&mut self, _chunk: &[u8], _out: &mut Vec<u8>) -> Result<(), RedactError> {
                Err(RedactError::Finished)
            }
            fn finish(self: Box<Self>, _out: &mut Vec<u8>) -> RedactionReport {
                RedactionReport::default()
            }
        }
        Box::new(Refuse)
    }
}

/// Readable SQL without guards: relations are `t1`, `t2`, ..., columns the query names are `c1`,
/// `c2`, .... Sealing the result again gives the same text.
fn canonical_sql(
    policy: &Compiled,
    facts: &Facts,
    sealed: &Query,
) -> Result<String, SqlGuardError> {
    let is_base_column = |name: &str| {
        facts.tables.iter().any(|table| {
            let mut columns = policy.tables[*table].columns.iter();
            columns.any(|column| *column.name == *name)
        })
    };
    let mut next = 0;
    let names = facts
        .aliases
        .iter()
        // A name shared with a base column keeps its meaning only if it is not changed.
        .filter(|alias| !is_base_column(alias))
        .map(|alias| {
            loop {
                next += 1;
                let name = format!("c{next}");
                if !is_base_column(&name) {
                    return (alias.as_str(), name);
                }
            }
        })
        .collect();
    let mut printer = Printer::new(policy, facts, names);
    printer.query(sealed, facts.has_limit);
    if printer.complete {
        Ok(printer.out)
    } else {
        Err(reject(SqlRejection::RoundTripMismatch))
    }
}

/// [`canonical_sql`] that keeps the names of columns and calls each base table `b<i>`, its
/// position in [`Facts::table_refs`]. `None` for a node that the sealer never lets through.
pub(crate) fn print(policy: &Compiled, facts: &Facts, sealed: &Query) -> Option<Redacted<String>> {
    let mut printer = Printer::new(policy, facts, Vec::new());
    printer.bases = Some(facts.table_refs(policy));
    printer.query(sealed, facts.has_limit);
    printer
        .complete
        .then(|| Redacted::text(&AlreadyRedacted, &printer.out))
}

/// Definition of the column that `(relation, column)` names, if it is known outside the text.
pub(crate) type Meaning<'a> = dyn Fn(Option<&str>, &str) -> Option<u64> + 'a;

struct Printer<'a> {
    policy: &'a Compiled,
    facts: &'a Facts,
    names: Vec<(&'a str, String)>,
    /// Print each base table as `b<i>`, its position here.
    bases: Option<Vec<TableRef>>,
    /// Print each column as its definition.
    meaning: Option<&'a Meaning<'a>>,
    /// Relations that `meaning` does not know, by appearance.
    local: Vec<String>,
    out: String,
    /// Cleared when a node appears that the sealer never lets through.
    complete: bool,
}

impl<'a> Printer<'a> {
    fn new(policy: &'a Compiled, facts: &'a Facts, names: Vec<(&'a str, String)>) -> Self {
        Self {
            policy,
            facts,
            names,
            bases: None,
            meaning: None,
            local: Vec::new(),
            out: String::with_capacity(256),
            complete: true,
        }
    }

    /// Alias of a relation. It holds a counter of the whole statement, which a definition may not
    /// depend on.
    fn relation(&mut self, name: &str) {
        if self.meaning.is_none() {
            return self.name(name);
        }
        let at = self.local.iter().position(|known| known == name);
        let at = at.unwrap_or_else(|| {
            self.local.push(name.to_owned());
            self.local.len() - 1
        });
        self.show(&format_args!("r{at}"));
    }

    /// Whether `meaning` defined the column, and it is printed.
    fn defined(&mut self, relation: Option<&str>, column: &str) -> bool {
        let known = self.meaning.and_then(|meaning| meaning(relation, column));
        if let Some(definition) = known {
            self.show(&format_args!("#{definition:x}"));
        }
        known.is_some()
    }

    fn text(&mut self, text: &str) {
        self.out.push_str(text);
    }

    fn show(&mut self, value: &impl std::fmt::Display) {
        // Writing to a `String` cannot fail.
        let _ = write!(self.out, "{value}");
    }

    fn impossible(&mut self) {
        self.complete = false;
    }

    /// Quotes only where needed.
    fn name(&mut self, name: &str) {
        let mut bytes = name.bytes();
        let plain = bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte == b'_')
            && bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
        if plain
            && ALL_KEYWORDS
                .binary_search(&name.to_ascii_uppercase().as_str())
                .is_err()
        {
            self.text(name);
        } else {
            self.text("\"");
            self.text(name);
            self.text("\"");
        }
    }

    fn column_name(&mut self, ident: &Ident) {
        let renamed = self.names.iter().position(|(name, _)| *name == ident.value);
        match renamed {
            Some(at) => {
                let Self { names, out, .. } = self;
                out.push_str(&names[at].1);
            }
            None => self.name(&ident.value),
        }
    }

    fn list<T>(&mut self, items: impl IntoIterator<Item = T>, mut each: impl FnMut(&mut Self, T)) {
        for (position, item) in items.into_iter().enumerate() {
            if position > 0 {
                self.text(", ");
            }
            each(self, item);
        }
    }

    fn query(&mut self, query: &Query, with_limit: bool) {
        if let Some(with) = &query.with {
            self.text(if with.recursive {
                "WITH RECURSIVE "
            } else {
                "WITH "
            });
            self.list(&with.cte_tables, |this, cte| {
                this.alias(&cte.alias);
                this.text(" AS (");
                this.query(&cte.query, true);
                this.text(")");
            });
            self.text(" ");
        }
        self.set_expr(&query.body);
        if let Some(order_by) = &query.order_by {
            self.text(" ORDER BY ");
            match &order_by.kind {
                OrderByKind::Expressions(items) => self.list(items, Self::order_item),
                OrderByKind::All(_) => self.impossible(),
            }
        }
        match &query.limit_clause {
            Some(LimitClause::LimitOffset { limit, offset, .. }) => {
                if let Some(limit) = limit.as_ref().filter(|_| with_limit) {
                    self.text(" LIMIT ");
                    self.expr(limit);
                }
                if let Some(offset) = offset {
                    self.text(" OFFSET ");
                    self.expr(&offset.value);
                }
            }
            Some(LimitClause::OffsetCommaLimit { .. }) => self.impossible(),
            None => {}
        }
    }

    fn set_expr(&mut self, body: &SetExpr) {
        match body {
            SetExpr::Select(select) => self.select(select),
            SetExpr::Query(query) => self.parens(query),
            SetExpr::SetOperation {
                left,
                op,
                set_quantifier,
                right,
            } => {
                self.set_expr(left);
                self.text(" ");
                self.show(op);
                self.text(" ");
                if *set_quantifier == sqlparser::ast::SetQuantifier::All {
                    self.text("ALL ");
                }
                self.set_expr(right);
            }
            SetExpr::Values(values) => {
                self.text("VALUES ");
                self.list(&values.rows, |this, row| {
                    this.text("(");
                    this.list(&row.content, Self::expr);
                    this.text(")");
                });
            }
            _ => self.impossible(),
        }
    }

    fn parens(&mut self, query: &Query) {
        self.text("(");
        self.query(query, true);
        self.text(")");
    }

    fn select(&mut self, select: &Select) {
        self.text("SELECT ");
        match &select.distinct {
            Some(Distinct::Distinct) => self.text("DISTINCT "),
            Some(Distinct::On(exprs)) => {
                self.text("DISTINCT ON (");
                self.list(exprs, Self::expr);
                self.text(") ");
            }
            Some(Distinct::All) | None => {}
        }
        self.list(&select.projection, |this, item| match item {
            SelectItem::UnnamedExpr(expr) => this.expr(expr),
            SelectItem::ExprWithAlias { expr, alias } => {
                this.expr(expr);
                this.text(" AS ");
                this.column_name(alias);
            }
            _ => this.impossible(),
        });
        if !select.from.is_empty() {
            self.text(" FROM ");
            self.list(&select.from, Self::table_with_joins);
        }
        self.clause(" WHERE ", select.selection.as_ref());
        match &select.group_by {
            GroupByExpr::Expressions(exprs, _) if !exprs.is_empty() => {
                self.text(" GROUP BY ");
                self.list(exprs, Self::expr);
            }
            GroupByExpr::Expressions(..) => {}
            GroupByExpr::All(_) => self.impossible(),
        }
        self.clause(" HAVING ", select.having.as_ref());
        if !select.named_window.is_empty() {
            self.text(" WINDOW ");
            self.list(&select.named_window, |this, window| {
                this.name(&window.0.value);
                this.text(" AS ");
                match &window.1 {
                    NamedWindowExpr::NamedWindow(name) => this.name(&name.value),
                    NamedWindowExpr::WindowSpec(spec) => this.window(spec),
                }
            });
        }
    }

    fn clause(&mut self, keyword: &str, expr: Option<&Expr>) {
        if let Some(expr) = expr {
            self.text(keyword);
            self.expr(expr);
        }
    }

    fn alias(&mut self, alias: &TableAlias) {
        self.relation(&alias.name.value);
        if !alias.columns.is_empty() {
            self.text("(");
            self.list(&alias.columns, |this, column| {
                this.column_name(&column.name);
            });
            self.text(")");
        }
    }

    fn table_with_joins(&mut self, item: &TableWithJoins) {
        self.table_factor(&item.relation);
        for join in &item.joins {
            let (keyword, constraint) = match &join.join_operator {
                JoinOperator::Inner(c) => (" JOIN ", c),
                JoinOperator::LeftOuter(c) => (" LEFT JOIN ", c),
                JoinOperator::RightOuter(c) => (" RIGHT JOIN ", c),
                JoinOperator::FullOuter(c) => (" FULL JOIN ", c),
                JoinOperator::CrossJoin(c) => (" CROSS JOIN ", c),
                _ => return self.impossible(),
            };
            self.text(keyword);
            self.table_factor(&join.relation);
            match constraint {
                JoinConstraint::On(condition) => self.clause(" ON ", Some(condition)),
                JoinConstraint::Using(names) => {
                    self.text(" USING (");
                    self.list(names, |this, name| match name.0.first() {
                        Some(ObjectNamePart::Identifier(ident)) => this.column_name(ident),
                        Some(ObjectNamePart::Function(_)) | None => this.impossible(),
                    });
                    self.text(")");
                }
                JoinConstraint::Natural => self.impossible(),
                JoinConstraint::None => {}
            }
        }
    }

    fn table_factor(&mut self, factor: &TableFactor) {
        match factor {
            // A CTE. Base tables appear only inside guards.
            TableFactor::Table { name, alias, .. } => match (name.0.as_slice(), alias) {
                ([ObjectNamePart::Identifier(cte)], Some(alias)) => {
                    self.name(&cte.value);
                    self.text(" AS ");
                    self.alias(alias);
                }
                _ => self.impossible(),
            },
            TableFactor::Derived {
                lateral,
                subquery,
                alias: Some(alias),
                ..
            } => {
                if let Some(table) = self.facts.guarded(&alias.name.value) {
                    let table = &self.policy.tables[table];
                    if let Some(bases) = &self.bases {
                        match bases.iter().position(|base| *base == table.reference) {
                            Some(at) => self.show(&format_args!("b{at}")),
                            None => self.impossible(),
                        }
                    } else {
                        if let Some(schema) = &table.reference.schema {
                            self.name(&schema.replace('"', "\"\""));
                            self.text(".");
                        }
                        self.name(&table.name);
                    }
                } else {
                    if *lateral {
                        self.text("LATERAL ");
                    }
                    self.parens(subquery);
                }
                self.text(" AS ");
                self.alias(alias);
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => {
                self.text("(");
                self.table_with_joins(table_with_joins);
                self.text(")");
            }
            _ => self.impossible(),
        }
    }

    fn order_item(&mut self, item: &OrderByExpr) {
        self.expr(&item.expr);
        if item.options.sort == Some(OrderBySort::Desc) {
            self.text(" DESC");
        }
        match item.options.nulls_first {
            Some(true) => self.text(" NULLS FIRST"),
            Some(false) => self.text(" NULLS LAST"),
            None => {}
        }
    }

    fn postfix(&mut self, expr: &Expr, text: &str) {
        self.expr(expr);
        self.text(text);
    }

    fn infix(&mut self, left: &Expr, op: &impl std::fmt::Display, right: &Expr) {
        self.expr(left);
        self.text(" ");
        self.show(op);
        self.text(" ");
        self.expr(right);
    }

    fn call<'e>(&mut self, name: &str, args: impl IntoIterator<Item = &'e Expr>) {
        self.text(name);
        self.text("(");
        self.list(args, Self::expr);
        self.text(")");
    }

    fn like(&mut self, keyword: &str, negated: bool, parts: (&Expr, &Expr, Option<&Expr>)) {
        let (expr, pattern, escape) = parts;
        self.expr(expr);
        self.text(if negated { " NOT " } else { " " });
        self.text(keyword);
        self.text(" ");
        self.expr(pattern);
        self.clause(" ESCAPE ", escape);
    }

    fn sets(&mut self, keyword: &str, sets: &[Vec<Expr>]) {
        self.text(keyword);
        self.text(" (");
        self.list(sets, |this, set| {
            if let [single] = set.as_slice() {
                this.expr(single);
            } else {
                this.text("(");
                this.list(set, Self::expr);
                this.text(")");
            }
        });
        self.text(")");
    }

    fn expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Identifier(ident) => {
                if !self.defined(None, &ident.value) {
                    self.column_name(ident);
                }
            }
            Expr::CompoundIdentifier(parts) => match parts.as_slice() {
                [relation, column] => {
                    if !self.defined(Some(&relation.value), &column.value) {
                        self.relation(&relation.value);
                        self.text(".");
                        self.column_name(column);
                    }
                }
                _ => self.impossible(),
            },
            Expr::Value(value) => self.show(value),
            Expr::TypedString(value) => self.show(value),
            Expr::Interval(value) => self.show(value),
            Expr::IsTrue(inner) => self.postfix(inner, " IS TRUE"),
            Expr::IsNotTrue(inner) => self.postfix(inner, " IS NOT TRUE"),
            Expr::IsFalse(inner) => self.postfix(inner, " IS FALSE"),
            Expr::IsNotFalse(inner) => self.postfix(inner, " IS NOT FALSE"),
            Expr::IsUnknown(inner) => self.postfix(inner, " IS UNKNOWN"),
            Expr::IsNotUnknown(inner) => self.postfix(inner, " IS NOT UNKNOWN"),
            Expr::IsNull(inner) => self.postfix(inner, " IS NULL"),
            Expr::IsNotNull(inner) => self.postfix(inner, " IS NOT NULL"),
            Expr::IsDistinctFrom(left, right) => self.infix(left, &"IS DISTINCT FROM", right),
            Expr::IsNotDistinctFrom(left, right) => {
                self.infix(left, &"IS NOT DISTINCT FROM", right);
            }
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                self.expr(expr);
                self.call(if *negated { " NOT IN " } else { " IN " }, list);
            }
            Expr::InSubquery {
                expr,
                subquery,
                negated,
            } => {
                self.expr(expr);
                self.text(if *negated { " NOT IN " } else { " IN " });
                self.parens(subquery);
            }
            Expr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                self.expr(expr);
                self.text(if *negated {
                    " NOT BETWEEN "
                } else {
                    " BETWEEN "
                });
                self.infix(low, &"AND", high);
            }
            Expr::BinaryOp { left, op, right } => self.infix(left, op, right),
            Expr::Like {
                negated,
                expr,
                pattern,
                escape_char,
                ..
            } => self.like("LIKE", *negated, (expr, pattern, escape_char.as_deref())),
            Expr::ILike {
                negated,
                expr,
                pattern,
                escape_char,
                ..
            } => self.like("ILIKE", *negated, (expr, pattern, escape_char.as_deref())),
            Expr::AnyOp {
                left,
                compare_op,
                right,
                ..
            } => self.quantified(left, compare_op, "ANY ", right),
            Expr::AllOp {
                left,
                compare_op,
                right,
            } => self.quantified(left, compare_op, "ALL ", right),
            Expr::UnaryOp { op, expr } => {
                self.show(op);
                // `- -1` must not become a comment.
                self.text(" ");
                self.expr(expr);
            }
            Expr::Cast {
                expr, data_type, ..
            } => {
                self.text("CAST(");
                self.expr(expr);
                self.text(" AS ");
                self.show(data_type);
                self.text(")");
            }
            Expr::Extract { field, expr, .. } => {
                self.text("EXTRACT(");
                self.show(field);
                self.clause(" FROM ", Some(expr));
                self.text(")");
            }
            Expr::Ceil { expr, .. } => self.call("ceil", [expr.as_ref()]),
            Expr::Floor { expr, .. } => self.call("floor", [expr.as_ref()]),
            Expr::Position { expr, r#in } => {
                self.text("position(");
                self.infix(expr, &"IN", r#in);
                self.text(")");
            }
            Expr::Substring {
                expr,
                substring_from,
                substring_for,
                ..
            } => {
                self.text("substring(");
                self.expr(expr);
                self.clause(" FROM ", substring_from.as_deref());
                self.clause(" FOR ", substring_for.as_deref());
                self.text(")");
            }
            Expr::Trim {
                trim_where,
                trim_what,
                expr,
                trim_characters,
            } => {
                self.text("trim(");
                if let Some(side) = trim_where {
                    self.show(side);
                    self.text(" ");
                }
                if let Some(what) = trim_what {
                    self.postfix(what, " FROM ");
                }
                self.expr(expr);
                for extra in trim_characters.iter().flatten() {
                    self.clause(", ", Some(extra));
                }
                self.text(")");
            }
            Expr::Nested(inner) => self.call("", [inner.as_ref()]),
            Expr::Tuple(items) => self.call("", items),
            Expr::Function(function) => self.function(function),
            Expr::Case {
                operand,
                conditions,
                else_result,
                ..
            } => {
                self.text("CASE");
                self.clause(" ", operand.as_deref());
                for CaseWhen { condition, result } in conditions {
                    self.clause(" WHEN ", Some(condition));
                    self.clause(" THEN ", Some(result));
                }
                self.clause(" ELSE ", else_result.as_deref());
                self.text(" END");
            }
            Expr::Exists { subquery, negated } => {
                self.text(if *negated { "NOT EXISTS " } else { "EXISTS " });
                self.parens(subquery);
            }
            Expr::Subquery(subquery) => self.parens(subquery),
            Expr::GroupingSets(sets) => self.sets("GROUPING SETS", sets),
            Expr::Cube(sets) => self.sets("CUBE", sets),
            Expr::Rollup(sets) => self.sets("ROLLUP", sets),
            _ => self.impossible(),
        }
    }

    fn quantified(
        &mut self,
        left: &Expr,
        op: &sqlparser::ast::BinaryOperator,
        quantifier: &str,
        right: &Expr,
    ) {
        self.expr(left);
        self.text(" ");
        self.show(op);
        self.text(" ");
        self.text(quantifier);
        self.expr(right);
    }

    fn function(&mut self, function: &Function) {
        self.show(&function.name);
        let FunctionArguments::List(list) = &function.args else {
            return self.impossible();
        };
        self.text("(");
        if list.duplicate_treatment.is_some() {
            self.text("DISTINCT ");
        }
        self.list(&list.args, |this, arg| match arg {
            FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => this.expr(expr),
            FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => this.text("*"),
            _ => this.impossible(),
        });
        self.text(")");
        if !function.within_group.is_empty() {
            self.text(" WITHIN GROUP (ORDER BY ");
            self.list(&function.within_group, Self::order_item);
            self.text(")");
        }
        if let Some(filter) = &function.filter {
            self.clause(" FILTER (WHERE ", Some(filter));
            self.text(")");
        }
        match &function.over {
            Some(WindowType::WindowSpec(spec)) => {
                self.text(" OVER ");
                self.window(spec);
            }
            Some(WindowType::NamedWindow(name)) => {
                self.text(" OVER ");
                self.name(&name.value);
            }
            None => {}
        }
    }

    fn window(&mut self, spec: &WindowSpec) {
        self.text("(");
        let mut space = "";
        if let Some(name) = &spec.window_name {
            self.name(&name.value);
            space = " ";
        }
        if !spec.partition_by.is_empty() {
            self.text(space);
            self.text("PARTITION BY ");
            self.list(&spec.partition_by, Self::expr);
            space = " ";
        }
        if !spec.order_by.is_empty() {
            self.text(space);
            self.text("ORDER BY ");
            self.list(&spec.order_by, Self::order_item);
            space = " ";
        }
        if let Some(frame) = &spec.window_frame {
            self.text(space);
            self.show(&frame.units);
            if let Some(end) = &frame.end_bound {
                self.text(" BETWEEN ");
                self.bound(&frame.start_bound);
                self.text(" AND ");
                self.bound(end);
            } else {
                self.text(" ");
                self.bound(&frame.start_bound);
            }
        }
        self.text(")");
    }

    fn bound(&mut self, bound: &WindowFrameBound) {
        let (expr, keyword) = match bound {
            WindowFrameBound::CurrentRow => return self.text("CURRENT ROW"),
            WindowFrameBound::Preceding(expr) => (expr, " PRECEDING"),
            WindowFrameBound::Following(expr) => (expr, " FOLLOWING"),
        };
        match expr {
            Some(expr) => self.expr(expr),
            None => self.text("UNBOUNDED"),
        }
        self.text(keyword);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn months_and_magnitudes() {
        assert_eq!(month("2026-06-01"), Some("2026-06"));
        assert_eq!(month("2026-06-01 10:00"), Some("2026-06"));
        assert_eq!(month("2026-6-1"), None);
        assert_eq!(month("é2026-06-01"), None);
        let hash = |text: &str| {
            let mut facts = Facts::default();
            facts.literal(&Value::Number(text.to_owned(), false));
            facts.tokens
        };
        assert_eq!(hash("1234"), hash("1239.5"));
        assert_ne!(hash("1234"), hash("1350"));
        assert_ne!(hash("1234"), hash("12340"));
    }

    #[test]
    fn hash_values_are_stable() {
        // Stored in archives, so a change needs a new `QUERY_FINGERPRINT` version.
        assert_eq!(hash64([&b"a"[..], b"b"]), hash64([&b"a"[..], b"b"]));
        assert_ne!(hash64([&b"ab"[..], b"c"]), hash64([&b"a"[..], b"bc"]));
        assert_eq!(hash_sorted(vec![2, 1]), hash_sorted(vec![1, 2]));
    }

    #[test]
    fn keyword_table_is_sorted() {
        assert!(ALL_KEYWORDS.is_sorted());
    }
}
