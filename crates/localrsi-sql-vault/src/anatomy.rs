//! Takes a claim's query apart for the verifier, which may not parse SQL (`05` sections 2.9
//! and 6, P2-C1, P2-H3).
//!
//! [`crate::roles`] says which base columns play which role. This module says how: what each
//! output computes, what tells its groups apart, and which rows were measured. It is a read-only
//! walk over a tree that is already sealed, so every relation has its own alias `t<id>`, every
//! wildcard is written out, and a base table appears only inside its guard.
//!
//! It proves things or gives up. Where it meets a construct it has no rule for, the output stays
//! [`OutputForm::Other`] or the measured rows are left out, and the verifier refuses the claim.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    rc::Rc,
};

use localrsi_types::data::{
    BaseColumn, MeasuredRows, OutputForm as Form, QueryFingerprint, QueryParts, Selection,
};
use sqlparser::ast::{
    BinaryOperator, CaseWhen, DataType, Distinct, ExactNumberInfo, Expr, Function, FunctionArg,
    FunctionArgExpr, FunctionArguments, GroupByExpr, JoinConstraint, JoinOperator, ObjectNamePart,
    Query, Select, SelectItem, SetExpr, SetOperator, SetQuantifier, TableAlias,
    TableAliasColumnDef, TableFactor, TableWithJoins, Value, ValueWithSpan,
};

use crate::{
    allow::{self, FunctionKind},
    ast,
    fingerprint::{Facts, hash_text, print},
    policy::{Compiled, Origin},
};

/// A CTE that is used often is copied often. No claim needs more.
const MAX_RELATIONS: usize = 256;
const MAX_NESTING: usize = 24;

type Set = BTreeSet<Part>;

/// A part of what tells one value from another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    Column(Origin),
    /// Two columns of different relations that must be equal, neither of which the catalog has as
    /// a key. The ontology may know that one table points at the other. This crate does not.
    Link(Origin, Origin),
}

/// What is known about the value of an expression.
#[derive(Debug, Clone, Default)]
struct Fact {
    /// What decides the value, without the columns that only link two tables.
    contrast: Set,
    /// Identity of the expression in terms of base columns.
    definition: u64,
    form: Known,
    /// Identity of the aggregated expression.
    argument: u64,
    population: u64,
    counts: bool,
    /// Nonzero if an aggregate summarizes only some of the rows of its query: it has a `FILTER`,
    /// or it counts something other than a column (P5-C2a-fix3 #1). Its identity.
    subset: u64,
}

/// [`Form`] and one step on the way to a variance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Known {
    Is(Form),
    Deviation,
}

impl Default for Known {
    fn default() -> Self {
        Self::Is(Form::Other)
    }
}

/// Filters of a query, each by its definition with what it reads.
#[derive(Debug, Clone, Default)]
struct Filters {
    all: BTreeMap<u64, Set>,
    /// Those that hold in every branch of a set operation.
    common: BTreeSet<u64>,
}

impl Filters {
    fn add(&mut self, fact: &Fact) {
        self.all.insert(fact.definition, fact.contrast.clone());
        self.common.insert(fact.definition);
    }

    fn include(&mut self, inner: Self) {
        self.all.extend(inner.all);
        self.common.extend(inner.common);
    }

    /// What tells the branches apart.
    fn differences(&self) -> Set {
        self.all
            .iter()
            .filter(|(definition, _)| !self.common.contains(definition))
            .flat_map(|(_, reads)| reads.iter().copied())
            .collect()
    }
}

#[derive(Debug, Clone, Default)]
struct Summary {
    columns: Vec<(String, Fact)>,
    filters: Filters,
}

/// A relation in a `FROM` clause.
struct Relation {
    alias: String,
    columns: Vec<(String, Fact)>,
    /// What decides whether it has a row for a row of the others.
    presence: Set,
    /// On the side of an outer join that may be missing.
    optional: bool,
    /// Columns that a join compares with a column of another relation.
    linked: BTreeSet<String>,
}

struct Analysis<'a> {
    policy: &'a Compiled,
    facts: &'a Facts,
    /// Innermost last.
    scopes: Vec<Vec<Relation>>,
    populations: u64,
    /// A filter depends on a number of rows.
    filters_by_count: bool,
}

/// Fills the parts of a fingerprint that only a claim needs.
pub(crate) fn describe(
    policy: &Compiled,
    facts: &Facts,
    mut query: Query,
    fingerprint: &mut QueryFingerprint,
) {
    let body = print(policy, facts, &query);
    // The order of a result and the limit of the sealer are no part of what it measures.
    query.order_by = None;
    query.limit_clause = None;
    let mut budget = MAX_RELATIONS;
    let inlined = inline(&mut query, &HashMap::new(), &mut budget, 0).is_some();
    let mut analysis = Analysis {
        policy,
        facts,
        scopes: Vec::new(),
        populations: 0,
        filters_by_count: false,
    };
    let Some(summary) = inlined.then(|| analysis.query(&query)).flatten() else {
        return;
    };
    fingerprint.roles.filters_by_count = analysis.filters_by_count;
    let base = |origin: Origin| base_column(policy, origin);
    for (output, (_, fact)) in fingerprint.roles.outputs.iter_mut().zip(&summary.columns) {
        (output.contrast, output.links) = (Vec::new(), Vec::new());
        for part in &fact.contrast {
            match *part {
                Part::Column(column) => output.contrast.push(base(column)),
                Part::Link(from, to) => output.links.push([base(from), base(to)]),
            }
        }
        output.contrast.sort();
        output.links.sort();
        output.form = match fact.form {
            Known::Is(form) => form,
            Known::Deviation => Form::Other,
        };
        output.argument = fact.argument;
        output.population = fact.population;
        output.counts_rows = fact.counts;
    }
    let find = |name: &str| {
        let mut columns = summary.columns.iter();
        columns
            .find(|(column, _)| column == name)
            .map(|(_, fact)| fact)
    };
    // A summary has a column `n` that counts rows. Every other shape has one row per unit.
    let summarizes =
        find("n").is_some_and(|n| matches!(n.form, Known::Is(Form::Rows | Form::Count)));
    // The mean of a number of rows measures the rows that were counted.
    let counted = find("mean").is_some_and(|mean| mean.counts && mean.contrast.is_empty());
    let depth = match (summarizes, counted) {
        (false, _) => Depth::Rows,
        (true, false) => Depth::Summarized,
        (true, true) => Depth::Counted,
    };
    if summarizes && filters_groups(&query.body) {
        fingerprint.roles.selection.push(Selection::Having);
        fingerprint.roles.selection.sort_unstable();
    }
    let tables = fingerprint.tables.clone();
    let Some(body) = body else {
        return;
    };
    let mut measured = Vec::new();
    for reference in &tables {
        let at = policy
            .tables
            .iter()
            .position(|table| table.reference == *reference);
        let rows = at.and_then(|table| measured_rows(&analysis, query.clone(), table, depth));
        measured.extend(rows.and_then(|(columns, query)| {
            Some(MeasuredRows {
                table: reference.clone(),
                columns,
                sql: print(policy, facts, &query)?,
            })
        }));
    }
    fingerprint.parts = Some(QueryParts {
        tables,
        body,
        measured,
    });
}

/// [`Fact::definition`] of a base column.
fn identity(origin: Origin) -> u64 {
    hash_text(&[
        "column",
        &origin.table.to_string(),
        &origin.column.to_string(),
    ])
}

fn base_column(policy: &Compiled, origin: Origin) -> BaseColumn {
    let table = &policy.tables[origin.table];
    BaseColumn {
        table: table.reference.clone(),
        column: table.columns[origin.column].name.replace("\"\"", "\""),
    }
}

// ---------------------------------------------------------------- common table expressions

/// Shared, because each nested query gets the names of the ones around it. Only a use is a copy.
type Bodies = HashMap<String, Rc<(Query, Vec<TableAliasColumnDef>)>>;

/// Writes each CTE where it is used, so that a relation is a guard or a derived table. `None` for
/// a recursive reference and for a query that would grow too large.
fn inline(query: &mut Query, outer: &Bodies, budget: &mut usize, depth: usize) -> Option<()> {
    if depth > MAX_NESTING {
        return None;
    }
    let Some(with) = query.with.take() else {
        return inline_body(&mut query.body, outer, budget, depth);
    };
    let mut bodies = outer.clone();
    for mut cte in with.cte_tables {
        // A recursive reference finds no body.
        inline(&mut cte.query, &bodies, budget, depth + 1)?;
        let body = Rc::new((*cte.query, cte.alias.columns));
        bodies.insert(cte.alias.name.value, body);
    }
    inline_body(&mut query.body, &bodies, budget, depth)
}

fn inline_body(
    body: &mut SetExpr,
    bodies: &Bodies,
    budget: &mut usize,
    depth: usize,
) -> Option<()> {
    match body {
        SetExpr::Select(select) => {
            for item in &mut select.from {
                inline_joins(item, bodies, budget, depth)?;
            }
            let mut found = Some(());
            each_expr(select, &mut |expr| {
                found = found.and_then(|()| inline_expr(expr, bodies, budget, depth));
            });
            found
        }
        SetExpr::Query(query) => inline(query, bodies, budget, depth + 1),
        SetExpr::SetOperation { left, right, .. } => {
            inline_body(left, bodies, budget, depth + 1)?;
            inline_body(right, bodies, budget, depth + 1)
        }
        SetExpr::Values(_) => Some(()),
        _ => None,
    }
}

fn inline_joins(
    item: &mut TableWithJoins,
    bodies: &Bodies,
    budget: &mut usize,
    depth: usize,
) -> Option<()> {
    let factors = std::iter::once(&mut item.relation)
        .chain(item.joins.iter_mut().map(|join| &mut join.relation));
    for factor in factors {
        *budget = budget.checked_sub(1)?;
        match factor {
            TableFactor::Table { name, alias, .. } => {
                let [ObjectNamePart::Identifier(name)] = name.0.as_slice() else {
                    return None;
                };
                let (body, columns) = bodies.get(&name.value)?.as_ref().clone();
                let mut alias = alias.take()?;
                if alias.columns.is_empty() {
                    alias.columns = columns;
                }
                *budget = budget.checked_sub(count_relations(&body.body))?;
                *factor = TableFactor::Derived {
                    lateral: false,
                    subquery: Box::new(body),
                    alias: Some(alias),
                    sample: None,
                };
            }
            // Also a guard, which has no CTE inside.
            TableFactor::Derived { subquery, .. } => {
                if !is_guard(subquery) {
                    inline(subquery, bodies, budget, depth + 1)?;
                }
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => inline_joins(table_with_joins, bodies, budget, depth + 1)?,
            _ => return None,
        }
    }
    for join in &mut item.joins {
        if let Some(condition) = condition_mut(&mut join.join_operator) {
            inline_expr(condition, bodies, budget, depth)?;
        }
    }
    Some(())
}

/// The subquery of a guard reads a base table by a schema-qualified name, which no CTE has.
fn is_guard(query: &Query) -> bool {
    let SetExpr::Select(select) = &*query.body else {
        return false;
    };
    matches!(
        select.from.as_slice(),
        [TableWithJoins { relation: TableFactor::Table { name, .. }, .. }] if name.0.len() == 2
    )
}

fn count_relations(body: &SetExpr) -> usize {
    match body {
        SetExpr::Select(select) => select
            .from
            .iter()
            .flat_map(factors)
            .map(|factor| match factor {
                TableFactor::Derived { subquery, .. } if !is_guard(subquery) => {
                    1 + count_relations(&subquery.body)
                }
                _ => 1,
            })
            .sum(),
        SetExpr::Query(query) => count_relations(&query.body),
        SetExpr::SetOperation { left, right, .. } => count_relations(left) + count_relations(right),
        _ => 0,
    }
}

fn inline_expr(expr: &mut Expr, bodies: &Bodies, budget: &mut usize, depth: usize) -> Option<()> {
    let subquery = match expr {
        Expr::Subquery(subquery)
        | Expr::Exists { subquery, .. }
        | Expr::InSubquery { subquery, .. } => Some(subquery),
        _ => None,
    };
    if let Some(subquery) = subquery {
        inline(subquery, bodies, budget, depth + 1)?;
    }
    let mut found = Some(());
    for child in children_mut(expr)? {
        found = found.and_then(|()| inline_expr(child, bodies, budget, depth));
    }
    found
}

// ---------------------------------------------------------------- the tree

/// Every expression of a select, without those of its `FROM` clause.
fn each_expr(select: &mut Select, visit: &mut dyn FnMut(&mut Expr)) {
    for item in &mut select.projection {
        if let SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } = item {
            visit(expr);
        }
    }
    if let Some(Distinct::On(exprs)) = &mut select.distinct {
        exprs.iter_mut().for_each(&mut *visit);
    }
    select.selection.iter_mut().for_each(&mut *visit);
    if let GroupByExpr::Expressions(exprs, _) = &mut select.group_by {
        exprs.iter_mut().for_each(&mut *visit);
    }
    select.having.iter_mut().for_each(visit);
}

/// The operands of an expression, without the subquery of one. `None` for a node this module has
/// no rule for.
fn children_mut(expr: &mut Expr) -> Option<Vec<&mut Expr>> {
    Some(match expr {
        Expr::Identifier(_)
        | Expr::CompoundIdentifier(_)
        | Expr::Value(_)
        | Expr::TypedString(_)
        | Expr::Interval(_)
        | Expr::Subquery(_)
        | Expr::Exists { .. } => Vec::new(),
        Expr::IsTrue(inner)
        | Expr::IsNotTrue(inner)
        | Expr::IsFalse(inner)
        | Expr::IsNotFalse(inner)
        | Expr::IsUnknown(inner)
        | Expr::IsNotUnknown(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::Nested(inner)
        | Expr::UnaryOp { expr: inner, .. }
        | Expr::Cast { expr: inner, .. }
        | Expr::Extract { expr: inner, .. }
        | Expr::Ceil { expr: inner, .. }
        | Expr::Floor { expr: inner, .. }
        | Expr::InSubquery { expr: inner, .. } => vec![inner.as_mut()],
        Expr::IsDistinctFrom(left, right)
        | Expr::IsNotDistinctFrom(left, right)
        | Expr::BinaryOp { left, right, .. }
        | Expr::AnyOp { left, right, .. }
        | Expr::AllOp { left, right, .. }
        | Expr::Position {
            expr: left,
            r#in: right,
        } => vec![left.as_mut(), right.as_mut()],
        Expr::InList { expr, list, .. } => std::iter::once(expr.as_mut()).chain(list).collect(),
        Expr::Between {
            expr, low, high, ..
        } => vec![expr.as_mut(), low.as_mut(), high.as_mut()],
        Expr::Like {
            expr,
            pattern,
            escape_char,
            ..
        }
        | Expr::ILike {
            expr,
            pattern,
            escape_char,
            ..
        } => [expr.as_mut(), pattern.as_mut()]
            .into_iter()
            .chain(escape_char.as_deref_mut())
            .collect(),
        Expr::Substring {
            expr,
            substring_from,
            substring_for,
            ..
        } => std::iter::once(expr.as_mut())
            .chain(substring_from.as_deref_mut())
            .chain(substring_for.as_deref_mut())
            .collect(),
        Expr::Trim {
            trim_what,
            expr,
            trim_characters,
            ..
        } => std::iter::once(expr.as_mut())
            .chain(trim_what.as_deref_mut())
            .chain(trim_characters.iter_mut().flatten())
            .collect(),
        Expr::Tuple(items) => items.iter_mut().collect(),
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let mut children: Vec<&mut Expr> = operand.as_deref_mut().into_iter().collect();
            for CaseWhen { condition, result } in conditions {
                children.push(condition);
                children.push(result);
            }
            children.extend(else_result.as_deref_mut());
            children
        }
        Expr::Function(function) => {
            let mut children = Vec::new();
            if let FunctionArguments::List(list) = &mut function.args {
                for arg in &mut list.args {
                    match arg {
                        FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => children.push(expr),
                        FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => {}
                        _ => return None,
                    }
                }
            }
            children.extend(function.within_group.iter_mut().map(|item| &mut item.expr));
            children.extend(function.filter.as_deref_mut());
            children
        }
        _ => return None,
    })
}

/// [`children_mut`] for reading.
fn children(expr: &Expr) -> Option<Vec<Expr>> {
    let mut expr = expr.clone();
    children_mut(&mut expr)
        .map(|children| children.into_iter().map(|child| child.clone()).collect())
}

fn condition(operator: &JoinOperator) -> Option<&JoinConstraint> {
    match operator {
        JoinOperator::Inner(c)
        | JoinOperator::LeftOuter(c)
        | JoinOperator::RightOuter(c)
        | JoinOperator::FullOuter(c)
        | JoinOperator::CrossJoin(c) => Some(c),
        _ => None,
    }
}

fn condition_mut(operator: &mut JoinOperator) -> Option<&mut Expr> {
    match operator {
        JoinOperator::Inner(JoinConstraint::On(expr))
        | JoinOperator::LeftOuter(JoinConstraint::On(expr))
        | JoinOperator::RightOuter(JoinConstraint::On(expr))
        | JoinOperator::FullOuter(JoinConstraint::On(expr)) => Some(expr),
        _ => None,
    }
}

/// The relations of one item of a `FROM` clause.
fn factors(item: &TableWithJoins) -> Vec<&TableFactor> {
    let direct = std::iter::once(&item.relation).chain(item.joins.iter().map(|j| &j.relation));
    direct
        .flat_map(|factor| match factor {
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => factors(table_with_joins),
            other => vec![other],
        })
        .collect()
}

fn alias_of(factor: &TableFactor) -> Option<&TableAlias> {
    match factor {
        TableFactor::Derived { alias, .. } => alias.as_ref(),
        _ => None,
    }
}

/// The conditions that `AND` joins.
fn conjuncts<'e>(expr: &'e Expr, into: &mut Vec<&'e Expr>) {
    match expr {
        Expr::Nested(inner) => conjuncts(inner, into),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            conjuncts(left, into);
            conjuncts(right, into);
        }
        other => into.push(other),
    }
}

fn unnested(expr: &Expr) -> &Expr {
    match expr {
        Expr::Nested(inner) => unnested(inner),
        other => other,
    }
}

fn function_name(function: &Function) -> &str {
    match function.name.0.as_slice() {
        [ObjectNamePart::Identifier(ident)] => &ident.value,
        _ => "",
    }
}

fn is_aggregate(function: &Function) -> bool {
    let kind = allow::function(function_name(function));
    function.over.is_none()
        && matches!(
            kind,
            Some(FunctionKind::Aggregate | FunctionKind::OrderedSet)
        )
}

/// The aggregate functions of this query level.
fn aggregates(expr: &Expr) -> Vec<Function> {
    if let Expr::Function(function) = expr
        && is_aggregate(function)
    {
        return vec![function.clone()];
    }
    children(expr)
        .unwrap_or_default()
        .iter()
        .flat_map(aggregates)
        .collect()
}

fn output(item: &SelectItem) -> Option<(&str, &Expr)> {
    match item {
        SelectItem::ExprWithAlias { expr, alias } => Some((&alias.value, expr)),
        SelectItem::UnnamedExpr(expr) => match expr {
            Expr::Identifier(ident) => Some((&ident.value, expr)),
            Expr::CompoundIdentifier(parts) => Some((&parts.last()?.value, expr)),
            _ => None,
        },
        _ => None,
    }
}

fn grouped(select: &Select) -> &[Expr] {
    match &select.group_by {
        GroupByExpr::Expressions(exprs, _) => exprs,
        GroupByExpr::All(_) => &[],
    }
}

/// Whether several rows of its `FROM` clause become one.
fn collapses(select: &Select) -> bool {
    select.distinct.is_some()
        || !grouped(select).is_empty()
        || select.having.is_some()
        || select
            .projection
            .iter()
            .filter_map(output)
            .any(|(_, expr)| !aggregates(expr).is_empty())
}

fn number(expr: &Expr) -> Option<f64> {
    match unnested(expr) {
        Expr::Value(ValueWithSpan {
            value: Value::Number(text, _),
            ..
        }) => text.parse().ok(),
        _ => None,
    }
}

/// Keeps every number that a measure or a moment can have.
fn is_lossless(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::DoublePrecision | DataType::Numeric(ExactNumberInfo::None)
    )
}

// ---------------------------------------------------------------- facts

impl Analysis<'_> {
    /// A schema key, which joins compare and which says nothing about a row but its identity.
    fn is_key(&self, origin: Origin) -> bool {
        let column = base_column(self.policy, origin);
        let mut tables = self.policy.visible.tables.iter();
        tables
            .find(|table| table.table == column.table)
            .is_some_and(|table| table.primary_key.contains(&column.column))
    }

    /// `query` must have no CTE left.
    fn query(&mut self, query: &Query) -> Option<Summary> {
        if self.scopes.len() > MAX_NESTING {
            return None;
        }
        self.body(&query.body)
    }

    fn body(&mut self, body: &SetExpr) -> Option<Summary> {
        match body {
            SetExpr::Select(select) => {
                self.scopes.push(Vec::new());
                let summary = self.select(select);
                self.scopes.pop();
                summary
            }
            SetExpr::Query(query) => self.query(query),
            SetExpr::SetOperation { left, right, .. } => {
                let left = self.body(left)?;
                let right = self.body(right)?;
                Some(merged(left, right))
            }
            SetExpr::Values(values) => {
                let width = values.rows.first().map_or(0, |row| row.content.len());
                // Rows that the author wrote. Their columns read nothing.
                let constant = Fact {
                    form: Known::Is(Form::Constant),
                    ..Fact::default()
                };
                Some(Summary {
                    columns: (1..=width)
                        .map(|n| (format!("column{n}"), constant.clone()))
                        .collect(),
                    filters: Filters::default(),
                })
            }
            _ => None,
        }
    }

    fn select(&mut self, select: &Select) -> Option<Summary> {
        let mut filters = Filters::default();
        for item in &select.from {
            self.from(item, &mut filters)?;
        }
        let mut conditions = Vec::new();
        let filtered = select.selection.iter().chain(&select.having);
        filtered.for_each(|expr| conjuncts(expr, &mut conditions));
        for condition in conditions {
            let fact = self.expr(condition)?;
            self.filters_by_count |= fact.counts;
            filters.add(&fact);
        }
        self.populations += 1;
        let population = self.populations;
        let columns = select
            .projection
            .iter()
            .map(|item| {
                let (name, expr) = output(item)?;
                let mut fact = self.expr(expr)?;
                if !aggregates(expr).is_empty() {
                    // `count(*) FILTER (WHERE y = 0)` does not count the rows that `sum(y)` sums.
                    fact.population = if fact.subset == 0 {
                        population
                    } else {
                        hash_text(&["subset", &population.to_string(), &fact.subset.to_string()])
                    };
                }
                Some((name.to_owned(), fact))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Summary { columns, filters })
    }

    fn from(&mut self, item: &TableWithJoins, filters: &mut Filters) -> Option<()> {
        let left = self.scopes.last()?.len();
        self.factor(&item.relation, filters)?;
        for join in &item.joins {
            let right = self.scopes.last()?.len();
            self.factor(&join.relation, filters)?;
            let end = self.scopes.last()?.len();
            let optional: Vec<usize> = match &join.join_operator {
                JoinOperator::LeftOuter(_) => (right..end).collect(),
                JoinOperator::RightOuter(_) => (left..right).collect(),
                JoinOperator::FullOuter(_) => (left..end).collect(),
                _ => Vec::new(),
            };
            let mut presence = Set::new();
            match condition(&join.join_operator)? {
                JoinConstraint::On(condition) => {
                    let mut conditions = Vec::new();
                    conjuncts(condition, &mut conditions);
                    for condition in conditions {
                        let fact = self.expr(condition)?;
                        self.filters_by_count |= fact.counts;
                        self.link(condition);
                        presence.extend(fact.contrast.iter().copied());
                        filters.add(&fact);
                    }
                }
                JoinConstraint::Using(names) => {
                    for name in names {
                        let [ObjectNamePart::Identifier(name)] = name.0.as_slice() else {
                            return None;
                        };
                        let scope = self.scopes.last_mut()?;
                        for relation in &mut scope[left..end] {
                            if relation.columns.iter().any(|(c, _)| *c == name.value) {
                                relation.linked.insert(name.value.clone());
                            }
                        }
                        let mut fact = self.merged_name(&name.value)?;
                        let parts: Vec<Part> = fact.contrast.iter().copied().collect();
                        let key =
                            |part: &Part| matches!(part, Part::Column(one) if self.is_key(*one));
                        if parts.iter().any(key) {
                            fact.contrast.clear();
                        } else if let [Part::Column(a), Part::Column(b)] = parts.as_slice() {
                            fact.contrast = Set::from([Part::Link(*a, *b)]);
                        }
                        presence.extend(fact.contrast.iter().copied());
                        filters.add(&fact);
                    }
                }
                JoinConstraint::None => {}
                JoinConstraint::Natural => return None,
            }
            let scope = self.scopes.last_mut()?;
            for at in optional {
                scope[at].optional = true;
                scope[at].presence.extend(presence.iter().copied());
            }
        }
        Some(())
    }

    fn factor(&mut self, factor: &TableFactor, filters: &mut Filters) -> Option<()> {
        let TableFactor::Derived {
            subquery,
            alias: Some(alias),
            ..
        } = factor
        else {
            let TableFactor::NestedJoin {
                table_with_joins, ..
            } = factor
            else {
                return None;
            };
            return self.from(table_with_joins, filters);
        };
        let name = alias.name.value.clone();
        let (mut columns, presence) = if let Some(table) = self.facts.guarded(&name) {
            let columns = self.policy.tables[table].columns.iter().enumerate();
            let columns = columns.map(|(column, known)| {
                let origin = Origin { table, column };
                let id = identity(origin);
                let fact = Fact {
                    contrast: Set::from([Part::Column(origin)]),
                    definition: id,
                    form: Known::Is(Form::Value),
                    argument: id,
                    ..Fact::default()
                };
                (known.name.to_string(), fact)
            });
            (columns.collect::<Vec<_>>(), Set::new())
        } else {
            let summary = self.query(subquery)?;
            let presence = summary.filters.all.values().flatten().copied().collect();
            filters.include(summary.filters);
            (summary.columns, presence)
        };
        for ((column, _), renamed) in columns.iter_mut().zip(&alias.columns) {
            column.clone_from(&renamed.name.value);
        }
        // Two references to one query are two sets of rows: `a.n` does not go with `b.mean`.
        for (_, fact) in &mut columns {
            if fact.population != 0 {
                fact.population = hash_text(&["through", &name, &fact.population.to_string()]);
            }
        }
        self.scopes.last_mut()?.push(Relation {
            alias: name,
            columns,
            presence,
            optional: false,
            linked: BTreeSet::new(),
        });
        Some(())
    }

    fn relation(&self, alias: &str) -> Option<&Relation> {
        let mut scopes = self.scopes.iter().rev().flatten();
        scopes.find(|relation| relation.alias == alias)
    }

    fn named(&self, relation: &str, column: &str) -> Option<Fact> {
        let relation = self.relation(relation)?;
        let (_, fact) = relation.columns.iter().find(|(name, _)| name == column)?;
        let mut fact = fact.clone();
        if relation.optional {
            // The value is null where the row is missing.
            fact.contrast.extend(relation.presence.iter().copied());
        }
        Some(fact)
    }

    /// A column that `USING` merged, or an output name.
    fn merged_name(&self, name: &str) -> Option<Fact> {
        let relations = self.scopes.last()?.iter();
        let mut facts = relations.filter_map(|relation| self.named(&relation.alias, name));
        let first = facts.next()?;
        Some(facts.fold(first, |mut all, fact| {
            all.contrast.extend(fact.contrast);
            all.counts |= fact.counts;
            all
        }))
    }

    fn column(&self, expr: &Expr) -> Option<Fact> {
        match unnested(expr) {
            Expr::Identifier(ident) => self.merged_name(&ident.value),
            Expr::CompoundIdentifier(parts) => match parts.as_slice() {
                [relation, column] => self.named(&relation.value, &column.value),
                _ => None,
            },
            _ => None,
        }
    }

    /// `a.k = b.k` for one column on each side. Such a condition finds the rows that belong to
    /// another one, and compares nothing, if a side is a key of its table: then the set is empty.
    /// Else it holds the link, for the verifier to find in the ontology.
    fn links(&self, expr: &Expr) -> Option<([(String, String); 2], Set)> {
        let Expr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } = unnested(expr)
        else {
            return None;
        };
        let name = |expr: &Expr| match unnested(expr) {
            Expr::CompoundIdentifier(parts) => match parts.as_slice() {
                [relation, column] => Some((relation.value.clone(), column.value.clone())),
                _ => None,
            },
            _ => None,
        };
        let (a, b) = (name(left)?, name(right)?);
        let origin = |(relation, column): &(String, String)| {
            let columns = &self.relation(relation)?.columns;
            let (_, fact) = columns.iter().find(|(name, _)| name == column)?;
            let mut reads = fact.contrast.iter();
            match (reads.next(), reads.next()) {
                // The column itself: `id % 2` is made of a key and is none.
                (Some(Part::Column(one)), None) if fact.definition == identity(*one) => Some(*one),
                _ => None,
            }
        };
        if a.0 == b.0 {
            return None;
        }
        let (left, right) = (origin(&a), origin(&b));
        let is_key = |side: Option<Origin>| side.is_some_and(|one| self.is_key(one));
        if is_key(left) || is_key(right) {
            return Some(([a, b], Set::new()));
        }
        Some(([a, b], Set::from([Part::Link(left?, right?)])))
    }

    fn link(&mut self, condition: &Expr) {
        let Some((sides, _)) = self.links(condition) else {
            return;
        };
        for (relation, column) in sides {
            let mut scopes = self.scopes.iter_mut().rev().flatten();
            if let Some(relation) = scopes.find(|known| known.alias == relation) {
                relation.linked.insert(column);
            }
        }
    }

    /// `p.order_id IS NOT NULL`, where a join found `p` by that column: is there such a row?
    fn is_presence(&self, expr: &Expr) -> Option<Set> {
        let Expr::CompoundIdentifier(parts) = unnested(expr) else {
            return None;
        };
        let [relation, column] = parts.as_slice() else {
            return None;
        };
        let relation = self.relation(&relation.value)?;
        (relation.optional && relation.linked.contains(&column.value))
            .then(|| relation.presence.clone())
    }

    /// The text of an expression with every column replaced by its definition.
    fn definition(&self, expr: &Expr) -> u64 {
        let meaning = |relation: Option<&str>, column: &str| {
            let fact = match relation {
                Some(relation) => self.named(relation, column),
                None => self.merged_name(column),
            };
            fact.map(|fact| fact.definition)
        };
        hash_text(&["text", &self.facts.definition(self.policy, expr, &meaning)])
    }

    fn expr(&mut self, expr: &Expr) -> Option<Fact> {
        match expr {
            Expr::Nested(inner) => return self.expr(inner),
            Expr::Identifier(_) | Expr::CompoundIdentifier(_) => return self.column(expr),
            Expr::Cast {
                expr: inner,
                data_type,
                ..
            } if is_lossless(data_type) => return self.expr(inner),
            Expr::Function(function) => {
                if let Some(fact) = self.function(function)? {
                    return Some(fact);
                }
            }
            Expr::BinaryOp {
                left,
                op: BinaryOperator::Multiply,
                right,
            } => {
                let (a, b) = (self.expr(left)?, self.expr(right)?);
                if a.form == Known::Deviation && a.definition == b.definition {
                    return Some(squared(a));
                }
            }
            _ => {}
        }
        let mut fact = Fact {
            definition: self.definition(expr),
            form: Known::Is(Form::Constant),
            ..Fact::default()
        };
        fact.argument = fact.definition;
        if let Expr::IsNull(inner) | Expr::IsNotNull(inner) = expr
            && let Some(presence) = self.is_presence(inner)
        {
            fact.contrast = presence;
            fact.form = Known::Is(Form::Value);
            return Some(fact);
        }
        if let Some((_, unproven)) = self.links(expr) {
            fact.contrast = unproven;
            fact.form = Known::Is(Form::Value);
            return Some(fact);
        }
        for child in &children(expr)? {
            let child = self.expr(child)?;
            fact.contrast.extend(child.contrast);
            fact.counts |= child.counts;
            if child.subset != 0 {
                fact.subset = hash_text(&[
                    "subsets",
                    &fact.subset.to_string(),
                    &child.subset.to_string(),
                ]);
            }
            fact.form = match (fact.form, child.form) {
                (Known::Is(Form::Constant | Form::Value), Known::Is(Form::Value)) => {
                    Known::Is(Form::Value)
                }
                (form, Known::Is(Form::Constant)) => form,
                _ => Known::Is(Form::Other),
            };
        }
        let subquery = match expr {
            Expr::Subquery(subquery) => Some((subquery, true)),
            Expr::InSubquery { subquery, .. } => Some((subquery, false)),
            Expr::Exists { subquery, .. } => Some((subquery, false)),
            _ => None,
        };
        if let Some((subquery, scalar)) = subquery {
            let summary = self.query(subquery)?;
            fact.contrast
                .extend(summary.filters.all.into_values().flatten());
            let exists = matches!(expr, Expr::Exists { .. });
            for (_, column) in summary.columns {
                fact.counts |= column.counts;
                if !exists {
                    fact.contrast.extend(column.contrast);
                }
            }
            // One value for all rows of the outer query, however it was made.
            fact.form = Known::Is(if scalar { Form::Other } else { Form::Value });
        }
        Some(fact)
    }

    /// `Some(None)` if the function is one like any other.
    fn function(&mut self, function: &Function) -> Option<Option<Fact>> {
        let FunctionArguments::List(list) = &function.args else {
            return None;
        };
        let name = function_name(function);
        let args: Vec<&Expr> = list
            .args
            .iter()
            .filter_map(|arg| match arg {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => Some(expr),
                _ => None,
            })
            .collect();
        if !is_aggregate(function) {
            return Some(match (name, args.as_slice()) {
                ("coalesce", [inner, zero]) if number(zero) == Some(0.0) => {
                    let mut fact = self.expr(inner)?;
                    // The sum over no row is null.
                    let sum = Known::Is(Form::Sum);
                    let counts = [Known::Is(Form::Rows), Known::Is(Form::Count)];
                    if fact.form == sum || counts.contains(&fact.form) {
                        Some(fact)
                    } else if fact.form == Known::Is(Form::Value) {
                        fact.definition = hash_text(&["or zero", &fact.definition.to_string()]);
                        fact.argument = fact.definition;
                        Some(fact)
                    } else {
                        None
                    }
                }
                ("power", [inner, two]) if number(two) == Some(2.0) => {
                    let fact = self.expr(inner)?;
                    (fact.form == Known::Deviation).then(|| squared(fact))
                }
                _ => None,
            });
        }
        let mut contrast = Set::new();
        let mut counts = false;
        let mut definitions = Vec::new();
        let mut plain = list.duplicate_treatment.is_none() && function.within_group.is_empty();
        // `count(x)` of a column, or of a number, counts rows of its query without choosing them.
        // `count(CASE WHEN y = 0 THEN 1 END)` chooses them by the value (P5-C2a-fix3 #1).
        let mut unconditional = function.filter.is_none();
        let mut literal = false;
        for arg in &args {
            let fact = self.expr(arg)?;
            if name == "count" {
                literal = number(arg).is_some();
                unconditional &= literal || is_column(&fact);
            }
            // An aggregate of an aggregate of the same level is no valid SQL.
            plain &= fact.form != Known::Is(Form::Constant) || literal;
            contrast.extend(fact.contrast);
            counts |= fact.counts;
            definitions.push(fact.definition.to_string());
        }
        for item in &function.within_group {
            contrast.extend(self.expr(&item.expr)?.contrast);
        }
        if let Some(filter) = &function.filter {
            let fact = self.expr(filter)?;
            self.filters_by_count |= fact.counts;
            contrast.extend(fact.contrast);
            definitions.push(format!("where {}", fact.definition));
        }
        let form = match (name, args.len()) {
            _ if !plain => Known::default(),
            // A count that chooses its rows is no `n`: neither `count(*) FILTER (WHERE y = 0)`
            // nor `count(CASE WHEN y = 0 THEN 1 END)` (P5-C2a-fix3 #1).
            ("count", _) if !unconditional => Known::default(),
            ("count", 0) => Known::Is(Form::Rows),
            // `count(1)` is `count(*)`.
            ("count", 1) if literal => Known::Is(Form::Rows),
            ("count", 1) => Known::Is(Form::Count),
            ("sum", 1) => Known::Is(Form::Sum),
            ("avg", 1) => Known::Is(Form::Mean),
            // Welch takes the unbiased variance. `var_pop` divides by `n` and makes every
            // difference look surer than it is (P5-C2a-fix3 #2).
            ("var_samp", 1) => Known::Is(Form::Variance),
            ("stddev_samp", 1) => Known::Deviation,
            _ => Known::default(),
        };
        definitions.sort_unstable();
        let argument = hash_text(&["argument", &definitions.join(",")]);
        let definition = hash_text(&[name, &format!("{form:?}"), &argument.to_string()]);
        Some(Some(Fact {
            contrast,
            definition,
            form,
            argument,
            population: 0,
            counts: counts || name == "count" || name == "regr_count",
            subset: if unconditional { 0 } else { definition },
        }))
    }
}

/// The value of one base column, passed on unchanged.
fn is_column(fact: &Fact) -> bool {
    fact.form == Known::Is(Form::Value)
        && fact
            .contrast
            .iter()
            .any(|part| matches!(part, Part::Column(one) if fact.definition == identity(*one)))
}

fn squared(fact: Fact) -> Fact {
    Fact {
        definition: hash_text(&["squared", &fact.definition.to_string()]),
        form: Known::Is(Form::Variance),
        ..fact
    }
}

/// The result of a set operation. Where its branches define a column differently, the value tells
/// which branch a row is from, and so depends on whatever tells the branches apart.
fn merged(left: Summary, right: Summary) -> Summary {
    let mut filters = Filters {
        common: left
            .filters
            .common
            .intersection(&right.filters.common)
            .copied()
            .collect(),
        all: left.filters.all,
    };
    filters.all.extend(right.filters.all);
    let differences = filters.differences();
    let columns = left
        .columns
        .into_iter()
        .zip(right.columns)
        .map(|((name, a), (_, b))| {
            let same = a.definition == b.definition && a.form == b.form;
            let literals = a.form == Known::Is(Form::Constant) && b.form == a.form;
            let mut contrast = a.contrast;
            contrast.extend(b.contrast);
            if !same {
                contrast.extend(differences.iter().copied());
            }
            let population = if a.population == 0 && b.population == 0 {
                0
            } else {
                hash_text(&[
                    "branches",
                    &a.population.to_string(),
                    &b.population.to_string(),
                ])
            };
            let fact = Fact {
                contrast,
                form: match (same, literals) {
                    (true, _) => a.form,
                    (false, true) => Known::Is(Form::Value),
                    (false, false) => Known::default(),
                },
                definition: if same {
                    a.definition
                } else {
                    hash_text(&[
                        "one of",
                        &a.definition.to_string(),
                        &b.definition.to_string(),
                    ])
                },
                argument: if a.argument == b.argument {
                    a.argument
                } else {
                    hash_text(&["one of", &a.argument.to_string(), &b.argument.to_string()])
                },
                population,
                counts: a.counts || b.counts,
                subset: if a.subset == b.subset {
                    a.subset
                } else {
                    hash_text(&["one of", &a.subset.to_string(), &b.subset.to_string()])
                },
            };
            (name, fact)
        })
        .collect();
    Summary { columns, filters }
}

// ---------------------------------------------------------------- measured rows

/// How far the aggregation is undone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Depth {
    /// Not at all: the result already has one row per unit.
    Rows,
    /// The outermost aggregation, wherever it is.
    Summarized,
    /// And the one below it, whose counts are measured.
    Counted,
}

/// Whether something chooses among the groups of the outermost aggregation: its `HAVING`, or a
/// filter or a join around it.
fn filters_groups(body: &SetExpr) -> bool {
    match body {
        SetExpr::Select(select) if collapses(select) => select.having.is_some(),
        SetExpr::Select(select) => {
            let [item] = select.from.as_slice() else {
                return true;
            };
            let TableFactor::Derived { subquery, .. } = &item.relation else {
                return true;
            };
            select.selection.is_some()
                || !item.joins.is_empty()
                || is_guard(subquery)
                || filters_groups(&subquery.body)
        }
        SetExpr::Query(query) => filters_groups(&query.body),
        SetExpr::SetOperation {
            left, op, right, ..
        } => *op != SetOperator::Union || filters_groups(left) || filters_groups(right),
        _ => true,
    }
}

/// `query` with one row per measured row, and the columns of `table` that it still has.
fn measured_rows(
    analysis: &Analysis<'_>,
    mut query: Query,
    table: usize,
    depth: Depth,
) -> Option<(Vec<String>, Query)> {
    if depth != Depth::Rows {
        undo(&mut query.body, depth)?;
    }
    let threader = Threader {
        facts: analysis.facts,
        policy: analysis.policy,
        table,
    };
    if !threader.has(&query.body) {
        return None;
    }
    let keys = threader.reachable(&query.body, Measured::Any).ok()?;
    threader.append(&mut query.body, &keys, Measured::Any)?;
    let columns = &analysis.policy.tables[table].columns;
    let names = keys
        .iter()
        .map(|key| columns[*key].name.replace("\"\"", "\""));
    Some((names.collect(), query))
}

/// Replaces the outermost aggregation by the rows under it.
fn undo(body: &mut SetExpr, depth: Depth) -> Option<()> {
    match body {
        SetExpr::Select(select) if collapses(select) => {
            for item in &mut select.projection {
                let (SelectItem::ExprWithAlias { expr, .. } | SelectItem::UnnamedExpr(expr)) = item
                else {
                    return None;
                };
                if let Some(aggregate) = aggregates(expr).first() {
                    *expr = row_value(aggregate)?;
                }
            }
            select.group_by = GroupByExpr::Expressions(Vec::new(), Vec::new());
            select.having = None;
            select.distinct = None;
            if depth == Depth::Counted {
                let mean = select.projection.iter().filter_map(output);
                let mean = mean
                    .filter(|(name, _)| *name == "mean")
                    .map(|(_, e)| e)
                    .next();
                let relation = mean.and_then(|expr| relations(expr).into_iter().next())?;
                let subquery = derived_mut(select, &relation)?;
                undo(&mut subquery.body, Depth::Summarized)?;
            }
            Some(())
        }
        SetExpr::Select(select) => {
            // Only passes on what one inner query summarized: see `filters_groups`.
            let [item] = select.from.as_mut_slice() else {
                return None;
            };
            let TableFactor::Derived { subquery, .. } = &mut item.relation else {
                return None;
            };
            if is_guard(subquery) || !item.joins.is_empty() {
                return None;
            }
            undo(&mut subquery.body, depth)
        }
        SetExpr::Query(query) => {
            query.order_by = None;
            undo(&mut query.body, depth)
        }
        SetExpr::SetOperation {
            left,
            op: SetOperator::Union,
            set_quantifier,
            right,
        } => {
            *set_quantifier = SetQuantifier::All;
            undo(left, depth)?;
            undo(right, depth)
        }
        _ => None,
    }
}

/// What an aggregate takes from one row.
fn row_value(aggregate: &Function) -> Option<Expr> {
    let FunctionArguments::List(list) = &aggregate.args else {
        return None;
    };
    let value = match list.args.first()? {
        FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => expr.clone(),
        FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => ast::number(1),
        _ => return None,
    };
    Some(match &aggregate.filter {
        None => value,
        Some(filter) => ast::when((**filter).clone(), value),
    })
}

/// Aliases of the relations that an expression names, in order.
fn relations(expr: &Expr) -> Vec<String> {
    if let Expr::CompoundIdentifier(parts) = expr
        && let [relation, _] = parts.as_slice()
    {
        return vec![relation.value.clone()];
    }
    children(expr)
        .unwrap_or_default()
        .iter()
        .flat_map(relations)
        .collect()
}

fn derived_mut<'q>(select: &'q mut Select, alias: &str) -> Option<&'q mut Query> {
    fn find<'q>(item: &'q mut TableWithJoins, name: &str) -> Option<&'q mut Query> {
        let direct = std::iter::once(&mut item.relation)
            .chain(item.joins.iter_mut().map(|join| &mut join.relation));
        for factor in direct {
            match factor {
                TableFactor::Derived {
                    subquery,
                    alias: Some(alias),
                    ..
                } if alias.name.value == name && !is_guard(subquery) => return Some(subquery),
                TableFactor::NestedJoin {
                    table_with_joins, ..
                } => {
                    if let Some(found) = find(table_with_joins, name) {
                        return Some(found);
                    }
                }
                _ => {}
            }
        }
        None
    }
    let mut items = select.from.iter_mut();
    items.find_map(|item| find(item, alias))
}

/// The output whose value decides between two relations that both reach the table.
#[derive(Clone, Copy)]
enum Measured<'e> {
    /// The value columns of the shapes.
    Any,
    Output(&'e str),
}

impl Measured<'_> {
    fn covers(self, name: &str) -> bool {
        match self {
            Self::Any => ["mean", "successes", "value", "y", "outcome", "n"].contains(&name),
            Self::Output(output) => output == name,
        }
    }
}

/// The table is there more than once, and nothing says which one was measured.
struct Ambiguous;

/// Carries the columns of one table from its guard to the outermost select.
struct Threader<'a> {
    facts: &'a Facts,
    policy: &'a Compiled,
    table: usize,
}

/// Where one relation of a select has the table's columns.
struct Source<'q> {
    alias: &'q str,
    /// Positions in the table.
    keys: Vec<usize>,
    /// `None`: the guard itself.
    inner: Option<String>,
}

impl Threader<'_> {
    fn reachable(&self, body: &SetExpr, measured: Measured<'_>) -> Result<Vec<usize>, Ambiguous> {
        match body {
            SetExpr::Select(select) => Ok(self
                .source(select, measured)?
                .map_or_else(Vec::new, |s| s.keys)),
            SetExpr::Query(query) => self.reachable(&query.body, measured),
            SetExpr::SetOperation {
                left,
                op: SetOperator::Union,
                set_quantifier: SetQuantifier::All,
                right,
            } => {
                let left = self.reachable(left, measured)?;
                let right = self.reachable(right, measured)?;
                Ok(left.into_iter().filter(|key| right.contains(key)).collect())
            }
            // Equal rows of different units became one.
            _ => Ok(Vec::new()),
        }
    }

    fn source<'q>(
        &self,
        select: &'q Select,
        measured: Measured<'_>,
    ) -> Result<Option<Source<'q>>, Ambiguous> {
        let values: Vec<&Expr> = select
            .projection
            .iter()
            .filter_map(output)
            .filter(|(name, _)| measured.covers(name))
            .map(|(_, expr)| expr)
            .collect();
        let mut found = Vec::new();
        for factor in select.from.iter().flat_map(factors) {
            let (Some(alias), TableFactor::Derived { subquery, .. }) = (alias_of(factor), factor)
            else {
                continue;
            };
            let name = alias.name.value.as_str();
            let source = match self.facts.guarded(name) {
                Some(table) if table == self.table => Source {
                    alias: name,
                    keys: (0..self.policy.tables[table].columns.len()).collect(),
                    inner: None,
                },
                Some(_) => continue,
                None => {
                    // The measured value of this level is an output of the next.
                    let inner = values.iter().find_map(|expr| column_of(expr, name));
                    let inner = inner.map(|column| inner_name(alias, subquery, &column));
                    let next = match &inner {
                        Some(column) => Measured::Output(column),
                        None => Measured::Output(""),
                    };
                    let keys = self.reachable(&subquery.body, next)?;
                    if keys.is_empty() {
                        // It may still have the table, with its rows aggregated away.
                        if self.has(&subquery.body) {
                            found.push((
                                Source {
                                    alias: name,
                                    keys,
                                    inner,
                                },
                                false,
                            ));
                        }
                        continue;
                    }
                    Source {
                        alias: name,
                        keys,
                        inner,
                    }
                }
            };
            found.push((source, true));
        }
        let read: BTreeSet<String> = values.iter().flat_map(|expr| relations(expr)).collect();
        let chosen = if found.len() > 1 {
            let mut read = found.into_iter().filter(|(s, _)| read.contains(s.alias));
            match (read.next(), read.next()) {
                (Some(one), None) => Some(one),
                _ => return Err(Ambiguous),
            }
        } else {
            found.pop()
        };
        let Some((mut source, _)) = chosen else {
            return Ok(None);
        };
        if collapses(select) {
            let groups = group_columns(select);
            let kept = source.keys.iter().copied().filter(|key| {
                let name = self.column(&source, *key);
                groups.contains(&(source.alias.to_owned(), name))
            });
            source.keys = kept.collect();
        }
        Ok(Some(source))
    }

    /// Whether the table is anywhere below, in a `FROM` clause.
    fn has(&self, body: &SetExpr) -> bool {
        match body {
            SetExpr::Select(select) => select.from.iter().flat_map(factors).any(|factor| {
                let TableFactor::Derived {
                    subquery,
                    alias: Some(alias),
                    ..
                } = factor
                else {
                    return false;
                };
                match self.facts.guarded(&alias.name.value) {
                    Some(table) => table == self.table,
                    None => self.has(&subquery.body),
                }
            }),
            SetExpr::Query(query) => self.has(&query.body),
            SetExpr::SetOperation { left, right, .. } => self.has(left) || self.has(right),
            _ => false,
        }
    }

    /// Name of a key column in the relation it comes from.
    fn column(&self, source: &Source<'_>, key: usize) -> String {
        if source.inner.is_none() && self.facts.guarded(source.alias).is_some() {
            self.policy.tables[self.table].columns[key].name.to_string()
        } else {
            carried(key)
        }
    }

    /// Adds `keys` to every select on the way. They must come from [`Self::reachable`].
    fn append(&self, body: &mut SetExpr, keys: &[usize], measured: Measured<'_>) -> Option<()> {
        self.carry(body, keys, measured)?;
        rename_carried(body, keys)
    }

    fn carry(&self, body: &mut SetExpr, keys: &[usize], measured: Measured<'_>) -> Option<()> {
        match body {
            SetExpr::Select(select) => {
                if keys.is_empty() {
                    return Some(());
                }
                let source = self.source(select, measured).ok()??;
                let columns: Vec<String> =
                    keys.iter().map(|key| self.column(&source, *key)).collect();
                let (alias, inner) = (source.alias.to_owned(), source.inner);
                if self.facts.guarded(&alias).is_none() {
                    let next = Measured::Output(inner.as_deref().unwrap_or(""));
                    let subquery = derived_mut(select, &alias)?;
                    self.carry(&mut subquery.body, keys, next)?;
                    extend_alias(select, &alias, keys);
                }
                for (key, column) in keys.iter().zip(columns) {
                    select.projection.push(SelectItem::ExprWithAlias {
                        expr: ast::column(&alias, &column),
                        alias: ast::ident(carried(*key)),
                    });
                }
                Some(())
            }
            SetExpr::Query(query) => self.carry(&mut query.body, keys, measured),
            SetExpr::SetOperation { left, right, .. } => {
                self.carry(left, keys, measured)?;
                self.carry(right, keys, measured)
            }
            _ => keys.is_empty().then_some(()),
        }
    }
}

/// Name of a key column while it is carried up.
fn carried(key: usize) -> String {
    format!("unit_column_{key}")
}

/// The outermost names count from zero, so a reader needs only the list of columns.
fn rename_carried(body: &mut SetExpr, keys: &[usize]) -> Option<()> {
    match body {
        SetExpr::Select(select) => {
            let first = select.projection.len().checked_sub(keys.len())?;
            for (at, item) in select.projection[first..].iter_mut().enumerate() {
                if let SelectItem::ExprWithAlias { alias, .. } = item {
                    *alias = ast::ident(format!("unit_key_{at}"));
                }
            }
            Some(())
        }
        SetExpr::Query(query) => rename_carried(&mut query.body, keys),
        SetExpr::SetOperation { left, right, .. } => {
            rename_carried(left, keys)?;
            rename_carried(right, keys)
        }
        _ => keys.is_empty().then_some(()),
    }
}

/// `AS t1(a, b)` lists every column, so it must list the carried ones too.
fn extend_alias(select: &mut Select, name: &str, keys: &[usize]) {
    fn visit(item: &mut TableWithJoins, name: &str, keys: &[usize]) {
        let direct = std::iter::once(&mut item.relation)
            .chain(item.joins.iter_mut().map(|join| &mut join.relation));
        for factor in direct {
            match factor {
                TableFactor::Derived {
                    alias: Some(alias), ..
                } if alias.name.value == name && !alias.columns.is_empty() => {
                    alias
                        .columns
                        .extend(keys.iter().map(|key| TableAliasColumnDef {
                            name: ast::ident(carried(*key)),
                            data_type: None,
                        }));
                }
                TableFactor::NestedJoin {
                    table_with_joins, ..
                } => visit(table_with_joins, name, keys),
                _ => {}
            }
        }
    }
    for item in &mut select.from {
        visit(item, name, keys);
    }
}

/// The first column of `relation` that `expr` names.
fn column_of(expr: &Expr, relation: &str) -> Option<String> {
    if let Expr::CompoundIdentifier(parts) = expr
        && let [name, column] = parts.as_slice()
    {
        return (name.value == relation).then(|| column.value.clone());
    }
    children(expr)?
        .iter()
        .find_map(|child| column_of(child, relation))
}

/// What a derived table calls the column inside, if its alias renames it.
fn inner_name(alias: &TableAlias, subquery: &Query, column: &str) -> String {
    let at = alias.columns.iter().position(|c| c.name.value == column);
    let mut body = &*subquery.body;
    loop {
        body = match body {
            SetExpr::Query(query) => &query.body,
            SetExpr::SetOperation { left, .. } => left,
            _ => break,
        };
    }
    let SetExpr::Select(select) = body else {
        return column.to_owned();
    };
    at.and_then(|at| output(select.projection.get(at)?))
        .map_or_else(|| column.to_owned(), |(name, _)| name.to_owned())
}

/// `(relation, column)` of every plain column that a select groups by, or that `DISTINCT` keeps.
fn group_columns(select: &Select) -> BTreeSet<(String, String)> {
    let plain = |expr: &Expr| match unnested(expr) {
        Expr::CompoundIdentifier(parts) => match parts.as_slice() {
            [relation, column] => Some((relation.value.clone(), column.value.clone())),
            _ => None,
        },
        _ => None,
    };
    let outputs: Vec<(&str, &Expr)> = select.projection.iter().filter_map(output).collect();
    if grouped(select).is_empty() {
        // `DISTINCT` groups by every output. An aggregate without `GROUP BY` groups by none.
        let distinct = matches!(select.distinct, Some(Distinct::Distinct));
        let kept = outputs.iter().filter(|_| distinct);
        return kept.filter_map(|(_, expr)| plain(expr)).collect();
    }
    grouped(select)
        .iter()
        .filter_map(|expr| {
            let position = number(expr).and_then(|at| outputs.get((at as usize).checked_sub(1)?));
            let named = match expr {
                Expr::Identifier(ident) => outputs.iter().find(|(name, _)| *name == ident.value),
                _ => None,
            };
            plain(position.or(named).map_or(expr, |(_, expr)| expr))
        })
        .collect()
}
