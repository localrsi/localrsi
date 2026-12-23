//! Validates, resolves and rewrites a query in one pass (spec `04`, sections 2 and 3.5).
//!
//! Rules for this module:
//! * Patterns that let a node through name all its fields, and matches that decide name all
//!   variants, so a parser upgrade that adds syntax fails to compile (SQL-06). `..` appears only
//!   where the whole node is rejected or its output name is chosen. To upgrade `sqlparser`:
//!   raise the version, classify each node the compiler reports, rerun the matrix.
//! * [`Sealer::table`] is the only place that meets a base table, and it always emits a guard.
//!   When unsure whether a name is a CTE, it guards (VLT-15).
//! * Relations are renamed to `t1`, `t2`, ... and CTEs to `q1`, `q2`, .... No agent-chosen
//!   relation name reaches an engine, and queries that differ only in aliases share a memo key.
#![deny(
    clippy::wildcard_enum_match_arm,
    clippy::rest_pat_in_fully_bound_structs
)]

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use localrsi_types::error::{SqlGuardError, SqlRejection as R};
use sqlparser::ast::{
    CaseWhen, CastKind, CeilFloorKind, Cte, DateTimeField, Distinct, DuplicateTreatment, Expr,
    ExtractSyntax, Function, FunctionArg, FunctionArgExpr, FunctionArgumentList, FunctionArguments,
    GroupByExpr, Ident, Interval, Join, JoinConstraint, JoinOperator, LimitClause,
    NamedWindowDefinition, NamedWindowExpr, ObjectName, ObjectNamePart, Offset, OrderBy,
    OrderByExpr, OrderByKind, OrderByOptions, OrderBySort, Parens, Query, Select, SelectFlavor,
    SelectItem, SelectItemQualifiedWildcardKind, SetExpr, SetOperator, SetQuantifier, TableAlias,
    TableAliasColumnDef, TableFactor, TableWithJoins, TypedString, UnaryOperator, Value,
    ValueWithSpan, Values, WildcardAdditionalOptions, WindowFrame, WindowFrameBound, WindowSpec,
    WindowType, With,
};

use crate::{
    allow::{self, FunctionKind, OperatorKind},
    ast,
    fingerprint::{Facts, TokenKind},
    policy::{Column, Columns, Compiled, Origin, Reads, Side, reads},
    reject, reject_name,
    roles::{self, Role},
    scope::{self, Chain, Relation, Resolved, Scope, quote},
};
use localrsi_types::data::Selection;

/// Window functions that number or rank rows, and so can pick a winner (P2-H2).
const RANKING: [&str; 6] = [
    "row_number",
    "rank",
    "dense_rank",
    "ntile",
    "percent_rank",
    "cume_dist",
];

/// SQL-05.
const MAX_EXPR_DEPTH: u32 = 96;
const MAX_QUERY_DEPTH: u32 = 32;
const MAX_NODES: u32 = 20_000;

type Sealed<T> = Result<T, SqlGuardError>;
type Outer<'a> = Option<&'a Chain<'a>>;

struct CteEntry {
    /// Folded name the author used.
    name: String,
    /// Rendered as `q<id>`.
    id: usize,
    /// `None`: recursive, not yet defined, and without a declared column list.
    columns: Option<Columns>,
    /// Every base column its body reads, in any role. A reference brings them along, because
    /// they decide which rows it has.
    rows: Reads,
}

/// The column an operand is about, for fingerprints.
#[derive(Clone, Copy)]
enum Lead {
    Column(Option<Origin>),
    Other,
}

impl Lead {
    fn or(self, other: Self) -> Self {
        match self {
            Self::Column(_) => self,
            Self::Other => other,
        }
    }
}

pub(crate) struct Sealer<'p> {
    policy: &'p Compiled,
    side: Side,
    /// CTEs in scope. The last match wins. Leaving a query truncates the list (VLT-14).
    ctes: Vec<CteEntry>,
    relations: usize,
    cte_count: usize,
    nodes: u32,
    expr_depth: u32,
    query_depth: u32,
    in_predicate: bool,
    /// Depths of the roles of `RoleFacts`. Reset inside a subquery, whose own clauses decide.
    aggregate: u32,
    grouping: u32,
    ordering: u32,
    /// The operand of `IS NOT NULL` is a base column, unchanged (P2-C1).
    null_test: bool,
    /// The `WINDOW` clause of the select being walked, inherited parts written out.
    windows: Vec<(String, WindowSpec)>,
    pub(crate) facts: Facts,
}

impl<'p> Sealer<'p> {
    pub(crate) fn new(policy: &'p Compiled, side: Side) -> Self {
        Self {
            policy,
            side,
            ctes: Vec::new(),
            relations: 0,
            cte_count: 0,
            nodes: 0,
            expr_depth: 0,
            query_depth: 0,
            in_predicate: false,
            aggregate: 0,
            grouping: 0,
            ordering: 0,
            null_test: false,
            windows: Vec::new(),
            facts: Facts::default(),
        }
    }

    const fn role(&self) -> Role {
        Role {
            aggregate: self.aggregate > 0,
            grouping: self.grouping > 0,
            predicate: self.in_predicate && !self.null_test,
            ordering: self.ordering > 0,
        }
    }

    fn read(&mut self, reads: &[Origin]) {
        let role = self.role();
        self.facts.roles.read(reads, role);
    }

    /// Seals the outermost query and returns the row limit it is bound to (SQL-50).
    pub(crate) fn top(&mut self, query: &mut Query, max_rows: u32) -> Sealed<u32> {
        let columns = self.query(query, None)?;
        self.facts.roles.outputs(&columns);
        let (written, offset) = match query.limit_clause.take() {
            Some(LimitClause::LimitOffset {
                limit,
                offset,
                limit_by: _,
            }) => (limit, offset.map(|offset| offset.value)),
            Some(LimitClause::OffsetCommaLimit { .. }) => return Err(reject(R::QueryClause)),
            None => (None, None),
        };
        self.facts.has_limit = written.is_some();
        // Within `max_rows` the author's limit is exact. Otherwise one more row is fetched, to
        // learn whether the result was cut.
        let written = written.as_ref().and_then(limit_value);
        let row_limit = written
            .and_then(|limit| u32::try_from(limit).ok())
            .filter(|limit| *limit <= max_rows);
        let fetched = row_limit.map_or(u64::from(max_rows) + 1, u64::from);
        query.limit_clause = Some(ast::limit(Some(fetched), offset));
        Ok(row_limit.unwrap_or(max_rows))
    }

    fn node(&mut self) -> Sealed<()> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(reject(R::TooLong));
        }
        Ok(())
    }

    // --- queries ----------------------------------------------------------------------------

    fn subquery(&mut self, query: &mut Query, outer: Outer<'_>) -> Sealed<Columns> {
        self.facts.subqueries += 1;
        let in_predicate = std::mem::replace(&mut self.in_predicate, false);
        let depths = (
            std::mem::take(&mut self.aggregate),
            std::mem::take(&mut self.grouping),
            std::mem::take(&mut self.ordering),
            std::mem::take(&mut self.null_test),
        );
        let columns = self.query(query, outer)?;
        (self.aggregate, self.grouping, self.ordering, self.null_test) = depths;
        self.in_predicate = in_predicate;
        Ok(columns)
    }

    /// A scalar, `IN`, `EXISTS` or quantified subquery. What it reads is recorded as a role of its
    /// own: its value can depend on any row it reads (P2-H2).
    fn expr_subquery(&mut self, query: &mut Query, outer: Outer<'_>) -> Sealed<()> {
        self.facts.roles.open();
        self.subquery(query, outer)?;
        let reads = self.facts.roles.close();
        self.facts.roles.subquery(&reads);
        Ok(())
    }

    fn query(&mut self, query: &mut Query, outer: Outer<'_>) -> Sealed<Columns> {
        let Query {
            with,
            body,
            order_by,
            limit_clause,
            fetch,
            locks,
            for_clause,
            settings,
            format_clause,
            pipe_operators,
        } = query;
        self.query_depth += 1;
        if self.query_depth > MAX_QUERY_DEPTH {
            return Err(reject(R::Depth));
        }
        if !locks.is_empty() {
            return Err(reject(R::Lock));
        }
        if fetch.is_some()
            || for_clause.is_some()
            || settings.is_some()
            || format_clause.is_some()
            || !pipe_operators.is_empty()
        {
            return Err(reject(R::QueryClause));
        }
        let visible_ctes = self.ctes.len();
        if let Some(with) = with {
            self.with(with, outer)?;
        }
        let columns = if let SetExpr::Select(select) = body.as_mut() {
            self.select(select, order_by.as_mut(), outer)?
        } else {
            let columns = self.set_expr(body, outer)?;
            if let Some(order_by) = order_by {
                self.order_by(order_by, &columns, outer)?;
            }
            columns
        };
        if let Some(clause) = limit_clause {
            if check_limit(clause)? {
                *limit_clause = None;
            } else {
                self.facts.roles.select(Selection::Limit);
            }
        }
        self.ctes.truncate(visible_ctes);
        self.query_depth -= 1;
        Ok(columns)
    }

    /// VLT-10 and VLT-11.
    fn with(&mut self, with: &mut With, outer: Outer<'_>) -> Sealed<()> {
        let With {
            with_token: _,
            recursive,
            cte_tables,
        } = with;
        let first = self.ctes.len();
        if *recursive {
            for cte in cte_tables.iter_mut() {
                let entry = self.cte_entry(cte, first)?;
                self.ctes.push(entry);
            }
        }
        for (position, cte) in cte_tables.iter_mut().enumerate() {
            let entry = if *recursive {
                None
            } else {
                Some(self.cte_entry(cte, first)?)
            };
            let Cte {
                alias:
                    TableAlias {
                        explicit: _,
                        name,
                        columns: declared,
                        at: _,
                    },
                query,
                from,
                materialized,
                closing_paren_token: _,
            } = cte;
            if from.is_some() {
                return Err(reject(R::QueryClause));
            }
            // A planner hint. Results are the same, and guards carry their own fence.
            *materialized = None;
            // Without `RECURSIVE` the body cannot see its own name, because it is pushed later.
            self.facts.roles.open();
            let columns = self.subquery(query, outer)?;
            let rows = self.facts.roles.close();
            let columns = self.rename_columns(columns, declared)?;
            let id = match entry {
                Some(mut entry) => {
                    entry.columns = Some(columns);
                    entry.rows = rows;
                    let id = entry.id;
                    self.ctes.push(entry);
                    id
                }
                None => {
                    let entry = &mut self.ctes[first + position];
                    entry.columns = Some(columns);
                    entry.rows = rows;
                    entry.id
                }
            };
            *name = ast::ident(cte_name(id));
        }
        Ok(())
    }

    fn cte_entry(&mut self, cte: &Cte, first: usize) -> Sealed<CteEntry> {
        let TableAlias {
            explicit: _,
            name,
            columns,
            at,
        } = &cte.alias;
        if at.is_some() {
            return Err(reject(R::TableClause));
        }
        let folded = scope::fold(name)?.into_owned();
        if self.ctes[first..].iter().any(|entry| entry.name == folded) {
            return Err(reject_name(R::DuplicateAlias, name));
        }
        let declared = columns
            .iter()
            .map(|column| {
                Ok(Column {
                    name: scope::fold(&column.name)?.into(),
                    origin: None,
                    reads: reads([]),
                })
            })
            .collect::<Sealed<Vec<_>>>()?;
        self.cte_count += 1;
        Ok(CteEntry {
            name: folded,
            id: self.cte_count,
            columns: (!declared.is_empty()).then(|| declared.into()),
            rows: reads([]),
        })
    }

    fn set_expr(&mut self, body: &mut SetExpr, outer: Outer<'_>) -> Sealed<Columns> {
        match body {
            SetExpr::Select(select) => self.select(select, None, outer),
            SetExpr::Query(query) => self.query(query, outer),
            SetExpr::SetOperation {
                left,
                op,
                set_quantifier,
                right,
            } => {
                match set_quantifier {
                    SetQuantifier::All | SetQuantifier::None => {}
                    SetQuantifier::Distinct => *set_quantifier = SetQuantifier::None,
                    SetQuantifier::ByName
                    | SetQuantifier::AllByName
                    | SetQuantifier::DistinctByName => return Err(reject(R::ByName)),
                }
                let name = match op {
                    SetOperator::Union => "union",
                    SetOperator::Except => "except",
                    SetOperator::Intersect => "intersect",
                    SetOperator::Minus => return Err(reject(R::QueryClause)),
                };
                self.facts.token(TokenKind::Clause, name);
                self.expr_depth += 1;
                if self.expr_depth > MAX_EXPR_DEPTH {
                    return Err(reject(R::Depth));
                }
                let distinct = *set_quantifier != SetQuantifier::All;
                let removes = !matches!(op, SetOperator::Union);
                let columns = self.set_expr(left, outer)?;
                let other = self.set_expr(right, outer)?;
                self.expr_depth -= 1;
                // Equal rows become one, or rows go because an equal one exists. Either way the
                // values of every column decide which rows are left (P2-H2).
                let values = columns.iter().chain(other.iter());
                let values = reads(values.flat_map(|column| column.reads.iter().copied()));
                let role = Role {
                    grouping: distinct,
                    predicate: removes,
                    ..Role::default()
                };
                self.facts.roles.read(&values, role);
                Ok(roles::merge(&columns, &other))
            }
            SetExpr::Values(values) => self.values(values, outer),
            SetExpr::Insert(_) | SetExpr::Update(_) | SetExpr::Delete(_) | SetExpr::Merge(_) => {
                Err(reject(R::DataModifying))
            }
            SetExpr::Table(_) => Err(reject(R::TableCommand)),
        }
    }

    fn values(&mut self, values: &mut Values, outer: Outer<'_>) -> Sealed<Columns> {
        let Values {
            explicit_row,
            value_keyword,
            rows,
        } = values;
        if *explicit_row || *value_keyword {
            return Err(reject(R::QueryClause));
        }
        let mut width = 0;
        for row in rows {
            let Parens {
                opening_token: _,
                content,
                closing_token: _,
            } = row;
            width = content.len();
            for expr in content {
                self.expr(expr, outer)?;
            }
        }
        Ok((1..=width)
            .map(|n| Column {
                name: format!("column{n}").into(),
                origin: None,
                reads: reads([]),
            })
            .collect())
    }

    fn select(
        &mut self,
        select: &mut Select,
        order_by: Option<&mut OrderBy>,
        outer: Outer<'_>,
    ) -> Sealed<Columns> {
        let Select {
            select_token: _,
            optimizer_hints,
            distinct,
            select_modifiers,
            top,
            top_before_distinct,
            projection,
            exclude,
            into,
            from,
            lateral_views,
            prewhere,
            selection,
            connect_by,
            group_by,
            cluster_by,
            distribute_by,
            sort_by,
            having,
            named_window,
            qualify,
            // Order of two clauses. `QUALIFY` is refused below, and `WINDOW` is written out.
            window_before_qualify,
            value_table_mode,
            flavor,
        } = select;
        if into.is_some() {
            return Err(reject(R::SelectInto));
        }
        let standard = match flavor {
            SelectFlavor::Standard => true,
            SelectFlavor::FromFirst | SelectFlavor::FromFirstNoSelect => false,
        };
        if !standard
            || !optimizer_hints.is_empty()
            || select_modifiers.is_some()
            || top.is_some()
            || *top_before_distinct
            || projection.is_empty()
            || exclude.is_some()
            || !lateral_views.is_empty()
            || prewhere.is_some()
            || !connect_by.is_empty()
            || !cluster_by.is_empty()
            || !distribute_by.is_empty()
            || !sort_by.is_empty()
            || qualify.is_some()
            || value_table_mode.is_some()
        {
            return Err(reject(R::SelectClause));
        }

        let mut scope = Scope::default();
        for item in from {
            self.table_with_joins(item, &mut scope, outer)?;
        }
        let chain = Chain {
            scope: &scope,
            outer,
        };
        let inner = Some(&chain);

        // Written out where they are used, so what a window reads belongs to the output or the
        // filter that uses it (P2-C1).
        let outer_windows = std::mem::take(&mut self.windows);
        for definition in named_window.drain(..) {
            self.define_window(definition, inner)?;
        }
        *window_before_qualify = false;
        let (columns, spans) = self.projection(projection, &chain)?;
        match distinct {
            Some(Distinct::All) => *distinct = None,
            Some(Distinct::Distinct) => {
                self.facts.token(TokenKind::Clause, "distinct");
                let values = columns.iter();
                let values = reads(values.flat_map(|column| column.reads.iter().copied()));
                let role = Role {
                    grouping: true,
                    ..Role::default()
                };
                self.facts.roles.read(&values, role);
            }
            Some(Distinct::On(exprs)) => {
                self.facts.token(TokenKind::Clause, "distinct on");
                // Keeps one row of each group, by an order that the data decides (P2-H2).
                self.facts.roles.select(Selection::DistinctOn);
                self.grouping += 1;
                for expr in exprs {
                    self.expr(expr, inner)?;
                }
                self.grouping -= 1;
            }
            None => {}
        }
        if let Some(selection) = selection {
            self.predicate(selection, inner)?;
        }
        match group_by {
            GroupByExpr::Expressions(exprs, modifiers) if modifiers.is_empty() => {
                for expr in exprs {
                    self.group_item(expr, &columns, &spans, inner)?;
                }
            }
            GroupByExpr::Expressions(_, _) | GroupByExpr::All(_) => {
                return Err(reject(R::SelectClause));
            }
        }
        if let Some(having) = having {
            self.predicate(having, inner)?;
        }
        if let Some(order_by) = order_by {
            self.order_by(order_by, &columns, inner)?;
        }
        self.windows = outer_windows;
        Ok(columns)
    }

    /// Checks one definition of a `WINDOW` clause and keeps it for [`Self::function`]. It is
    /// walked here too, because the select may never use it.
    fn define_window(
        &mut self,
        NamedWindowDefinition(name, definition): NamedWindowDefinition,
        chain: Outer<'_>,
    ) -> Sealed<()> {
        let folded = scope::fold(&name)?.into_owned();
        if self.windows.iter().any(|(known, _)| *known == folded) {
            return Err(reject_name(R::DuplicateAlias, &name));
        }
        let spec = match definition {
            NamedWindowExpr::NamedWindow(other) => self.named_window(&other)?,
            NamedWindowExpr::WindowSpec(spec) => self.inherit(spec)?,
        };
        self.window(&mut spec.clone(), chain)?;
        self.windows.push((folded, spec));
        Ok(())
    }

    /// An earlier definition of this select, as the author wrote it.
    fn named_window(&self, name: &Ident) -> Sealed<WindowSpec> {
        let folded = scope::fold(name)?;
        self.windows
            .iter()
            .find(|(known, _)| **known == *folded)
            .map(|(_, spec)| spec.clone())
            .ok_or_else(|| reject_name(R::SelectClause, name))
    }

    /// `(w ORDER BY y)` with the parts of `w` written out. As in PostgreSQL, the base keeps its
    /// partitions, an order comes from one of the two, and a base with a frame cannot be extended.
    fn inherit(&self, mut spec: WindowSpec) -> Sealed<WindowSpec> {
        let Some(name) = spec.window_name.take() else {
            return Ok(spec);
        };
        let base = self.named_window(&name)?;
        if !spec.partition_by.is_empty()
            || base.window_frame.is_some()
            || !(base.order_by.is_empty() || spec.order_by.is_empty())
        {
            return Err(reject_name(R::SelectClause, &name));
        }
        spec.partition_by = base.partition_by;
        if spec.order_by.is_empty() {
            spec.order_by = base.order_by;
        }
        Ok(spec)
    }

    /// Expands wildcards (SQL-33), names every output, and returns the outputs with the range of
    /// fingerprint tokens each one produced.
    fn projection(
        &mut self,
        projection: &mut Vec<SelectItem>,
        chain: &Chain<'_>,
    ) -> Sealed<(Columns, Vec<std::ops::Range<usize>>)> {
        let mut items = Vec::with_capacity(projection.len());
        let mut columns: Vec<Column> = Vec::with_capacity(projection.len());
        let mut spans = Vec::with_capacity(projection.len());
        // Output names so far, and the last number given to each generated name.
        let mut names: HashSet<Arc<str>> = HashSet::new();
        let mut numbers: HashMap<String, u32> = HashMap::new();
        for item in projection.drain(..) {
            self.node()?;
            let start = self.facts.token_count();
            let (mut expr, alias) = match item {
                SelectItem::UnnamedExpr(expr) => (expr, None),
                SelectItem::ExprWithAlias { expr, alias } => (expr, Some(alias)),
                SelectItem::ExprWithAliases { .. } => return Err(reject(R::SelectClause)),
                SelectItem::Wildcard(options) => {
                    check_wildcard(&options)?;
                    let relations = &chain.scope.relations;
                    if relations.is_empty() {
                        return Err(reject_name(R::UnknownColumn, "*"));
                    }
                    let mut merged_done: Vec<&str> = Vec::new();
                    for relation in relations {
                        for column in relation.columns.iter() {
                            let merged = chain.scope.merged.contains(&column.name);
                            if merged {
                                // `USING` shows a merged column once.
                                if merged_done.contains(&&*column.name) {
                                    continue;
                                }
                                merged_done.push(&column.name);
                            }
                            let relation = (!merged).then_some(relation);
                            self.read(&column.reads);
                            items.push(self.expanded(relation, column)?);
                            names.insert(Arc::clone(&column.name));
                            columns.push(column.clone());
                            let end = self.facts.token_count();
                            spans.push(end - 1..end);
                        }
                    }
                    continue;
                }
                SelectItem::QualifiedWildcard(kind, options) => {
                    check_wildcard(&options)?;
                    let relation = wildcard_relation(&kind, chain)?;
                    for column in relation.columns.iter() {
                        self.read(&column.reads);
                        items.push(self.expanded(Some(relation), column)?);
                        names.insert(Arc::clone(&column.name));
                        columns.push(column.clone());
                        let end = self.facts.token_count();
                        spans.push(end - 1..end);
                    }
                    continue;
                }
            };
            self.facts.roles.open();
            let lead = self.expr(&mut expr, Some(chain))?;
            let item_reads = self.facts.roles.close();
            let plain = plain_name(&expr);
            let origin = match (plain, lead) {
                (Some(_), Lead::Column(origin)) => origin,
                (Some(_), Lead::Other) | (None, _) => None,
            };
            let (name, item) = match (alias, plain) {
                (None, Some(name)) => (Arc::from(name), SelectItem::UnnamedExpr(expr)),
                (Some(mut alias), plain) => {
                    quote(&mut alias)?;
                    let name = Arc::from(alias.value.as_str());
                    if plain == Some(alias.value.as_str()) {
                        (name, SelectItem::UnnamedExpr(expr))
                    } else {
                        self.facts.alias(&alias.value);
                        (name, SelectItem::ExprWithAlias { expr, alias })
                    }
                }
                (None, None) => {
                    // Engines disagree on the name of an unnamed expression. A fixed name lets
                    // outer queries refer to it and keeps relation aliases out of results.
                    let base = generated_name(&expr);
                    let next = numbers.entry(base.to_owned()).or_insert(1u32);
                    let mut name = base.to_owned();
                    while names.contains(name.as_str()) {
                        *next += 1;
                        name = format!("{base}_{next}");
                    }
                    self.facts.alias(&name);
                    let alias = ast::ident(name.as_str());
                    (Arc::from(name), SelectItem::ExprWithAlias { expr, alias })
                }
            };
            items.push(item);
            names.insert(Arc::clone(&name));
            columns.push(Column {
                name,
                origin,
                reads: item_reads,
            });
            spans.push(start..self.facts.token_count());
        }
        *projection = items;
        Ok((columns.into(), spans))
    }

    fn expanded(&mut self, relation: Option<&Relation>, column: &Column) -> Sealed<SelectItem> {
        self.node()?;
        self.facts.column(self.policy, column.origin);
        Ok(SelectItem::UnnamedExpr(match relation {
            Some(relation) => ast::column(&relation.alias(), &column.name),
            None => Expr::Identifier(ast::ident(&*column.name)),
        }))
    }

    fn predicate(&mut self, expr: &mut Expr, chain: Outer<'_>) -> Sealed<()> {
        let before = std::mem::replace(&mut self.in_predicate, true);
        self.expr(expr, chain)?;
        self.in_predicate = before;
        Ok(())
    }

    /// PostgreSQL looks for an input column of this query first, then for an output name.
    fn group_item(
        &mut self,
        expr: &mut Expr,
        columns: &Columns,
        spans: &[std::ops::Range<usize>],
        chain: Outer<'_>,
    ) -> Sealed<()> {
        if let Expr::GroupingSets(sets) | Expr::Cube(sets) | Expr::Rollup(sets) = expr {
            self.node()?;
            self.facts.token(TokenKind::Clause, "grouping sets");
            for item in sets.iter_mut().flatten() {
                self.group_item(item, columns, spans, chain)?;
            }
            return Ok(());
        }
        let output = if let Expr::Identifier(ident) = &*expr {
            let name = scope::fold(ident)?;
            let here = chain.map(|chain| Chain {
                scope: chain.scope,
                outer: None,
            });
            match scope::resolve_bare(here.as_ref(), &name, ident) {
                Ok(_) => None,
                Err(_) => columns.iter().position(|column| *column.name == *name),
            }
        } else {
            // `GROUP BY 1`
            limit_value(expr).and_then(|position| usize::try_from(position).ok()?.checked_sub(1))
        };
        let start = self.facts.token_count();
        self.grouping += 1;
        if let Some(column) = output.and_then(|position| columns.get(position)) {
            let reads = Arc::clone(&column.reads);
            self.read(&reads);
        }
        match (output, &mut *expr) {
            (Some(_), Expr::Identifier(ident)) => quote(ident)?,
            (_, expr) => {
                self.expr(expr, chain)?;
            }
        }
        self.grouping -= 1;
        let span = output
            .and_then(|position| spans.get(position).cloned())
            .unwrap_or(start..self.facts.token_count());
        self.facts.grouping(span);
        Ok(())
    }

    /// An output name is recognized only as a whole item. Inside an expression PostgreSQL
    /// resolves names against the input, so `ORDER BY o || ''` may be a whole row.
    fn order_by(
        &mut self,
        order_by: &mut OrderBy,
        columns: &Columns,
        chain: Outer<'_>,
    ) -> Sealed<()> {
        let OrderBy { kind, interpolate } = order_by;
        let items = match kind {
            OrderByKind::Expressions(items) if interpolate.is_none() => items,
            OrderByKind::Expressions(_) | OrderByKind::All(_) => {
                return Err(reject(R::QueryClause));
            }
        };
        // Without a `LIMIT`, which claims may not have, the order of the outermost result is
        // presentation. Anywhere else it can choose rows (P2-H2).
        let nested = self.query_depth > 1;
        if nested && !items.is_empty() {
            self.facts.roles.select(Selection::OrderBy);
        }
        for item in items {
            if let Expr::Identifier(ident) = &mut item.expr {
                let name = scope::fold(ident)?;
                if let Some(column) = columns.iter().find(|column| *column.name == *name) {
                    quote(ident)?;
                    order_options(item)?;
                    self.facts.token(TokenKind::Clause, "order by output");
                    let reads = Arc::clone(&column.reads);
                    self.ordering += 1;
                    self.read(&reads);
                    self.ordering -= 1;
                    continue;
                }
            }
            if limit_value(&item.expr).is_none() {
                self.facts.roles.select(Selection::OrderBy);
            }
            self.order_item(item, chain)?;
        }
        Ok(())
    }

    fn order_item(&mut self, item: &mut OrderByExpr, chain: Outer<'_>) -> Sealed<()> {
        order_options(item)?;
        self.facts.token(TokenKind::Clause, "order by");
        self.ordering += 1;
        self.expr(&mut item.expr, chain)?;
        self.ordering -= 1;
        Ok(())
    }

    // --- relations --------------------------------------------------------------------------

    fn table_with_joins(
        &mut self,
        item: &mut TableWithJoins,
        scope: &mut Scope,
        outer: Outer<'_>,
    ) -> Sealed<()> {
        let TableWithJoins { relation, joins } = item;
        let left = scope.relations.len();
        self.table_factor(relation, scope, outer)?;
        for join in joins {
            let Join {
                relation,
                global,
                join_operator,
            } = join;
            if *global {
                return Err(reject(R::JoinKind));
            }
            let right = scope.relations.len();
            self.table_factor(relation, scope, outer)?;
            self.join(join_operator, scope, left, right, outer)?;
        }
        Ok(())
    }

    /// SQL-23. `left` and `right` are the first relations of the two operands.
    fn join(
        &mut self,
        operator: &mut JoinOperator,
        scope: &mut Scope,
        left: usize,
        right: usize,
        outer: Outer<'_>,
    ) -> Sealed<()> {
        type Kind = fn(JoinConstraint) -> JoinOperator;
        let taken = std::mem::replace(operator, JoinOperator::CrossApply);
        let (kind, name, mut constraint): (Kind, _, _) = match taken {
            JoinOperator::Join(c) | JoinOperator::Inner(c) => {
                (JoinOperator::Inner, "inner join", c)
            }
            JoinOperator::Left(c) | JoinOperator::LeftOuter(c) => {
                (JoinOperator::LeftOuter, "left join", c)
            }
            JoinOperator::Right(c) | JoinOperator::RightOuter(c) => {
                (JoinOperator::RightOuter, "right join", c)
            }
            JoinOperator::FullOuter(c) => (JoinOperator::FullOuter, "full join", c),
            JoinOperator::CrossJoin(c @ JoinConstraint::None) => {
                (JoinOperator::CrossJoin, "cross join", c)
            }
            JoinOperator::CrossJoin(_)
            | JoinOperator::Semi(_)
            | JoinOperator::LeftSemi(_)
            | JoinOperator::RightSemi(_)
            | JoinOperator::Anti(_)
            | JoinOperator::LeftAnti(_)
            | JoinOperator::RightAnti(_)
            | JoinOperator::CrossApply
            | JoinOperator::OuterApply
            | JoinOperator::AsOf { .. }
            | JoinOperator::StraightJoin(_)
            | JoinOperator::ArrayJoin
            | JoinOperator::LeftArrayJoin
            | JoinOperator::InnerArrayJoin => return Err(reject(R::JoinKind)),
        };
        self.facts.token(TokenKind::Clause, name);
        match &mut constraint {
            JoinConstraint::On(condition) => {
                let chain = Chain { scope, outer };
                self.predicate(condition, Some(&chain))?;
            }
            JoinConstraint::Using(names) => {
                for name in names {
                    self.using(name, scope, left, right)?;
                }
            }
            JoinConstraint::Natural => return Err(reject(R::NaturalJoin)),
            JoinConstraint::None => {}
        }
        *operator = kind(constraint);
        Ok(())
    }

    fn using(
        &mut self,
        name: &mut ObjectName,
        scope: &mut Scope,
        left: usize,
        right: usize,
    ) -> Sealed<()> {
        let unknown = reject_name(R::UnknownColumn, &*name);
        let ObjectName(parts) = name;
        let [ObjectNamePart::Identifier(ident)] = parts.as_mut_slice() else {
            return Err(unknown);
        };
        quote(ident)?;
        let find = |relations: &[Relation]| {
            relations
                .iter()
                .flat_map(|relation| relation.columns.iter())
                .find(|column| *column.name == *ident.value)
                .cloned()
        };
        let (Some(column), Some(other)) = (
            find(&scope.relations[left..right]),
            find(&scope.relations[right..]),
        ) else {
            return Err(unknown);
        };
        self.facts.roles.read(
            &reads(column.reads.iter().chain(other.reads.iter()).copied()),
            Role {
                predicate: true,
                ..self.role()
            },
        );
        self.facts.column(self.policy, column.origin);
        self.facts.atom(self.policy, column.origin, "=");
        if !scope.merged.contains(&column.name) {
            scope.merged.push(column.name);
        }
        Ok(())
    }

    fn table_factor(
        &mut self,
        factor: &mut TableFactor,
        scope: &mut Scope,
        outer: Outer<'_>,
    ) -> Sealed<()> {
        self.node()?;
        match factor {
            TableFactor::Table {
                name,
                alias,
                args,
                with_hints,
                version,
                with_ordinality,
                partitions,
                json_path,
                sample,
                index_hints,
            } => {
                if args.is_some() || *with_ordinality {
                    return Err(reject_name(R::TableFunction, name));
                }
                if sample.is_some() {
                    return Err(reject(R::TableSample));
                }
                if version.is_some()
                    || json_path.is_some()
                    || !with_hints.is_empty()
                    || !partitions.is_empty()
                    || !index_hints.is_empty()
                {
                    return Err(reject(R::TableClause));
                }
                let sealed = self.table(name, alias.take(), scope)?;
                *factor = sealed;
                Ok(())
            }
            TableFactor::Derived {
                lateral,
                subquery,
                alias,
                sample,
            } => {
                if sample.is_some() {
                    return Err(reject(R::TableSample));
                }
                let Some(alias) = alias else {
                    return Err(reject(R::DerivedNeedsAlias));
                };
                let chain = Chain { scope, outer };
                let columns =
                    self.subquery(subquery, if *lateral { Some(&chain) } else { outer })?;
                self.enter(alias, columns, scope)
            }
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                if let Some(alias) = alias {
                    return Err(reject_name(R::NestedAlias, &alias.name));
                }
                self.table_with_joins(table_with_joins, scope, outer)
            }
            TableFactor::TableFunction { .. }
            | TableFactor::Function { .. }
            | TableFactor::UNNEST { .. } => Err(reject(R::TableFunction)),
            TableFactor::JsonTable { .. }
            | TableFactor::OpenJsonTable { .. }
            | TableFactor::Pivot { .. }
            | TableFactor::Unpivot { .. }
            | TableFactor::UnpivotExpr { .. }
            | TableFactor::MatchRecognize { .. }
            | TableFactor::XmlTable { .. }
            | TableFactor::SemanticView { .. } => Err(reject(R::TableClause)),
        }
    }

    /// The only function that meets the name of a base table. Its result is a guard or a
    /// reference to a CTE, which was confined where it was defined.
    fn table(
        &mut self,
        name: &ObjectName,
        alias: Option<TableAlias>,
        scope: &mut Scope,
    ) -> Sealed<TableFactor> {
        let ObjectName(parts) = name;
        let mut idents = Vec::with_capacity(2);
        for part in parts {
            match part {
                ObjectNamePart::Identifier(ident) => idents.push(scope::fold(ident)?),
                ObjectNamePart::Function(_) => return Err(reject_name(R::TableFunction, name)),
            }
        }
        let (schema, table) = match idents.as_slice() {
            [table] => (None, &**table),
            // A qualified name never refers to a CTE (VLT-12).
            [schema, table] => (Some(&**schema), &**table),
            _ => return Err(reject_name(R::ForbiddenSchema, name)),
        };
        let mut alias = alias.unwrap_or_else(|| ast::table_alias(table));
        let cte = schema.is_none().then(|| {
            let mut newest_first = self.ctes.iter().rev();
            newest_first.find(|entry| entry.name == table)
        });
        if let Some(entry) = cte.flatten() {
            let Some(columns) = &entry.columns else {
                return Err(reject_name(R::RecursiveCteNeedsColumns, name));
            };
            let (cte, columns) = (cte_name(entry.id), Arc::clone(columns));
            let rows = Arc::clone(&entry.rows);
            self.facts.roles.touch(&rows);
            self.enter(&mut alias, columns, scope)?;
            return Ok(TableFactor::Table {
                name: ast::object(&[&cte]),
                alias: Some(alias),
                args: None,
                with_hints: Vec::new(),
                version: None,
                with_ordinality: false,
                partitions: Vec::new(),
                json_path: None,
                sample: None,
                index_hints: Vec::new(),
            });
        }
        let table = self
            .policy
            .lookup(schema, table)
            .map_err(|code| reject_name(code, name))?;
        let columns = Arc::clone(&self.policy.tables[table].columns);
        self.enter(&mut alias, columns, scope)?;
        self.facts.table(self.policy, table, self.relations);
        let mut guard = self.policy.guard(table, self.side);
        if let TableFactor::Derived {
            lateral: _,
            subquery: _,
            alias: slot,
            sample: _,
        } = &mut guard
        {
            *slot = Some(alias);
        }
        Ok(guard)
    }

    /// Adds a relation to the scope and gives it its unique alias.
    fn enter(&mut self, alias: &mut TableAlias, columns: Columns, scope: &mut Scope) -> Sealed<()> {
        let TableAlias {
            explicit,
            name,
            columns: renamed,
            at,
        } = alias;
        if at.is_some() {
            return Err(reject(R::TableClause));
        }
        let author_name = scope::fold(name)?;
        if scope
            .relations
            .iter()
            .any(|relation| *relation.name == *author_name)
        {
            return Err(reject_name(R::DuplicateAlias, name));
        }
        let author_name = Arc::from(author_name);
        let columns = self.rename_columns(columns, renamed)?;
        self.relations += 1;
        let relation = Relation {
            name: author_name,
            id: self.relations,
            columns,
        };
        *explicit = true;
        *name = ast::ident(relation.alias());
        scope.relations.push(relation);
        Ok(())
    }

    /// `AS t(a, b)` renames the first columns and keeps the rest. The sealed text lists them
    /// all, because DataFusion refuses a partial list.
    fn rename_columns(
        &mut self,
        columns: Columns,
        names: &mut Vec<TableAliasColumnDef>,
    ) -> Sealed<Columns> {
        if names.is_empty() {
            return Ok(columns);
        }
        if names.len() > columns.len() {
            return Err(reject(R::TooManyAliasColumns));
        }
        let mut renamed = columns.to_vec();
        for (column, TableAliasColumnDef { name, data_type }) in
            renamed.iter_mut().zip(names.iter_mut())
        {
            if data_type.is_some() {
                return Err(reject(R::TableClause));
            }
            quote(name)?;
            if *column.name != *name.value {
                self.facts.alias(&name.value);
                column.name = Arc::from(name.value.as_str());
            }
        }
        for column in &renamed[names.len()..] {
            names.push(TableAliasColumnDef {
                name: ast::ident(&*column.name),
                data_type: None,
            });
        }
        Ok(renamed.into())
    }

    // --- expressions ------------------------------------------------------------------------

    fn exprs<'e>(
        &mut self,
        exprs: impl IntoIterator<Item = &'e mut Expr>,
        chain: Outer<'_>,
    ) -> Sealed<Lead> {
        let mut lead = Lead::Other;
        for expr in exprs {
            lead = lead.or(self.expr(expr, chain)?);
        }
        Ok(lead)
    }

    /// Records a comparison if the expression filters rows.
    fn atom(&mut self, lead: Lead, op: &str) {
        self.facts.token(TokenKind::Operator, op);
        if self.in_predicate {
            let origin = match lead {
                Lead::Column(origin) => origin,
                Lead::Other => None,
            };
            self.facts.atom(self.policy, origin, op);
        }
    }

    fn expr(&mut self, expr: &mut Expr, chain: Outer<'_>) -> Sealed<Lead> {
        self.node()?;
        self.expr_depth += 1;
        if self.expr_depth > MAX_EXPR_DEPTH {
            return Err(reject(R::Depth));
        }
        let lead = self.expr_node(expr, chain)?;
        self.expr_depth -= 1;
        Ok(lead)
    }

    /// SQL-44.
    fn expr_node(&mut self, expr: &mut Expr, chain: Outer<'_>) -> Sealed<Lead> {
        match expr {
            Expr::Identifier(ident) => {
                let name = scope::fold(ident)?.into_owned();
                let (relation, origin, reads) = match scope::resolve_bare(chain, &name, ident)? {
                    Resolved::Column(relation, column) => {
                        (Some(relation), column.origin, Arc::clone(&column.reads))
                    }
                    Resolved::Shared(origin, reads) => (None, origin, reads),
                };
                *expr = match relation {
                    Some(relation) => ast::column(&relation.alias(), &name),
                    None => Expr::Identifier(ast::ident(name)),
                };
                self.read(&reads);
                self.facts.column(self.policy, origin);
                Ok(Lead::Column(origin))
            }
            Expr::CompoundIdentifier(parts) => {
                let origin = {
                    let written = || written_path(parts);
                    let [relation, column] = parts.as_slice() else {
                        return Err(reject_name(R::UnknownColumn, written()));
                    };
                    let (relation, column) = (scope::fold(relation)?, scope::fold(column)?);
                    let (relation, found) = scope::resolve_qualified(chain, &relation, &column)
                        .map_err(|code| reject_name(code, written()))?;
                    let resolved = (relation.alias(), found.origin, Arc::clone(&found.reads));
                    let column = ast::ident(&*found.name);
                    *parts = vec![ast::ident(resolved.0), column];
                    (resolved.1, resolved.2)
                };
                let (origin, reads) = origin;
                self.read(&reads);
                self.facts.column(self.policy, origin);
                Ok(Lead::Column(origin))
            }
            Expr::CompoundFieldAccess { .. } | Expr::QualifiedWildcard(_, _) => {
                Err(reject(R::WholeRow))
            }
            Expr::IsTrue(inner)
            | Expr::IsNotTrue(inner)
            | Expr::IsFalse(inner)
            | Expr::IsNotFalse(inner)
            | Expr::IsUnknown(inner)
            | Expr::IsNotUnknown(inner) => {
                let lead = self.expr(inner, chain)?;
                self.atom(lead, "is");
                Ok(lead)
            }
            Expr::IsNull(inner) => {
                let lead = self.expr(inner, chain)?;
                self.atom(lead, "is");
                Ok(lead)
            }
            // Leaves out rows without a value, and reads no value. Only a base column can say so:
            // whether a derived column is null may depend on anything (P2-C1).
            Expr::IsNotNull(inner) => {
                let missing = is_source(inner, chain);
                let before = std::mem::replace(&mut self.null_test, missing);
                let lead = self.expr(inner, chain);
                self.null_test = before;
                let lead = lead?;
                self.atom(lead, "is");
                Ok(lead)
            }
            Expr::IsDistinctFrom(left, right) | Expr::IsNotDistinctFrom(left, right) => {
                let lead = self.exprs([left.as_mut(), right.as_mut()], chain)?;
                self.atom(lead, "is distinct");
                Ok(lead)
            }
            Expr::InList {
                expr,
                list,
                negated: _,
            } => {
                let lead = self.expr(expr, chain)?;
                self.exprs(list, chain)?;
                self.atom(lead, "in");
                Ok(lead)
            }
            Expr::InSubquery {
                expr,
                subquery,
                negated: _,
            } => {
                let lead = self.expr(expr, chain)?;
                self.expr_subquery(subquery, chain)?;
                self.atom(lead, "in query");
                Ok(lead)
            }
            Expr::Between {
                expr,
                negated: _,
                low,
                high,
            } => {
                let lead = self.expr(expr, chain)?;
                self.exprs([low.as_mut(), high.as_mut()], chain)?;
                self.atom(lead, "between");
                Ok(lead)
            }
            Expr::BinaryOp { left, op, right } => {
                let (kind, name) = allow::operator(op)?;
                let left = self.expr(left, chain)?;
                let right = self.expr(right, chain)?;
                match kind {
                    OperatorKind::Logic => {
                        self.facts.token(TokenKind::Operator, name);
                        Ok(Lead::Other)
                    }
                    OperatorKind::Arithmetic => {
                        self.facts.token(TokenKind::Operator, name);
                        Ok(left.or(right))
                    }
                    OperatorKind::Comparison => {
                        // `5 < a` and `a > 5` have the same shape.
                        match left {
                            Lead::Column(_) => self.atom(left, name),
                            Lead::Other => self.atom(right, allow::flip(name)),
                        }
                        Ok(left.or(right))
                    }
                }
            }
            Expr::Like {
                negated: _,
                any,
                expr,
                pattern,
                escape_char,
            }
            | Expr::ILike {
                negated: _,
                any,
                expr,
                pattern,
                escape_char,
            } => {
                if *any {
                    return Err(reject(R::ExprKind));
                }
                let lead = self.expr(expr, chain)?;
                self.expr(pattern, chain)?;
                if let Some(escape) = escape_char {
                    self.expr(escape, chain)?;
                }
                self.atom(lead, "like");
                Ok(lead)
            }
            Expr::AnyOp {
                left,
                compare_op,
                right,
                is_some,
            } => {
                *is_some = false;
                self.quantified(left, compare_op, right, chain)
            }
            Expr::AllOp {
                left,
                compare_op,
                right,
            } => self.quantified(left, compare_op, right, chain),
            Expr::UnaryOp { op, expr } => {
                let name = match op {
                    UnaryOperator::Plus => "+",
                    UnaryOperator::Minus => "-",
                    UnaryOperator::Not => "not",
                    UnaryOperator::AtDashAt
                    | UnaryOperator::BangNot
                    | UnaryOperator::BitwiseNot
                    | UnaryOperator::DoubleAt
                    | UnaryOperator::Hash
                    | UnaryOperator::PGAbs
                    | UnaryOperator::PGCubeRoot
                    | UnaryOperator::PGPostfixFactorial
                    | UnaryOperator::PGPrefixFactorial
                    | UnaryOperator::PGSquareRoot
                    | UnaryOperator::QuestionDash
                    | UnaryOperator::QuestionPipe => {
                        return Err(reject_name(R::Operator, op));
                    }
                };
                self.facts.token(TokenKind::Operator, name);
                self.expr(expr, chain)
            }
            Expr::Cast {
                kind,
                expr,
                data_type,
                format,
            } => {
                match kind {
                    CastKind::Cast | CastKind::DoubleColon => *kind = CastKind::Cast,
                    CastKind::TryCast | CastKind::SafeCast => return Err(reject(R::CastType)),
                }
                if format.is_some() {
                    return Err(reject(R::CastType));
                }
                let lead = self.expr(expr, chain)?;
                let name = allow::cast_type(data_type)?;
                self.facts.token(TokenKind::Type, name);
                Ok(lead)
            }
            Expr::Extract {
                field,
                syntax,
                expr,
            } => {
                let name = allow::extract_field(field)?;
                match syntax {
                    ExtractSyntax::From => {}
                    ExtractSyntax::Comma => return Err(reject_name(R::FunctionSyntax, "extract")),
                }
                self.facts.token(TokenKind::Function, "extract");
                self.facts.token(TokenKind::Literal, name);
                self.expr(expr, chain)
            }
            Expr::Ceil { expr, field } => self.rounding("ceil", expr, field, chain),
            Expr::Floor { expr, field } => self.rounding("floor", expr, field, chain),
            Expr::Position { expr, r#in } => {
                self.facts.token(TokenKind::Function, "position");
                let needle = self.expr(expr, chain)?;
                Ok(self.expr(r#in, chain)?.or(needle))
            }
            Expr::Substring {
                expr,
                substring_from,
                substring_for,
                special: _,
                shorthand: _,
            } => {
                self.facts.token(TokenKind::Function, "substring");
                let lead = self.expr(expr, chain)?;
                let bounds = [substring_from, substring_for];
                self.exprs(bounds.into_iter().flatten().map(Box::as_mut), chain)?;
                Ok(lead)
            }
            Expr::Trim {
                trim_where: _,
                trim_what,
                expr,
                trim_characters,
            } => {
                self.facts.token(TokenKind::Function, "trim");
                let lead = self.expr(expr, chain)?;
                self.exprs(trim_what.as_deref_mut(), chain)?;
                self.exprs(trim_characters.iter_mut().flatten(), chain)?;
                Ok(lead)
            }
            Expr::Nested(inner) => self.expr(inner, chain),
            Expr::Value(ValueWithSpan { value, span: _ }) => {
                allow::literal(value)?;
                self.facts.literal(value);
                Ok(Lead::Other)
            }
            Expr::TypedString(TypedString {
                data_type,
                value: ValueWithSpan { value, span: _ },
                uses_odbc_syntax,
            }) => {
                let name = allow::cast_type(data_type)?;
                if *uses_odbc_syntax || !matches!(value, Value::SingleQuotedString(_)) {
                    return Err(reject(R::LiteralKind));
                }
                allow::literal(value)?;
                self.facts.token(TokenKind::Type, name);
                self.facts.literal(value);
                Ok(Lead::Other)
            }
            Expr::Interval(interval) => self.interval(interval),
            Expr::Function(function) => self.function(function, chain),
            Expr::Case {
                case_token: _,
                end_token: _,
                operand,
                conditions,
                else_result,
            } => {
                self.facts.token(TokenKind::Clause, "case");
                let mut lead = self.exprs(operand.as_deref_mut(), chain)?;
                for CaseWhen { condition, result } in conditions {
                    lead = lead.or(self.exprs([condition, result], chain)?);
                }
                Ok(lead.or(self.exprs(else_result.as_deref_mut(), chain)?))
            }
            Expr::Exists {
                subquery,
                negated: _,
            } => {
                self.expr_subquery(subquery, chain)?;
                self.atom(Lead::Other, "exists");
                Ok(Lead::Other)
            }
            Expr::Subquery(subquery) => {
                self.expr_subquery(subquery, chain)?;
                Ok(Lead::Other)
            }
            Expr::Tuple(items) => self.exprs(items, chain),
            // Valid only as items of `GROUP BY`, see `group_item`.
            Expr::GroupingSets(_)
            | Expr::Cube(_)
            | Expr::Rollup(_)
            | Expr::JsonAccess { .. }
            | Expr::IsJson { .. }
            | Expr::IsNormalized { .. }
            | Expr::InUnnest { .. }
            | Expr::SimilarTo { .. }
            | Expr::RLike { .. }
            | Expr::Convert { .. }
            | Expr::AtTimeZone { .. }
            | Expr::Overlay { .. }
            | Expr::Collate { .. }
            | Expr::Struct { .. }
            | Expr::Named { .. }
            | Expr::Dictionary(_)
            | Expr::Map(_)
            | Expr::Array(_)
            | Expr::MatchAgainst { .. }
            | Expr::Wildcard(_)
            | Expr::OuterJoin(_)
            | Expr::Prior(_)
            | Expr::Lambda(_)
            | Expr::MemberOf(_) => Err(reject(R::ExprKind)),
            // `N'x'` and `_utf8'x'`.
            Expr::Prefixed { .. } => Err(reject(R::LiteralKind)),
        }
    }

    /// `x op ANY (query)`. The operator is checked too. The right side is always a query, since
    /// arrays are not allowed.
    fn quantified(
        &mut self,
        left: &mut Expr,
        op: &sqlparser::ast::BinaryOperator,
        right: &mut Expr,
        chain: Outer<'_>,
    ) -> Sealed<Lead> {
        let (kind, name) = allow::operator(op)?;
        match kind {
            OperatorKind::Comparison => {}
            OperatorKind::Logic | OperatorKind::Arithmetic => {
                return Err(reject_name(R::Operator, op));
            }
        }
        let lead = self.expr(left, chain)?;
        if !matches!(right, Expr::Subquery(_)) {
            return Err(reject(R::ExprKind));
        }
        self.expr(right, chain)?;
        self.atom(lead, name);
        Ok(lead)
    }

    fn rounding(
        &mut self,
        name: &str,
        expr: &mut Expr,
        field: &CeilFloorKind,
        chain: Outer<'_>,
    ) -> Sealed<Lead> {
        if *field != CeilFloorKind::DateTimeField(DateTimeField::NoDateTime) {
            return Err(reject_name(R::FunctionSyntax, name));
        }
        self.facts.token(TokenKind::Function, name);
        self.expr(expr, chain)
    }

    fn interval(&mut self, interval: &mut Interval) -> Sealed<Lead> {
        let Interval {
            value,
            leading_field,
            leading_precision,
            last_field,
            fractional_seconds_precision,
        } = interval;
        let plain = leading_precision.is_none()
            && last_field.is_none()
            && fractional_seconds_precision.is_none()
            && leading_field.as_ref().is_none_or(allow::interval_field);
        let Expr::Value(ValueWithSpan {
            value: value @ Value::SingleQuotedString(_),
            span: _,
        }) = value.as_ref()
        else {
            return Err(reject(R::LiteralKind));
        };
        if !plain {
            return Err(reject(R::LiteralKind));
        }
        allow::literal(value)?;
        self.facts.token(TokenKind::Type, "interval");
        self.facts.literal(value);
        Ok(Lead::Other)
    }

    /// SQL-40. The name is checked before the arguments, so a forbidden call on a whole row is
    /// reported as a forbidden call.
    fn function(&mut self, function: &mut Function, chain: Outer<'_>) -> Sealed<Lead> {
        let Function {
            name,
            uses_odbc_syntax,
            parameters,
            args,
            within_group,
            filter,
            null_treatment,
            over,
        } = function;
        let forbidden = || reject_name(R::ForbiddenFunction, &*name);
        let ObjectName(parts) = &*name;
        let [ObjectNamePart::Identifier(ident)] = parts.as_slice() else {
            return Err(forbidden());
        };
        let folded = scope::fold(ident)?.into_owned();
        let kind = allow::function(&folded).ok_or_else(forbidden)?;
        *name = ObjectName(vec![ObjectNamePart::Identifier(Ident::new(
            folded.as_str(),
        ))]);

        let syntax = || reject_name(R::FunctionSyntax, folded.as_str());
        let FunctionArguments::List(FunctionArgumentList {
            duplicate_treatment,
            args,
            clauses,
        }) = args
        else {
            return Err(syntax());
        };
        let aggregates = matches!(kind, FunctionKind::Aggregate | FunctionKind::OrderedSet);
        if *uses_odbc_syntax
            || !matches!(parameters, FunctionArguments::None)
            || null_treatment.is_some()
            || !clauses.is_empty()
            || (filter.is_some() && !aggregates)
            || (kind == FunctionKind::OrderedSet) == within_group.is_empty()
            || (over.is_some() && matches!(kind, FunctionKind::Scalar | FunctionKind::OrderedSet))
            || (over.is_none() && kind == FunctionKind::Window)
            || (folded == "age" && args.len() != 2)
        {
            return Err(syntax());
        }
        let distinct = match duplicate_treatment {
            Some(DuplicateTreatment::Distinct) => true,
            Some(DuplicateTreatment::All) => {
                *duplicate_treatment = None;
                false
            }
            None => false,
        };
        if distinct {
            if kind != FunctionKind::Aggregate {
                return Err(syntax());
            }
            self.facts.token(TokenKind::Clause, "distinct");
        }
        self.facts.token(TokenKind::Function, &folded);
        if over.is_some() {
            self.facts.roles.select(Selection::Window);
        }
        if over.is_some() && RANKING.contains(&folded.as_str()) {
            self.facts.roles.select(Selection::RankingWindow);
        }

        // The arguments of an aggregate, and the order of an ordered-set aggregate, are what it
        // measures.
        self.aggregate += u32::from(aggregates);
        let mut lead = Lead::Other;
        for arg in args.iter_mut() {
            match arg {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => {
                    lead = lead.or(self.expr(expr, chain)?);
                }
                FunctionArg::Unnamed(FunctionArgExpr::QualifiedWildcard(_)) => {
                    return Err(reject(R::WholeRow));
                }
                FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => {
                    if folded != "count" || distinct {
                        return Err(syntax());
                    }
                }
                FunctionArg::Unnamed(FunctionArgExpr::WildcardWithOptions(_))
                | FunctionArg::Named { .. }
                | FunctionArg::ExprNamed { .. } => return Err(syntax()),
            }
        }
        for item in within_group {
            order_options(item)?;
            self.facts.token(TokenKind::Clause, "order by");
            self.expr(&mut item.expr, chain)?;
        }
        self.aggregate -= u32::from(aggregates);
        if let Some(filter) = filter {
            self.predicate(filter, chain)?;
        }
        if let Some(over) = over {
            let mut spec = match over {
                WindowType::WindowSpec(spec) => self.inherit(spec.clone())?,
                WindowType::NamedWindow(name) => self.named_window(name)?,
            };
            self.window(&mut spec, chain)?;
            *over = WindowType::WindowSpec(spec);
        }
        Ok(lead)
    }

    fn window(&mut self, spec: &mut WindowSpec, chain: Outer<'_>) -> Sealed<()> {
        // `inherit` has written the base window out.
        let WindowSpec {
            window_name: _,
            partition_by,
            order_by,
            window_frame,
        } = spec;
        self.facts.token(TokenKind::Clause, "window");
        self.grouping += 1;
        self.exprs(partition_by, chain)?;
        self.grouping -= 1;
        for item in order_by {
            self.order_item(item, chain)?;
        }
        if let Some(WindowFrame {
            units: _,
            start_bound,
            end_bound,
        }) = window_frame
        {
            for bound in [Some(start_bound), end_bound.as_mut()]
                .into_iter()
                .flatten()
            {
                match bound {
                    WindowFrameBound::CurrentRow
                    | WindowFrameBound::Preceding(None)
                    | WindowFrameBound::Following(None) => {}
                    WindowFrameBound::Preceding(Some(expr))
                    | WindowFrameBound::Following(Some(expr)) => {
                        self.expr(expr, chain)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Whether `expr` names a base column and its value is that column, unchanged, wherever it is
/// read. A name that a set operation or `USING` merged from different columns is not.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "anything else is not a name, and gets no exemption"
)]
fn is_source(expr: &Expr, chain: Outer<'_>) -> bool {
    let source = |column: &Column| {
        column
            .origin
            .is_some_and(|origin| *column.reads == [origin])
    };
    match expr {
        Expr::Identifier(ident) => scope::fold(ident).is_ok_and(|name| {
            matches!(
                scope::resolve_bare(chain, &name, ident),
                Ok(Resolved::Column(_, column)) if source(column)
            )
        }),
        Expr::CompoundIdentifier(parts) => {
            let [relation, column] = parts.as_slice() else {
                return false;
            };
            let (Ok(relation), Ok(column)) = (scope::fold(relation), scope::fold(column)) else {
                return false;
            };
            scope::resolve_qualified(chain, &relation, &column)
                .is_ok_and(|(_, column)| source(column))
        }
        _ => false,
    }
}

fn cte_name(id: usize) -> String {
    format!("q{id}")
}

fn written_path(parts: &[Ident]) -> String {
    let parts = parts.iter().map(ToString::to_string).collect::<Vec<_>>();
    parts.join(".")
}

fn order_options(item: &mut OrderByExpr) -> Sealed<()> {
    let OrderByExpr {
        expr: _,
        options: OrderByOptions {
            sort,
            nulls_first: _,
        },
        with_fill,
    } = item;
    if with_fill.is_some() {
        return Err(reject(R::QueryClause));
    }
    match sort {
        // The default.
        Some(OrderBySort::Asc) => *sort = None,
        Some(OrderBySort::Desc) | None => {}
        Some(OrderBySort::Using(_)) => return Err(reject(R::Operator)),
    }
    Ok(())
}

/// SQL-14: integer literals that fit PostgreSQL's `bigint`. Returns whether the clause is empty,
/// which `LIMIT ALL` is.
fn check_limit(clause: &mut LimitClause) -> Sealed<bool> {
    let LimitClause::LimitOffset {
        limit,
        offset,
        limit_by,
    } = clause
    else {
        return Err(reject(R::QueryClause));
    };
    if !limit_by.is_empty() {
        return Err(reject(R::QueryClause));
    }
    let literal = |value: &Expr| limit_value(value).is_some();
    if !limit.as_ref().is_none_or(literal)
        || !offset.as_ref().is_none_or(|offset| literal(&offset.value))
    {
        return Err(reject(R::LimitNotLiteral));
    }
    if let Some(Offset { value: _, rows }) = offset {
        *rows = sqlparser::ast::OffsetRows::None;
    }
    Ok(limit.is_none() && offset.is_none())
}

/// The value of an integer literal within `bigint`.
fn limit_value(expr: &Expr) -> Option<u64> {
    let Expr::Value(ValueWithSpan {
        value: Value::Number(text, false),
        span: _,
    }) = expr
    else {
        return None;
    };
    if !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<i64>().ok()?.try_into().ok()
}

fn check_wildcard(options: &WildcardAdditionalOptions) -> Sealed<()> {
    let WildcardAdditionalOptions {
        wildcard_token: _,
        opt_ilike,
        opt_exclude,
        opt_except,
        opt_replace,
        opt_rename,
        opt_alias,
    } = options;
    if opt_ilike.is_some()
        || opt_exclude.is_some()
        || opt_except.is_some()
        || opt_replace.is_some()
        || opt_rename.is_some()
        || opt_alias.is_some()
    {
        return Err(reject(R::SelectClause));
    }
    Ok(())
}

fn wildcard_relation<'a>(
    kind: &SelectItemQualifiedWildcardKind,
    chain: &'a Chain<'a>,
) -> Sealed<&'a Relation> {
    match kind {
        SelectItemQualifiedWildcardKind::ObjectName(name) => {
            let unknown = || reject_name(R::UnknownRelation, name);
            let [ObjectNamePart::Identifier(ident)] = name.0.as_slice() else {
                return Err(unknown());
            };
            scope::resolve_relation(Some(chain), &scope::fold(ident)?).ok_or_else(unknown)
        }
        // `(o).*`
        SelectItemQualifiedWildcardKind::Expr(_) => Err(reject(R::WholeRow)),
    }
}

/// The name of an output that is just a column.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "chooses a name, decides nothing about access"
)]
fn plain_name(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Identifier(ident) => Some(&ident.value),
        Expr::CompoundIdentifier(parts) => parts.last().map(|ident| ident.value.as_str()),
        _ => None,
    }
}

/// What PostgreSQL calls an unnamed output, where that is a readable name.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "chooses a name, decides nothing about access"
)]
fn generated_name(expr: &Expr) -> &str {
    match expr {
        Expr::Function(function) => match function.name.0.first() {
            Some(ObjectNamePart::Identifier(ident)) => &ident.value,
            Some(ObjectNamePart::Function(_)) | None => "expr",
        },
        Expr::Nested(inner) => plain_or_generated(inner),
        Expr::Cast {
            kind: _,
            expr,
            data_type: _,
            format: _,
        } => plain_or_generated(expr),
        Expr::Case { .. } => "case",
        Expr::Exists { .. } => "exists",
        Expr::Extract { .. } => "extract",
        Expr::Ceil { .. } => "ceil",
        Expr::Floor { .. } => "floor",
        Expr::Position { .. } => "position",
        Expr::Substring { .. } => "substring",
        Expr::Trim { .. } => "trim",
        _ => "expr",
    }
}

fn plain_or_generated(expr: &Expr) -> &str {
    // Leaves room for a `_2` suffix within the limit for identifiers.
    plain_name(expr)
        .filter(|name| name.len() <= 56)
        .unwrap_or_else(|| generated_name(expr))
}
