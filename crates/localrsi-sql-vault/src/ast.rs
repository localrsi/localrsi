//! Small constructors for the ASTs this crate writes itself: guards and generated aliases.
//!
//! All text inside an AST is in *escaped* form (a quote is doubled), because the tokenizer runs
//! with `with_unescape(false)`. In that mode `sqlparser` prints identifiers and strings byte for
//! byte. In its default mode it guesses whether a doubled quote is already escaped, and gets
//! values such as `a''b` and `\'` wrong.

use sqlparser::{
    ast::{
        BinaryOperator, CaseWhen, CastKind, DataType, Expr, Function, FunctionArg, FunctionArgExpr,
        FunctionArgumentList, FunctionArguments, GroupByExpr, Ident, LimitClause, ObjectName,
        ObjectNamePart, Offset, OffsetRows, Query, Select, SelectFlavor, SelectItem, SetExpr,
        TableAlias, TableFactor, TableWithJoins, TypedString, Value, ValueWithSpan,
        helpers::attached_token::AttachedToken,
    },
    tokenizer::Span,
};

/// `"name"`. `name` is already escaped.
pub(crate) fn ident(name: impl Into<String>) -> Ident {
    Ident {
        value: name.into(),
        quote_style: Some('"'),
        span: Span::empty(),
    }
}

pub(crate) fn object(parts: &[&str]) -> ObjectName {
    ObjectName(
        parts
            .iter()
            .map(|part| ObjectNamePart::Identifier(ident(*part)))
            .collect(),
    )
}

pub(crate) fn table_alias(name: impl Into<String>) -> TableAlias {
    TableAlias {
        explicit: true,
        name: ident(name),
        columns: Vec::new(),
        at: None,
    }
}

pub(crate) fn column(relation: &str, name: &str) -> Expr {
    Expr::CompoundIdentifier(vec![ident(relation), ident(name)])
}

pub(crate) fn value(value: Value) -> Expr {
    Expr::Value(with_span(value))
}

fn with_span(value: Value) -> ValueWithSpan {
    ValueWithSpan {
        value,
        span: Span::empty(),
    }
}

pub(crate) fn number(n: u64) -> Expr {
    value(Value::Number(n.to_string(), false))
}

/// `text` must not contain a quote.
pub(crate) fn string(text: impl Into<String>) -> Expr {
    value(Value::SingleQuotedString(text.into()))
}

pub(crate) fn typed_string(data_type: DataType, text: String) -> Expr {
    Expr::TypedString(TypedString {
        data_type,
        value: with_span(Value::SingleQuotedString(text)),
        uses_odbc_syntax: false,
    })
}

pub(crate) fn binary(left: Expr, op: BinaryOperator, right: Expr) -> Expr {
    Expr::BinaryOp {
        left: Box::new(left),
        op,
        right: Box::new(right),
    }
}

pub(crate) fn all(mut terms: Vec<Expr>) -> Expr {
    let Some(first) = (!terms.is_empty()).then(|| terms.remove(0)) else {
        return value(Value::Boolean(true));
    };
    terms.into_iter().fold(first, |left, right| {
        binary(left, BinaryOperator::And, right)
    })
}

pub(crate) fn nested(expr: Expr) -> Expr {
    Expr::Nested(Box::new(expr))
}

/// `(expr) IS TRUE`: SQL `NULL` never means "visible" (VLT-03).
pub(crate) fn is_true(expr: Expr) -> Expr {
    Expr::IsTrue(Box::new(nested(expr)))
}

pub(crate) fn cast(expr: Expr, data_type: DataType) -> Expr {
    Expr::Cast {
        kind: CastKind::Cast,
        expr: Box::new(expr),
        data_type,
        format: None,
    }
}

pub(crate) fn call(name: &str, args: Vec<Expr>) -> Expr {
    Expr::Function(Function {
        name: ObjectName(vec![ObjectNamePart::Identifier(Ident {
            value: name.to_owned(),
            quote_style: None,
            span: Span::empty(),
        })]),
        uses_odbc_syntax: false,
        parameters: FunctionArguments::None,
        args: FunctionArguments::List(FunctionArgumentList {
            duplicate_treatment: None,
            args: args
                .into_iter()
                .map(|arg| FunctionArg::Unnamed(FunctionArgExpr::Expr(arg)))
                .collect(),
            clauses: Vec::new(),
        }),
        within_group: Vec::new(),
        filter: None,
        null_treatment: None,
        over: None,
    })
}

/// `CASE WHEN condition THEN value END`.
pub(crate) fn when(condition: Expr, value: Expr) -> Expr {
    Expr::Case {
        case_token: AttachedToken::empty(),
        end_token: AttachedToken::empty(),
        operand: None,
        conditions: vec![CaseWhen {
            condition,
            result: value,
        }],
        else_result: None,
    }
}

pub(crate) fn exists(subquery: Query, negated: bool) -> Expr {
    Expr::Exists {
        subquery: Box::new(subquery),
        negated,
    }
}

/// `schema.name AS alias`, bare. Only guards may contain it.
pub(crate) fn base_table(schema: &str, name: &str, alias: &str) -> TableFactor {
    TableFactor::Table {
        name: object(&[schema, name]),
        alias: Some(table_alias(alias)),
        args: None,
        with_hints: Vec::new(),
        version: None,
        with_ordinality: false,
        partitions: Vec::new(),
        json_path: None,
        sample: None,
        index_hints: Vec::new(),
    }
}

pub(crate) fn derived(subquery: Query) -> TableFactor {
    TableFactor::Derived {
        lateral: false,
        subquery: Box::new(subquery),
        alias: None,
        sample: None,
    }
}

/// `SELECT projection FROM from WHERE selection`.
pub(crate) fn select(projection: Vec<Expr>, from: TableFactor, selection: Expr) -> Query {
    let select = Select {
        select_token: AttachedToken::empty(),
        optimizer_hints: Vec::new(),
        distinct: None,
        select_modifiers: None,
        top: None,
        top_before_distinct: false,
        projection: projection
            .into_iter()
            .map(SelectItem::UnnamedExpr)
            .collect(),
        exclude: None,
        into: None,
        from: vec![TableWithJoins {
            relation: from,
            joins: Vec::new(),
        }],
        lateral_views: Vec::new(),
        prewhere: None,
        selection: Some(selection),
        connect_by: Vec::new(),
        group_by: GroupByExpr::Expressions(Vec::new(), Vec::new()),
        cluster_by: Vec::new(),
        distribute_by: Vec::new(),
        sort_by: Vec::new(),
        having: None,
        named_window: Vec::new(),
        qualify: None,
        window_before_qualify: false,
        value_table_mode: None,
        flavor: SelectFlavor::Standard,
    };
    Query {
        with: None,
        body: Box::new(SetExpr::Select(Box::new(select))),
        order_by: None,
        limit_clause: None,
        fetch: None,
        locks: Vec::new(),
        for_clause: None,
        settings: None,
        format_clause: None,
        pipe_operators: Vec::new(),
    }
}

pub(crate) fn limit(limit: Option<u64>, offset: Option<Expr>) -> LimitClause {
    LimitClause::LimitOffset {
        limit: limit.map(number),
        offset: offset.map(|value| Offset {
            value,
            rows: OffsetRows::None,
        }),
        limit_by: Vec::new(),
    }
}
