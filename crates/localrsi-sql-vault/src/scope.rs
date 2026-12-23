//! Name resolution: identifiers, relations in scope, and what a name refers to.

use std::{borrow::Cow, sync::Arc};

use localrsi_types::error::{SqlGuardError, SqlRejection};
use sqlparser::ast::Ident;

use crate::{
    policy::{Column, Columns, Origin, Reads, reads},
    reject, reject_name,
};

/// PostgreSQL truncates longer names without an error, so two names could become one (SQL-27).
const MAX_IDENT_BYTES: usize = 63;

/// Folded, escaped form of an identifier (SQL-26, SQL-27). Borrows when nothing changes.
pub(crate) fn fold(ident: &Ident) -> Result<Cow<'_, str>, SqlGuardError> {
    let value = ident.value.as_str();
    let doubled = match ident.quote_style {
        None => 0,
        Some('"') => value.bytes().filter(|byte| *byte == b'"').count() / 2,
        Some(_) => return Err(reject_name(SqlRejection::IdentQuote, ident)),
    };
    if value.is_empty() || value.contains('\0') {
        return Err(reject(SqlRejection::IdentLength));
    }
    if value.len() - doubled > MAX_IDENT_BYTES {
        return Err(reject_name(SqlRejection::IdentLength, ident));
    }
    if ident.quote_style.is_none() && value.bytes().any(|byte| byte.is_ascii_uppercase()) {
        return Ok(Cow::Owned(value.to_ascii_lowercase()));
    }
    Ok(Cow::Borrowed(value))
}

/// Rewrites an identifier to its folded, double-quoted form (SQL-28).
pub(crate) fn quote(ident: &mut Ident) -> Result<(), SqlGuardError> {
    if let Cow::Owned(folded) = fold(ident)? {
        ident.value = folded;
    }
    ident.quote_style = Some('"');
    Ok(())
}

pub(crate) struct Relation {
    /// Name the author can use.
    pub(crate) name: Arc<str>,
    /// Rendered as `t<id>`. Unique in the whole statement, so no name shadows another.
    pub(crate) id: usize,
    pub(crate) columns: Columns,
}

impl Relation {
    pub(crate) fn alias(&self) -> String {
        format!("t{}", self.id)
    }

    fn find(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|column| *column.name == *name)
    }
}

/// Inverse of [`Relation::alias`].
pub(crate) fn relation_id(alias: &str) -> Option<usize> {
    alias.strip_prefix('t')?.parse().ok()
}

/// The relations of one `FROM` clause.
#[derive(Default)]
pub(crate) struct Scope {
    pub(crate) relations: Vec<Relation>,
    /// Columns merged by `USING`. They belong to no single relation, so they stay unqualified.
    pub(crate) merged: Vec<Arc<str>>,
}

/// A scope and the scopes around it, innermost first.
#[derive(Clone, Copy)]
pub(crate) struct Chain<'a> {
    pub(crate) scope: &'a Scope,
    pub(crate) outer: Option<&'a Chain<'a>>,
}

pub(crate) enum Resolved<'a> {
    Column(&'a Relation, &'a Column),
    /// Merged or ambiguous. Valid names only; the engine applies its own rule. The reads are
    /// those of every column the name could mean.
    Shared(Option<Origin>, Reads),
}

fn levels<'a>(chain: Option<&'a Chain<'a>>) -> impl Iterator<Item = &'a Scope> {
    std::iter::successors(chain, |chain| chain.outer).map(|chain| chain.scope)
}

/// SQL-31 and SQL-32 for a bare name. `written` is what an error repeats.
pub(crate) fn resolve_bare<'a>(
    chain: Option<&'a Chain<'a>>,
    name: &str,
    written: &Ident,
) -> Result<Resolved<'a>, SqlGuardError> {
    for scope in levels(chain) {
        let mut found = scope.relations.iter().flat_map(|relation| {
            relation
                .columns
                .iter()
                .filter(|column| *column.name == *name)
                .map(move |column| (relation, column))
        });
        let Some((relation, column)) = found.next() else {
            continue;
        };
        let others: Vec<&Column> = found.map(|(_, other)| other).collect();
        let shared = !others.is_empty() || scope.merged.iter().any(|merged| **merged == *name);
        return Ok(if shared {
            let all = std::iter::once(column).chain(others);
            let all = all.flat_map(|column| column.reads.iter().copied());
            Resolved::Shared(column.origin, reads(all))
        } else {
            Resolved::Column(relation, column)
        });
    }
    let is_relation = levels(chain)
        .flat_map(|scope| &scope.relations)
        .any(|relation| *relation.name == *name);
    Err(reject_name(
        if is_relation {
            SqlRejection::WholeRow
        } else {
            SqlRejection::UnknownColumn
        },
        written,
    ))
}

pub(crate) fn resolve_relation<'a>(
    chain: Option<&'a Chain<'a>>,
    name: &str,
) -> Option<&'a Relation> {
    levels(chain)
        .flat_map(|scope| &scope.relations)
        .find(|relation| *relation.name == *name)
}

/// SQL-31 for `relation.column`.
pub(crate) fn resolve_qualified<'a>(
    chain: Option<&'a Chain<'a>>,
    relation: &str,
    name: &str,
) -> Result<(&'a Relation, &'a Column), SqlRejection> {
    let relation = resolve_relation(chain, relation).ok_or(SqlRejection::UnknownRelation)?;
    let column = relation.find(name).ok_or(SqlRejection::UnknownColumn)?;
    Ok((relation, column))
}
