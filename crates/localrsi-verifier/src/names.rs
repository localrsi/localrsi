//! Which base column a lineage names, and which key the ontology gives a table (P2-C1).
//!
//! A bare name is a column of the claim's own table. A column of another table is written
//! `table.column`, or bare if only one of the tables that the SQL reads has it. The same rule
//! serves the role check and the falsifiers, so both look at the column that the claim measured.

use localrsi_types::{
    data::{BaseColumn, OntologyGraph, TableRef, VisibleSchema, VisibleTable},
    error::VerifyError,
    verify::ClaimLineage,
};

fn refuse(reason: String) -> VerifyError {
    VerifyError::ClaimRoles { reason }
}

pub(crate) fn table<'s>(
    schema: &'s VisibleSchema,
    reference: &TableRef,
) -> Option<&'s VisibleTable> {
    schema.tables.iter().find(|table| table.table == *reference)
}

fn has(table: &VisibleTable, column: &str) -> bool {
    table.columns.iter().any(|known| known.name == column)
}

/// `read` holds the tables of the claim's SQL.
pub(crate) fn resolve(
    name: &str,
    entity: &TableRef,
    schema: &VisibleSchema,
    read: &[TableRef],
) -> Result<BaseColumn, VerifyError> {
    let column = |table: &VisibleTable, column: &str| BaseColumn {
        table: table.table.clone(),
        column: column.to_owned(),
    };
    if let Some(own) = table(schema, entity).filter(|own| has(own, name)) {
        return Ok(column(own, name));
    }
    let mut found: Vec<BaseColumn> = Vec::new();
    for other in &schema.tables {
        let qualified = [other.table.to_string(), other.table.name.clone()];
        let after = qualified.iter().find_map(|table| {
            let rest = name.strip_prefix(table.as_str())?;
            rest.strip_prefix('.').filter(|rest| has(other, rest))
        });
        if let Some(rest) = after {
            found.push(column(other, rest));
        } else if has(other, name) && read.contains(&other.table) {
            found.push(column(other, name));
        }
    }
    found.dedup();
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err(refuse(format!("no visible column is called `{name}`"))),
        [a, b, ..] => Err(refuse(format!(
            "`{name}` may be `{}.{}` or `{}.{}`; write `table.column`",
            a.table, a.column, b.table, b.column
        ))),
    }
}

/// The key that names one unit of `entity`: the one of the ontology, if the schema shows it.
pub(crate) fn unit_key<'o>(
    entity: &TableRef,
    schema: &VisibleSchema,
    ontology: &'o OntologyGraph,
) -> Option<&'o [String]> {
    let own = table(schema, entity)?;
    ontology
        .entities
        .iter()
        .filter(|known| known.table == *entity)
        .map(|known| known.key.as_slice())
        .find(|key| !key.is_empty() && key.iter().all(|column| has(own, column)))
}

fn same(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().all(|column| b.contains(column))
}

/// A claim may cluster by the key of its table, or by the columns that link its rows to a parent.
/// Both come from the ontology. A key that the claim made up would hide its extra columns from
/// the search for confounders, and could make repeated rows look like different units.
pub(crate) fn check_key(
    lineage: &ClaimLineage,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
) -> Result<(), VerifyError> {
    let key = &lineage.entity_key;
    let own = unit_key(&lineage.entity, schema, ontology);
    let declared = table(schema, &lineage.entity).map(|table| table.primary_key.as_slice());
    let mut links = ontology
        .relations
        .iter()
        .filter(|relation| relation.from == lineage.entity)
        .map(|relation| relation.from_columns.as_slice());
    let known = key.is_empty()
        || own.is_some_and(|own| same(own, key))
        || declared.is_some_and(|declared| same(declared, key))
        || links.any(|link| same(link, key));
    if known {
        return Ok(());
    }
    Err(refuse(format!(
        "the entity key ({}) is neither the key of `{}` in the ontology nor a link to a parent",
        key.join(", "),
        lineage.entity
    )))
}

/// Whether a column is part of the key of its own table, whatever a claim says its key is.
pub(crate) fn is_own_key(
    column: &str,
    own: &VisibleTable,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
) -> bool {
    own.primary_key.iter().any(|key| key == column)
        || unit_key(&own.table, schema, ontology)
            .is_some_and(|key| key.iter().any(|key| key == column))
}
