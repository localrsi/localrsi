//! Column roles of a query (`05` section 6, P2-C1 and P2-H2), collected by the sealer while it
//! resolves names, so every role names the base column the author really meant.
//!
//! A read is recorded under each role that is active where it happens, and into every open
//! capture. A capture collects the lineage of one output column, of one CTE body or of one
//! expression subquery. Columns of CTEs and derived tables carry the reads of the expressions
//! that define them ([`crate::policy::Column::reads`]), so a label built in a CTE still reads the
//! columns it was built from, and a reference to a CTE brings in whatever decided its rows.

use std::{collections::BTreeSet, sync::Arc};

use localrsi_types::data::{BaseColumn, OutputRole, QueryRoles, Selection};

use crate::policy::{Columns, Compiled, Origin, Reads, reads};

/// The roles active at one read.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Role {
    pub(crate) aggregate: bool,
    pub(crate) grouping: bool,
    /// A row filter, other than `IS NOT NULL` on a base column.
    pub(crate) predicate: bool,
    pub(crate) ordering: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct RoleFacts {
    /// Open captures, innermost last.
    captures: Vec<Vec<Origin>>,
    aggregated: BTreeSet<Origin>,
    grouping: BTreeSet<Origin>,
    predicates: BTreeSet<Origin>,
    subqueries: BTreeSet<Origin>,
    ordering: BTreeSet<Origin>,
    selection: BTreeSet<Selection>,
    outputs: Vec<(Arc<str>, Reads)>,
}

impl RoleFacts {
    pub(crate) fn read(&mut self, reads: &[Origin], role: Role) {
        self.touch(reads);
        let sets = [
            (role.aggregate, &mut self.aggregated),
            (role.grouping, &mut self.grouping),
            (role.predicate, &mut self.predicates),
            (role.ordering, &mut self.ordering),
        ];
        for (active, set) in sets {
            if active {
                set.extend(reads.iter().copied());
            }
        }
    }

    /// Into the open captures only: the rows of a relation depend on these.
    pub(crate) fn touch(&mut self, reads: &[Origin]) {
        for capture in &mut self.captures {
            capture.extend_from_slice(reads);
        }
    }

    pub(crate) fn open(&mut self) {
        self.captures.push(Vec::new());
    }

    /// The reads since the matching [`RoleFacts::open`].
    pub(crate) fn close(&mut self) -> Reads {
        reads(self.captures.pop().unwrap_or_default())
    }

    pub(crate) fn subquery(&mut self, reads: &[Origin]) {
        self.subqueries.extend(reads.iter().copied());
    }

    pub(crate) fn select(&mut self, selection: Selection) {
        self.selection.insert(selection);
    }

    /// The columns of the outermost query.
    pub(crate) fn outputs(&mut self, columns: &Columns) {
        self.outputs = columns
            .iter()
            .map(|column| (Arc::clone(&column.name), Arc::clone(&column.reads)))
            .collect();
    }

    pub(crate) fn roles(&self, policy: &Compiled) -> QueryRoles {
        let base = |origin: &Origin| {
            let table = &policy.tables[origin.table];
            BaseColumn {
                table: table.reference.clone(),
                column: unescape(&table.columns[origin.column].name),
            }
        };
        let list = |set: &BTreeSet<Origin>| {
            let mut columns: Vec<BaseColumn> = set.iter().map(base).collect();
            columns.sort();
            columns.dedup();
            columns
        };
        QueryRoles {
            outputs: self
                .outputs
                .iter()
                .map(|(name, reads)| {
                    let mut reads: Vec<BaseColumn> = reads.iter().map(base).collect();
                    reads.sort();
                    reads.dedup();
                    OutputRole {
                        name: unescape(name),
                        reads,
                        ..OutputRole::default()
                    }
                })
                .collect(),
            aggregated: list(&self.aggregated),
            grouping: list(&self.grouping),
            predicates: list(&self.predicates),
            subqueries: list(&self.subqueries),
            ordering: list(&self.ordering),
            selection: self.selection.iter().copied().collect(),
            filters_by_count: false,
        }
    }
}

/// Names are kept with `"` doubled, as they are rendered.
fn unescape(name: &str) -> String {
    name.replace("\"\"", "\"")
}

/// Positional union of the lineage of two branches of a set operation. The names are the left's.
/// A column whose branches differ is no base column any more.
pub(crate) fn merge(left: &Columns, right: &Columns) -> Columns {
    left.iter()
        .enumerate()
        .map(|(at, column)| {
            let mut column = column.clone();
            if let Some(other) = right.get(at) {
                if column.origin != other.origin || column.reads != other.reads {
                    column.origin = None;
                }
                column.reads = reads(column.reads.iter().chain(other.reads.iter()).copied());
            }
            column
        })
        .collect()
}
