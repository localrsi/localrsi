//! Does a claim's SQL measure what its lineage says, without choosing groups by the outcome or
//! re-choosing a winner on the rows it runs on? (`05` sections 5.2 and 6, P2-C1, P2-H2, P2-H5.)
//!
//! The roles come from the guard, which read them from the sealed AST
//! ([`localrsi_types::data::QueryRoles`]). The rules, for a measure `m` and the shape's columns:
//!
//! | Rule | Why |
//! | :--- | :--- |
//! | The claim's table is read | The falsifiers rebuild the contrast on it |
//! | No `LIMIT`, inner `ORDER BY` or ranking window | Would pick a winner again on the Vault |
//! | The value columns read `m` and nothing else; for `*`, nothing at all | The headline names `m` |
//! | `*` aggregates nothing | A row count has no outcome column |
//! | No label, grouping, row filter or expression subquery reads `m` | Groups by the outcome are circular |
//! | Every feature is read by a label, a grouping or a row filter | The contrast is about the features |
//! | `m` is neither a feature nor part of the entity key | Either would switch falsifiers off |
//!
//! A contingency table is the one shape whose labels may read `m`: exactly one of them, and the
//! other must not.

use localrsi_types::{
    data::{BaseColumn, QueryFingerprint, QueryRoles},
    error::VerifyError,
    verify::{Claim, SampleShape},
};

/// The row count, which has no outcome column.
pub const ROW_COUNT: &str = "*";

fn refuse(reason: impl Into<String>) -> VerifyError {
    VerifyError::ClaimRoles {
        reason: reason.into(),
    }
}

/// `(labels, values)` of a shape. Labels define the comparison, values carry the outcome.
fn columns(shape: SampleShape, roles: &QueryRoles) -> (Vec<String>, Vec<String>) {
    let names = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
    match shape {
        SampleShape::GroupedMoments => (names(&["grp"]), names(&["mean", "variance"])),
        SampleShape::GroupedCounts => (names(&["grp"]), names(&["successes"])),
        SampleShape::Contingency => (names(&["row_label", "col_label"]), Vec::new()),
        SampleShape::GroupedValues => (names(&["grp"]), names(&["value"])),
        SampleShape::Pairs => (names(&["x"]), names(&["y"])),
        SampleShape::Design => (
            roles
                .outputs
                .iter()
                .map(|output| output.name.clone())
                .filter(|name| name != "y")
                .collect(),
            names(&["y"]),
        ),
        // The prediction is a label in this sense: it must come from something other than the
        // outcome it predicts.
        SampleShape::PairedLosses => (names(&["block", "prediction"]), names(&["outcome"])),
    }
}

fn reads<'a>(roles: &'a QueryRoles, name: &str) -> Option<&'a [BaseColumn]> {
    roles
        .outputs
        .iter()
        .find(|output| output.name == name)
        .map(|output| output.reads.as_slice())
}

fn has(columns: &[BaseColumn], name: &str) -> bool {
    columns.iter().any(|column| column.column == name)
}

fn list(columns: &[BaseColumn]) -> String {
    let names: Vec<String> = columns
        .iter()
        .map(|c| format!("{}.{}", c.table, c.column))
        .collect();
    names.join(", ")
}

pub(crate) fn check(claim: &Claim, fingerprint: &QueryFingerprint) -> Result<(), VerifyError> {
    let lineage = &claim.lineage;
    let roles = &fingerprint.roles;
    let measure = lineage.measure.as_str();
    if !fingerprint.tables.contains(&lineage.entity) {
        return Err(refuse(format!(
            "the SQL does not read the claim's table `{}`",
            lineage.entity
        )));
    }
    if let Some(selection) = roles.selection.first() {
        return Err(refuse(format!(
            "the SQL chooses rows or groups from the data it runs on ({selection:?}); a claim \
             may not use LIMIT, OFFSET, an inner ORDER BY or a ranking window"
        )));
    }
    if measure != ROW_COUNT && lineage.entity_key.iter().any(|key| key == measure) {
        return Err(refuse("the measure is part of the entity key"));
    }
    if lineage.features.iter().any(|feature| feature == measure) {
        return Err(refuse("the measure is also a feature"));
    }
    let shape = claim.measurement.shape;
    let (labels, values) = columns(shape, roles);
    let mut measured: Vec<BaseColumn> = Vec::new();
    for name in &values {
        let found = reads(roles, name)
            .ok_or_else(|| refuse(format!("the SQL has no output column `{name}`")))?;
        measured.extend(found.iter().cloned());
    }
    measured.sort();
    measured.dedup();
    if measure == ROW_COUNT {
        if !roles.aggregated.is_empty() || !measured.is_empty() {
            let read: Vec<BaseColumn> = roles.aggregated.iter().chain(&measured).cloned().collect();
            return Err(refuse(format!(
                "a row count may aggregate nothing but count(*), and the SQL measures {}",
                list(&read)
            )));
        }
    } else if shape != SampleShape::Contingency {
        if measured.is_empty() {
            return Err(refuse(format!("the SQL does not measure `{measure}`")));
        }
        if let Some(other) = measured.iter().find(|column| column.column != measure) {
            return Err(refuse(format!(
                "the claim says it measures `{measure}`, and the SQL measures `{}.{}`",
                other.table, other.column
            )));
        }
    }
    let mut label_reads: Vec<BaseColumn> = Vec::new();
    let mut outcome_labels = 0;
    for name in &labels {
        let found = reads(roles, name)
            .ok_or_else(|| refuse(format!("the SQL has no output column `{name}`")))?;
        if measure != ROW_COUNT && has(found, measure) {
            outcome_labels += 1;
        }
        label_reads.extend(found.iter().cloned());
    }
    if measure != ROW_COUNT {
        let circular = |role: &str| {
            refuse(format!(
                "the {role} reads the measure `{measure}`, so the groups depend on the outcome"
            ))
        };
        match shape {
            SampleShape::Contingency => match outcome_labels {
                1 => {}
                0 => return Err(refuse(format!("no label of the table is `{measure}`"))),
                _ => return Err(circular("other label")),
            },
            _ if outcome_labels > 0 => return Err(circular("group label")),
            _ => {
                if has(&roles.grouping, measure) {
                    return Err(circular("grouping"));
                }
            }
        }
        if has(&roles.predicates, measure) {
            return Err(circular("row filter"));
        }
        if has(&roles.subqueries, measure) {
            return Err(circular("subquery"));
        }
    }
    let defining: Vec<&BaseColumn> = label_reads
        .iter()
        .chain(&roles.grouping)
        .chain(&roles.predicates)
        .collect();
    for feature in &lineage.features {
        if !defining.iter().any(|column| column.column == *feature) {
            return Err(refuse(format!(
                "the SQL does not compare by the feature `{feature}`"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use localrsi_types::{
        data::{OutputRole, Selection, TableRef},
        id::ContentHash,
        redact::Redacted,
        verify::{ClaimLineage, Direction, Measurement, MinEffect, StatTest},
    };

    use super::*;

    fn table() -> TableRef {
        TableRef {
            schema: None,
            name: "orders".to_owned(),
        }
    }

    fn column(name: &str) -> BaseColumn {
        BaseColumn {
            table: table(),
            column: name.to_owned(),
        }
    }

    fn claim(measure: &str, features: &[&str], shape: SampleShape) -> Claim {
        Claim {
            statement: Redacted::literal("s"),
            lineage: ClaimLineage {
                entity: table(),
                entity_key: vec!["id".to_owned()],
                measure: measure.to_owned(),
                features: features.iter().map(|f| (*f).to_owned()).collect(),
                event_time: None,
                window: None,
            },
            measurement: Measurement {
                sql: Redacted::literal("SELECT 1"),
                transform: None,
                shape,
            },
            test: StatTest::WelchT,
            direction: Direction::TwoSided,
            min_effect: MinEffect::Absolute {
                value: localrsi_types::num::FiniteF64::ZERO,
            },
        }
    }

    fn print(outputs: &[(&str, &[&str])], roles: QueryRoles) -> QueryFingerprint {
        QueryFingerprint {
            schema_version: 1,
            sealed_hash: ContentHash([0; 32]),
            memo_key: ContentHash([0; 32]),
            tables: vec![table()],
            canonical_sql: Redacted::literal("SELECT 1"),
            predicate_shape: 0,
            grouping: 0,
            sketch: 0,
            complexity: 0,
            roles: QueryRoles {
                outputs: outputs
                    .iter()
                    .map(|(name, reads)| OutputRole {
                        name: (*name).to_owned(),
                        reads: reads.iter().map(|r| column(r)).collect(),
                    })
                    .collect(),
                ..roles
            },
        }
    }

    fn moments(grp: &[&str], mean: &[&str], roles: QueryRoles) -> QueryFingerprint {
        print(
            &[("grp", grp), ("n", &[]), ("mean", mean), ("variance", mean)],
            roles,
        )
    }

    fn reason(result: Result<(), VerifyError>) -> String {
        match result {
            Err(VerifyError::ClaimRoles { reason }) => reason,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn an_honest_comparison_passes() {
        let roles = QueryRoles {
            aggregated: vec![column("revenue")],
            grouping: vec![column("region")],
            ..QueryRoles::default()
        };
        let found = moments(&["region"], &["revenue"], roles);
        let claim = claim("revenue", &["region"], SampleShape::GroupedMoments);
        assert!(check(&claim, &found).is_ok());
    }

    /// P2-C1: the repro, declared as a row count and as the outcome.
    #[test]
    fn a_group_built_from_the_outcome_is_refused_whatever_the_claim_calls_it() {
        let roles = QueryRoles {
            aggregated: vec![column("revenue")],
            grouping: vec![column("revenue")],
            ..QueryRoles::default()
        };
        let found = moments(&["revenue"], &["revenue"], roles);
        let as_count = reason(check(&claim("*", &[], SampleShape::GroupedMoments), &found));
        assert!(as_count.contains("count(*)"), "{as_count}");
        let as_outcome = reason(check(
            &claim("revenue", &[], SampleShape::GroupedMoments),
            &found,
        ));
        assert!(as_outcome.contains("group label"), "{as_outcome}");
    }

    #[test]
    fn the_declared_measure_must_be_what_the_sql_measures() {
        let roles = QueryRoles {
            aggregated: vec![column("cost")],
            grouping: vec![column("region")],
            ..QueryRoles::default()
        };
        let found = moments(&["region"], &["cost"], roles);
        let why = reason(check(
            &claim("revenue", &["region"], SampleShape::GroupedMoments),
            &found,
        ));
        assert!(why.contains("orders.cost"), "{why}");
    }

    #[test]
    fn a_row_count_that_counts_rows_passes() {
        let roles = QueryRoles {
            grouping: vec![column("region")],
            ..QueryRoles::default()
        };
        let found = moments(&["region"], &[], roles);
        assert!(
            check(
                &claim("*", &["region"], SampleShape::GroupedMoments),
                &found
            )
            .is_ok()
        );
    }

    /// P2-H2: selection, and a subquery that reads the outcome.
    #[test]
    fn selection_and_outcome_subqueries_are_refused() {
        let limited = moments(
            &["region"],
            &["revenue"],
            QueryRoles {
                selection: vec![Selection::Limit],
                ..QueryRoles::default()
            },
        );
        let claim_ = claim("revenue", &["region"], SampleShape::GroupedMoments);
        assert!(reason(check(&claim_, &limited)).contains("LIMIT"));
        let adaptive = moments(
            &["region"],
            &["revenue"],
            QueryRoles {
                grouping: vec![column("region")],
                subqueries: vec![column("region"), column("revenue")],
                ..QueryRoles::default()
            },
        );
        assert!(reason(check(&claim_, &adaptive)).contains("subquery"));
        let filtered = moments(
            &["region"],
            &["revenue"],
            QueryRoles {
                predicates: vec![column("revenue")],
                ..QueryRoles::default()
            },
        );
        assert!(reason(check(&claim_, &filtered)).contains("row filter"));
    }

    #[test]
    fn features_must_define_the_comparison_and_cannot_be_the_measure() {
        let found = moments(&["region"], &["revenue"], QueryRoles::default());
        let why = reason(check(
            &claim("revenue", &["channel"], SampleShape::GroupedMoments),
            &found,
        ));
        assert!(why.contains("channel"), "{why}");
        let why = reason(check(
            &claim("revenue", &["revenue"], SampleShape::GroupedMoments),
            &found,
        ));
        assert!(why.contains("also a feature"), "{why}");
        let mut keyed = claim("revenue", &["region"], SampleShape::GroupedMoments);
        keyed.lineage.entity_key = vec!["revenue".to_owned()];
        assert!(reason(check(&keyed, &found)).contains("entity key"));
    }

    #[test]
    fn a_contingency_table_has_exactly_one_outcome_label() {
        let claim_ = claim("churned", &["plan"], SampleShape::Contingency);
        let good = print(
            &[
                ("row_label", &["plan"]),
                ("col_label", &["churned"]),
                ("n", &[]),
            ],
            QueryRoles {
                grouping: vec![column("churned"), column("plan")],
                ..QueryRoles::default()
            },
        );
        assert!(check(&claim_, &good).is_ok());
        let circular = print(
            &[
                ("row_label", &["churned"]),
                ("col_label", &["churned"]),
                ("n", &[]),
            ],
            QueryRoles::default(),
        );
        assert!(reason(check(&claim_, &circular)).contains("other label"));
    }

    #[test]
    fn a_prediction_may_not_read_its_outcome() {
        let claim_ = claim("sales", &["promo"], SampleShape::PairedLosses);
        let leaky = print(
            &[
                ("block", &["week"]),
                ("outcome", &["sales"]),
                ("prediction", &["promo", "sales"]),
            ],
            QueryRoles::default(),
        );
        assert!(reason(check(&claim_, &leaky)).contains("group label"));
        let honest = print(
            &[
                ("block", &["week"]),
                ("outcome", &["sales"]),
                ("prediction", &["promo"]),
            ],
            QueryRoles::default(),
        );
        assert!(check(&claim_, &honest).is_ok());
    }
}
