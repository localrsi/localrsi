//! Does a claim's SQL measure what its lineage says, without choosing groups by the outcome or
//! re-choosing a winner on the rows it runs on? (`05` sections 5.2 and 6, P2-C1, P2-H2, P2-H5.)
//!
//! The facts come from the guard, which read them from the sealed AST
//! ([`localrsi_types::data::QueryRoles`], [`localrsi_types::data::QueryParts`]). A fact that the
//! guard could not prove counts against the claim. The rules, for a measure `m`:
//!
//! | Rule | Why |
//! | :--- | :--- |
//! | The claim's table is read, and its rows can be followed to the sample | The falsifiers rebuild the contrast on it, and its entities are counted there |
//! | No transform | Code could write the groups from the outcome, on both partitions |
//! | No `LIMIT`, inner `ORDER BY`, window, `DISTINCT ON` or filter on the groups | Would pick a winner again on the Vault |
//! | The value columns read `m` of the right table and nothing else | The headline names `m` |
//! | `n` counts, the mean averages, the variance is one of the same rows and values | A literal is no evidence |
//! | `*` is the mean number of rows per bucket, and nothing else | A row count has no outcome column |
//! | No label, grouping, row filter or expression subquery reads `m` | Groups by the outcome are circular |
//! | The labels are told apart by every feature, and by nothing else but the event time | The falsifiers see only what the lineage names |
//! | `m` is neither a feature nor part of the entity key, and the key is one of the ontology | Either would switch falsifiers off |
//!
//! A contingency table is the one shape whose labels may read `m`: exactly one of them, and the
//! two may not share a column.

use localrsi_types::{
    data::{
        BaseColumn, OntologyGraph, OutputForm, OutputRole, QueryFingerprint, QueryRoles, Selection,
        VisibleSchema,
    },
    error::VerifyError,
    verify::{Claim, SampleShape},
};

use crate::names;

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
        // outcome it predicts. So must the block, which only says when the row happened.
        SampleShape::PairedLosses => (names(&["prediction", "block"]), names(&["outcome"])),
    }
}

fn output<'a>(roles: &'a QueryRoles, name: &str) -> Result<&'a OutputRole, VerifyError> {
    let mut outputs = roles.outputs.iter();
    outputs
        .find(|output| output.name == name)
        .ok_or_else(|| refuse(format!("the SQL has no output column `{name}`")))
}

fn list(columns: &[BaseColumn]) -> String {
    let names: Vec<String> = columns
        .iter()
        .map(|c| format!("{}.{}", c.table, c.column))
        .collect();
    names.join(", ")
}

const fn selects(selection: Selection) -> &'static str {
    match selection {
        Selection::Limit => "a LIMIT or an OFFSET",
        Selection::OrderBy => "an inner ORDER BY",
        Selection::RankingWindow | Selection::Window => "a window function",
        Selection::DistinctOn => "DISTINCT ON",
        Selection::Having => "a filter on the groups it compares",
    }
}

pub(crate) fn check(
    claim: &Claim,
    fingerprint: &QueryFingerprint,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
) -> Result<(), VerifyError> {
    let lineage = &claim.lineage;
    let roles = &fingerprint.roles;
    if !fingerprint.tables.contains(&lineage.entity) {
        return Err(refuse(format!(
            "the SQL does not read the claim's table `{}`",
            lineage.entity
        )));
    }
    if claim.measurement.transform.is_some() {
        return Err(refuse(
            "the sample of a claim may not pass through a transform: it could write the groups \
             from the outcome; compute them in the SQL",
        ));
    }
    if let Some(selection) = roles.selection.first() {
        return Err(refuse(format!(
            "the SQL uses {}, which chooses rows or groups from the data it runs on",
            selects(*selection)
        )));
    }
    names::check_key(lineage, schema, ontology)?;
    let named = |name: &String| names::resolve(name, &lineage.entity, schema, &fingerprint.tables);
    let features = lineage
        .features
        .iter()
        .map(named)
        .collect::<Result<Vec<_>, _>>()?;
    let measure = if lineage.measure == ROW_COUNT {
        None
    } else {
        Some(named(&lineage.measure)?)
    };
    if let Some(measure) = &measure {
        if measure.table == lineage.entity && lineage.entity_key.contains(&measure.column) {
            return Err(refuse("the measure is part of the entity key"));
        }
        if features.contains(measure) {
            return Err(refuse("the measure is also a feature"));
        }
    }
    let shape = claim.measurement.shape;
    let (labels, values) = columns(shape, roles);
    let values = values
        .iter()
        .map(|name| output(roles, name))
        .collect::<Result<Vec<_>, _>>()?;
    let labels = labels
        .iter()
        .map(|name| output(roles, name))
        .collect::<Result<Vec<_>, _>>()?;
    match &measure {
        None => row_count(claim, roles, &values)?,
        Some(measure) => {
            measured(shape, measure, roles, &values)?;
            circular(shape, measure, roles, &labels)?;
        }
    }
    units(claim, fingerprint, schema, ontology)?;
    contrast(claim, &features, measure.as_ref(), &labels, ontology)
}

/// `n` counts every eligible row, and everything next to it summarizes the same rows.
///
/// The guard gives a count that chooses its rows, `count(*) FILTER (WHERE …)` or
/// `count(CASE WHEN y = 0 THEN 1 END)`, no count form, and an aggregate with a `FILTER` rows of
/// its own (P5-C2a-fix3 #1).
fn same_rows(n: &OutputRole, values: &[&OutputRole]) -> Result<(), VerifyError> {
    if !matches!(n.form, OutputForm::Rows | OutputForm::Count) {
        return Err(refuse(
            "`n` must be count(*) or count of the measured column, with no FILTER and no CASE, \
             and nothing else",
        ));
    }
    if values
        .iter()
        .any(|value| value.population == 0 || value.population != n.population)
    {
        return Err(refuse(
            "`n` and the values next to it must summarize the same rows, with no FILTER on any \
             of them",
        ));
    }
    Ok(())
}

/// The mean and the variance are those of one value.
fn moments(roles: &QueryRoles) -> Result<(), VerifyError> {
    let (n, mean, variance) = (
        output(roles, "n")?,
        output(roles, "mean")?,
        output(roles, "variance")?,
    );
    if mean.form != OutputForm::Mean {
        return Err(refuse("`mean` must be avg of the measured column"));
    }
    if variance.form != OutputForm::Variance {
        return Err(refuse(
            "`variance` must be var_samp of the measured column (a standard deviation is no \
             variance; square it)",
        ));
    }
    if mean.argument != variance.argument {
        return Err(refuse(
            "`mean` and `variance` must summarize the same expression",
        ));
    }
    if n.form == OutputForm::Count && n.argument != mean.argument {
        return Err(refuse("`n` must count the values that `mean` averages"));
    }
    same_rows(n, &[mean, variance])
}

/// The volume template: the mean of `count(*)` over buckets of an inner query.
fn row_count(claim: &Claim, roles: &QueryRoles, values: &[&OutputRole]) -> Result<(), VerifyError> {
    if claim.measurement.shape != SampleShape::GroupedMoments {
        return Err(refuse(
            "a row count is compared by its mean per bucket: n, mean and variance of an inner \
             count(*)",
        ));
    }
    let mut read: Vec<BaseColumn> = roles.aggregated.clone();
    read.extend(values.iter().flat_map(|value| value.reads.iter().cloned()));
    if !read.is_empty() {
        return Err(refuse(format!(
            "a row count may aggregate nothing but count(*), and the SQL measures {}",
            list(&read)
        )));
    }
    moments(roles)?;
    if values.iter().any(|value| !value.counts_rows) {
        return Err(refuse(
            "a row count must average the count(*) of an inner query",
        ));
    }
    if roles.filters_by_count {
        return Err(refuse(
            "a filter on a number of rows chooses the buckets by the outcome",
        ));
    }
    Ok(())
}

/// The values are the measure, computed the way the shape says.
fn measured(
    shape: SampleShape,
    measure: &BaseColumn,
    roles: &QueryRoles,
    values: &[&OutputRole],
) -> Result<(), VerifyError> {
    for value in values {
        if value.reads.is_empty() {
            return Err(refuse(format!(
                "`{}` does not measure `{}`",
                value.name,
                list(std::slice::from_ref(measure))
            )));
        }
        if let Some(other) = value.reads.iter().find(|column| *column != measure) {
            return Err(refuse(format!(
                "the claim says it measures `{}.{}`, and the SQL measures `{}.{}`",
                measure.table, measure.column, other.table, other.column
            )));
        }
        if value.counts_rows && value.form != OutputForm::Count {
            return Err(refuse(format!(
                "`{}` depends on a number of rows, which is not `{}`",
                value.name, measure.column
            )));
        }
    }
    // A count beside the values may skip rows without a value, and nothing else.
    let counts = |n: &OutputRole| {
        if n.reads.iter().all(|column| column == measure) {
            Ok(())
        } else {
            Err(refuse(format!(
                "`n` counts by {}, which is not what is measured",
                list(&n.reads)
            )))
        }
    };
    match shape {
        SampleShape::GroupedMoments => {
            counts(output(roles, "n")?)?;
            moments(roles)
        }
        SampleShape::GroupedCounts => {
            let (n, successes) = (output(roles, "n")?, output(roles, "successes")?);
            if !matches!(successes.form, OutputForm::Sum | OutputForm::Count) {
                return Err(refuse(
                    "`successes` must be the sum of a value that is 0 or 1",
                ));
            }
            counts(n)?;
            // A proportion is `successes / n`: `n` is every row of the arm, or exactly the rows
            // whose value `successes` adds up. `count(y)` beside `sum(CASE WHEN y IS NULL …)`
            // counts other rows than the ones it is divided into (P5-C2a-fix3 #1).
            if n.form == OutputForm::Count && n.argument != successes.argument {
                return Err(refuse(
                    "`n` must be count(*), or count the values that `successes` sums",
                ));
            }
            same_rows(n, &[successes])
        }
        SampleShape::Contingency => {
            let n = output(roles, "n")?;
            if n.form != OutputForm::Rows {
                return Err(refuse("`n` must be count(*)"));
            }
            Ok(())
        }
        SampleShape::GroupedValues
        | SampleShape::Pairs
        | SampleShape::Design
        | SampleShape::PairedLosses => {
            let whole = values.iter().all(|value| {
                matches!(
                    value.form,
                    OutputForm::Value | OutputForm::Sum | OutputForm::Mean
                )
            });
            if whole {
                Ok(())
            } else {
                Err(refuse(
                    "the value must be the measured column, its sum or its mean, and the same \
                     in every branch of a UNION",
                ))
            }
        }
    }
}

/// No role that forms the groups reads the measure.
fn circular(
    shape: SampleShape,
    measure: &BaseColumn,
    roles: &QueryRoles,
    labels: &[&OutputRole],
) -> Result<(), VerifyError> {
    let reads = |label: &OutputRole| {
        label.reads.contains(measure)
            || label.contrast.contains(measure)
            || label.links.iter().flatten().any(|column| column == measure)
    };
    let refused = |role: &str| {
        refuse(format!(
            "the {role} reads the measure `{}`, so the groups depend on the outcome",
            measure.column
        ))
    };
    let outcomes = labels.iter().filter(|label| reads(label)).count();
    if shape == SampleShape::Contingency {
        match outcomes {
            1 => {}
            0 => {
                return Err(refuse(format!(
                    "no label of the table is `{}`",
                    measure.column
                )));
            }
            _ => return Err(refused("other label")),
        }
    } else {
        if outcomes > 0 {
            return Err(refused("group label"));
        }
        if roles.grouping.contains(measure) {
            return Err(refused("grouping"));
        }
    }
    if roles.predicates.contains(measure) {
        return Err(refused("row filter"));
    }
    if roles.subqueries.contains(measure) {
        return Err(refused("subquery"));
    }
    Ok(())
}

/// The measured rows must still say which entity they belong to (P2-H3).
fn units(
    claim: &Claim,
    fingerprint: &QueryFingerprint,
    schema: &VisibleSchema,
    ontology: &OntologyGraph,
) -> Result<(), VerifyError> {
    let entity = &claim.lineage.entity;
    let Some(parts) = &fingerprint.parts else {
        return Err(refuse(
            "the SQL has a construct whose rows cannot be followed, like a recursive query",
        ));
    };
    let Some(rows) = parts.measured.iter().find(|rows| rows.table == *entity) else {
        return Err(refuse(format!(
            "the measured rows cannot be followed back to `{entity}`; aggregate it once, at the \
             outermost level, and do not join it to itself"
        )));
    };
    let Some(key) = names::unit_key(entity, schema, ontology) else {
        return Ok(());
    };
    let kept = key.iter().all(|column| rows.columns.contains(column));
    // Each row of the table is its own entity, and an aggregation puts it into one group.
    let single = names::table(schema, entity).is_some_and(|table| {
        !table.primary_key.is_empty() && table.primary_key.iter().all(|c| key.contains(c))
    });
    if kept || single {
        return Ok(());
    }
    Err(refuse(format!(
        "an inner aggregation loses the entity key ({}), so repeated entities cannot be counted; \
         group by it",
        key.join(", ")
    )))
}

/// The groups differ in the features, and in nothing the lineage does not name.
fn contrast(
    claim: &Claim,
    features: &[BaseColumn],
    measure: Option<&BaseColumn>,
    labels: &[&OutputRole],
    ontology: &OntologyGraph,
) -> Result<(), VerifyError> {
    let lineage = &claim.lineage;
    let is_time = |column: &BaseColumn| {
        if column.table == lineage.entity {
            return lineage.event_time.as_ref() == Some(&column.column);
        }
        // The day of a calendar, or the time of a related event.
        ontology.entities.iter().any(|entity| {
            entity.table == column.table && entity.event_time.as_ref() == Some(&column.column)
        })
    };
    if let Some(label) = labels.iter().find(|label| label.counts_rows) {
        return Err(refuse(format!(
            "`{}` depends on a number of rows, which no feature can name",
            label.name
        )));
    }
    if claim.measurement.shape == SampleShape::Contingency
        && let [a, b] = labels
        && let Some(both) = (a.reads.iter().chain(&a.contrast))
            .find(|column| b.reads.contains(column) || b.contrast.contains(column))
    {
        return Err(refuse(format!(
            "both labels of the table read `{}.{}`, so they are associated whatever the data says",
            both.table, both.column
        )));
    }
    // A link that only the ontology knows compares nothing. Any other pair of columns that must be
    // equal tells the groups apart.
    for [a, b] in labels.iter().flat_map(|label| &label.links) {
        let leads = |from: &BaseColumn, to: &BaseColumn| {
            ontology.relations.iter().any(|link| {
                let mut pairs = link.from_columns.iter().zip(&link.to_columns);
                link.from == from.table
                    && link.to == to.table
                    && pairs.any(|(x, y)| *x == from.column && *y == to.column)
            })
        };
        if !leads(a, b) && !leads(b, a) {
            return Err(refuse(format!(
                "the groups depend on whether `{}.{}` equals `{}.{}`, and the ontology has no such \
                 link",
                a.table, a.column, b.table, b.column
            )));
        }
    }
    let outcome = |label: &OutputRole| measure.is_some_and(|m| label.contrast.contains(m));
    let mut defining: Vec<&BaseColumn> = Vec::new();
    for label in labels {
        if claim.measurement.shape == SampleShape::PairedLosses && label.name == "block" {
            if label.contrast.is_empty() || !label.contrast.iter().all(is_time) {
                return Err(refuse(
                    "`block` must be made of the event time of the ontology and nothing else",
                ));
            }
            continue;
        }
        if outcome(label) {
            if let Some(other) = label
                .contrast
                .iter()
                .find(|column| Some(*column) != measure)
            {
                return Err(refuse(format!(
                    "the outcome label also reads `{}.{}`",
                    other.table, other.column
                )));
            }
            continue;
        }
        defining.extend(&label.contrast);
    }
    for (feature, written) in features.iter().zip(&lineage.features) {
        if !defining.contains(&feature) {
            return Err(refuse(format!(
                "the SQL does not compare by the feature `{written}`"
            )));
        }
    }
    if let Some(other) = defining
        .iter()
        .find(|column| !features.contains(column) && !is_time(column))
    {
        return Err(refuse(format!(
            "the groups also differ in `{}.{}`, which the claim does not name as a feature",
            other.table, other.column
        )));
    }
    if defining.is_empty() {
        return Err(refuse("the groups do not differ in any column"));
    }
    if features.is_empty() && lineage.window.is_none() {
        return Err(refuse(
            "the claim names no feature and no window, so nothing says what is compared",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use localrsi_types::{
        data::{OntologyGraph, OutputForm as F, OutputRole, Selection},
        id::ContentHash,
        redact::Redacted,
        sandbox::TransformSpec,
        verify::StatTest,
    };

    use super::*;
    use crate::testing::{base, claim_on, clinic, fingerprint, table_ref};

    const MOMENTS: SampleShape = SampleShape::GroupedMoments;

    fn role(name: &str, reads: &[&str], form: F) -> OutputRole {
        let columns: Vec<BaseColumn> = reads.iter().map(|r| base(r)).collect();
        let aggregate = !matches!(form, F::Constant | F::Value);
        OutputRole {
            name: name.to_owned(),
            contrast: columns.clone(),
            links: Vec::new(),
            argument: 7,
            population: u64::from(aggregate),
            reads: columns,
            form,
            counts_rows: false,
        }
    }

    /// `grp`, `count(*)`, `avg` and `var_samp` of one column.
    fn summary(group: &[&str], measure: &str) -> Vec<OutputRole> {
        vec![
            role("grp", group, F::Value),
            role("n", &[], F::Rows),
            role("mean", &[measure], F::Mean),
            role("variance", &[measure], F::Variance),
        ]
    }

    fn honest(group: &[&str], measure: &str) -> QueryRoles {
        QueryRoles {
            outputs: summary(group, measure),
            aggregated: vec![base(measure)],
            grouping: group.iter().map(|g| base(g)).collect(),
            ..QueryRoles::default()
        }
    }

    fn verdict(claim: &Claim, roles: QueryRoles) -> Result<(), VerifyError> {
        let (schema, ontology) = clinic();
        check(claim, &fingerprint(roles, &schema), &schema, &ontology)
    }

    fn refused(claim: &Claim, roles: QueryRoles) -> String {
        match verdict(claim, roles) {
            Err(VerifyError::ClaimRoles { reason }) => reason,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn an_honest_comparison_passes() {
        let claim = claim_on("cost", &["ward"], MOMENTS);
        verdict(&claim, honest(&["ward"], "cost")).unwrap();
        // The same names, written out.
        let claim = claim_on("visits.cost", &["visits.ward"], MOMENTS);
        verdict(&claim, honest(&["ward"], "cost")).unwrap();
        // A column of a parent.
        let claim = claim_on("cost", &["patients.region"], MOMENTS);
        verdict(&claim, honest(&["patients.region"], "cost")).unwrap();
        // Filters on other columns say which rows are compared.
        let mut filtered = honest(&["ward"], "cost");
        filtered.predicates = vec![base("severity")];
        verdict(&claim_on("cost", &["ward"], MOMENTS), filtered).unwrap();
    }

    /// P2-C1: the repro, declared as a row count and as the outcome.
    #[test]
    fn a_group_built_from_the_outcome_is_refused_whatever_the_claim_calls_it() {
        let circular = || honest(&["cost"], "cost");
        let as_count = refused(&claim_on("*", &[], MOMENTS), circular());
        assert!(as_count.contains("count(*)"), "{as_count}");
        let as_outcome = refused(&claim_on("cost", &[], MOMENTS), circular());
        assert!(as_outcome.contains("group label"), "{as_outcome}");
        let as_feature = refused(&claim_on("cost", &["cost"], MOMENTS), circular());
        assert!(as_feature.contains("also a feature"), "{as_feature}");
    }

    #[test]
    fn the_declared_measure_must_be_what_the_sql_measures() {
        let why = refused(
            &claim_on("cost", &["ward"], MOMENTS),
            honest(&["ward"], "severity"),
        );
        assert!(why.contains("visits.severity"), "{why}");
    }

    fn volume(group: &[&str]) -> QueryRoles {
        let mut outputs = summary(group, "cost");
        for output in &mut outputs[2..] {
            output.reads.clear();
            output.contrast.clear();
            output.counts_rows = true;
        }
        QueryRoles {
            outputs,
            grouping: group.iter().map(|g| base(g)).collect(),
            ..QueryRoles::default()
        }
    }

    /// 11e section 1, `measure: "*"`: only the mean number of rows per bucket.
    #[test]
    fn a_row_count_is_the_mean_of_an_inner_count_and_nothing_else() {
        let claim = claim_on("*", &["ward"], MOMENTS);
        verdict(&claim, volume(&["ward"])).unwrap();
        let mut literal = volume(&["ward"]);
        literal.outputs[2].counts_rows = false;
        assert!(refused(&claim, literal).contains("inner"));
        let mut chosen = volume(&["ward"]);
        chosen.filters_by_count = true;
        assert!(refused(&claim, chosen).contains("chooses the buckets"));
        for shape in [
            SampleShape::GroupedCounts,
            SampleShape::Contingency,
            SampleShape::GroupedValues,
            SampleShape::Pairs,
            SampleShape::Design,
            SampleShape::PairedLosses,
        ] {
            let mut roles = volume(&["ward"]);
            for name in [
                "successes",
                "row_label",
                "col_label",
                "value",
                "x",
                "y",
                "prediction",
                "block",
                "outcome",
            ] {
                roles.outputs.push(role(name, &[], F::Value));
            }
            let why = refused(&claim_on("*", &["ward"], shape), roles);
            assert!(why.contains("mean per bucket"), "{shape:?}: {why}");
        }
    }

    /// 11e section 1: `SELECT x AS row_label, x AS col_label, count(*) AS n`.
    #[test]
    fn a_table_of_one_column_against_itself_is_refused() {
        let twice = || QueryRoles {
            outputs: vec![
                role("row_label", &["ward"], F::Value),
                role("col_label", &["ward"], F::Value),
                role("n", &[], F::Rows),
            ],
            grouping: vec![base("ward")],
            ..QueryRoles::default()
        };
        let shape = SampleShape::Contingency;
        refused(&claim_on("*", &["ward"], shape), twice());
        refused(&claim_on("ward", &["ward"], shape), twice());
        refused(&claim_on("ward", &[], shape), twice());
        // Both labels share a column next to the outcome.
        let mut shared = twice();
        shared.outputs[0] = role("row_label", &["severity"], F::Value);
        shared.outputs[1] = role("col_label", &["readmitted", "severity"], F::Value);
        let why = refused(&claim_on("readmitted", &["severity"], shape), shared);
        assert!(why.contains("both labels"), "{why}");
        let mut good = twice();
        good.outputs[1] = role("col_label", &["readmitted"], F::Value);
        good.grouping.push(base("readmitted"));
        verdict(&claim_on("readmitted", &["ward"], shape), good.clone()).unwrap();
        // And a table without the outcome.
        let why = refused(&claim_on("cost", &["ward"], shape), good);
        assert!(why.contains("no label"), "{why}");
    }

    /// 11e section 1: `1000000 AS n, avg(y) AS mean, 0.000001 AS variance`.
    #[test]
    fn fabricated_summary_statistics_are_refused() {
        let claim = claim_on("cost", &["ward"], MOMENTS);
        let with = |at: usize, output: OutputRole| {
            let mut roles = honest(&["ward"], "cost");
            roles.outputs[at] = output;
            roles
        };
        let refused_with = |at, output| refused(&claim, with(at, output));
        assert!(refused_with(1, role("n", &[], F::Constant)).contains("`n` must be count"));
        refused_with(3, role("variance", &[], F::Constant));
        // The column is read, and the value is still made up: `0 * var_samp(y) + 0.000001`.
        assert!(refused_with(3, role("variance", &["cost"], F::Other)).contains("var_samp"));
        assert!(refused_with(2, role("mean", &["cost"], F::Sum)).contains("avg"));
        assert!(refused_with(1, role("n", &["cost"], F::Other)).contains("`n` must be count"));
        // `n` counts by another column, or the rows of another relation.
        assert!(
            refused_with(1, role("n", &["severity"], F::Count)).contains("not what is measured")
        );
        let mut elsewhere = role("n", &[], F::Rows);
        elsewhere.population = 2;
        assert!(refused_with(1, elsewhere).contains("the same rows"));
        let mut other = role("variance", &["cost"], F::Variance);
        other.argument = 8;
        assert!(refused_with(3, other).contains("the same expression"));

        let shape = SampleShape::GroupedCounts;
        let claim = claim_on("readmitted", &["ward"], shape);
        let rates = |n: OutputRole, successes: OutputRole| QueryRoles {
            outputs: vec![role("grp", &["ward"], F::Value), n, successes],
            aggregated: vec![base("readmitted")],
            grouping: vec![base("ward")],
            ..QueryRoles::default()
        };
        let sum = || role("successes", &["readmitted"], F::Sum);
        verdict(&claim, rates(role("n", &[], F::Rows), sum())).unwrap();
        refused(&claim, rates(role("n", &[], F::Constant), sum()));
        for made_up in [F::Constant, F::Other, F::Mean] {
            let successes = role("successes", &["readmitted"], made_up);
            refused(&claim, rates(role("n", &[], F::Rows), successes));
        }
    }

    /// P5-C2a-fix3 #1: `count(CASE WHEN y = 0 THEN 1 END) AS n, sum(y) AS successes` divides the
    /// successes by the failures. The guard gives such a count no count form and other rows; a
    /// count of another expression than the one summed is refused as well.
    #[test]
    fn a_proportion_is_divided_by_every_row_it_counts() {
        let claim = claim_on("readmitted", &["ward"], SampleShape::GroupedCounts);
        let rates = |n: OutputRole| QueryRoles {
            outputs: vec![
                role("grp", &["ward"], F::Value),
                n,
                role("successes", &["readmitted"], F::Sum),
            ],
            aggregated: vec![base("readmitted")],
            grouping: vec![base("ward")],
            ..QueryRoles::default()
        };
        // `count(readmitted)` beside `sum(readmitted)`: the same values.
        verdict(&claim, rates(role("n", &["readmitted"], F::Count))).unwrap();
        // `count(CASE WHEN readmitted IS NULL THEN 1 END)`: rows that `successes` does not sum.
        let mut failures = role("n", &["readmitted"], F::Count);
        failures.argument = 8;
        let why = refused(&claim, rates(failures));
        assert!(
            why.contains("count the values that `successes` sums"),
            "{why}"
        );
        // A count with a FILTER or a CASE, as the guard describes it.
        let why = refused(&claim, rates(role("n", &["readmitted"], F::Other)));
        assert!(why.contains("no FILTER and no CASE"), "{why}");
        let mut chosen = role("n", &[], F::Rows);
        chosen.population = 9;
        let why = refused(&claim, rates(chosen));
        assert!(why.contains("the same rows"), "{why}");
    }

    /// 11e section 1: a transform that writes `grp` from `y`.
    #[test]
    fn a_transform_between_the_query_and_the_test_is_refused() {
        let mut claim = claim_on("cost", &["ward"], SampleShape::GroupedValues);
        claim.test = StatTest::MannWhitneyU;
        let roles = || QueryRoles {
            outputs: vec![
                role("grp", &["ward"], F::Value),
                role("value", &["cost"], F::Value),
            ],
            ..QueryRoles::default()
        };
        verdict(&claim, roles()).unwrap();
        claim.measurement.transform = Some(TransformSpec {
            schema_version: 1,
            source: Redacted::literal(
                "def transform(columns):\n    y = columns['value']\n    \
                 return {'grp': ['a' if v > 0 else 'b' for v in y], 'value': y}",
            ),
            code_hash: ContentHash([0; 32]),
            engine: "monty".to_owned(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        });
        let why = refused(&claim, roles());
        assert!(why.contains("transform"), "{why}");
    }

    /// 11e section 1: `A.y` declared, `B.y` measured, and names that could be either.
    #[test]
    fn a_measure_is_the_column_of_the_table_it_names() {
        // `visits.cost` and `patients.cost` both exist.
        let of_patient = || honest(&["ward"], "patients.cost");
        let why = refused(&claim_on("cost", &["ward"], MOMENTS), of_patient());
        assert!(why.contains("patients.cost"), "{why}");
        verdict(&claim_on("patients.cost", &["ward"], MOMENTS), of_patient()).unwrap();
        // `label` is in two parents and not in the claim's table.
        let why = refused(
            &claim_on("cost", &["label"], MOMENTS),
            honest(&["patients.label"], "cost"),
        );
        assert!(why.contains("write `table.column`"), "{why}");
        let why = refused(
            &claim_on("cost", &["wards.label"], MOMENTS),
            honest(&["patients.label"], "cost"),
        );
        assert!(why.contains("wards.label"), "{why}");
    }

    /// 11e section 1: `WHERE x = x`, and groups by something the claim does not mention.
    #[test]
    fn a_feature_must_tell_the_groups_apart() {
        let claim = claim_on("cost", &["ward"], MOMENTS);
        let mut proxy = honest(&["severity"], "cost");
        proxy.predicates = vec![base("ward")];
        let why = refused(&claim, proxy);
        assert!(
            why.contains("does not compare by the feature `ward`"),
            "{why}"
        );
        // Named, and next to a column that is not.
        let why = refused(&claim, honest(&["ward", "severity"], "cost"));
        assert!(why.contains("visits.severity"), "{why}");
        // The day needs no feature.
        let mut window = claim_on("cost", &[], MOMENTS);
        let days = || honest(&["visited_at"], "cost");
        assert!(refused(&window, days()).contains("no feature and no window"));
        window.lineage.window = Some((
            localrsi_types::time::UnixMillis(0),
            localrsi_types::time::UnixMillis(86_400_000),
        ));
        verdict(&window, days()).unwrap();
        let mut counted = honest(&["ward"], "cost");
        counted.outputs[0].counts_rows = true;
        assert!(refused(&claim, counted).contains("number of rows"));
    }

    /// The guard could not prove that a pair of columns is a key and its reference. It is a link if
    /// the ontology has it, and otherwise one more thing that tells the groups apart.
    #[test]
    fn a_pair_of_columns_is_a_link_only_if_the_ontology_has_it() {
        let claim = claim_on("cost", &["calls.kind"], MOMENTS);
        let with = |pair: [&str; 2]| {
            let mut roles = honest(&["calls.kind"], "cost");
            roles.outputs[0].links = vec![pair.map(base)];
            roles
        };
        verdict(&claim, with(["calls.visit_id", "visits.visit_id"])).unwrap();
        verdict(&claim, with(["visits.visit_id", "calls.visit_id"])).unwrap();
        for pair in [
            ["calls.agent", "visits.ward"],
            ["calls.visit_id", "visits.severity"],
        ] {
            assert!(refused(&claim, with(pair)).contains("no such link"));
        }
        // Not even a link may read the outcome.
        let why = refused(&claim, with(["calls.minutes", "visits.cost"]));
        assert!(why.contains("depend on the outcome"), "{why}");
    }

    /// 11e section 1: `key: ["id", "confounder"]`.
    #[test]
    fn the_entity_key_comes_from_the_ontology() {
        let with = |key: &[&str]| {
            let mut claim = claim_on("cost", &["ward"], MOMENTS);
            claim.lineage.entity_key = key.iter().map(|k| (*k).to_owned()).collect();
            claim
        };
        let roles = || honest(&["ward"], "cost");
        for key in [&["visit_id"][..], &["patient_id"], &[]] {
            verdict(&with(key), roles()).unwrap();
        }
        for key in [
            &["visit_id", "severity"][..],
            &["patient_id", "severity"],
            &["severity"],
        ] {
            let why = refused(&with(key), roles());
            assert!(why.contains("ontology"), "{key:?}: {why}");
        }
        let why = refused(&with(&["cost"]), roles());
        assert!(why.contains("ontology"), "{why}");
    }

    /// P2-H2: selection, and a subquery that reads the outcome.
    #[test]
    fn selection_and_outcome_subqueries_are_refused() {
        let claim = claim_on("cost", &["ward"], MOMENTS);
        for (selection, name) in [
            (Selection::Limit, "LIMIT"),
            (Selection::OrderBy, "ORDER BY"),
            (Selection::RankingWindow, "window"),
            (Selection::Window, "window"),
            (Selection::DistinctOn, "DISTINCT ON"),
            (Selection::Having, "filter on the groups"),
        ] {
            let mut roles = honest(&["ward"], "cost");
            roles.selection = vec![selection];
            assert!(refused(&claim, roles).contains(name));
        }
        let mut adaptive = honest(&["ward"], "cost");
        adaptive.subqueries = vec![base("cost"), base("ward")];
        assert!(refused(&claim, adaptive).contains("subquery"));
        let mut filtered = honest(&["ward"], "cost");
        filtered.predicates = vec![base("cost")];
        assert!(refused(&claim, filtered).contains("row filter"));
        let mut grouped = honest(&["ward"], "cost");
        grouped.grouping.push(base("cost"));
        assert!(refused(&claim, grouped).contains("grouping"));
    }

    #[test]
    fn a_prediction_may_not_read_its_outcome_and_a_block_is_a_time() {
        let claim = claim_on("cost", &["severity"], SampleShape::PairedLosses);
        let losses = |block: &str, prediction: &[&str]| QueryRoles {
            outputs: vec![
                role("block", &[block], F::Value),
                role("outcome", &["cost"], F::Value),
                role("prediction", prediction, F::Value),
            ],
            ..QueryRoles::default()
        };
        verdict(&claim, losses("visited_at", &["severity"])).unwrap();
        let why = refused(&claim, losses("visited_at", &["cost", "severity"]));
        assert!(why.contains("group label"), "{why}");
        let why = refused(&claim, losses("ward", &["severity"]));
        assert!(why.contains("event time"), "{why}");
    }

    /// P2-H3: rows that cannot be followed, or that lost their entity on the way.
    #[test]
    fn the_measured_rows_must_say_whose_they_are() {
        let claim = claim_on("cost", &["ward"], MOMENTS);
        let (schema, ontology) = clinic();
        let full = || fingerprint(honest(&["ward"], "cost"), &schema);
        let why = |print: QueryFingerprint, ontology: &OntologyGraph| match check(
            &claim, &print, &schema, ontology,
        ) {
            Err(VerifyError::ClaimRoles { reason }) => reason,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let mut opaque = full();
        opaque.parts = None;
        assert!(why(opaque, &ontology).contains("cannot be followed"));
        let mut lost = full();
        let parts = lost.parts.as_mut().unwrap();
        parts
            .measured
            .retain(|rows| rows.table != table_ref("visits"));
        assert!(why(lost, &ontology).contains("followed back to `visits`"));
        // An inner aggregation by ward. The patients of a ward cannot be counted any more.
        let mut merged = full();
        for rows in &mut merged.parts.as_mut().unwrap().measured {
            rows.columns = vec!["ward".to_owned()];
        }
        let mut by_patient = ontology.clone();
        by_patient.entities[0].key = vec!["patient_id".to_owned()];
        assert!(why(merged.clone(), &by_patient).contains("group by it"));
        // Each visit is an entity of its own, and is in one group.
        check(&claim, &merged, &schema, &ontology).unwrap();
        let mut elsewhere = full();
        elsewhere.tables = vec![table_ref("patients")];
        assert!(why(elsewhere, &ontology).contains("does not read"));
    }
}
