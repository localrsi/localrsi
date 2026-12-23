//! Column roles read from the sealed AST (P2-C1, P2-H2). Names are resolved by the guard, so an
//! alias, a CTE or a set operation cannot hide what a column is used for.

use localrsi_types::data::{BaseColumn, QueryRoles, Selection};

use super::fixture::{seal, table_ref};

fn roles(sql: &str) -> QueryRoles {
    match seal(sql) {
        Ok(sealed) => sealed.fingerprint().roles.clone(),
        Err(error) => panic!("{sql}: {error}"),
    }
}

fn column(table: &str, column: &str) -> BaseColumn {
    BaseColumn {
        table: table_ref(table),
        column: column.to_owned(),
    }
}

fn names(columns: &[BaseColumn]) -> Vec<String> {
    columns
        .iter()
        .map(|c| format!("{}.{}", c.table, c.column))
        .collect()
}

fn output(roles: &QueryRoles, name: &str) -> Vec<String> {
    roles
        .outputs
        .iter()
        .find(|output| output.name == name)
        .map(|output| names(&output.reads))
        .unwrap_or_else(|| panic!("no output {name}"))
}

/// The repro of P2-C1: the group is defined by the outcome.
#[test]
fn a_group_label_built_from_the_measure_reads_the_measure() {
    let found = roles(
        "SELECT CASE WHEN amount > 100 THEN 'a' ELSE 'b' END AS grp, count(*) AS n, \
         avg(amount) AS mean, var_samp(amount) AS variance FROM orders GROUP BY 1",
    );
    assert_eq!(output(&found, "grp"), ["orders.amount"]);
    assert_eq!(output(&found, "mean"), ["orders.amount"]);
    assert!(output(&found, "n").is_empty());
    assert_eq!(names(&found.grouping), ["orders.amount"]);
    assert_eq!(names(&found.aggregated), ["orders.amount"]);
    assert!(found.selection.is_empty());
}

#[test]
fn lineage_follows_ctes_derived_tables_and_aliases() {
    let found = roles(
        "WITH x AS (SELECT CASE WHEN status = 'paid' THEN 'a' ELSE 'b' END AS g, amount AS v \
         FROM orders) SELECT q.g AS grp, count(*) AS n, avg(q.v) AS mean, \
         var_samp(q.v) AS variance FROM (SELECT g, v FROM x) AS q GROUP BY q.g",
    );
    assert_eq!(output(&found, "grp"), ["orders.status"]);
    assert_eq!(output(&found, "mean"), ["orders.amount"]);
    assert_eq!(names(&found.grouping), ["orders.status"]);
    assert_eq!(names(&found.aggregated), ["orders.amount"]);
}

/// The shape of every TrapBench claim: a union of two branches whose groups are predicates.
#[test]
fn a_union_of_two_filtered_branches_groups_by_its_predicates() {
    let inner = "SELECT CASE WHEN status = 'paid' THEN 1 ELSE 0 END AS hit, amount AS y \
                 FROM orders WHERE amount IS NOT NULL";
    let side = |label: &str, hit: u8| {
        format!(
            "SELECT '{label}' AS grp, COUNT(*) AS n, AVG(q.y) AS mean, VAR_SAMP(q.y) AS variance \
             FROM ({inner}) AS q WHERE q.hit = {hit}"
        )
    };
    let sql = format!(
        "{} UNION ALL {} ORDER BY grp",
        side("a_in", 1),
        side("b_out", 0)
    );
    let found = roles(&sql);
    assert!(output(&found, "grp").is_empty());
    assert_eq!(output(&found, "mean"), ["orders.amount"]);
    // The null test reads no value, so the measure is in no predicate.
    assert_eq!(names(&found.predicates), ["orders.status"]);
    assert!(found.selection.is_empty(), "{:?}", found.selection);
}

/// The repro of P2-H2: a winner chosen on the rows the query runs on.
#[test]
fn a_winner_chosen_in_a_cte_is_selection_and_reaches_the_subquery() {
    let found = roles(
        "WITH best AS (SELECT region FROM customers GROUP BY region \
         ORDER BY avg(score) DESC LIMIT 1) \
         SELECT CASE WHEN region = (SELECT region FROM best) THEN 'best' ELSE 'rest' END AS grp, \
         count(*) AS n, avg(score) AS mean, var_samp(score) AS variance FROM customers GROUP BY 1",
    );
    assert!(found.selection.contains(&Selection::Limit));
    assert!(found.selection.contains(&Selection::OrderBy));
    assert!(
        found.subqueries.contains(&column("customers", "score")),
        "{:?}",
        found.subqueries
    );
    // The label depends on the subquery, and so on the measure.
    assert!(output(&found, "grp").contains(&"customers.score".to_owned()));
}

#[test]
fn ranking_windows_limits_and_inner_orders_are_selection() {
    let ranked = roles(
        "SELECT q.region AS grp, count(*) AS n FROM (SELECT region, \
         row_number() OVER (PARTITION BY region ORDER BY score DESC) AS r FROM customers) AS q \
         WHERE q.r <= 3 GROUP BY q.region",
    );
    assert!(ranked.selection.contains(&Selection::RankingWindow));
    assert!(ranked.ordering.contains(&column("customers", "score")));
    assert!(ranked.grouping.contains(&column("customers", "region")));
    let limited = roles("SELECT region AS grp, count(*) AS n FROM customers GROUP BY 1 LIMIT 5");
    assert_eq!(limited.selection, [Selection::Limit]);
    // At the top, without a limit, an order of output names is presentation.
    let shown = roles("SELECT region AS grp, count(*) AS n FROM customers GROUP BY 1 ORDER BY grp");
    assert!(shown.selection.is_empty());
    let by_value =
        roles("SELECT region AS grp, count(*) AS n FROM customers GROUP BY 1 ORDER BY avg(score)");
    assert_eq!(by_value.selection, [Selection::OrderBy]);
}

#[test]
fn predicates_include_having_join_and_filter_but_not_null_tests() {
    let found = roles(
        "SELECT c.region AS grp, count(*) FILTER (WHERE o.status = 'paid') AS n \
         FROM orders o JOIN customers c ON c.customer_id = o.customer_id \
         WHERE o.amount IS NOT NULL GROUP BY c.region HAVING avg(o.amount) > 10",
    );
    assert_eq!(
        names(&found.predicates),
        [
            "customers.customer_id",
            "orders.amount",
            "orders.customer_id",
            "orders.status"
        ]
    );
    let count_only = roles("SELECT region AS grp, count(*) AS n FROM customers GROUP BY 1");
    assert!(count_only.aggregated.is_empty());
    assert!(count_only.predicates.is_empty());
}

#[test]
fn ordered_set_aggregates_measure_their_order() {
    let found = roles(
        "SELECT region AS grp, percentile_cont(0.5) WITHIN GROUP (ORDER BY score) AS median \
         FROM customers GROUP BY 1",
    );
    assert_eq!(names(&found.aggregated), ["customers.score"]);
    assert!(found.ordering.is_empty());
}
