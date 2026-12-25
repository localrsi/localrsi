//! What the parts of a claim's query prove (P2-C1, P2-H3).

use localrsi_types::data::{
    BaseColumn, MeasuredRows, OutputForm, OutputRole, Partition, QueryFingerprint, Selection,
    SqlDialect,
};

use super::fixture::{describe, seal};

fn parts(sql: &str) -> QueryFingerprint {
    match describe(sql) {
        Ok(found) => found,
        Err(error) => panic!("{sql}: {error}"),
    }
}

fn output<'f>(found: &'f QueryFingerprint, name: &str) -> &'f OutputRole {
    let mut outputs = found.roles.outputs.iter();
    outputs
        .find(|output| output.name == name)
        .unwrap_or_else(|| panic!("no output {name}"))
}

fn contrast(found: &QueryFingerprint, name: &str) -> Vec<String> {
    let columns = &output(found, name).contrast;
    columns
        .iter()
        .map(|c| format!("{}.{}", c.table, c.column))
        .collect()
}

fn forms(sql: &str, names: &[&str]) -> Vec<OutputForm> {
    let found = parts(sql);
    names.iter().map(|name| output(&found, name).form).collect()
}

fn measured<'f>(found: &'f QueryFingerprint, table: &str) -> Option<&'f MeasuredRows> {
    let parts = found.parts.as_ref()?;
    parts.measured.iter().find(|rows| rows.table.name == table)
}

/// The text over the tables it names, which must pass the guard like any other query.
fn runs(found: &QueryFingerprint, sql: &str) {
    let tables = &found.parts.as_ref().expect("parts").tables;
    let bases: Vec<String> = tables
        .iter()
        .enumerate()
        .map(|(at, table)| format!("\"b{at}\" AS (SELECT * FROM {table})"))
        .collect();
    let whole = format!("WITH {} SELECT * FROM ({sql}) AS u", bases.join(", "));
    if let Err(error) = seal(&whole) {
        panic!("{whole}: {error}");
    }
}

const MOMENTS: [&str; 4] = ["grp", "n", "mean", "variance"];

#[test]
fn an_honest_summary_shows_what_each_output_computes() {
    use OutputForm::{Mean, Rows, Value, Variance};
    let honest = "SELECT status AS grp, count(*) AS n, avg(amount) AS mean, \
                  var_samp(CAST(amount AS double precision)) AS variance FROM orders GROUP BY 1";
    assert_eq!(forms(honest, &MOMENTS), [Value, Rows, Mean, Variance]);
    let found = parts(honest);
    let (n, mean, variance) = (
        output(&found, "n"),
        output(&found, "mean"),
        output(&found, "variance"),
    );
    assert_eq!(mean.argument, variance.argument);
    assert_ne!(mean.population, 0);
    assert_eq!([n.population, variance.population], [mean.population; 2]);
    assert_eq!(contrast(&found, "grp"), ["orders.status"]);
    // The same through a CTE that is passed on, and with the square of a standard deviation.
    let passed = "WITH g AS (SELECT status AS grp, count(amount) AS n, avg(amount) AS mean, \
                  power(stddev_samp(amount), 2) AS variance FROM orders GROUP BY status) \
                  SELECT grp, n, mean, variance FROM g ORDER BY grp";
    let found = parts(passed);
    let of = |name| output(&found, name);
    assert_eq!(of("n").form, OutputForm::Count);
    assert_eq!(of("variance").form, Variance);
    assert_eq!(of("variance").argument, of("mean").argument);
    assert_eq!(of("variance").population, of("n").population);
}

/// P2-C1, 11e section 1: precision that the author wrote.
#[test]
fn a_literal_in_a_summary_is_a_constant() {
    use OutputForm::{Constant, Mean, Value};
    let fabricated = "SELECT status AS grp, 1000000 AS n, avg(amount) AS mean, \
                      0.000001 AS variance FROM orders GROUP BY status";
    assert_eq!(
        forms(fabricated, &MOMENTS),
        [Value, Constant, Mean, Constant]
    );
    for (n, form) in [
        ("count(*) * 1000", OutputForm::Other),
        ("count(DISTINCT amount)", OutputForm::Other),
        ("sum(1)", OutputForm::Other),
        ("(SELECT count(*) FROM order_items)", OutputForm::Other),
        ("greatest(count(*), 1000)", OutputForm::Other),
        ("stddev_samp(amount)", OutputForm::Other),
    ] {
        let sql = format!("SELECT status AS grp, {n} AS n FROM orders GROUP BY status");
        assert_eq!(forms(&sql, &["n"]), [form], "{n}");
    }
}

/// P5-C2a-fix3 #1 and #2: a count that chooses its rows is no count, an aggregate with a
/// `FILTER` summarizes rows of its own, and a population variance is no variance.
#[test]
fn a_count_that_chooses_its_rows_and_a_population_variance_have_no_form() {
    for (n, form) in [
        ("count(*)", OutputForm::Rows),
        ("count(1)", OutputForm::Rows),
        ("count(amount)", OutputForm::Count),
        ("count(CAST(amount AS double precision))", OutputForm::Count),
        ("count(*) FILTER (WHERE amount = 0)", OutputForm::Other),
        ("count(amount) FILTER (WHERE amount = 0)", OutputForm::Other),
        ("count(CASE WHEN amount = 0 THEN 1 END)", OutputForm::Other),
        ("count(coalesce(amount, 0))", OutputForm::Other),
        ("count(NULL)", OutputForm::Other),
        ("var_pop(amount)", OutputForm::Other),
        ("power(stddev_pop(amount), 2)", OutputForm::Other),
        ("var_samp(amount)", OutputForm::Variance),
        ("power(stddev_samp(amount), 2)", OutputForm::Variance),
    ] {
        let sql = format!("SELECT status AS grp, {n} AS n FROM orders GROUP BY status");
        assert_eq!(forms(&sql, &["n"]), [form], "{n}");
    }
    let found = parts(
        "SELECT status AS grp, count(*) AS n, sum(amount) FILTER (WHERE amount > 1) AS successes \
         FROM orders GROUP BY status",
    );
    assert_eq!(output(&found, "successes").form, OutputForm::Sum);
    assert_ne!(
        output(&found, "n").population,
        output(&found, "successes").population
    );
    let same = parts(
        "SELECT status AS grp, count(amount) AS n, sum(amount) AS successes FROM orders \
         GROUP BY status",
    );
    assert_eq!(
        output(&same, "n").population,
        output(&same, "successes").population
    );
    assert_eq!(
        output(&same, "n").argument,
        output(&same, "successes").argument
    );
}

/// `n` of one set of rows does not go with the mean of another.
#[test]
fn outputs_of_different_rows_have_different_populations() {
    let joined = parts(
        "SELECT a.grp AS grp, a.n AS n, b.mean AS mean FROM \
         (SELECT status AS grp, count(*) AS n FROM orders GROUP BY status) AS a JOIN \
         (SELECT status AS grp, avg(amount) AS mean FROM orders WHERE id < 9 GROUP BY status) AS b \
         ON a.grp = b.grp",
    );
    let population = |found: &QueryFingerprint, name: &str| output(found, name).population;
    assert_ne!(population(&joined, "n"), population(&joined, "mean"));
    let twice = parts(
        "WITH g AS (SELECT status AS grp, count(*) AS n, avg(amount) AS mean FROM orders \
         GROUP BY status) SELECT a.grp AS grp, b.n AS n, a.mean AS mean FROM g AS a \
         JOIN g AS b ON a.grp < b.grp",
    );
    assert_ne!(population(&twice, "n"), population(&twice, "mean"));
    let filtered = parts(
        "SELECT status AS grp, count(*) FILTER (WHERE id < 9) AS n, avg(amount) AS mean, \
         var_samp(amount) FILTER (WHERE id < 9) AS variance FROM orders GROUP BY status",
    );
    let argument = |name| output(&filtered, name).argument;
    assert_ne!(argument("mean"), argument("variance"));
}

/// The shape of every TrapBench claim.
fn branches(a: &str, b: &str) -> String {
    let inner = "SELECT CASE WHEN status = 'paid' THEN 1 ELSE 0 END AS hit, \
                 CAST(amount AS DOUBLE PRECISION) AS y, id FROM orders WHERE amount IS NOT NULL";
    let side = |label: &str, filter: &str| {
        format!(
            "SELECT '{label}' AS grp, COUNT(*) AS n, AVG(q.y) AS mean, VAR_SAMP(q.y) AS variance \
             FROM ({inner}) AS q WHERE {filter}"
        )
    };
    format!(
        "{} UNION ALL {} ORDER BY grp",
        side("a_in", a),
        side("b_out", b)
    )
}

#[test]
fn constant_labels_contrast_what_the_filters_of_their_branches_do_not_share() {
    let found = parts(&branches("q.hit = 1", "q.hit = 0"));
    assert_eq!(contrast(&found, "grp"), ["orders.status"]);
    assert_eq!(output(&found, "grp").form, OutputForm::Value);
    assert_eq!(output(&found, "mean").form, OutputForm::Mean);
    assert_eq!(contrast(&found, "mean"), ["orders.amount"]);
    // A filter of both branches tells nothing apart, wherever it is written.
    let shared = parts(&branches(
        "q.hit = 1 AND q.id > 5",
        "(q.id > 5) AND q.hit = 0",
    ));
    assert_eq!(contrast(&shared, "grp"), ["orders.status"]);
    let hidden = parts(&branches("q.hit = 1 AND q.id > 5", "q.hit = 0"));
    assert_eq!(contrast(&hidden, "grp"), ["orders.id", "orders.status"]);
    // The branches measure two different things.
    let split = parts(
        "SELECT 'a' AS grp, amount AS value FROM orders WHERE status = 'x' UNION ALL \
         SELECT 'b', amount * 0 + 3 FROM orders WHERE status = 'y'",
    );
    assert_eq!(output(&split, "value").form, OutputForm::Other);
}

/// P2-C1, 11e section 1: `WHERE x = x` names a feature that the groups do not use.
#[test]
fn a_filter_is_no_contrast() {
    let found =
        parts("SELECT status AS grp, amount AS value FROM orders WHERE customer_id = customer_id");
    assert_eq!(contrast(&found, "grp"), ["orders.status"]);
}

#[test]
fn links_to_a_key_are_no_contrast_and_a_missing_row_is_one() {
    let exists = parts(
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.id \
         AND i.qty > 2) THEN 'a' ELSE 'b' END AS grp, o.amount AS value FROM orders o",
    );
    assert_eq!(contrast(&exists, "grp"), ["order_items.qty"]);
    let outer = parts(
        "SELECT CASE WHEN p.order_id IS NOT NULL THEN 'a' ELSE 'b' END AS grp, o.amount AS value \
         FROM orders o LEFT JOIN (SELECT DISTINCT order_id FROM order_items WHERE qty > 2) AS p \
         ON p.order_id = o.id",
    );
    assert_eq!(contrast(&outer, "grp"), ["order_items.qty"]);
    // The policy cannot know what this pair means, so it says what is compared.
    let pairs = |found: &QueryFingerprint| -> Vec<String> {
        let links = output(found, "grp").links.iter();
        let name = |c: &BaseColumn| format!("{}.{}", c.table, c.column);
        links
            .map(|[a, b]| format!("{} = {}", name(a), name(b)))
            .collect()
    };
    let unproven = parts(
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.customer_id \
         AND i.qty > 2) THEN 'a' ELSE 'b' END AS grp, o.amount AS value FROM orders o",
    );
    assert_eq!(contrast(&unproven, "grp"), ["order_items.qty"]);
    assert_eq!(
        pairs(&unproven),
        ["order_items.order_id = orders.customer_id"]
    );
    assert!(pairs(&exists).is_empty() && pairs(&outer).is_empty());
    let compared = parts(
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = o.customer_id \
         AND c.region = o.status) THEN 'a' ELSE 'b' END AS grp, o.amount AS value FROM orders o",
    );
    assert_eq!(pairs(&compared), ["customers.region = orders.status"]);
    // A number that is made from a key is no key, and tells the rows apart.
    let made = parts(
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM order_items i WHERE i.qty = h.half) THEN 'a' \
         ELSE 'b' END AS grp, h.amount AS value FROM (SELECT o.id % 2 AS half, o.amount FROM \
         orders o) AS h",
    );
    assert_eq!(contrast(&made, "grp"), ["order_items.qty", "orders.id"]);
    let counted = parts(
        "SELECT CASE WHEN k.c > 2 THEN 'a' ELSE 'b' END AS grp, o.amount AS value FROM orders o \
         JOIN (SELECT order_id, count(*) AS c FROM order_items GROUP BY order_id) AS k \
         ON k.order_id = o.id",
    );
    assert!(output(&counted, "grp").counts_rows);
}

/// P2-H3, 11e section 1: the rows after filters, joins and missing values, with their entity.
#[test]
fn measured_rows_follow_the_filters_of_the_claim() {
    let found = parts(
        "SELECT status AS grp, count(*) AS n, avg(amount) AS mean, var_samp(amount) AS variance \
         FROM orders o JOIN customers c ON c.customer_id = o.customer_id \
         WHERE c.region = 'EU' GROUP BY status",
    );
    let rows = measured(&found, "orders").expect("rows of orders");
    assert_eq!(
        rows.columns,
        ["id", "customer_id", "event_ts", "amount", "status"]
    );
    assert_eq!(
        rows.sql.get().replace('"', ""),
        "SELECT t1.status AS grp, 1 AS n, t1.amount AS mean, t1.amount AS variance, \
         t1.id AS unit_key_0, t1.customer_id AS unit_key_1, t1.event_ts AS unit_key_2, \
         t1.amount AS unit_key_3, t1.status AS unit_key_4 \
         FROM b1 AS t1 JOIN b0 AS t2 ON t2.customer_id = t1.customer_id WHERE t2.region = 'EU'"
    );
    runs(&found, rows.sql.get());
    runs(&found, found.parts.as_ref().expect("parts").body.get());
    assert!(measured(&found, "customers").is_some());
}

#[test]
fn keys_travel_through_ctes_unions_and_renamed_columns() {
    let found = parts(&branches("q.hit = 1", "q.hit = 0"));
    let rows = measured(&found, "orders").expect("rows of orders");
    assert_eq!(rows.columns.len(), 5);
    assert_eq!(rows.sql.get().matches("unit_key_4").count(), 2);
    runs(&found, rows.sql.get());
    let renamed = parts(
        "WITH s(g, v) AS (SELECT status, amount FROM orders WHERE id > 7), \
         t AS (SELECT g, v FROM s UNION ALL SELECT a.g, a.v FROM s AS a) \
         SELECT q.x AS grp, count(q.y) AS n, avg(q.y) AS mean, var_samp(q.y) AS variance \
         FROM t AS q(x, y) GROUP BY q.x",
    );
    let rows = measured(&renamed, "orders").expect("rows of orders");
    assert_eq!(rows.columns.len(), 5);
    runs(&renamed, rows.sql.get());
}

#[test]
fn an_inner_group_by_keeps_only_the_columns_it_groups_by() {
    let spend = parts(
        "SELECT c.region AS grp, count(*) AS n, avg(s.total) AS mean, var_samp(s.total) AS \
         variance FROM (SELECT customer_id, sum(amount) AS total FROM orders GROUP BY customer_id) \
         AS s JOIN customers c ON c.customer_id = s.customer_id GROUP BY c.region",
    );
    let rows = measured(&spend, "orders").expect("rows of orders");
    assert_eq!(rows.columns, ["customer_id"]);
    runs(&spend, rows.sql.get());
    // The rows that a volume claim counts are the rows under its buckets.
    let volume = parts(
        "SELECT q.status AS grp, count(*) AS n, avg(q.c) AS mean, var_samp(q.c) AS variance \
         FROM (SELECT status, CAST(event_ts AS date) AS day, CAST(count(*) AS double precision) \
         AS c FROM orders GROUP BY status, CAST(event_ts AS date)) AS q GROUP BY q.status",
    );
    let mean = output(&volume, "mean");
    assert!(mean.counts_rows && mean.contrast.is_empty());
    let rows = measured(&volume, "orders").expect("rows of orders");
    assert_eq!(rows.columns.len(), 5);
    runs(&volume, rows.sql.get());
}

#[test]
fn a_table_that_is_joined_to_itself_has_no_measured_rows_unless_the_value_names_one() {
    let clear = parts(
        "SELECT CASE WHEN b.status = 'x' THEN 'a' ELSE 'b' END AS grp, a.amount AS value \
         FROM orders a JOIN orders b ON a.customer_id = b.customer_id",
    );
    assert!(measured(&clear, "orders").is_some());
    let both = parts(
        "SELECT a.status AS grp, a.amount + b.amount AS value \
         FROM orders a JOIN orders b ON a.customer_id = b.customer_id",
    );
    assert!(measured(&both, "orders").is_none());
}

#[test]
fn a_filter_on_the_compared_groups_is_selection() {
    let having = "SELECT status AS grp, count(*) AS n FROM orders GROUP BY status \
                  HAVING count(*) > 30";
    let around = "SELECT g.grp, g.n FROM (SELECT status AS grp, count(*) AS n FROM orders \
                  GROUP BY status) AS g WHERE g.n > 30";
    for sql in [having, around] {
        let found = parts(sql);
        assert_eq!(found.roles.selection, [Selection::Having], "{sql}");
        assert!(found.roles.filters_by_count, "{sql}");
    }
    // A cohort of units is no choice among the groups.
    let cohort = parts(
        "SELECT q.g AS grp, count(*) AS n, avg(q.v) AS mean, var_samp(q.v) AS variance FROM \
         (SELECT status AS g, customer_id, sum(amount) AS v FROM orders \
         GROUP BY status, customer_id HAVING count(*) > 1) AS q GROUP BY q.g",
    );
    assert!(cohort.roles.selection.is_empty());
    assert!(cohort.roles.filters_by_count);
}

#[test]
fn what_cannot_be_followed_proves_nothing() {
    let recursive = parts(
        "WITH RECURSIVE r(g, n) AS (SELECT status, 1 FROM orders UNION ALL \
         SELECT r.g, r.n + 1 FROM r WHERE r.n < 3) SELECT g AS grp, count(*) AS n FROM r GROUP BY g",
    );
    assert!(recursive.parts.is_none());
    assert_eq!(output(&recursive, "n").form, OutputForm::Other);
}

/// `11f`, section 10: a claim is described when it is proposed, registered, tested and checked. Only
/// the first time takes the query apart, and the seal that follows finds its result too.
#[test]
fn a_claim_is_taken_apart_once() {
    let policy = super::fixture::policy(SqlDialect::Postgres);
    let sql = "WITH u AS (SELECT id, status FROM orders), v AS (SELECT id, status FROM u) \
               SELECT status AS g, count(*) AS n FROM v GROUP BY status";
    let ask = |rows| policy.describe(sql, Partition::Discovery, rows).unwrap();
    let first = ask(100);
    let (described, sealed) = (policy.described.bytes(), policy.recent.bytes());
    assert!(described > 0 && sealed > 0);
    assert_eq!(ask(100), first);
    let known = policy.seal(sql, Partition::Discovery, 100).unwrap();
    assert_eq!(known.fingerprint().sealed_hash, first.sealed_hash);
    assert_eq!(
        (policy.described.bytes(), policy.recent.bytes()),
        (described, sealed)
    );
    // Another limit is another query, and what was kept is what a new policy finds.
    assert_ne!(ask(99).sealed_hash, first.sealed_hash);
    let fresh = super::fixture::policy(SqlDialect::Postgres);
    assert_eq!(
        fresh.describe(sql, Partition::Discovery, 100).unwrap(),
        first
    );
    for n in 0..2_000 {
        let sql = format!("SELECT count(*) AS n FROM orders WHERE status = 'c{n}'");
        policy.describe(&sql, Partition::Discovery, 100).unwrap();
    }
    assert!(policy.described.bytes() <= crate::DESCRIBED_BYTES);
}
