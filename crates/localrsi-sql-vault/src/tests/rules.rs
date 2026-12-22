//! Rules of spec `04`, sections 2 and 3.5, that the matrix does not reach.

use localrsi_types::{
    data::{Partition, SqlDialect},
    error::{SqlGuardError, SqlRejection as R},
};

use super::fixture::{DIALECTS, code, policy, seal, table_ref};
use crate::SealPolicy;

fn sql(source: &str) -> String {
    match seal(source) {
        Ok(sealed) => sealed.as_sql().to_owned(),
        Err(error) => panic!("{error}: {source}"),
    }
}

/// Everything outside the guards.
fn shape(source: &str) -> String {
    let mut text = sql(source);
    while let Some(start) = text.find("(SELECT \"_b\".") {
        let end = start + text[start..].find(" OFFSET 0)").unwrap() + " OFFSET 0)".len();
        text.replace_range(start..end, "<guard>");
    }
    text
}

/// SQL-35. An agent cannot tell a withheld column from one that does not exist.
#[test]
fn withheld_and_missing_columns_look_the_same() {
    for template in [
        "SELECT # FROM orders",
        "SELECT o.# FROM orders o",
        "SELECT id FROM orders WHERE # = 1",
        "SELECT id FROM orders ORDER BY #",
        "SELECT count(*) FROM orders GROUP BY #",
        "SELECT count(*) FROM orders JOIN customers USING (#)",
        "SELECT sum(id) OVER (PARTITION BY #) FROM orders",
        "SELECT (SELECT max(#) FROM customers) FROM orders",
        "SELECT * FROM orders o JOIN customers c ON o.# = c.region",
    ] {
        let [withheld, missing] =
            ["email", "emial"].map(|name| seal(&template.replace('#', name)).unwrap_err());
        assert_eq!(withheld.code, R::UnknownColumn, "{template}");
        assert_eq!(withheld.code, missing.code, "{template}");
        let swap = |error: &SqlGuardError| error.to_string().replace("emial", "email");
        assert_eq!(swap(&withheld), swap(&missing), "{template}");
    }
    // The same holds for tables: no class, a view, a system view, or nothing at all.
    for name in ["orders_2027", "v_orders", "pg_stats", "nope"] {
        let error = seal(&format!("SELECT * FROM {name}")).unwrap_err();
        assert_eq!(
            (error.code, error.name.as_deref()),
            (R::UnknownRelation, Some(name))
        );
    }
}

/// SQL-50.
#[test]
fn every_query_has_a_row_limit() {
    let policy = policy(SqlDialect::Postgres);
    for (tail, end, row_limit) in [
        ("", "LIMIT 101", 100),
        (" LIMIT 7", "LIMIT 7", 7),
        (" LIMIT 100", "LIMIT 100", 100),
        (" LIMIT 101", "LIMIT 101", 100),
        (" LIMIT 99999999999", "LIMIT 101", 100),
        (" LIMIT 0", "LIMIT 0", 0),
        (" LIMIT ALL", "LIMIT 101", 100),
        (" LIMIT 5 OFFSET 3", "LIMIT 5 OFFSET 3", 5),
        (" OFFSET 3", "LIMIT 101 OFFSET 3", 100),
    ] {
        let source = format!("SELECT 1 AS x{tail}");
        let sealed = policy.seal(&source, Partition::Discovery, 100).unwrap();
        assert_eq!(
            sealed.as_sql(),
            format!("SELECT 1 AS \"x\" {end}"),
            "{source}"
        );
        assert_eq!(sealed.receipt().row_limit, row_limit, "{source}");
    }
    for tail in [
        "LIMIT -1",
        "LIMIT 1+1",
        "LIMIT 1.5",
        "LIMIT NULL",
        "LIMIT '1'",
        "OFFSET id",
    ] {
        let source = format!("SELECT id FROM orders {tail}");
        assert_eq!(code(&source), Some(R::LimitNotLiteral), "{source}");
    }
    // An inner limit is a part of the question. The outer one still holds.
    let nested = shape("SELECT x FROM (SELECT id AS x FROM orders LIMIT 50000) d");
    assert!(nested.contains("LIMIT 50000) AS"), "{nested}");
    assert!(nested.ends_with(" LIMIT 10001"), "{nested}");
}

/// SQL-26 to SQL-28.
#[test]
fn identifiers_are_folded_checked_and_quoted() {
    assert_eq!(
        shape("SELECT ID, \"status\" FROM Public.ORDERS"),
        r#"SELECT "t1"."id", "t1"."status" FROM <guard> AS "t1" LIMIT 10001"#
    );
    let name = |length: usize| format!("SELECT 1 AS {}", "a".repeat(length));
    assert_eq!(code(&name(63)), None);
    assert_eq!(code(&name(64)), Some(R::IdentLength));
    // The limit is in bytes.
    assert_eq!(code(&format!("SELECT 1 AS \"{}\"", "é".repeat(31))), None);
    assert_eq!(
        code(&format!("SELECT 1 AS \"{}\"", "é".repeat(32))),
        Some(R::IdentLength)
    );
    assert!(code("SELECT 1 AS \"\"").is_some());
    assert!(code("SELECT 1 AS \"a\0b\"").is_some());
    assert!(code("SELECT 'a\0b'").is_some());
    assert_eq!(code("SELECT \"ID\" FROM orders"), Some(R::UnknownColumn));
    assert_eq!(
        shape(r#"SELECT 1 AS "a""; DROP TABLE x; --""#),
        r#"SELECT 1 AS "a""; DROP TABLE x; --" LIMIT 10001"#
    );
    assert_eq!(code("SELECT /*+ SeqScan(x) */ 1"), Some(R::SelectClause));
    // No comment or odd space reaches the engine (SQL-03).
    assert_eq!(
        sql("SELECT/* a */ 1\t\r\nAS x -- tail"),
        r#"SELECT 1 AS "x" LIMIT 10001"#
    );
}

/// SQL-33.
#[test]
fn wildcards_become_visible_columns() {
    assert_eq!(
        shape("SELECT r.*, 1 AS one FROM regions r"),
        r#"SELECT "t1"."region", "t1"."label", 1 AS "one" FROM <guard> AS "t1" LIMIT 10001"#
    );
    // A column merged by `USING` appears once and is not tied to one side.
    assert_eq!(
        shape("SELECT * FROM regions JOIN customers USING (region)"),
        "SELECT \"region\", \"t1\".\"label\", \"t2\".\"customer_id\", \"t2\".\"score\" \
         FROM <guard> AS \"t1\" INNER JOIN <guard> AS \"t2\" USING(\"region\") LIMIT 10001"
    );
    for (source, expected) in [
        ("SELECT *", R::UnknownColumn),
        ("SELECT x.* FROM orders", R::UnknownRelation),
        ("SELECT orders.* FROM orders o", R::UnknownRelation),
    ] {
        assert_eq!(code(source), Some(expected), "{source}");
    }
    for option in [
        "EXCLUDE (id)",
        "EXCEPT (id)",
        "REPLACE (1 AS id)",
        "RENAME id AS x",
    ] {
        let source = format!("SELECT * {option} FROM orders");
        assert!(code(&source).is_some(), "{source}");
    }
}

/// SQL-10, SQL-16: no statement but a query.
#[test]
fn only_queries_pass() {
    for source in [
        "INSERT INTO orders (id) VALUES (1)",
        "UPDATE orders SET id = 1",
        "DELETE FROM orders",
        "MERGE INTO orders o USING regions r ON true WHEN MATCHED THEN DELETE",
        "TRUNCATE orders",
        "CREATE TABLE x (id int)",
        "CREATE TABLE x AS SELECT * FROM orders",
        "CREATE FUNCTION f() RETURNS int LANGUAGE sql AS 'SELECT 1'",
        "ALTER TABLE orders ADD COLUMN x int",
        "DROP TABLE orders",
        "GRANT ALL ON orders TO PUBLIC",
        "COPY orders TO STDOUT",
        "COPY (SELECT * FROM orders) TO '/tmp/x'",
        "CALL p()",
        "EXECUTE p",
        "DECLARE c CURSOR FOR SELECT 1",
        "FETCH ALL FROM c",
        "BEGIN",
        "COMMIT",
        "SAVEPOINT s",
        "SET search_path = public",
        "RESET ALL",
        "SHOW ALL",
        "LISTEN c",
        "NOTIFY c",
        "VACUUM orders",
        "ANALYZE orders",
        "LOCK TABLE orders",
        "REFRESH MATERIALIZED VIEW v",
        "EXPLAIN SELECT 1",
        "DISCARD ALL",
        "LOAD 'x'",
        "",
        ";",
        "   -- nothing",
    ] {
        assert!(
            matches!(code(source), Some(R::NotAQuery | R::ParseError)),
            "{source}: {:?}",
            code(source)
        );
    }
    for source in [
        "WITH x AS (UPDATE orders SET id = 1 RETURNING id) SELECT * FROM x",
        "WITH x AS (MERGE INTO orders o USING regions r ON true WHEN MATCHED THEN DELETE) SELECT 1",
        "SELECT * FROM (WITH x AS (DELETE FROM orders RETURNING id) SELECT * FROM x) d",
    ] {
        assert!(code(source).is_some(), "{source}");
    }
    assert_eq!(code("SELECT 1; SELECT 2"), Some(R::MultiStatement));
    assert_eq!(code("SELECT 1;"), None);
}

/// SQL-40. These names are dangerous. They are refused because they are not on the list.
#[test]
fn dangerous_functions_are_not_on_the_list() {
    for name in [
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_sleep",
        "pg_sleep_for",
        "pg_terminate_backend",
        "pg_reload_conf",
        "pg_advisory_lock",
        "pg_notify",
        "lo_import",
        "lo_export",
        "lo_get",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "set_config",
        "current_setting",
        "query_to_xml",
        "table_to_xml",
        "cursor_to_xml",
        "database_to_xml",
        "row_to_json",
        "to_json",
        "to_jsonb",
        "json_agg",
        "jsonb_agg",
        "json_build_object",
        "array_agg",
        "string_agg",
        "xmlagg",
        "ts_stat",
        "nextval",
        "setval",
        "currval",
        "txid_current",
        "version",
        "inet_server_addr",
        "has_table_privilege",
        "pg_get_viewdef",
        "pg_relation_size",
        "to_regclass",
        "repeat",
        "generate_series",
        "random",
        "md5",
        "sha256",
        "encode",
        "convert_to",
        "format",
        "_localrsi_entity_bucket",
        "read_parquet",
        "arrow_cast",
    ] {
        for source in [
            format!("SELECT {name}('orders')"),
            format!("SELECT {}('orders')", name.to_uppercase()),
            format!("SELECT \"{name}\"('orders')"),
            format!("SELECT id FROM orders ORDER BY {name}(status)"),
        ] {
            assert_eq!(code(&source), Some(R::ForbiddenFunction), "{source}");
        }
        for source in [
            format!("SELECT * FROM {name}('orders')"),
            format!("SELECT * FROM {name}('orders') AS f(x)"),
        ] {
            assert_eq!(code(&source), Some(R::TableFunction), "{source}");
        }
    }
    for source in ["SELECT current_user", "SELECT session_user", "SELECT now()"] {
        assert!(code(source).is_some(), "{source}");
    }
}

#[test]
fn every_listed_function_passes_in_its_own_syntax() {
    let numbers = "corr covar_samp covar_pop regr_slope regr_intercept regr_r2 regr_count";
    let aggregates = "sum avg min max stddev_samp stddev_pop var_samp var_pop";
    let scalars = [
        "abs(id)",
        "ceil(amount)",
        "floor(amount)",
        "round(amount, 1)",
        "trunc(amount)",
        "sign(id)",
        "sqrt(id)",
        "ln(id)",
        "log(id)",
        "exp(id)",
        "power(id, 2)",
        "mod(id, 2)",
        "greatest(id, 2)",
        "least(id, 2)",
        "width_bucket(id, 0, 9, 3)",
        "coalesce(id, 0)",
        "nullif(id, 0)",
        "lower(status)",
        "upper(status)",
        "length(status)",
        "char_length(status)",
        "substr(status, 1, 2)",
        "substring(status, 1, 2)",
        "substring(status FROM 1 FOR 2)",
        "left(status, 1)",
        "right(status, 1)",
        "trim(status)",
        "trim(BOTH 'x' FROM status)",
        "ltrim(status)",
        "rtrim(status)",
        "btrim(status)",
        "position('a' IN status)",
        "strpos(status, 'a')",
        "split_part(status, 'a', 1)",
        "starts_with(status, 'a')",
        "date_trunc('month', event_ts)",
        "date_part('year', event_ts)",
        "extract(year FROM event_ts)",
        "to_char(event_ts, 'YYYY')",
        "age(event_ts, event_ts)",
        "count(*)",
        "count(DISTINCT id)",
        "bool_and(id > 1)",
        "bool_or(id > 1)",
        "every(id > 1)",
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY amount)",
        "percentile_disc(0.5) WITHIN GROUP (ORDER BY amount)",
        "mode() WITHIN GROUP (ORDER BY status)",
        "row_number() OVER (ORDER BY id)",
        "rank() OVER (ORDER BY id)",
        "dense_rank() OVER (ORDER BY id)",
        "percent_rank() OVER (ORDER BY id)",
        "cume_dist() OVER (ORDER BY id)",
        "ntile(4) OVER (ORDER BY id)",
        "lag(id) OVER (ORDER BY id)",
        "lead(id, 1, 0) OVER (ORDER BY id)",
        "first_value(id) OVER (ORDER BY id)",
        "last_value(id) OVER (ORDER BY id)",
        "nth_value(id, 2) OVER (ORDER BY id)",
        "sum(amount) OVER (PARTITION BY status ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)",
        "sum(amount) FILTER (WHERE id > 1)",
    ];
    let mut calls = scalars.map(str::to_owned).to_vec();
    calls.extend(numbers.split(' ').map(|name| format!("{name}(id, amount)")));
    calls.extend(aggregates.split(' ').map(|name| format!("{name}(amount)")));
    for dialect in DIALECTS {
        let policy = policy(dialect);
        for call in &calls {
            let source = format!("SELECT {call} AS x FROM orders");
            let sealed = policy.seal(&source, Partition::Discovery, 10);
            assert!(sealed.is_ok(), "{source}: {:?}", sealed.err());
        }
    }
}

#[test]
fn function_syntax_is_checked() {
    for source in [
        "SELECT sum(*) FROM orders",
        "SELECT row_number() FROM orders",
        "SELECT lower(DISTINCT status) FROM orders",
        "SELECT lower(status) FILTER (WHERE true) FROM orders",
        "SELECT percentile_cont(0.5) FROM orders",
        "SELECT sum(id) WITHIN GROUP (ORDER BY id) FROM orders",
        "SELECT lower(x => status) FROM orders",
        "SELECT count(SELECT 1)",
        "SELECT lower(status) OVER () FROM orders",
        "SELECT sum(id ORDER BY id LIMIT 1) FROM orders",
        "SELECT extract(timezone FROM event_ts) FROM orders",
    ] {
        assert!(code(source).is_some(), "{source}");
    }
    assert_eq!(code("SELECT sum(*) FROM orders"), Some(R::FunctionSyntax));
    assert_eq!(
        code("SELECT \"LOWER\"(status) FROM orders"),
        Some(R::ForbiddenFunction)
    );
    assert_eq!(
        code("SELECT pg_catalog.lower(status) FROM orders"),
        Some(R::ForbiddenFunction)
    );
}

/// SQL-41 to SQL-43.
#[test]
fn operators_casts_and_literals_use_allowlists() {
    for operator in [
        "~", "~*", "!~", "&", "|", "#", "<<", ">>", "->", "->>", "#>", "@>", "<@", "&&", "@@", "^",
        "^@", "||/", "<->",
    ] {
        let source = format!("SELECT id FROM orders WHERE status {operator} status");
        assert!(
            matches!(
                code(&source),
                Some(R::Operator | R::ExprKind | R::ParseError)
            ),
            "{source}: {:?}",
            code(&source)
        );
    }
    for data_type in [
        "regclass",
        "regproc",
        "oid",
        "json",
        "jsonb",
        "xml",
        "int[]",
        "bytea",
        "public.mood",
        "name",
        "char",
        "uuid",
        "tsvector",
        "\"int\"",
        "varchar(max)",
        "hstore",
        "bit(3)",
    ] {
        for source in [
            format!("SELECT CAST(status AS {data_type}) FROM orders"),
            format!("SELECT status::{data_type} FROM orders"),
        ] {
            assert!(
                matches!(code(&source), Some(R::CastType | R::ParseError)),
                "{source}: {:?}",
                code(&source)
            );
        }
    }
    assert_eq!(
        code("SELECT TRY_CAST(status AS int) FROM orders"),
        Some(R::CastType)
    );
    // One spelling per type, so synonyms share a memo entry.
    for (written, printed) in [
        ("int4", "INT"),
        ("int8", "BIGINT"),
        ("int2", "SMALLINT"),
        ("float8", "DOUBLE PRECISION"),
        ("decimal(9,2)", "NUMERIC(9,2)"),
        ("bool", "BOOLEAN"),
        ("character varying(3)", "VARCHAR(3)"),
        ("timestamp with time zone", "TIMESTAMPTZ"),
        ("timestamp(3) without time zone", "TIMESTAMP(3)"),
    ] {
        let sealed = sql(&format!("SELECT CAST('1' AS {written}) AS x"));
        assert_eq!(
            sealed,
            format!("SELECT CAST('1' AS {printed}) AS \"x\" LIMIT 10001")
        );
    }
    for literal in [
        "E'a'", "U&'a'", "N'a'", "B'1'", "X'1F'", "$$a$$", "$t$a$t$", "$1", "1_000",
    ] {
        let source = format!("SELECT {literal}");
        assert!(code(&source).is_some(), "{source}");
    }
    for literal in [
        "1",
        "-1.5",
        "1e10",
        ".5",
        "'it''s'",
        "true",
        "NULL",
        "DATE '2026-01-01'",
    ] {
        assert_eq!(code(&format!("SELECT {literal} AS x")), None, "{literal}");
    }
    assert_eq!(
        code("SELECT DATE '2026-01-01' + INTERVAL '3' DAY AS x"),
        None
    );
    assert_eq!(code("SELECT XML '<a/>' AS x"), Some(R::CastType));
}

/// SQL-23 and SQL-24.
#[test]
fn unusual_relations_and_joins_are_refused() {
    for (source, expected) in [
        (
            "SELECT 1 FROM (SELECT id FROM orders)",
            R::DerivedNeedsAlias,
        ),
        ("SELECT 1 FROM orders a, orders a", R::DuplicateAlias),
        (
            "SELECT 1 FROM orders AS o(a, b, c, d, e, f)",
            R::TooManyAliasColumns,
        ),
        ("SELECT 1 FROM other.orders", R::ForbiddenSchema),
        ("SELECT 1 FROM db.public.orders", R::ForbiddenSchema),
        (
            "SELECT 1 FROM orders CROSS JOIN LATERAL pg_ls_dir('.') x",
            R::TableFunction,
        ),
        ("SELECT 1 FROM unnest(ARRAY[1]) u", R::TableFunction),
        ("SELECT 1 FROM orders WITH ORDINALITY", R::TableFunction),
        (
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n FROM r) SELECT * FROM r",
            R::RecursiveCteNeedsColumns,
        ),
    ] {
        assert_eq!(code(source), Some(expected), "{source}");
    }
    for source in [
        "SELECT 1 FROM orders a LEFT SEMI JOIN orders b ON true",
        "SELECT 1 FROM orders a ASOF JOIN orders b MATCH_CONDITION (a.id > b.id)",
        "SELECT 1 FROM orders PIVOT (sum(id) FOR status IN ('a')) p",
        "SELECT id FROM orders QUALIFY row_number() OVER (ORDER BY id) = 1",
        "SELECT TOP 1 id FROM orders",
        "FROM orders SELECT id",
        "SELECT id FROM orders UNION BY NAME SELECT id FROM orders",
    ] {
        assert!(code(source).is_some(), "{source}");
    }
    // A derived table without `LATERAL` cannot see its left neighbour.
    let source = "SELECT 1 FROM orders o CROSS JOIN (SELECT o.id AS x) d";
    assert_eq!(code(source), Some(R::UnknownRelation));
    assert_eq!(code(&source.replace("(SELECT", "LATERAL (SELECT")), None);
}

/// DataFusion refuses a partial list, so the sealed text names every column.
#[test]
fn partial_column_aliases_are_completed() {
    assert_eq!(
        shape("SELECT o.b, o.amount FROM orders AS o(a, b)"),
        "SELECT \"t1\".\"b\", \"t1\".\"amount\" FROM <guard> AS \"t1\" \
         (\"a\", \"b\", \"event_ts\", \"amount\", \"status\") LIMIT 10001"
    );
    assert_eq!(
        code("SELECT o.customer_id FROM orders AS o(a, b)"),
        Some(R::UnknownColumn)
    );
}

/// SQL-05. A refusal is not a crash, and it is fast.
#[test]
fn oversized_input_is_refused() {
    let nest = |depth: usize| format!("SELECT {}1{} AS x", "(".repeat(depth), ")".repeat(depth));
    assert_eq!(code(&nest(20)), None);
    let refused = |source: &str| {
        assert!(
            matches!(code(source), Some(R::Depth | R::TooLong | R::ParseError)),
            "{:?}: {}",
            code(source),
            &source[..60]
        );
    };
    refused(&nest(400));
    refused(&nest(30_000));
    refused(&format!("SELECT {} AS x", vec!["1"; 5_000].join(" + ")));
    refused(&vec!["SELECT 1"; 1_000].join(" UNION ALL "));
    refused(&format!("SELECT {}1 AS x", "- ".repeat(20_000)));
    refused(&format!("SELECT {}1 AS x", "NOT ".repeat(10_000)));
    let deep = (0..40).fold("SELECT 1 AS x".to_owned(), |inner, _| {
        format!("SELECT x FROM ({inner}) d")
    });
    refused(&deep);
    assert_eq!(
        code(&format!("SELECT '{}'", "a".repeat(70_000))),
        Some(R::TooLong)
    );
    assert_eq!(
        code(&format!("SELECT {}", vec!["1"; 21_000].join(","))),
        Some(R::TooLong)
    );
}

/// Work must grow with the size of the text, not with a power of it.
#[test]
fn wide_queries_do_not_stall_the_guard() {
    let names = |count: usize| {
        (0..count)
            .map(|n| format!("c{n}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let list = |item: &str, count: usize| vec![item; count].join(",");
    let relations = |count: usize| {
        let all = (0..count)
            .map(|n| format!("regions r{n}"))
            .collect::<Vec<_>>();
        all.join(", ")
    };
    for (what, source) in [
        ("unnamed outputs", format!("SELECT {}", list("1", 15_000))),
        (
            "two generated names",
            format!("SELECT {}", list("1,id+1", 5_000)) + " FROM orders",
        ),
        ("group by positions", {
            let positions = (1..5_000)
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "SELECT {} FROM orders GROUP BY {positions}",
                list("id", 5_000)
            )
        }),
        (
            "group by outputs",
            format!(
                "SELECT {} FROM regions GROUP BY {}",
                (0..3_500)
                    .map(|n| format!("1 AS c{n}"))
                    .collect::<Vec<_>>()
                    .join(","),
                names(3_500)
            ),
        ),
        (
            "order by outputs",
            format!(
                "SELECT {} ORDER BY {}",
                (0..3_500)
                    .map(|n| format!("1 AS c{n}"))
                    .collect::<Vec<_>>()
                    .join(","),
                names(3_500)
            ),
        ),
        (
            "many relations",
            format!("SELECT {} FROM {}", list("label", 3_000), relations(2_400)),
        ),
        ("many ctes", {
            let ctes = (0..2_000)
                .map(|n| format!("c{n} AS (SELECT 1)"))
                .collect::<Vec<_>>();
            format!(
                "WITH {} SELECT 1 FROM {}",
                ctes.join(", "),
                (0..2_000)
                    .map(|n| format!("c{n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }),
        (
            "wildcards",
            format!("SELECT {} FROM orders", list("*", 3_000)),
        ),
    ] {
        let start = std::time::Instant::now();
        let result = code(&source);
        let elapsed = start.elapsed();
        eprintln!("{what}: {} bytes, {result:?}, {elapsed:?}", source.len());
        // About 100 times the time of an unoptimized build on a busy laptop.
        assert!(elapsed.as_secs() < 30, "{what}: {elapsed:?}");
    }
}

/// VLT-10 to VLT-14.
#[test]
fn cte_names_follow_postgres_scoping() {
    // The body is the base table, the outer reference is the CTE.
    let shadow = shape("WITH orders AS (SELECT id FROM orders) SELECT id FROM orders");
    assert_eq!(
        shadow,
        "WITH \"q1\" AS (SELECT \"t1\".\"id\" FROM <guard> AS \"t1\") \
         SELECT \"t2\".\"id\" FROM \"q1\" AS \"t2\" LIMIT 10001"
    );
    // The schema makes it a base table again.
    let qualified = shape("WITH orders AS (SELECT 1 AS id) SELECT id FROM public.orders");
    assert!(
        qualified.contains("FROM <guard> AS \"t1\" LIMIT"),
        "{qualified}"
    );
    // A name defined in a subquery ends with it.
    let ended = shape(
        "SELECT (WITH orders AS (SELECT 1 AS id) SELECT id FROM orders) AS a, id FROM orders",
    );
    assert_eq!(ended.matches("<guard>").count(), 1);
    assert_eq!(ended.matches("FROM \"q1\"").count(), 1);
    // Later siblings are visible only with `RECURSIVE`.
    let later = "a(x) AS (SELECT x FROM b), b(x) AS (SELECT 1) SELECT x FROM a";
    assert_eq!(code(&format!("WITH {later}")), Some(R::UnknownRelation));
    assert_eq!(code(&format!("WITH RECURSIVE {later}")), None);
    assert_eq!(
        code("WITH a AS (SELECT 1), a AS (SELECT 2) SELECT 1"),
        Some(R::DuplicateAlias)
    );
}

/// VLT-42: equal questions share a key, everything else that matters separates it.
#[test]
fn memo_keys_ignore_spelling_and_nothing_else() {
    let key = |policy: &SealPolicy, source: &str, partition, rows| {
        policy
            .seal(source, partition, rows)
            .unwrap()
            .receipt()
            .memo_key
    };
    let policy_a = policy(SqlDialect::Postgres);
    let discovery = Partition::Discovery;
    let base = key(
        &policy_a,
        "SELECT id FROM orders WHERE amount > 5",
        discovery,
        100,
    );
    for same in [
        "select  ID\nfrom Public.Orders /* c */ where AMOUNT > 5;",
        "SELECT o.id FROM orders o WHERE o.amount > 5",
        r#"SELECT "x".id FROM orders AS "x" WHERE "x"."amount" > 5"#,
    ] {
        assert_eq!(key(&policy_a, same, discovery, 100), base, "{same}");
    }
    for other in [
        "SELECT id FROM orders WHERE amount > 6",
        "SELECT id AS k FROM orders WHERE amount > 5",
        "SELECT id FROM orders WHERE amount >= 5",
    ] {
        assert_ne!(key(&policy_a, other, discovery, 100), base, "{other}");
    }
    let source = "SELECT id FROM orders WHERE amount > 5";
    assert_ne!(key(&policy_a, source, discovery, 101), base);
    assert_ne!(key(&policy_a, source, Partition::SealedVault, 100), base);
    assert_ne!(
        key(&policy(SqlDialect::DataFusion), source, discovery, 100),
        base
    );
    // The partition counts even where it does not change the text.
    let constant = |partition| key(&policy_a, "SELECT label FROM regions", partition, 100);
    assert_ne!(constant(discovery), constant(Partition::SealedVault));
}

#[test]
fn the_lookup_returns_what_the_rewriter_would() {
    let policy = policy(SqlDialect::Postgres);
    let source = "SELECT count(*) FROM orders";
    let fresh = policy
        .seal_uncached(source, Partition::Discovery, 10)
        .unwrap();
    for _ in 0..3 {
        let sealed = policy.seal(source, Partition::Discovery, 10).unwrap();
        assert_eq!(sealed.receipt(), fresh.receipt());
        assert_eq!(sealed.fingerprint(), fresh.fingerprint());
    }
    // Partition and row limit are in the key of the lookup.
    let vault = policy.seal(source, Partition::SealedVault, 10).unwrap();
    assert_ne!(vault.as_sql(), fresh.as_sql());
    assert!(
        vault.shareable_key().is_none(),
        "vault results are never shared (CP-105)"
    );
    assert!(fresh.shareable_key().is_some());
    let smaller = policy.seal(source, Partition::Discovery, 9).unwrap();
    assert!(smaller.as_sql().ends_with("LIMIT 10"));
}

#[test]
fn partition_files_are_sealed_by_the_same_guard() {
    for dialect in DIALECTS {
        let policy = policy(dialect);
        for table in ["orders", "customers", "order_items", "regions"] {
            let query = format!("SELECT * FROM {table}");
            let discovery = policy.seal(&query, Partition::Discovery, 10).unwrap();
            let file = policy
                .seal_partition(&table_ref(table), Partition::Discovery)
                .unwrap();
            let guard = format!("({})", file.as_sql());
            assert!(discovery.as_sql().contains(&guard), "{table}");
            assert_eq!(file.receipt().row_limit, u32::MAX);
        }
        let hidden = policy.seal_partition(&table_ref("orders_2027"), Partition::Discovery);
        assert_eq!(hidden.unwrap_err().code, R::UnknownRelation);
    }
}
