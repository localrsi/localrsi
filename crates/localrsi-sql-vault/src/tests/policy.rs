//! Split policies: what compiles, and which predicate each table gets (spec `04`, section 3).

use localrsi_types::{
    data::*,
    error::{DataError, SqlRejection as R},
    id::ContentHash,
    time::UnixMillis,
};

use super::fixture::{CUTOFF, DECIMAL, UPPER, catalog, table, table_ref};
use crate::SealPolicy;

const DAY_MS: i64 = 86_400_000;
const PG: SqlDialect = SqlDialect::Postgres;

fn with_tables(dialect: SqlDialect, tables: Vec<TableSchema>) -> SchemaCatalog {
    SchemaCatalog {
        tables,
        ..catalog(dialect)
    }
}

fn split(rule: SplitRule, classes: Vec<(&str, TableClass)>) -> VaultSplitSpec {
    let tables = classes.into_iter().map(|(name, class)| TableSplit {
        table: table_ref(name),
        class,
    });
    VaultSplitSpec {
        schema_version: 1,
        seed: 7,
        rule,
        tables: tables.collect(),
    }
}

fn temporal(embargo_ms: u64) -> SplitRule {
    SplitRule::Temporal {
        cutoff: CUTOFF,
        upper: UPPER,
        embargo_ms,
    }
}

fn entity() -> SplitRule {
    SplitRule::Entity { salt: "s1".into() }
}

fn by_time(column: &str) -> TableClass {
    TableClass::Temporal {
        column: column.into(),
    }
}

fn by_entity(column: &str) -> TableClass {
    TableClass::Entity {
        column: column.into(),
    }
}

fn inherits(columns: &[&str], parent: &str, parent_columns: &[&str]) -> TableClass {
    let owned = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
    TableClass::Inherits {
        columns: owned(columns),
        parent: table_ref(parent),
        parent_columns: owned(parent_columns),
    }
}

fn fixed() -> TableClass {
    TableClass::Static {
        reason: "reference".into(),
    }
}

fn compile(
    catalog: &SchemaCatalog,
    rule: SplitRule,
    classes: Vec<(&str, TableClass)>,
) -> Result<SealPolicy, DataError> {
    SealPolicy::compile(catalog, &split(rule, classes), None)
}

fn refusal(result: Result<SealPolicy, DataError>) -> String {
    match result {
        Err(DataError::Split { reason }) => reason,
        Err(other) => panic!("wrong error: {other}"),
        Ok(_) => panic!("the policy compiled"),
    }
}

/// The `WHERE` clause of the guard for `SELECT 1 FROM table`.
fn predicate(policy: &SealPolicy, table: &str, partition: Partition) -> String {
    let sealed = policy
        .seal(&format!("SELECT 1 FROM {table}"), partition, 10)
        .unwrap();
    let (_, tail) = sealed.as_sql().split_once(" WHERE ").unwrap();
    let (predicate, _) = tail.rsplit_once(") AS \"t1\"").unwrap();
    predicate.trim_end_matches(" OFFSET 0").to_owned()
}

/// VLT-02, through the public constructor.
#[test]
fn a_run_has_one_policy_for_all_tables() {
    let mixed = vec![
        ("orders", by_time("event_ts")),
        ("customers", by_entity("customer_id")),
    ];
    assert!(refusal(compile(&catalog(PG), temporal(0), mixed.clone())).contains("temporal split"));
    assert!(refusal(compile(&catalog(PG), entity(), mixed)).contains("entity split"));

    let policy = compile(
        &catalog(PG),
        temporal(0),
        vec![("orders", by_time("event_ts")), ("regions", fixed())],
    )
    .unwrap();
    assert!(
        policy
            .seal("SELECT * FROM orders", Partition::Discovery, 1)
            .is_ok()
    );
    // A table without a class is invisible, not unfiltered.
    let error = policy
        .seal("SELECT * FROM customers", Partition::Discovery, 1)
        .unwrap_err();
    assert_eq!(error.code, R::UnknownRelation);
}

#[test]
fn temporal_predicates_follow_the_key_type_and_the_embargo() {
    let tables = |logical_type: LogicalType| {
        let columns = [("id", LogicalType::Int), ("at", logical_type)];
        with_tables(PG, vec![table("t", "id", &columns)])
    };
    let policy = |logical_type, embargo_ms| {
        compile(
            &tables(logical_type),
            temporal(embargo_ms),
            vec![("t", by_time("at"))],
        )
        .unwrap()
    };
    let utc = policy(LogicalType::Timestamp { utc: true }, 2 * DAY_MS as u64 + 1);
    assert_eq!(
        predicate(&utc, "t", Partition::Discovery),
        r#"("_b"."at" < TIMESTAMPTZ '2026-05-29 23:59:59.999+00') IS TRUE"#
    );
    // The gap is in neither partition.
    assert_eq!(
        predicate(&utc, "t", Partition::SealedVault),
        "(\"_b\".\"at\" >= TIMESTAMPTZ '2026-06-01 00:00:00.000+00' AND \
         \"_b\".\"at\" <= TIMESTAMPTZ '2026-12-01 00:00:00.000+00') IS TRUE"
    );
    let local = policy(LogicalType::Timestamp { utc: false }, 0);
    assert_eq!(
        predicate(&local, "t", Partition::Discovery),
        r#"("_b"."at" < TIMESTAMP '2026-06-01 00:00:00.000') IS TRUE"#
    );
    // Midnight of 2026-05-31 is before the bound, midnight of 2026-06-01 is not.
    let date = policy(LogicalType::Date, 1);
    assert_eq!(
        predicate(&date, "t", Partition::Discovery),
        r#"("_b"."at" < DATE '2026-06-01') IS TRUE"#
    );
    for (logical_type, why) in [
        (LogicalType::Text, "VLT-21"),
        (LogicalType::Int, "unit"),
        (LogicalType::Json, "VLT-21"),
    ] {
        let result = compile(
            &tables(logical_type),
            temporal(0),
            vec![("t", by_time("at"))],
        );
        assert!(refusal(result).contains(why));
    }
}

/// VLT-04: canonical text per key type, and no type whose text is ambiguous.
#[test]
fn entity_predicates_follow_the_key_type() {
    let tables =
        |dialect, logical_type| with_tables(dialect, vec![table("t", "k", &[("k", logical_type)])]);
    let of = |dialect, logical_type| {
        let policy = compile(
            &tables(dialect, logical_type),
            entity(),
            vec![("t", by_entity("k"))],
        );
        predicate(&policy.unwrap(), "t", Partition::Discovery)
    };
    for logical_type in [LogicalType::Int, LogicalType::Text, LogicalType::Uuid] {
        assert_eq!(
            of(SqlDialect::DataFusion, logical_type.clone()),
            r#"(_localrsi_entity_bucket('s1', CAST("_b"."k" AS TEXT)) < 60) IS TRUE"#
        );
        assert_eq!(
            of(PG, logical_type),
            "((CAST(CAST('x' || SUBSTR(encode(sha256(convert_to('s1:' || CAST(\"_b\".\"k\" AS \
             TEXT), 'UTF8')), 'hex'), 1, 15) AS BIT(60)) AS BIGINT) % 100) < 60) IS TRUE"
        );
    }
    assert!(of(PG, DECIMAL).contains(r#"CAST(CAST("_b"."k" AS BIGINT) AS TEXT)"#));
    for logical_type in [LogicalType::Float, LogicalType::Date, LogicalType::Bool] {
        let result = compile(
            &tables(PG, logical_type),
            entity(),
            vec![("t", by_entity("k"))],
        );
        assert!(refusal(result).contains("VLT-04"));
    }
}

/// A withheld key still splits the table, and nothing says that it exists.
#[test]
fn a_withheld_key_guards_without_becoming_visible() {
    use LogicalType::Int;
    let columns = [("ssn!", Int), ("v", Int), ("ctid", Int)];
    let catalog = with_tables(PG, vec![table("t", "ssn", &columns)]);
    let policy = compile(&catalog, entity(), vec![("t", by_entity("ssn"))]).unwrap();
    let seen = format!("{:?}", policy.visible_schema());
    assert!(!seen.contains("ssn") && !seen.contains("ctid"), "{seen}");
    assert!(policy.visible_schema().tables[0].primary_key.is_empty());

    let discovery = Partition::Discovery;
    let all = policy.seal("SELECT * FROM t", discovery, 9).unwrap();
    assert!(
        all.as_sql().starts_with(
            r#"SELECT "t1"."v" FROM (SELECT "_b"."v" FROM "public"."t" AS "_b" WHERE "#
        )
    );
    for column in ["ssn", "ctid"] {
        let sql = format!("SELECT {column} FROM t");
        let error = policy.seal(&sql, discovery, 9).unwrap_err();
        assert_eq!(
            (error.code, error.name.as_deref()),
            (R::UnknownColumn, Some(column))
        );
    }
    // Partition files keep the key, because the rewriter also runs over them (VLT-22).
    let file = policy.seal_partition(&table_ref("t"), discovery).unwrap();
    assert!(
        file.as_sql()
            .starts_with(r#"SELECT "_b"."v", "_b"."ssn" FROM "#)
    );

    // Rows of a table with no visible column can be counted and nothing else.
    let hidden = with_tables(PG, vec![table("t", "ssn", &[("ssn!", Int)])]);
    let policy = compile(&hidden, entity(), vec![("t", by_entity("ssn"))]).unwrap();
    let count = policy.seal("SELECT count(*) FROM t", discovery, 9).unwrap();
    assert!(
        count
            .as_sql()
            .contains(r#"(SELECT 1 FROM "public"."t" AS "_b" WHERE "#)
    );
}

/// Four tables in a chain, and the two ways a chain can fail.
#[test]
fn inheritance_nests_to_the_table_with_the_key() {
    use LogicalType::Int;
    let names = ["t0", "t1", "t2", "t3", "t4", "t5"];
    let tables = names.map(|name| table(name, "id", &[("id", Int), ("up", Int)]));
    let catalog = with_tables(PG, tables.to_vec());
    let chain = |length: usize, root: TableClass| {
        let mut classes = vec![("t0", root)];
        for at in 1..length {
            classes.push((names[at], inherits(&["up"], names[at - 1], &["id"])));
        }
        classes
    };
    let policy = compile(&catalog, entity(), chain(5, by_entity("id"))).unwrap();
    let deepest = predicate(&policy, "t4", Partition::Discovery);
    for (hop, name) in ["t3", "t2", "t1", "t0"].iter().enumerate() {
        let parent = format!(r#"EXISTS (SELECT 1 FROM "public"."{name}" AS "_p{hop}" WHERE "#);
        assert_eq!(deepest.matches(&parent).count(), 1, "{deepest}");
    }
    // The parent key is unique, so one `EXISTS` per hop decides.
    assert!(!deepest.contains("NOT EXISTS"));

    let long = compile(&catalog, entity(), chain(6, by_entity("id")));
    assert!(refusal(long).contains("4 hops"));
    let rootless = compile(&catalog, entity(), chain(2, fixed()));
    assert!(refusal(rootless).contains("no split key"));
    let cycle = vec![
        ("t0", inherits(&["up"], "t1", &["id"])),
        ("t1", inherits(&["up"], "t0", &["id"])),
    ];
    assert!(refusal(compile(&catalog, entity(), cycle)).contains("4 hops"));
}

/// Parents that share a key may be on both sides. Their children belong to neither.
#[test]
fn children_of_disagreeing_parents_are_quarantined() {
    use LogicalType::{Int, Text};
    let catalog = with_tables(
        PG,
        vec![
            table("child", "id", &[("id", Int), ("grp", Text)]),
            table("parent", "id", &[("id", Int), ("grp", Text)]),
        ],
    );
    let policy = |key: &str| {
        let classes = vec![
            ("child", inherits(&["grp"], "parent", &["grp"])),
            ("parent", by_entity(key)),
        ];
        compile(&catalog, entity(), classes).unwrap()
    };
    let split_parents = predicate(&policy("id"), "child", Partition::SealedVault);
    assert!(
        split_parents.contains(" AND NOT EXISTS (SELECT 1 FROM "),
        "{split_parents}"
    );
    assert!(
        split_parents.contains(">= 60) IS TRUE) IS NOT TRUE)"),
        "{split_parents}"
    );
    // If the shared key is the split key, all parents of a child agree.
    let agreeing = predicate(&policy("grp"), "child", Partition::SealedVault);
    assert!(!agreeing.contains("NOT EXISTS"), "{agreeing}");
}

#[test]
fn malformed_policies_do_not_compile() {
    let ok = || vec![("orders", by_time("event_ts"))];
    let pg = catalog(PG);
    let cases = [
        (
            compile(&pg, temporal(0), vec![("nope", fixed())]),
            "not in the catalog",
        ),
        (
            compile(&pg, temporal(0), vec![("orders", by_time("nope"))]),
            "no column",
        ),
        (
            compile(
                &pg,
                temporal(0),
                vec![("orders", by_time("event_ts")), ("orders", fixed())],
            ),
            "two classes",
        ),
        (
            compile(
                &pg,
                temporal(0),
                vec![("order_items", inherits(&["order_id"], "orders", &["id"]))],
            ),
            "not classified",
        ),
        (
            compile(
                &pg,
                temporal(0),
                vec![
                    ("orders", by_time("event_ts")),
                    ("order_items", inherits(&[], "orders", &[])),
                ],
            ),
            "equally many",
        ),
        (
            compile(
                &pg,
                temporal(0),
                vec![
                    ("orders", by_time("event_ts")),
                    (
                        "order_items",
                        inherits(&["order_id"], "orders", &["status"]),
                    ),
                ],
            ),
            "type differs",
        ),
        (compile(&pg, temporal(u64::MAX), ok()), "embargo"),
        (
            compile(
                &pg,
                SplitRule::Temporal {
                    cutoff: UPPER,
                    upper: CUTOFF,
                    embargo_ms: 0,
                },
                ok(),
            ),
            "ends before",
        ),
        (
            compile(
                &pg,
                SplitRule::Temporal {
                    cutoff: CUTOFF,
                    upper: UnixMillis(i64::MAX),
                    embargo_ms: 0,
                },
                ok(),
            ),
            "years",
        ),
        (
            compile(
                &pg,
                SplitRule::Entity {
                    salt: "a' OR 1=1".into(),
                },
                vec![("regions", fixed())],
            ),
            "salt",
        ),
        (
            compile(
                &pg,
                SplitRule::Entity {
                    salt: String::new(),
                },
                vec![("regions", fixed())],
            ),
            "salt",
        ),
    ];
    for (result, why) in cases {
        let reason = refusal(result);
        assert!(reason.contains(why), "{why}: {reason}");
    }
    let mut system = catalog(PG);
    system.tables[0].table.schema = Some("pg_catalog".into());
    assert!(refusal(SealPolicy::production(&system)).contains("system schema"));
    let mut twice = catalog(PG);
    twice.tables[1].table = TableRef {
        schema: Some("public".into()),
        name: "customers".into(),
    };
    assert!(refusal(SealPolicy::production(&twice)).contains("twice"));
    let mut newer = catalog(PG);
    newer.schema_version = 99;
    assert!(SealPolicy::production(&newer).is_err());
}

fn inner(split: &VaultSplitSpec, folds: Vec<InnerFold>) -> InnerSplit {
    InnerSplit {
        schema_version: 1,
        split_hash: ContentHash::of_json("localrsi.split.v1", split).unwrap(),
        folds,
    }
}

/// FR-074: `Fit` and `InnerHoldout` divide Discovery and never touch the vault.
#[test]
fn inner_folds_divide_discovery() {
    let split = split(entity(), vec![("customers", by_entity("customer_id"))]);
    let folds = |high: u8| {
        let fold = |k: u8| InnerFold::Entity {
            low: 15 * k,
            high: 15 * k + 15,
        };
        let mut folds = (0..4).map(fold).collect::<Vec<_>>();
        folds[3] = InnerFold::Entity { low: 45, high };
        folds
    };
    let compile = |inner: &InnerSplit| {
        SealPolicy::compile(&catalog(SqlDialect::DataFusion), &split, Some(inner))
    };
    let policy = compile(&inner(&split, folds(60))).unwrap();
    let bucket = r#"_localrsi_entity_bucket('s1', CAST("_b"."customer_id" AS TEXT))"#;
    assert_eq!(
        predicate(&policy, "customers", Partition::Fit { fold: 1 }),
        format!("({bucket} < 15 OR ({bucket} >= 30 AND {bucket} < 60)) IS TRUE")
    );
    assert_eq!(
        predicate(&policy, "customers", Partition::InnerHoldout { fold: 1 }),
        format!("({bucket} >= 15 AND {bucket} < 30) IS TRUE")
    );
    let missing = Partition::InnerHoldout { fold: 4 };
    assert!(policy.seal("SELECT 1", missing, 1).is_err());

    assert!(refusal(compile(&inner(&split, folds(61)))).contains("inside Discovery"));
    assert!(refusal(compile(&inner(&split, folds(60)[..3].to_vec()))).contains("4 folds"));
    let mut foreign = inner(&split, folds(60));
    foreign.split_hash = ContentHash([9; 32]);
    assert!(refusal(compile(&foreign)).contains("another split"));
}

#[test]
fn temporal_folds_keep_the_embargo() {
    let split = split(
        temporal(DAY_MS as u64),
        vec![("orders", by_time("event_ts"))],
    );
    let day = |n: i64| UnixMillis(CUTOFF.0 + n * DAY_MS);
    let folds = |gap: i64, last: i64| {
        let fold = |k: i64| InnerFold::Temporal {
            fit_before: day(last - 10 * (4 - k) - gap),
            from: day(last - 10 * (4 - k)),
            until: day(last - 10 * (3 - k)),
        };
        inner(&split, (0..4).map(fold).collect())
    };
    let compile = |inner: &InnerSplit| SealPolicy::compile(&catalog(PG), &split, Some(inner));
    let policy = compile(&folds(1, -1)).unwrap();
    assert_eq!(
        predicate(&policy, "orders", Partition::Fit { fold: 3 }),
        r#"("_b"."event_ts" < TIMESTAMPTZ '2026-05-20 00:00:00.000+00') IS TRUE"#
    );
    assert_eq!(
        predicate(&policy, "orders", Partition::InnerHoldout { fold: 3 }),
        "(\"_b\".\"event_ts\" >= TIMESTAMPTZ '2026-05-21 00:00:00.000+00' AND \
         \"_b\".\"event_ts\" < TIMESTAMPTZ '2026-05-31 00:00:00.000+00') IS TRUE"
    );
    // The holdout reaches into the embargo gap, or the fit rows into the holdout's gap.
    assert!(refusal(compile(&folds(1, 0))).contains("inner fold"));
    assert!(refusal(compile(&folds(0, -1))).contains("inner fold"));
}

/// `Unfiltered` exists only without a split, and only `Unfiltered` does.
#[test]
fn production_and_split_policies_do_not_mix() {
    let production = SealPolicy::production(&catalog(PG)).unwrap();
    let split = super::fixture::policy(PG);
    let sql = "SELECT count(*) FROM orders";
    for partition in [
        Partition::Discovery,
        Partition::SealedVault,
        Partition::Fit { fold: 0 },
        Partition::InnerHoldout { fold: 0 },
    ] {
        assert!(production.seal(sql, partition, 1).is_err());
        assert!(
            production
                .seal_partition(&table_ref("orders"), partition)
                .is_err()
        );
    }
    assert!(split.seal(sql, Partition::Unfiltered, 1).is_err());
    assert!(
        split
            .seal_partition(&table_ref("orders"), Partition::Unfiltered)
            .is_err()
    );
    assert_eq!(
        predicate(&production, "orders", Partition::Unfiltered),
        "true"
    );
    // Masks hold without a split.
    let error = production.seal("SELECT email FROM orders", Partition::Unfiltered, 1);
    assert_eq!(error.unwrap_err().code, R::UnknownColumn);
}

/// Everything that changes the meaning of sealed text changes the policy.
#[test]
fn the_policy_id_covers_schema_split_and_folds() {
    let id = |catalog: &SchemaCatalog, seed: u64, embargo: u64| {
        let mut split = split(temporal(embargo), vec![("orders", by_time("event_ts"))]);
        split.seed = seed;
        SealPolicy::compile(catalog, &split, None).unwrap().id()
    };
    let base = catalog(PG);
    let first = id(&base, 7, 0);
    assert_eq!(first, id(&base, 7, 0));
    assert_ne!(first, id(&base, 8, 0));
    assert_ne!(first, id(&base, 7, 1));
    assert_ne!(first, id(&catalog(SqlDialect::DataFusion), 7, 0));
    let mut masked = catalog(PG);
    masked.tables[0].columns[1].access = ColumnAccess::Withheld;
    assert_ne!(first, id(&masked, 7, 0));
    // Row estimates are not structure.
    let mut grown = catalog(PG);
    grown.tables[0].row_estimate += 1;
    assert_eq!(first, id(&grown, 7, 0));
}
