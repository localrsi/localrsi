//! The Postgres migrations against the SQLite ones, without a server: same tables, columns,
//! constraints, indexes and triggers under the type mapping of `03` section 7.3, and valid syntax.
//! Running them on Postgres 16 is a CI job.

use std::collections::BTreeSet;

use localrsi_swarm::store::recipes::Recipe;
use sqlparser::{dialect::PostgreSqlDialect, parser::Parser};

const SQLITE: [&str; 14] = [
    include_str!("../migrations/state/0001_init.sql"),
    include_str!("../migrations/state/0002_control_plane.sql"),
    include_str!("../migrations/state/0003_control_commands.sql"),
    include_str!("../migrations/state/0004_step_attempts.sql"),
    include_str!("../migrations/state/0005_attempt_ids.sql"),
    include_str!("../migrations/state/0006_program_crashes.sql"),
    include_str!("../migrations/state/0007_indexes_of_a_commit.sql"),
    include_str!("../migrations/vault_ledger/0001_init.sql"),
    include_str!("../migrations/vault_ledger/0002_manifest.sql"),
    include_str!("../migrations/vault_ledger/0003_former_lineages.sql"),
    include_str!("../migrations/vault_ledger/0004_populations.sql"),
    include_str!("../migrations/vault_ledger/0005_population_links.sql"),
    include_str!("../migrations/memo/0001_init.sql"),
    include_str!("../migrations/project/0001_init.sql"),
];
const POSTGRES: [&str; 10] = [
    include_str!("../migrations/postgres/0001_init.sql"),
    include_str!("../migrations/postgres/0002_control_plane.sql"),
    include_str!("../migrations/postgres/0003_control_commands.sql"),
    include_str!("../migrations/postgres/0004_former_lineages.sql"),
    include_str!("../migrations/postgres/0005_step_attempts.sql"),
    include_str!("../migrations/postgres/0006_populations.sql"),
    include_str!("../migrations/postgres/0007_attempt_ids.sql"),
    include_str!("../migrations/postgres/0008_population_links.sql"),
    include_str!("../migrations/postgres/0009_program_crashes.sql"),
    include_str!("../migrations/postgres/0010_indexes_of_a_commit.sql"),
];

/// Without comments, with single spaces.
fn squeeze(sql: &str) -> String {
    let code = sql.lines().map(|line| line.split("--").next().unwrap());
    let words: Vec<&str> = code.flat_map(str::split_whitespace).collect();
    words.join(" ")
}

/// Tables, indexes and column additions, one string each.
fn schema(files: &[&str]) -> BTreeSet<String> {
    const KEPT: [&str; 5] = [
        "CREATE TABLE",
        "CREATE INDEX",
        "CREATE UNIQUE",
        "ALTER",
        "DROP",
    ];
    let all: Vec<String> = files.iter().map(|file| squeeze(file)).collect();
    all.iter()
        .flat_map(|file| file.split(';'))
        .map(str::trim)
        .filter(|statement| KEPT.iter().any(|start| statement.starts_with(start)))
        .map(ToOwned::to_owned)
        .collect()
}

/// `name BEFORE operation ON table` of every trigger.
fn triggers(files: &[&str]) -> BTreeSet<String> {
    let all: Vec<String> = files.iter().map(|file| squeeze(file)).collect();
    all.iter()
        .flat_map(|file| file.split("CREATE TRIGGER ").skip(1))
        .map(|trigger| trigger.split(' ').take(5).collect::<Vec<_>>().join(" "))
        .collect()
}

/// The mapping of `03` section 7.3. JSON columns are text, so their length is in characters.
fn to_postgres(statement: &str) -> String {
    let mut out = statement
        .replace(" STRICT, WITHOUT ROWID", "")
        .replace(" STRICT", "")
        .replace(" AUTOINCREMENT", "")
        .replace(
            "INTEGER PRIMARY KEY",
            "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY",
        )
        .replace(" BLOB", " BYTEA")
        .replace(" INTEGER", " BIGINT")
        .replace(" REAL", " DOUBLE PRECISION")
        .replace("length(", "octet_length(")
        .replace("octet_length(body_json)", "length(body_json)");
    while let Some(start) = out.find("json_valid(") {
        let open = start + "json_valid(".len();
        let close = open + out[open..].find(')').unwrap();
        let column = &out[open..close];
        let mut check = format!("{column} IS NULL OR {column}::json IS NOT NULL");
        if out[close..].starts_with(") AND") {
            check = format!("({check})");
        }
        out.replace_range(start..=close, &check);
    }
    out
}

#[test]
fn postgres_has_the_schema_of_the_sqlite_files() {
    let expected: BTreeSet<String> = schema(&SQLITE).iter().map(|s| to_postgres(s)).collect();
    let found = schema(&POSTGRES);
    let missing: Vec<_> = expected.difference(&found).collect();
    let extra: Vec<_> = found.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "missing: {missing:#?}\nextra: {extra:#?}"
    );
    assert!(found.len() > 30);
    assert_eq!(triggers(&SQLITE), triggers(&POSTGRES));
}

/// `_sqlx_migrations` lives in `public`, and `sqlx` writes to it in the migration's transaction.
#[test]
fn postgres_migrations_keep_the_bookkeeping_table_visible() {
    for file in POSTGRES {
        assert!(file.contains("SET LOCAL search_path = localrsi, public;"));
    }
}

#[test]
fn postgres_sql_is_valid() {
    let dialect = PostgreSqlDialect {};
    for file in POSTGRES {
        let statements = Parser::parse_sql(&dialect, file).unwrap();
        assert!(statements.len() > 1);
    }
    for recipe in Recipe::ALL {
        for statement in recipe.statements() {
            let parsed = Parser::parse_sql(&dialect, &statement.postgres);
            assert_eq!(parsed.unwrap().len(), 1, "{}", recipe.name());
        }
    }
}
