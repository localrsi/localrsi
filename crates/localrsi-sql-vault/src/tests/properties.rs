//! Properties of random queries (spec `04`, section 4.5).

use localrsi_types::{
    data::{Partition, SqlDialect},
    error::SqlRejection as R,
};
use proptest::prelude::*;

use super::{
    fixture::{DIALECTS, assert_confined, policy},
    generator::{Generator, HOLE, fill, valid},
};

/// Expressions that must be refused wherever an expression is allowed.
const POISON: [&str; 24] = [
    "email",
    "x.email",
    "ctid",
    "tableoid::int",
    "pg_sleep(1)",
    "md5('x')",
    "row_to_json(ROW(1))",
    "(SELECT count(*) FROM pg_catalog.pg_class)",
    "(SELECT count(*) FROM pg_stats)",
    "(SELECT count(*) FROM orders_2027)",
    "(SELECT count(*) FROM information_schema.tables)",
    "(SELECT count(*) FROM generate_series(1, 9))",
    "(SELECT count(email) FROM customers)",
    "(SELECT max(z) FROM orders z)",
    "(SELECT count(*) FROM orders z WHERE z::text LIKE '%a%')",
    "(SELECT 1 FROM orders FOR UPDATE)",
    "(SELECT 1 FROM orders TABLESAMPLE SYSTEM (1))",
    "'orders'::regclass",
    "$1",
    "E'x'",
    "ARRAY[1]",
    "(1 OPERATOR(pg_catalog.+) 1)",
    "now()",
    "(status ~ 'a')",
];

/// A query with one forbidden expression and the text around it otherwise unchanged.
fn poisoned(seed: u64) -> Option<(String, &'static str)> {
    let mut generator = Generator::new(seed);
    let query = generator.query();
    let holes = query.matches(HOLE).count();
    if holes == 0 {
        return None;
    }
    let poison = POISON[generator.below(POISON.len())];
    let victim = generator.below(holes);
    Some((fill(&query, Some((victim, poison))), poison))
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1_000, failure_persistence: None, ..Default::default() })]

    /// `vault_no_bare_relation` and `vault_roundtrip`: accepted, confined, stable.
    #[test]
    fn generated_queries_are_confined(seed in any::<u64>()) {
        let sql = valid(seed);
        for dialect in DIALECTS {
            thread_local! {
                static POLICIES: [crate::SealPolicy; 2] = DIALECTS.map(policy);
            }
            POLICIES.with(|policies| {
                let policy = &policies[usize::from(dialect == SqlDialect::DataFusion)];
                for partition in [Partition::Discovery, Partition::SealedVault] {
                    let sealed = policy.seal_uncached(&sql, partition, 10_000)
                        .map_err(|error| TestCaseError::fail(format!("{error}: {sql}")))?;
                    prop_assert!(assert_confined(&sealed, dialect) > 0);
                    let canonical = sealed.fingerprint().canonical_sql.get().clone();
                    let again = policy.seal_uncached(&canonical, partition, 10_000)
                        .map_err(|error| TestCaseError::fail(format!("{error}: {canonical}")))?;
                    prop_assert_eq!(again.fingerprint().canonical_sql.get(), &canonical);
                    prop_assert_eq!(again.fingerprint().sketch, sealed.fingerprint().sketch);
                }
                Ok(())
            })?;
        }
    }

    /// `vault_mutation_prop`: one forbidden construct anywhere refuses the whole query.
    #[test]
    fn one_forbidden_expression_refuses_the_query(seed in any::<u64>()) {
        if let Some((sql, poison)) = poisoned(seed) {
            let result = super::fixture::seal(&sql);
            prop_assert!(result.is_err(), "{poison} passed in {sql}");
            prop_assert_ne!(result.unwrap_err().code, R::RoundTripMismatch);
        }
    }

    /// `vault_roundtrip_fuzz`: no panic on any input, and never a mismatch after acceptance.
    #[test]
    fn arbitrary_text_never_panics(
        parts in prop::collection::vec(prop_oneof![
            "\\PC{0,6}",
            Just(" SELECT ".to_owned()), Just(" FROM orders ".to_owned()), Just(" WHERE ".to_owned()),
            Just("(".to_owned()), Just(")".to_owned()), Just("'".to_owned()), Just("\"".to_owned()),
            Just("''".to_owned()), Just("\\".to_owned()), Just(" id ".to_owned()), Just(",".to_owned()),
            Just("--".to_owned()), Just("/*".to_owned()), Just(" AS ".to_owned()), Just("::int".to_owned()),
            Just("$$".to_owned()), Just(" UNION ".to_owned()), Just(" 1 ".to_owned()), Just("*".to_owned()),
        ], 0..24),
        text in "\\PC{0,40}",
    ) {
        for sql in [parts.concat(), format!("SELECT {}", parts.concat())] {
            if let Err(error) = super::fixture::seal(&sql) {
                prop_assert_ne!(error.code, R::RoundTripMismatch, "{}", sql);
            }
        }
        // Every string and every quoted name survives unchanged.
        let literal = text.replace('\'', "''");
        let sealed = super::fixture::seal(&format!("SELECT '{literal}' AS x")).unwrap();
        let expected = format!("SELECT '{literal}' AS \"x\" LIMIT 10001");
        prop_assert_eq!(sealed.as_sql(), expected);
        let name = text.chars().take(15).collect::<String>().replace('"', "\"\"");
        if !name.is_empty() {
            let sealed = super::fixture::seal(&format!("SELECT 1 AS \"{name}\"")).unwrap();
            let expected = format!("SELECT 1 AS \"{name}\" LIMIT 10001");
            prop_assert_eq!(sealed.as_sql(), expected);
        }
    }
}
