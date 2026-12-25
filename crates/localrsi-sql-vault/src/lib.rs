//! AST guard, vault rewriter, memo cache and the sealed vault capability.
//!
//! [`SealPolicy::seal`] is the only way from text to [`SealedSql`], and `SealedSql` is the only
//! thing an executor accepts. In between, every base table is replaced by a subquery that
//! contains only visible columns and only rows of one partition.
//!
//! ```
//! # use localrsi_sql_vault::{SealPolicy, entity_bucket};
//! # use localrsi_types::{data::*, id::ContentHash};
//! # let column = |name: &str, access| ColumnSchema {
//! #     name: name.into(), logical_type: LogicalType::Int, nullable: false, access,
//! #     null_fraction: None, distinct_estimate: None,
//! # };
//! # let table = TableRef { schema: None, name: "users".into() };
//! # let catalog = SchemaCatalog {
//! #     schema_version: 1, source_name: "demo".into(), dialect: SqlDialect::Postgres,
//! #     tables: vec![TableSchema {
//! #         table: table.clone(), primary_key: vec!["id".into()], row_estimate: 0,
//! #         columns: vec![column("id", ColumnAccess::Clear), column("ssn", ColumnAccess::Withheld)],
//! #     }],
//! #     dataset_fingerprint: ContentHash([0; 32]),
//! # };
//! # let split = VaultSplitSpec {
//! #     schema_version: 1, seed: 7, rule: SplitRule::Entity { salt: "a1".into() },
//! #     tables: vec![TableSplit { table, class: TableClass::Entity { column: "id".into() } }],
//! # };
//! let policy = SealPolicy::compile(&catalog, &split, None).unwrap();
//! let sealed = policy.seal("select * from users", Partition::Discovery, 100).unwrap();
//! assert!(sealed.as_sql().ends_with(r#"< 60) IS TRUE OFFSET 0) AS "t1" LIMIT 101"#));
//! assert!(policy.seal("select ssn from users", Partition::Discovery, 100).is_err());
//! ```
//!
//! # What does not compile
//!
//! `SealedSql` has no public field and no constructor:
//!
//! ```compile_fail,E0451
//! # use localrsi_sql_vault::SealedSql;
//! # fn forge(receipt: localrsi_types::data::VaultRewriteResult,
//! #          fingerprint: localrsi_types::data::QueryFingerprint) -> SealedSql {
//! SealedSql { receipt, fingerprint }
//! # }
//! ```
//!
//! ```compile_fail,E0308
//! # use localrsi_sql_vault::SealedSql;
//! let sealed = SealedSql::from(String::from("SELECT 1"));
//! ```
//!
//! An open vault cannot be used twice:
//!
//! ```compile_fail,E0382
//! # use localrsi_sql_vault::SealedVault;
//! # use localrsi_types::verify::{FrozenFinalists, StatTest};
//! async fn twice(
//!     vault: Box<dyn SealedVault>,
//!     frozen: &FrozenFinalists,
//!     tests: &[Option<StatTest>],
//! ) {
//!     let _ = vault.evaluate(frozen, tests).await;
//!     let _ = vault.evaluate(frozen, tests).await;
//! }
//! ```
//!
//! It cannot be copied or printed:
//!
//! ```compile_fail,E0277
//! # use localrsi_sql_vault::SealedVault;
//! fn needs_clone<T: Clone>(_: T) {}
//! fn copy(vault: Box<dyn SealedVault>) { needs_clone(vault) }
//! ```
//!
//! ```compile_fail,E0277
//! # use localrsi_sql_vault::SealedVault;
//! fn print(vault: Box<dyn SealedVault>) { println!("{vault:?}") }
//! ```
//!
//! A ticket opens once:
//!
//! ```compile_fail,E0382
//! # use localrsi_sql_vault::VaultTicket;
//! # use localrsi_types::{id::RunId, store::{RunStore, VaultLedger}};
//! async fn twice(ticket: Box<dyn VaultTicket>, run: RunId, runs: &dyn RunStore, ledger: &dyn VaultLedger) {
//!     let _ = ticket.open(run, runs, ledger).await;
//!     let _ = ticket.open(run, runs, ledger).await;
//! }
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{fmt, sync::Arc};

use localrsi_types::{
    data::{
        InnerSplit, OutputRole, Partition, QueryFingerprint, SchemaCatalog, TableRef,
        VaultRewriteResult, VaultSplitSpec, VisibleSchema,
    },
    error::{DataError, SqlGuardError, SqlRejection},
    id::ContentHash,
    schema,
};
use sha2::{Digest, Sha256};
use sqlparser::ast::Query;

mod allow;
mod anatomy;
mod ast;
pub mod failure;
mod fingerprint;
pub mod flight;
mod memo;
mod parse;
mod policy;
mod roles;
mod scope;
mod seal;
mod vault;

#[cfg(test)]
mod tests;

pub use memo::MemoCache;
pub use vault::{GateTicket, SealedVault, VaultPermit, VaultTicket};

use fingerprint::Facts;
use memo::ByteLru;
use policy::Compiled;

/// Bumped whenever the function, type or operator allowlist changes. Part of every memo key.
pub const ALLOWLIST_VERSION: u32 = 1;

/// Name of the scalar function that guards call on DataFusion: `(salt, canonical key) -> bucket`,
/// both text, `NULL` for a `NULL` key. `localrsi-data-fabric` registers it with
/// [`entity_bucket`] as its body. It is not on the function allowlist, so agent SQL that names
/// it is refused.
pub const ENTITY_BUCKET_FUNCTION: &str = "_localrsi_entity_bucket";

/// Budget of the text-to-SQL lookup in front of the parser (spec `04`, section 4.6).
const SEAL_CACHE_BYTES: u64 = 2 * 1024 * 1024;
/// Budget of [`SealPolicy::describe`]. A claim is described when it is proposed, registered, tested
/// and checked, and each time costs two trees and a copy of every CTE (`11f`, section 10).
const DESCRIBED_BYTES: u64 = 512 * 1024;

fn reject(code: SqlRejection) -> SqlGuardError {
    SqlGuardError { code, name: None }
}

/// `name` is printed exactly as the author wrote it.
fn reject_name(code: SqlRejection, name: impl fmt::Display) -> SqlGuardError {
    SqlGuardError {
        code,
        name: Some(name.to_string()),
    }
}

/// Catalog, split and masks compiled once per run. Predicates are ASTs, never strings.
pub struct SealPolicy {
    compiled: Compiled,
    recent: ByteLru<SealedSql>,
    described: ByteLru<Arc<QueryFingerprint>>,
}

/// Key of the lookups in front of the parser.
fn input_key(sql: &str, partition: Partition, max_rows: u32) -> ContentHash {
    ContentHash::of_parts(
        "localrsi.seal_input.v1",
        &[
            sql.as_bytes(),
            &partition_tag(partition),
            &max_rows.to_le_bytes(),
        ],
    )
}

impl SealPolicy {
    /// For discovery, training and the gate.
    ///
    /// Fails with `DataError::Split` on anything that would weaken the split: a key type whose
    /// comparison can fail or differ between tables, an integer event time (the catalog has no
    /// unit for it), an inner fold outside Discovery, or an inheritance chain without a key.
    pub fn compile(
        catalog: &SchemaCatalog,
        split: &VaultSplitSpec,
        inner: Option<&InnerSplit>,
    ) -> Result<Self, DataError> {
        Compiled::split(catalog, split, inner).map(Self::new)
    }

    /// Masks and allowlist without a split, for certified programs on live data.
    pub fn production(catalog: &SchemaCatalog) -> Result<Self, DataError> {
        Compiled::production(catalog).map(Self::new)
    }

    fn new(compiled: Compiled) -> Self {
        Self {
            compiled,
            recent: ByteLru::new(SEAL_CACHE_BYTES),
            described: ByteLru::new(DESCRIBED_BYTES),
        }
    }

    #[must_use]
    pub fn id(&self) -> ContentHash {
        self.compiled.id
    }

    #[must_use]
    pub fn visible_schema(&self) -> &VisibleSchema {
        &self.compiled.visible
    }

    /// Parse, validate, resolve, mask, confine, bound, render, re-parse. The only constructor
    /// of [`SealedSql`]. `Unfiltered` works only on a `production` policy, and no other
    /// partition works on it.
    ///
    /// For Postgres, every guard subquery in the output ends with `OFFSET 0`. Without it the
    /// planner may run an agent's expression on a vault row before the guard removes it (VLT-20).
    pub fn seal(
        &self,
        sql: &str,
        partition: Partition,
        max_rows: u32,
    ) -> Result<SealedSql, SqlGuardError> {
        let key = input_key(sql, partition, max_rows);
        if let Some(sealed) = self.recent.get(&key) {
            return Ok(sealed);
        }
        let sealed = self.seal_uncached(sql, partition, max_rows)?;
        self.remember(key, &sealed);
        Ok(sealed)
    }

    fn remember(&self, key: ContentHash, sealed: &SealedSql) {
        let size = sealed.as_sql().len() + sealed.fingerprint.canonical_sql.get().len() + 512;
        self.recent.insert(key, sealed.clone(), size as u64);
    }

    /// [`Self::seal`] without the lookup, for benchmark `B4`.
    #[doc(hidden)]
    pub fn seal_uncached(
        &self,
        sql: &str,
        partition: Partition,
        max_rows: u32,
    ) -> Result<SealedSql, SqlGuardError> {
        let draft = self.rewrite(sql, partition, max_rows)?;
        draft.verify()?;
        self.finish(draft)
    }

    /// The fingerprint of a claim's query, with its parts (P2-C1, P2-H3). It costs more than the
    /// one that every sealed query has, and only the check of a claim needs it. The query is sealed
    /// on the way, so [`Self::seal`] finds it afterwards.
    pub fn describe(
        &self,
        sql: &str,
        partition: Partition,
        max_rows: u32,
    ) -> Result<QueryFingerprint, SqlGuardError> {
        let key = input_key(sql, partition, max_rows);
        if let Some(known) = self.described.get(&key) {
            return Ok(QueryFingerprint::clone(&known));
        }
        let draft = self.rewrite(sql, partition, max_rows)?;
        draft.verify()?;
        let (query, facts) = (draft.query.clone(), draft.facts.clone());
        let sealed = self.finish(draft)?;
        self.remember(key, &sealed);
        let mut fingerprint = sealed.fingerprint;
        anatomy::describe(&self.compiled, &facts, *query, &mut fingerprint);
        let known = Arc::new(fingerprint.clone());
        self.described.insert(key, known, weight(&fingerprint));
        Ok(fingerprint)
    }

    /// Everything before the round-trip check: parse, validate, rewrite, render.
    #[doc(hidden)]
    pub fn rewrite(
        &self,
        sql: &str,
        partition: Partition,
        max_rows: u32,
    ) -> Result<Draft, SqlGuardError> {
        let side = self
            .compiled
            .side(partition)
            .ok_or_else(policy::unavailable)?;
        let mut query = parse::parse(sql)?;
        let mut sealer = seal::Sealer::new(&self.compiled, side);
        let row_limit = sealer.top(&mut query, max_rows)?;
        let sql = parse::render(&query, sql.len() + 1_024);
        Ok(Draft {
            query,
            sql,
            facts: sealer.facts,
            partition,
            max_rows,
            row_limit,
        })
    }

    fn finish(&self, draft: Draft) -> Result<SealedSql, SqlGuardError> {
        let Draft {
            query,
            sql,
            facts,
            partition,
            max_rows,
            row_limit,
        } = draft;
        let policy = &self.compiled;
        let sealed_hash = ContentHash::of_parts("localrsi.sealed_sql.v1", &[sql.as_bytes()]);
        let memo_key = ContentHash::of_parts(
            "localrsi.memo.v1",
            &[
                sql.as_bytes(),
                &policy.dataset_fingerprint.0,
                &partition_tag(partition),
                &policy.id.0,
                &ALLOWLIST_VERSION.to_le_bytes(),
                &max_rows.to_le_bytes(),
            ],
        );
        let fingerprint = facts.fingerprint(policy, &query, sealed_hash, memo_key)?;
        Ok(SealedSql {
            receipt: VaultRewriteResult {
                schema_version: schema::VAULT_REWRITE,
                partition,
                rewritten_sql: sql,
                sealed_hash,
                memo_key,
                policy_id: policy.id,
                split_hash: policy.split_hash,
                tables: fingerprint.tables.clone(),
                row_limit,
            },
            fingerprint,
        })
    }

    /// Rows of `table` on one side, sealed. Used once, to write partition files.
    ///
    /// The output has the visible columns, plus any withheld column that a guard reads, because
    /// the rewriter still runs over the files as a second layer (VLT-22). It has no `LIMIT`, and
    /// the receipt says so with `row_limit = u32::MAX`.
    pub fn seal_partition(
        &self,
        table: &TableRef,
        partition: Partition,
    ) -> Result<SealedSql, SqlGuardError> {
        let side = self
            .compiled
            .side(partition)
            .ok_or_else(policy::unavailable)?;
        let position = self.compiled.find_ref(table)?;
        let query = self.compiled.partition_query(position, side);
        let sql = parse::render(&query, 1_024);
        parse::verify_round_trip(&sql, &query)?;

        // The fingerprint describes the same read as an author would write it.
        let mut facts = Facts::default();
        facts.table(&self.compiled, position, 1);
        let mut plain = ast::derived(query);
        if let sqlparser::ast::TableFactor::Derived { alias, .. } = &mut plain {
            *alias = Some(ast::table_alias("t1"));
        }
        let columns = self.compiled.tables[position].columns.iter();
        let mut projection = columns
            .map(|column| ast::column("t1", &column.name))
            .collect::<Vec<_>>();
        if projection.is_empty() {
            projection.push(ast::number(1));
        }
        let described = ast::select(projection, plain, ast::all(Vec::new()));
        self.finish(Draft {
            query: Box::new(described),
            sql,
            facts,
            partition,
            max_rows: u32::MAX,
            row_limit: u32::MAX,
        })
    }
}

/// Bytes of a fingerprint, for the budget of the ones that are kept. Names count with 64 bytes.
fn weight(fingerprint: &QueryFingerprint) -> u64 {
    let roles = &fingerprint.roles;
    let columns = [
        &roles.aggregated,
        &roles.grouping,
        &roles.predicates,
        &roles.subqueries,
        &roles.ordering,
    ];
    let of_output = |output: &OutputRole| 2 + output.contrast.len() + 2 * output.links.len();
    let mut names = fingerprint.tables.len()
        + columns.map(Vec::len).into_iter().sum::<usize>()
        + roles.outputs.iter().map(of_output).sum::<usize>();
    let mut text = fingerprint.canonical_sql.get().len();
    if let Some(parts) = &fingerprint.parts {
        text += parts.body.get().len();
        for rows in &parts.measured {
            text += rows.sql.get().len();
            names += 1 + rows.columns.len();
        }
    }
    (text + 64 * names + 1_024) as u64
}

/// Rewritten SQL that has not passed the round-trip check. Nothing executes it.
#[doc(hidden)]
pub struct Draft {
    query: Box<Query>,
    sql: String,
    facts: Facts,
    partition: Partition,
    max_rows: u32,
    row_limit: u32,
}

impl Draft {
    /// Metric `seal_verify` of spec `04`, section 4.6.
    #[doc(hidden)]
    pub fn verify(&self) -> Result<(), SqlGuardError> {
        parse::verify_round_trip(&self.sql, &self.query)
    }
}

/// Stable bytes for hashing. The second byte is the fold.
fn partition_tag(partition: Partition) -> [u8; 2] {
    match partition {
        Partition::Discovery => [0, 0],
        Partition::Fit { fold } => [1, fold],
        Partition::InnerHoldout { fold } => [2, fold],
        Partition::SealedVault => [3, 0],
        Partition::Unfiltered => [4, 0],
    }
}

/// SQL that passed the guard. No `Deserialize`, no `From<String>`, no public field.
#[derive(Debug, Clone)]
pub struct SealedSql {
    receipt: VaultRewriteResult,
    fingerprint: QueryFingerprint,
}

impl SealedSql {
    #[must_use]
    pub fn as_sql(&self) -> &str {
        &self.receipt.rewritten_sql
    }

    #[must_use]
    pub fn receipt(&self) -> &VaultRewriteResult {
        &self.receipt
    }

    #[must_use]
    pub fn fingerprint(&self) -> &QueryFingerprint {
        &self.fingerprint
    }

    /// The memo key, if results of this query may be shared between callers. `None` for
    /// `SealedVault` and `InnerHoldout`, whose results never enter a cache or a flight (VLT-42,
    /// CP-105).
    #[must_use]
    pub fn shareable_key(&self) -> Option<ContentHash> {
        match self.receipt.partition {
            Partition::Discovery | Partition::Fit { .. } | Partition::Unfiltered => {
                Some(self.receipt.memo_key)
            }
            Partition::InnerHoldout { .. } | Partition::SealedVault => None,
        }
    }
}

/// `(u64::from_be_bytes(sha256(salt ":" key)[0..8]) >> 4) % 100` (VLT-04). Must equal the SQL
/// expression the rewriter emits.
#[must_use]
pub fn entity_bucket(salt: &str, canonical_key: &str) -> u8 {
    let digest = Sha256::new()
        .chain_update(salt)
        .chain_update(":")
        .chain_update(canonical_key)
        .finalize();
    let head = digest
        .iter()
        .take(8)
        .fold(0u64, |value, byte| (value << 8) | u64::from(*byte));
    u8::try_from((head >> 4) % 100).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod capability_tests {
    use super::*;

    #[test]
    fn capabilities_are_object_safe_and_shareable() {
        fn assert_send_sync<T: Send + Sync + ?Sized>() {}
        assert_send_sync::<dyn SealedVault>();
        assert_send_sync::<dyn VaultTicket>();
        assert_send_sync::<SealPolicy>();
        assert_send_sync::<flight::Coalescer<u64, String>>();
    }

    /// Expected values from `(int(sha256(b"salt:key").hexdigest()[:15], 16)) % 100` in Python.
    #[test]
    fn entity_bucket_matches_the_sql_definition() {
        for (salt, key, bucket) in BUCKETS {
            assert_eq!(entity_bucket(salt, key), bucket, "{salt}:{key}");
        }
    }

    const BUCKETS: [(&str, &str, u8); 11] = [
        ("a", "1", 41),
        ("a", "2", 80),
        ("0f3c", "customer-42", 96),
        ("", "", 23),
        // Spec `04`, section 3.4.
        ("s", "42", 32),
        ("s1", "42", 49),
        ("s1", "5001", 2),
        ("s1", "5003", 84),
        ("s1", "abc", 18),
        ("s1", "ABC", 29),
        ("s1", "", 26),
    ];
}
