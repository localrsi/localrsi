//! AST guard, vault rewriter, memo cache and the sealed vault capability.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use async_trait::async_trait;
use localrsi_types::{
    data::*,
    error::*,
    id::{ContentHash, RunId},
    store::{RunStore, VaultLedger},
    verify::*,
};
use sha2::{Digest, Sha256};

pub mod flight;

/// Bumped whenever the function, type or operator allowlist changes. Part of every memo key.
pub const ALLOWLIST_VERSION: u32 = 1;

/// Catalog, split and masks compiled once per run. Predicates are ASTs, never strings.
pub struct SealPolicy {
    id: ContentHash,
    visible: VisibleSchema,
}

impl SealPolicy {
    /// For discovery, training and the gate.
    pub fn compile(
        _catalog: &SchemaCatalog,
        _split: &VaultSplitSpec,
        _inner: Option<&InnerSplit>,
    ) -> Result<Self, DataError> {
        Err(LocalRsiError::NotImplemented {
            feature: "SealPolicy::compile",
        }
        .into())
    }

    /// Masks and allowlist without a split, for certified programs on live data.
    pub fn production(_catalog: &SchemaCatalog) -> Result<Self, DataError> {
        Err(LocalRsiError::NotImplemented {
            feature: "SealPolicy::production",
        }
        .into())
    }

    #[must_use]
    pub fn id(&self) -> ContentHash {
        self.id
    }

    #[must_use]
    pub fn visible_schema(&self) -> &VisibleSchema {
        &self.visible
    }

    /// Parse, validate, resolve, mask, confine, bound, render, re-parse. The only constructor
    /// of [`SealedSql`]. `Unfiltered` works only on a `production` policy, and no other
    /// partition works on it.
    ///
    /// For Postgres, every guard subquery in the output ends with `OFFSET 0`. Without it the
    /// planner may run an agent's expression on a vault row before the guard removes it (VLT-20).
    ///
    /// Scaffold: fails closed. Every query is refused.
    pub fn seal(
        &self,
        _sql: &str,
        _partition: Partition,
        _max_rows: u32,
    ) -> Result<SealedSql, SqlGuardError> {
        Err(refused())
    }

    /// Rows of `table` on one side, sealed. Used once, to write partition files.
    pub fn seal_partition(
        &self,
        _table: &TableRef,
        _partition: Partition,
    ) -> Result<SealedSql, SqlGuardError> {
        Err(refused())
    }
}

const fn refused() -> SqlGuardError {
    SqlGuardError {
        code: SqlRejection::NotAQuery,
        name: None,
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

/// In-memory memo tier: strict LRU with an exact byte budget.
///
/// Scaffold: holds nothing, which is a correct cache that always misses.
pub struct MemoCache {
    _max_bytes: u64,
}

impl MemoCache {
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self {
            _max_bytes: max_bytes,
        }
    }

    #[must_use]
    pub fn get(&self, _sealed: &SealedSql) -> Option<QueryResult> {
        None
    }

    /// Ignores `SealedVault` and `InnerHoldout` results, and any result above a quarter of the budget.
    pub fn insert(&self, _sealed: &SealedSql, _result: &QueryResult) {}

    #[must_use]
    pub fn bytes(&self) -> u64 {
        0
    }
}

/// The Sealed Vault, as a capability that can be used once.
///
/// Not `Clone`, `Debug` or `Serialize`. Both reads consume it. It lives in this crate, not in
/// `localrsi-types`, so `localrsi-verifier`, `localrsi-specialize`, `localrsi-inference` and
/// `localrsi-cluster` cannot name it: they do not depend on this crate.
#[async_trait]
pub trait SealedVault: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Runs each frozen measurement and its vault checks once, in finalist order.
    async fn evaluate(
        self: Box<Self>,
        frozen: &FrozenFinalists,
    ) -> Result<Vec<VaultEvidence>, DataError>;

    async fn open_comparison(
        self: Box<Self>,
        frozen: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError>;
}

/// A right to open the Vault later. Holds a location, not a resource:
/// no file, connection, pool or `SessionContext` exists until `open` succeeds.
#[async_trait]
pub trait VaultTicket: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Reads the run, the freeze and the charge from disk and compares them. The caller cannot
    /// supply them, so a bug in the caller cannot open the Vault early.
    async fn open(
        self: Box<Self>,
        run: RunId,
        runs: &dyn RunStore,
        ledger: &dyn VaultLedger,
    ) -> Result<Box<dyn SealedVault>, DataError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_are_object_safe_and_shareable() {
        fn assert_send_sync<T: Send + Sync + ?Sized>() {}
        assert_send_sync::<dyn SealedVault>();
        assert_send_sync::<dyn VaultTicket>();
    }

    /// Expected values from `(int(sha256(b"salt:key").hexdigest()[:15], 16)) % 100` in Python.
    #[test]
    fn entity_bucket_matches_the_sql_definition() {
        for (salt, key, bucket) in BUCKETS {
            assert_eq!(entity_bucket(salt, key), bucket, "{salt}:{key}");
        }
    }

    const BUCKETS: [(&str, &str, u8); 4] = [
        ("a", "1", 41),
        ("a", "2", 80),
        ("0f3c", "customer-42", 96),
        ("", "", 23),
    ];
}
