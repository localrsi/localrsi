//! In-memory memo tier: strict LRU with an exact byte budget.

use std::sync::{Mutex, MutexGuard, PoisonError};

use localrsi_types::{
    data::{CacheOutcome, QueryResult},
    id::ContentHash,
};
use lru::LruCache;

use crate::SealedSql;

/// Charged per entry for keys, list links and the receipt.
const ENTRY_OVERHEAD: u64 = 512;

/// LRU list whose entries each carry a size. `bytes` is always the sum of the sizes.
struct Weighted<V> {
    entries: LruCache<ContentHash, (V, u64)>,
    bytes: u64,
}

pub(crate) struct ByteLru<V> {
    max_bytes: u64,
    inner: Mutex<Weighted<V>>,
}

impl<V: Clone> ByteLru<V> {
    pub(crate) fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            inner: Mutex::new(Weighted {
                entries: LruCache::unbounded(),
                bytes: 0,
            }),
        }
    }

    /// The state is valid after each statement, so a poisoned lock is usable.
    fn lock(&self) -> MutexGuard<'_, Weighted<V>> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn get(&self, key: &ContentHash) -> Option<V> {
        self.lock().entries.get(key).map(|(value, _)| value.clone())
    }

    /// Refuses a value above a quarter of the budget: it would evict too much else.
    pub(crate) fn insert(&self, key: ContentHash, value: V, size: u64) {
        if size > self.max_bytes / 4 {
            return;
        }
        let mut inner = self.lock();
        if let Some((_, old)) = inner.entries.pop(&key) {
            inner.bytes -= old;
        }
        while inner.bytes + size > self.max_bytes {
            let Some((_, (_, evicted))) = inner.entries.pop_lru() else {
                break;
            };
            inner.bytes -= evicted;
        }
        inner.entries.put(key, (value, size));
        inner.bytes += size;
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.lock().bytes
    }
}

/// In-memory memo tier: strict LRU with an exact byte budget.
pub struct MemoCache {
    results: ByteLru<QueryResult>,
}

impl MemoCache {
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self {
            results: ByteLru::new(max_bytes),
        }
    }

    /// A hit shares the Arrow buffers and says `CacheOutcome::Memory` in its receipt.
    #[must_use]
    pub fn get(&self, sealed: &SealedSql) -> Option<QueryResult> {
        let mut result = self.results.get(&sealed.shareable_key()?)?;
        result.receipt.cache = CacheOutcome::Memory;
        Some(result)
    }

    /// Ignores `SealedVault` and `InnerHoldout` results, and any result above a quarter of the
    /// budget. Also ignores a result whose receipt belongs to other SQL.
    pub fn insert(&self, sealed: &SealedSql, result: &QueryResult) {
        let Some(key) = sealed.shareable_key() else {
            return;
        };
        let (sql, receipt) = (sealed.receipt(), &result.receipt);
        if receipt.sealed_hash != sql.sealed_hash || receipt.partition != sql.partition {
            return;
        }
        let rows = result
            .batches
            .iter()
            .map(|batch| batch.get_array_memory_size() as u64)
            .fold(ENTRY_OVERHEAD, u64::saturating_add);
        self.results.insert(key, result.clone(), rows);
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.results.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> ContentHash {
        ContentHash([n; 32])
    }

    #[test]
    fn evicts_the_least_recently_used_within_an_exact_budget() {
        let cache = ByteLru::new(100);
        for n in 0..4 {
            cache.insert(key(n), n, 25);
        }
        assert_eq!(cache.bytes(), 100);
        assert_eq!(cache.get(&key(0)), Some(0));
        cache.insert(key(4), 4, 1);
        assert_eq!(cache.get(&key(1)), None, "oldest unused entry");
        assert_eq!(cache.get(&key(0)), Some(0), "was used");
        assert_eq!(cache.bytes(), 76);
        cache.insert(key(0), 9, 5);
        assert_eq!((cache.get(&key(0)), cache.bytes()), (Some(9), 56));
        cache.insert(key(7), 7, 26);
        assert_eq!(cache.get(&key(7)), None, "above a quarter of the budget");
    }
}
