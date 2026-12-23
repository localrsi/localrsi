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
    max_bytes: u64,
}

impl<V> Weighted<V> {
    /// Drops the least recently used entries until at most `bytes` are left.
    fn evict_to(&mut self, bytes: u64) {
        while self.bytes > bytes {
            let Some((_, (_, evicted))) = self.entries.pop_lru() else {
                break;
            };
            self.bytes -= evicted;
        }
    }
}

pub(crate) struct ByteLru<V> {
    inner: Mutex<Weighted<V>>,
}

impl<V: Clone> ByteLru<V> {
    pub(crate) fn new(max_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(Weighted {
                entries: LruCache::unbounded(),
                bytes: 0,
                max_bytes,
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
        let mut inner = self.lock();
        if size > inner.max_bytes / 4 {
            return;
        }
        if let Some((_, old)) = inner.entries.pop(&key) {
            inner.bytes -= old;
        }
        let room = inner.max_bytes - size;
        inner.evict_to(room);
        inner.entries.put(key, (value, size));
        inner.bytes += size;
    }

    /// Evicts what does not fit any more. What fits stays.
    pub(crate) fn set_budget(&self, max_bytes: u64) {
        let mut inner = self.lock();
        inner.max_bytes = max_bytes;
        inner.evict_to(max_bytes);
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

    /// Changes the budget. The least recently used entries leave until the rest fits, so a lower
    /// budget keeps what is in use (`11b`, P2-M2).
    pub fn set_budget(&self, max_bytes: u64) {
        self.results.set_budget(max_bytes);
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

    /// P2-M2: the memo was replaced by an empty one at every change of the memory level.
    #[test]
    fn p2_m2_a_lower_budget_evicts_only_what_does_not_fit() {
        let cache = ByteLru::new(100);
        for n in 0..4 {
            cache.insert(key(n), n, 25);
        }
        assert_eq!(cache.get(&key(0)), Some(0), "now the most recent one");
        cache.set_budget(50);
        assert_eq!(cache.bytes(), 50);
        assert_eq!((cache.get(&key(3)), cache.get(&key(0))), (Some(3), Some(0)));
        assert_eq!((cache.get(&key(1)), cache.get(&key(2))), (None, None));
        cache.insert(key(8), 8, 13);
        assert_eq!(cache.get(&key(8)), None, "a quarter of the new budget");
        cache.set_budget(100);
        assert_eq!(cache.bytes(), 50, "a higher budget drops nothing");
        cache.set_budget(0);
        assert_eq!(cache.bytes(), 0);
        cache.insert(key(9), 9, 1);
        assert_eq!(cache.bytes(), 0, "nothing fits into an empty budget");
    }
}
