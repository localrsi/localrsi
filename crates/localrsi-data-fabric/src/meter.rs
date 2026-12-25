//! What the data plane holds in memory, for the governor (`08` section 7.3; `11b`, P2-M2).

use std::sync::{
    Arc, Mutex, PoisonError, Weak,
    atomic::{AtomicU64, Ordering},
};

use datafusion::{
    error::DataFusionError,
    execution::{
        cache::{
            Cache, TableScopedPath,
            cache_manager::{
                CacheManagerConfig, CachedFileList, CachedFileMetadata, CachedFileMetadataEntry,
            },
            default_cache::DefaultCache,
        },
        disk_manager::{DiskManagerBuilder, DiskManagerMode},
        runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
    },
};
use object_store::path::Path;
use tokio::sync::Semaphore;

/// Limits per engine. The defaults of DataFusion add up to 71 MiB, more than the whole swarm may
/// use (NFR-001), and nothing reported them.
pub(crate) const FOOTERS: usize = 8 * 1024 * 1024;
pub(crate) const STATISTICS: usize = 2 * 1024 * 1024;
pub(crate) const FILE_LISTS: usize = 1024 * 1024;

/// The caches that every query of one engine shares.
pub(crate) struct Caches {
    footers: Arc<DefaultCache<Path, CachedFileMetadataEntry>>,
    statistics: Arc<DefaultCache<TableScopedPath, CachedFileMetadata>>,
    lists: Arc<DefaultCache<TableScopedPath, CachedFileList>>,
}

impl Caches {
    pub(crate) fn new() -> Self {
        Self {
            footers: Arc::new(DefaultCache::new(FOOTERS)),
            statistics: Arc::new(DefaultCache::new(STATISTICS)),
            lists: Arc::new(DefaultCache::new(FILE_LISTS)),
        }
    }

    /// The runtime of an engine. Queries share its files and caches and bring their own memory
    /// limit. No spill files: they would put rows into the temporary directory of the system.
    pub(crate) fn runtime(&self) -> Result<Arc<RuntimeEnv>, DataFusionError> {
        let config = CacheManagerConfig::default()
            .with_file_metadata_cache(Some(self.footers.clone()))
            .with_metadata_cache_limit(FOOTERS)
            .with_file_statistics_cache(Some(self.statistics.clone()))
            .with_file_statistics_cache_limit(STATISTICS)
            .with_list_files_cache(Some(self.lists.clone()))
            .with_list_files_cache_limit(FILE_LISTS);
        let no_disk = DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled);
        RuntimeEnvBuilder::new()
            .with_cache_manager(config)
            .with_disk_manager_builder(no_disk)
            .build_arc()
    }

    fn bytes(&self) -> u64 {
        let used = [
            self.footers.memory_used(),
            self.statistics.memory_used(),
            self.lists.memory_used(),
        ];
        used.into_iter().map(|bytes| bytes as u64).sum()
    }

    fn clear(&self) {
        self.footers.clear();
        self.statistics.clear();
        self.lists.clear();
    }
}

/// Plans that all engines of one data plane make at once. The queries run in parallel after that.
const PLANNING: usize = 1;

/// Bytes of running queries, their highest value, and the caches of the engines.
pub(crate) struct Meter {
    queries: AtomicU64,
    peak: AtomicU64,
    /// The part of a query that nothing can measure is limited by its number instead.
    pub(crate) planning: Semaphore,
    /// Weak, so an engine and its caches still end with their source.
    caches: Mutex<Vec<Weak<Caches>>>,
}

impl Default for Meter {
    fn default() -> Self {
        Self {
            queries: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            planning: Semaphore::new(PLANNING),
            caches: Mutex::default(),
        }
    }
}

impl std::fmt::Debug for Meter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Meter({})", self.queries())
    }
}

impl Meter {
    pub(crate) fn add(&self, bytes: u64) {
        let now = self.queries.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(now, Ordering::Relaxed);
    }

    pub(crate) fn sub(&self, bytes: u64) {
        self.queries.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Reserved by operators and held as results that are not handed over yet.
    pub(crate) fn queries(&self) -> u64 {
        self.queries.load(Ordering::Relaxed)
    }

    /// The highest value of [`Self::queries`] since the last call.
    pub(crate) fn take_peak(&self) -> u64 {
        let now = self.queries();
        self.peak.swap(now, Ordering::Relaxed).max(now)
    }

    pub(crate) fn watch(&self, caches: &Arc<Caches>) {
        let mut known = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        known.retain(|caches| caches.strong_count() > 0);
        known.push(Arc::downgrade(caches));
    }

    fn engines(&self) -> Vec<Arc<Caches>> {
        let known = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        known.iter().filter_map(Weak::upgrade).collect()
    }

    pub(crate) fn cache_bytes(&self) -> u64 {
        self.engines().iter().map(|caches| caches.bytes()).sum()
    }

    /// The next query reads what it needs from its files again.
    pub(crate) fn clear_caches(&self) {
        for caches in self.engines() {
            caches.clear();
        }
    }
}

/// Buffers of one query, counted until this is dropped.
pub(crate) struct Held {
    meter: Arc<Meter>,
    bytes: u64,
}

impl Held {
    pub(crate) const fn new(meter: Arc<Meter>) -> Self {
        Self { meter, bytes: 0 }
    }

    pub(crate) fn grow(&mut self, bytes: u64) {
        self.meter.add(bytes);
        self.bytes += bytes;
    }

    /// Down to `bytes`, when the parts of a result were joined into one.
    pub(crate) fn shrink_to(&mut self, bytes: u64) {
        let less = self.bytes.saturating_sub(bytes);
        self.meter.sub(less);
        self.bytes -= less;
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.meter.sub(self.bytes);
    }
}
