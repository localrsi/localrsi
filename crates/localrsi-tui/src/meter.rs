//! The bytes that the observatory holds, so that the governor can tell them from the swarm's
//! (P2-H7, `08` section 7.3).
//!
//! Counted: rows from the store, batches of events on their way to the screen, the state of the
//! screen, and the terminal's buffers. The snapshots and the live events of an attached run belong
//! to the swarm and are not counted. Neither are pages that the allocator keeps after a load, so
//! the sum is never more than what a viewer adds to the resident set.

use std::{
    collections::VecDeque,
    mem::size_of,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

/// One per observatory. It is gone when the last task and the drawing thread are.
#[derive(Debug, Default)]
pub struct Meter {
    /// Set by the poller of the store.
    store: AtomicU64,
    /// Added when a batch is sent, taken off when the screen applies it.
    batches: AtomicU64,
    /// Set by the drawing thread.
    screen: AtomicU64,
}

/// The observatory of this process. There is one terminal, so there is at most one.
static CURRENT: Mutex<Weak<Meter>> = Mutex::new(Weak::new());

/// Heap bytes that the observatory of this process holds now, and 0 while none runs. Never
/// blocks for longer than a pointer copy, so a governor can call it for each sample.
///
/// The observatory is no part of the swarm. Its owner reports these bytes on their own and takes
/// them off what it governs:
///
/// ```text
/// governed = max(ledger, rss - data_plane - localrsi_tui::resident_bytes())
/// ```
#[must_use]
pub fn resident_bytes() -> u64 {
    let current = CURRENT.lock().unwrap_or_else(PoisonError::into_inner);
    current.upgrade().map_or(0, |meter| meter.bytes())
}

impl Meter {
    /// The meter that [`resident_bytes`] reads from now on.
    pub fn install() -> Arc<Self> {
        let meter = Arc::new(Self::default());
        *CURRENT.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(&meter);
        meter
    }

    pub fn bytes(&self) -> u64 {
        [&self.store, &self.batches, &self.screen]
            .into_iter()
            .map(|part| part.load(Ordering::Relaxed))
            .fold(0, u64::saturating_add)
    }

    pub fn set_store(&self, bytes: usize) {
        self.store.store(bytes as u64, Ordering::Relaxed);
    }

    pub fn set_screen(&self, bytes: usize) {
        self.screen.store(bytes as u64, Ordering::Relaxed);
    }

    pub fn batch_sent(&self, bytes: usize) {
        self.batches.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Only after the [`Self::batch_sent`] of the same batch.
    pub fn batch_applied(&self, bytes: usize) {
        self.batches.fetch_sub(bytes as u64, Ordering::Relaxed);
    }
}

pub fn vec<T>(items: &Vec<T>) -> usize {
    items.capacity() * size_of::<T>()
}

pub fn deque<T>(items: &VecDeque<T>) -> usize {
    items.capacity() * size_of::<T>()
}

/// What an [`Arc`] allocates for `T` itself.
pub const fn shared<T>() -> usize {
    size_of::<T>() + 2 * size_of::<usize>()
}
