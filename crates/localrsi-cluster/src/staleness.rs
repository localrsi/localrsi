//! How old the policy of a rollout may be (FR-081, CP-147 to CP-149, TR-40 to TR-42).
//!
//! A batch within the limit is kept and tagged with its lag. The trainer needs the version and
//! the log-probabilities of every step for the clipped ratio `π_now / π_v`, so nothing here
//! changes them.

use std::collections::{HashSet, VecDeque};

use async_trait::async_trait;
use localrsi_types::{
    cluster::RolloutBatch,
    error::StoreError,
    id::BatchId,
    store::{Lease, RunStore},
};
use std::sync::Arc;

/// Batches held in memory when no [`BatchSink`] is set. At about 50 KB each, 50 MB.
const BATCHES_MAX: usize = 1_024;
const SEEN_MAX: usize = 8_192;

/// `trainer_version - rollout_version`. `None` for a version that the trainer has not reached,
/// which no honest worker can report.
#[must_use]
pub const fn adapter_version_lag(trainer_version: u64, rollout_version: u64) -> Option<u64> {
    trainer_version.checked_sub(rollout_version)
}

/// Lag of a trajectory whose steps may mix versions. The oldest step decides. `None` without
/// steps, or if any step is newer than the trainer.
#[must_use]
pub fn trajectory_lag(
    trainer_version: u64,
    step_versions: impl IntoIterator<Item = u64>,
) -> Option<u64> {
    step_versions
        .into_iter()
        .try_fold(None, |oldest: Option<u64>, version| {
            let lag = adapter_version_lag(trainer_version, version)?;
            Some(Some(oldest.map_or(lag, |known| known.max(lag))))
        })
        .flatten()
}

/// A batch that may train, with the tags that the importance ratio needs.
#[derive(Debug, Clone, PartialEq)]
pub struct TaggedBatch {
    pub batch: RolloutBatch,
    /// Against the trainer version at the time of tagging. At most the limit.
    pub adapter_version_lag: u64,
    /// The node's log-probabilities drifted by more than 0.05, or were never compared. The
    /// trainer must compute `π_v` itself (TR-42).
    pub recompute_logprobs: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StalenessReport {
    pub accepted: u64,
    pub stale_dropped: u64,
    /// From a node whose base model or tokenizer differs.
    pub wrong_base: u64,
    /// Repeated uploads. Answered like the first one and not counted again.
    pub duplicate: u64,
    /// Accepted batches by lag, from 0 to the limit.
    pub lag_histogram: Vec<u64>,
}

/// Where accepted batches go before they are acknowledged (ARC-64).
#[async_trait]
pub trait BatchSink: Send + Sync {
    /// Durable when it returns. Idempotent on `batch_id`; `false` for a duplicate.
    async fn store(&self, batch: &RolloutBatch) -> Result<bool, StoreError>;
}

/// Writes to `rollout_batches` of one run.
pub struct RunStoreSink {
    pub runs: Arc<dyn RunStore>,
    pub lease: Lease,
}

#[async_trait]
impl BatchSink for RunStoreSink {
    async fn store(&self, batch: &RolloutBatch) -> Result<bool, StoreError> {
        self.runs.put_batch(&self.lease, batch).await
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Offer {
    Fresh {
        lag: u64,
    },
    Stale,
    /// Newer than the trainer.
    Future,
}

pub(crate) struct StalenessGate {
    max_lag: u64,
    /// `oldest_accepted` of the last broadcast. Can be stricter than `max_lag`.
    floor: u64,
    pub report: StalenessReport,
    batches: VecDeque<RolloutBatch>,
    seen: HashSet<BatchId>,
    seen_order: VecDeque<BatchId>,
}

impl StalenessGate {
    pub fn new(max_lag: u64) -> Self {
        Self {
            max_lag,
            floor: 0,
            report: StalenessReport::default(),
            batches: VecDeque::new(),
            seen: HashSet::new(),
            seen_order: VecDeque::new(),
        }
    }

    pub fn raise_floor(&mut self, floor: u64) {
        self.floor = self.floor.max(floor);
    }

    pub fn oldest_accepted(&self, current: u64) -> u64 {
        self.floor.max(current.saturating_sub(self.max_lag))
    }

    pub fn judge(&self, current: u64, version: u64) -> Offer {
        match adapter_version_lag(current, version) {
            None => Offer::Future,
            Some(_) if version < self.oldest_accepted(current) => Offer::Stale,
            Some(lag) => Offer::Fresh { lag },
        }
    }

    pub fn count_accepted(&mut self, lag: u64) {
        self.report.accepted += 1;
        let index = usize::try_from(lag.min(self.max_lag).min(1_024)).unwrap_or(0);
        if self.report.lag_histogram.len() <= index {
            self.report.lag_histogram.resize(index + 1, 0);
        }
        self.report.lag_histogram[index] += 1;
    }

    pub fn was_seen(&self, id: BatchId) -> bool {
        self.seen.contains(&id)
    }

    /// `false` if the batch was recorded before.
    pub fn mark_seen(&mut self, id: BatchId) -> bool {
        if !self.seen.insert(id) {
            return false;
        }
        self.seen_order.push_back(id);
        if self.seen_order.len() > SEEN_MAX
            && let Some(oldest) = self.seen_order.pop_front()
        {
            self.seen.remove(&oldest);
        }
        true
    }

    /// `false` when the queue is full. The worker then keeps the batch and repeats.
    pub fn has_room(&self) -> bool {
        self.batches.len() < BATCHES_MAX
    }

    pub fn keep(&mut self, batch: RolloutBatch) {
        self.batches.push_back(batch);
    }

    /// Oldest first. Batches that became stale while they waited are dropped and counted.
    pub fn take(&mut self, current: u64, limit: usize) -> Vec<(RolloutBatch, u64)> {
        let mut taken = vec![];
        while taken.len() < limit
            && let Some(batch) = self.batches.pop_front()
        {
            match self.judge(current, batch.adapter_version) {
                Offer::Fresh { lag } => {
                    self.count_accepted(lag);
                    taken.push((batch, lag));
                }
                Offer::Stale | Offer::Future => self.report.stale_dropped += 1,
            }
        }
        taken
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fr_081_lag_is_exact_and_the_limit_is_inclusive() {
        assert_eq!(adapter_version_lag(7, 7), Some(0));
        assert_eq!(adapter_version_lag(7, 5), Some(2));
        assert_eq!(adapter_version_lag(7, 8), None);
        assert_eq!(adapter_version_lag(u64::MAX, 0), Some(u64::MAX));

        let gate = StalenessGate::new(2);
        assert_eq!(gate.judge(7, 7), Offer::Fresh { lag: 0 });
        assert_eq!(gate.judge(7, 5), Offer::Fresh { lag: 2 });
        assert_eq!(gate.judge(7, 4), Offer::Stale);
        assert_eq!(gate.judge(7, 8), Offer::Future);
        assert_eq!(gate.judge(1, 0), Offer::Fresh { lag: 1 });
        assert_eq!(gate.oldest_accepted(1), 0);
    }

    #[test]
    fn the_oldest_step_decides_the_lag_of_a_trajectory() {
        assert_eq!(trajectory_lag(9, [9, 7, 8]), Some(2));
        assert_eq!(trajectory_lag(9, [9]), Some(0));
        assert_eq!(trajectory_lag(9, [9, 10]), None);
        assert_eq!(trajectory_lag(9, []), None);
    }

    #[test]
    fn a_broadcast_can_only_tighten_the_limit() {
        let mut gate = StalenessGate::new(2);
        gate.raise_floor(6);
        gate.raise_floor(3);
        assert_eq!(gate.oldest_accepted(7), 6);
        assert_eq!(gate.judge(7, 5), Offer::Stale);
        assert_eq!(gate.oldest_accepted(10), 8);
    }

    #[test]
    fn a_batch_id_is_seen_once() {
        let mut gate = StalenessGate::new(2);
        let id = BatchId([1; 16]);
        assert!(!gate.was_seen(id));
        assert!(gate.mark_seen(id));
        assert!(!gate.mark_seen(id));
        assert!(gate.was_seen(id));
    }
}
