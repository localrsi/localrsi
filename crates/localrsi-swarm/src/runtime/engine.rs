//! What the effects of agents may reach: models, Discovery rows, the sandbox and the verifier.
//!
//! There is no Vault capability here. The run drops this value before the freeze.

use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use localrsi_sql_vault::flight::{Coalescer, FlightError, Join};
use localrsi_types::{
    data::{DiscoveryHandle, QueryFingerprint, QueryLimits, QueryReceipt, QueryResult, SqlRequest},
    error::{
        Classify, DataError, ErrorClass, QueryFailure, SandboxError, SqlGuardError, StoreError,
        VerifyError,
    },
    id::{AgentId, ContentHash},
    inference::{InferenceBackend, LoraAdapterRef},
    redact::{Redacted, Redactor},
    sandbox::SandboxLimits,
    verify::Verifier,
};
use tokio::{sync::Semaphore, time::Instant};
use tokio_util::sync::CancellationToken;

use super::{
    pool::{Pool, Priority},
    prompt::{Levels, WarmCache},
    turn::READERS,
};
use crate::{
    SpendMeter,
    core::{event::Cause, reducer, state::RunHeader},
    frame::{Batches, Frame},
    search::blackboard::CardPartition,
    store::{access::Packed, control::ControlStore},
};

/// Section 7.1: queries that run at once.
pub(crate) const SQL_PLACES: usize = 4;
/// Agents whose tools work at once: enough that no place of the pools below stays empty while some
/// of them compute. A tool that waits here is a few hundred bytes, and one that has begun holds its
/// statement, the analysis of it, and results (`11f`, section 10).
pub(super) const TOOL_PLACES: usize = 8;
const SANDBOX_PLACES: usize = 2;
/// Turns that the deadlines look at.
const TIMES: usize = 64;

pub(crate) struct Engines {
    pub(crate) store: Arc<dyn ControlStore>,
    pub(crate) header: Arc<RunHeader>,
    pub(crate) levels: Levels,
    /// In the order of `RunHeader::routes`.
    pub(crate) served: Vec<Served>,
    pub(crate) meter: Option<Arc<dyn SpendMeter>>,
    pub(crate) discovery: DiscoveryHandle,
    /// The sandbox, and the only code that looks into a batch.
    pub(crate) batches: Arc<dyn Batches>,
    pub(crate) verifier: Arc<dyn Verifier>,
    pub(crate) redactor: Arc<dyn Redactor>,
    /// One set for all agents, or a waiter could inherit another one's deadline (CP-106).
    pub(crate) limits: QueryLimits,
    pub(crate) sandbox_limits: SandboxLimits,
    pub(crate) shared: Shared,
}

/// Limits and caches of one process.
pub(crate) struct Shared {
    /// Entered before a tool reads what it has to do, and held until its answer is packed. The
    /// other pools are entered inside of it, never the other way round.
    pub(crate) tools: Pool,
    pub(crate) sql: Pool,
    pub(crate) transforms: Pool,
    pub(crate) cpu: Pool,
    /// For the answers that are read while their lane has a new call already.
    pub(crate) readers: Semaphore,
    warm: Mutex<WarmCache>,
    flights: Arc<Coalescer<Fetched, DataError>>,
    pub(crate) coalesced: AtomicU64,
    pub(crate) breach: Breach,
}

/// A layer below the agents has failed: the database refused a write that the AST guard let
/// through, or the source returned rows of another partition. This is nothing an agent can mend,
/// so the whole run stops (`04`, section 2.8).
#[derive(Default)]
pub(crate) struct Breach {
    found: Mutex<Option<DataError>>,
    /// Cancelled once `found` is set.
    pub(crate) told: CancellationToken,
}

impl Breach {
    fn note(&self, error: &DataError) {
        let kept = match error {
            DataError::Execute {
                kind: kind @ QueryFailure::WriteAttempt,
            } => DataError::Execute { kind: *kind },
            DataError::IsolationTooWeak => DataError::IsolationTooWeak,
            DataError::Role { reason } => DataError::Role {
                reason: reason.clone(),
            },
            _ => return,
        };
        let mut found = self.found.lock().unwrap_or_else(PoisonError::into_inner);
        found.get_or_insert(kept);
        self.told.cancel();
    }

    pub(crate) fn take(&self) -> Option<DataError> {
        self.found
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

/// The handle checks its source once. Every result says for itself where its rows come from.
pub(crate) fn discovery_only(result: QueryResult) -> Result<QueryResult, DataError> {
    // Every card of a discovery run says `Discovery`, so rows of `Fit` do not belong here either.
    match CardPartition::of(result.receipt.partition) {
        Some(CardPartition::Discovery) => Ok(result),
        _ => Err(DataError::IsolationTooWeak),
    }
}

impl Default for Shared {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        Self {
            tools: Pool::new(TOOL_PLACES),
            sql: Pool::new(SQL_PLACES),
            transforms: Pool::new(SANDBOX_PLACES),
            cpu: Pool::new(cores.saturating_sub(2).max(1)),
            readers: Semaphore::new(READERS),
            warm: Mutex::default(),
            flights: Arc::default(),
            coalesced: AtomicU64::new(0),
            breach: Breach::default(),
        }
    }
}

/// One model endpoint and what its last turns took.
pub(crate) struct Served {
    pub(crate) backend: Arc<dyn InferenceBackend>,
    pub(crate) adapter: Option<LoraAdapterRef>,
    first: Mutex<VecDeque<u64>>,
    whole: Mutex<VecDeque<u64>>,
}

impl Served {
    pub(crate) fn new(backend: Arc<dyn InferenceBackend>, adapter: Option<LoraAdapterRef>) -> Self {
        Self {
            backend,
            adapter,
            first: Mutex::default(),
            whole: Mutex::default(),
        }
    }

    /// Limits on a turn (section 7.2) and on the wait for its first token (section 8.3).
    pub(crate) fn patience(&self) -> (u64, u64) {
        (
            120_000.max(4 * p95(&self.whole)),
            30_000.max(8 * p95(&self.first)),
        )
    }

    pub(crate) fn took(&self, first_ms: u64, whole_ms: u64) {
        for (times, value) in [(&self.first, first_ms), (&self.whole, whole_ms)] {
            let mut times = times.lock().unwrap_or_else(PoisonError::into_inner);
            if times.len() == TIMES {
                times.pop_front();
            }
            times.push_back(value);
        }
    }
}

fn p95(times: &Mutex<VecDeque<u64>>) -> u64 {
    let times = times.lock().unwrap_or_else(PoisonError::into_inner);
    let mut sorted: Vec<u64> = times.iter().copied().collect();
    sorted.sort_unstable();
    sorted
        .get((sorted.len() * 95).div_ceil(100).saturating_sub(1))
        .copied()
        .unwrap_or(0)
}

/// A shared result with its decoded cells.
pub(crate) struct Fetched {
    pub(crate) result: QueryResult,
    pub(crate) frame: Frame,
}

/// What is left of an error once its text is gone (SQL-60).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Failed {
    pub(crate) class: ErrorClass,
    pub(crate) cause: Cause,
    pub(crate) deadline: bool,
    pub(crate) worker_died: bool,
}

impl Failed {
    pub(crate) const fn new(class: ErrorClass, cause: Cause) -> Self {
        Self {
            class,
            cause,
            deadline: false,
            worker_died: false,
        }
    }
}

impl From<&SqlGuardError> for Failed {
    fn from(error: &SqlGuardError) -> Self {
        Self::new(error.class(), Cause::Sql(error.code))
    }
}

impl From<&DataError> for Failed {
    fn from(error: &DataError) -> Self {
        let cause = match error {
            DataError::Guard(inner) => return inner.into(),
            DataError::Execute { kind } => Cause::Query(*kind),
            DataError::ResultTooLarge { .. } => Cause::ResultTooLarge,
            _ => Cause::Other,
        };
        Self {
            deadline: matches!(error, DataError::Timeout { .. }),
            ..Self::new(error.class(), cause)
        }
    }
}

impl From<&SandboxError> for Failed {
    fn from(error: &SandboxError) -> Self {
        let cause = match error {
            SandboxError::Syntax { .. } => Cause::TransformSource,
            SandboxError::Runtime { .. }
            | SandboxError::NonDeterministic
            | SandboxError::Blocked => Cause::TransformFailed,
            SandboxError::Limit { limit } => Cause::TransformLimit(*limit),
            SandboxError::OutputMismatch { .. } => Cause::TransformOutput,
            SandboxError::HostCallDenied { .. }
            | SandboxError::WorkerCrashed
            | SandboxError::NotImplemented(_) => Cause::Other,
        };
        Self {
            worker_died: matches!(error, SandboxError::WorkerCrashed),
            ..Self::new(error.class(), cause)
        }
    }
}

impl From<&VerifyError> for Failed {
    fn from(error: &VerifyError) -> Self {
        let cause = match error {
            VerifyError::InsufficientData { .. } => Cause::TooFewRows,
            VerifyError::DegenerateVariance => Cause::NoVariance,
            VerifyError::PseudoReplication { .. } => Cause::RepeatedEntities,
            _ => Cause::Other,
        };
        Self::new(error.class(), cause)
    }
}

/// A store that cannot be read fails every step, and the writer notices the same fault. So this
/// only has to end the step.
impl From<&StoreError> for Failed {
    fn from(error: &StoreError) -> Self {
        Self::new(error.class(), Cause::Other)
    }
}

/// The answer to one query.
pub(crate) struct Answer {
    pub(crate) fingerprint: QueryFingerprint,
    pub(crate) data: Arc<Fetched>,
    /// It cost nothing: from the memo, or shared with a query that was running.
    pub(crate) memo: bool,
}

impl Engines {
    pub(crate) fn request(&self, sql: &Redacted<String>) -> SqlRequest {
        SqlRequest {
            sql: sql.clone(),
            limits: self.limits,
        }
    }

    /// Runs `work` on a thread for computation (section 7.2). A panic there is a permanent
    /// failure of the step and not of the process.
    pub(crate) async fn compute<T: Send + 'static>(
        &self,
        priority: Priority,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, Failed> {
        let _place = self.shared.cpu.enter(priority).await;
        tokio::task::spawn_blocking(work)
            .await
            .map_err(|_| Failed::new(ErrorClass::Permanent, Cause::Other))
    }

    /// Identical queries of all agents run once (CP-100 to CP-107). The caller may leave at any
    /// time, and the last one to leave cancels the query.
    pub(crate) async fn fetch(
        self: &Arc<Self>,
        sql: &Redacted<String>,
        priority: Priority,
    ) -> Result<Answer, Failed> {
        let request = self.request(sql);
        let fingerprint = self
            .discovery
            .fingerprint(&request)
            .await
            .map_err(|error| Failed::from(&error))?;
        // The source has its own memo behind `query`, which outlives a flight.
        let (waiter, joined) = match self.shared.flights.join(fingerprint.memo_key, || None) {
            Join::Found(data) => {
                return Ok(Answer {
                    fingerprint,
                    data,
                    memo: true,
                });
            }
            Join::Joined(joined) => {
                let shared = joined.leader.is_none();
                if let Some(leader) = joined.leader {
                    let engines = Arc::clone(self);
                    // The first caller has no special role, so the query gets its own task.
                    tokio::spawn(
                        leader.run(async move { engines.run_query(&request, priority).await }),
                    );
                } else {
                    self.shared.coalesced.fetch_add(1, Ordering::Relaxed);
                }
                (joined.waiter, shared)
            }
        };
        match waiter.await {
            Ok(data) => {
                let memo =
                    joined || data.result.receipt.cache != localrsi_types::data::CacheOutcome::Miss;
                Ok(Answer {
                    fingerprint,
                    data,
                    memo,
                })
            }
            Err(FlightError::Failed(error)) => Err(Failed::from(&*error)),
            Err(FlightError::LeaderLost) => Err(Failed::new(ErrorClass::Transient, Cause::Other)),
        }
    }

    async fn run_query(
        &self,
        request: &SqlRequest,
        priority: Priority,
    ) -> Result<Fetched, DataError> {
        let _place = self.shared.sql.enter(priority).await;
        // SQL-61: once a layer behind the guard has failed, no further query reaches the source.
        // The ones already under way finish; the run is stopping.
        if self.shared.breach.told.is_cancelled() {
            return Err(DataError::Execute {
                kind: QueryFailure::SourceUnavailable,
            });
        }
        let result = self.discovery.query(request).await;
        let result = result
            .and_then(discovery_only)
            .inspect_err(|error| self.shared.breach.note(error))?;
        let batches = Arc::clone(&self.batches);
        let read = tokio::task::spawn_blocking(move || Fetched {
            frame: batches.read(&result),
            result,
        });
        read.await.map_err(|_| DataError::Execute {
            kind: QueryFailure::EngineRejected,
        })
    }

    /// The agent's messages from the warm cache or the store, checked against the hash chain of
    /// its slot (section 2.3).
    pub(crate) async fn hydrate(
        &self,
        agent: AgentId,
        head: ContentHash,
    ) -> Result<Vec<Packed>, StoreError> {
        let hashes = self.store.transcript(agent).await?;
        let found = hashes.iter().fold(ContentHash([0; 32]), |head, hash| {
            reducer::chain(head, *hash)
        });
        if found != head {
            return Err(crate::store::access::conflict(
                "a transcript",
                "another one than the agent wrote",
            ));
        }
        let mut blobs = Vec::with_capacity(hashes.len());
        for hash in hashes {
            blobs.push(self.packed(hash).await?);
        }
        Ok(blobs)
    }

    pub(crate) async fn packed(&self, hash: ContentHash) -> Result<Packed, StoreError> {
        let warm = self
            .shared
            .warm
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(hash);
        match warm {
            Some(blob) => Ok(blob),
            None => {
                let blob = self.store.packed(hash).await?;
                self.keep_warm(&blob);
                Ok(blob)
            }
        }
    }

    pub(crate) fn keep_warm(&self, blob: &Packed) {
        self.shared
            .warm
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .put(blob.clone());
    }

    pub(crate) fn warm_bytes(&self) -> u64 {
        self.shared
            .warm
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .bytes() as u64
    }

    pub(crate) fn cool(&self) {
        self.shared
            .warm
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

/// Receipts leave out what depends on load, so equal queries have equal receipts (`03`).
pub(crate) fn steady(receipt: &QueryReceipt) -> QueryReceipt {
    QueryReceipt {
        elapsed_us: 0,
        cache: localrsi_types::data::CacheOutcome::Miss,
        ..receipt.clone()
    }
}

pub(crate) fn millis_since(start: Instant) -> u32 {
    u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_95th_percentile_is_one_of_the_values() {
        let times = |values: &[u64]| Mutex::new(values.iter().copied().collect::<VecDeque<u64>>());
        assert_eq!(p95(&times(&[])), 0);
        assert_eq!(p95(&times(&[7])), 7);
        assert_eq!(p95(&times(&(1..=100).rev().collect::<Vec<_>>())), 95);
    }
}
