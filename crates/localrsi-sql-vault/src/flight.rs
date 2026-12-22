//! Singleflight for identical sealed queries (spec `08`, section 7.1).
//!
//! [`step`] is the pure state machine. The simulation uses it directly.
//!
//! [`Coalescer`] is the concurrent shell around it. It decides nothing: it applies `step` under a
//! lock and carries out the action. It needs no async runtime, so it starts no task. The caller
//! whose [`Joined`] has a [`Leader`] spawns the query:
//!
//! ```
//! # use std::sync::Arc;
//! # use localrsi_sql_vault::flight::{Coalescer, FlightError, Join};
//! # use localrsi_types::id::ContentHash;
//! # async fn execute() -> Result<u64, String> { Ok(7) }
//! # fn spawn<F: Future + Send + 'static>(_: F) {}
//! async fn query(
//!     flights: &Arc<Coalescer<u64, String>>,
//!     key: ContentHash,
//! ) -> Result<Arc<u64>, FlightError<String>> {
//!     match flights.join(key, || None /* look in the memo again (CP-102) */) {
//!         Join::Found(result) => Ok(result),
//!         Join::Joined(joined) => {
//!             if let Some(leader) = joined.leader {
//!                 // Stores the result in the memo before it returns.
//!                 spawn(leader.run(execute()));
//!             }
//!             joined.waiter.await
//!         }
//!     }
//! }
//! ```

use std::{
    collections::BTreeMap,
    fmt,
    future::{Future, poll_fn},
    pin::{Pin, pin},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll, Waker},
};

use localrsi_types::id::ContentHash;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flight {
    Flying { generation: u64, waiters: u32 },
    Cancelling { generation: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightEvent {
    /// `fresh` comes from a counter that never repeats.
    Join {
        fresh: u64,
    },
    Leave {
        generation: u64,
    },
    Landed {
        generation: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightAction {
    None,
    Wait { generation: u64 },
    Start { generation: u64 },
    Cancel { generation: u64 },
}

/// `None` means that no entry exists for the key.
#[must_use]
pub fn step(flight: Option<Flight>, event: FlightEvent) -> (Option<Flight>, FlightAction) {
    match (flight, event) {
        (None | Some(Flight::Cancelling { .. }), FlightEvent::Join { fresh }) => (
            Some(Flight::Flying {
                generation: fresh,
                waiters: 1,
            }),
            FlightAction::Start { generation: fresh },
        ),
        (
            Some(Flight::Flying {
                generation,
                waiters,
            }),
            FlightEvent::Join { .. },
        ) => (
            Some(Flight::Flying {
                generation,
                waiters: waiters.saturating_add(1),
            }),
            FlightAction::Wait { generation },
        ),
        (
            Some(Flight::Flying {
                generation,
                waiters,
            }),
            FlightEvent::Leave { generation: left },
        ) if left == generation => {
            if waiters > 1 {
                (
                    Some(Flight::Flying {
                        generation,
                        waiters: waiters - 1,
                    }),
                    FlightAction::None,
                )
            } else {
                (
                    Some(Flight::Cancelling { generation }),
                    FlightAction::Cancel { generation },
                )
            }
        }
        (
            Some(Flight::Flying { generation, .. } | Flight::Cancelling { generation }),
            FlightEvent::Landed { generation: landed },
        ) if landed == generation => (None, FlightAction::None),
        // A stale generation, or a leave of a flight that is already being cancelled.
        (unchanged, _) => (unchanged, FlightAction::None),
    }
}

const SHARDS: usize = 16;

/// Why a waiter got no result. Failures reach the waiters of one flight and are never stored
/// (CP-104).
pub enum FlightError<E> {
    /// The query failed. All waiters share the error.
    Failed(Arc<E>),
    /// The leader was dropped before it finished, for example by a panic. Try again.
    LeaderLost,
}

impl<E> Clone for FlightError<E> {
    fn clone(&self) -> Self {
        match self {
            Self::Failed(error) => Self::Failed(Arc::clone(error)),
            Self::LeaderLost => Self::LeaderLost,
        }
    }
}

impl<E: fmt::Debug> fmt::Debug for FlightError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(error) => f.debug_tuple("Failed").field(error).finish(),
            Self::LeaderLost => f.write_str("LeaderLost"),
        }
    }
}

impl<E: fmt::Display> fmt::Display for FlightError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(error) => error.fmt(f),
            Self::LeaderLost => f.write_str("the shared query ended without a result"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for FlightError<E> {}

type Landing<T, E> = Result<Arc<T>, FlightError<E>>;

struct Signals<T, E> {
    landing: Option<Landing<T, E>>,
    cancelled: bool,
    leader: Option<Waker>,
    /// Woken once, when the flight lands. Keyed by waiter, so a dropped waiter leaves nothing.
    waiters: BTreeMap<u64, Waker>,
}

/// One execution. Lives as long as its leader or any of its waiters.
struct Shared<T, E> {
    generation: u64,
    signals: Mutex<Signals<T, E>>,
}

/// The maps and signals are valid after each statement, so a poisoned lock is usable (CP-103).
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<T, E> Shared<T, E> {
    fn cancel(&self) {
        let leader = {
            let mut signals = lock(&self.signals);
            signals.cancelled = true;
            signals.leader.take()
        };
        if let Some(leader) = leader {
            leader.wake();
        }
    }

    fn publish(&self, landing: Landing<T, E>) {
        let waiters = {
            let mut signals = lock(&self.signals);
            signals.landing = Some(landing);
            std::mem::take(&mut signals.waiters)
        };
        for waiter in waiters.into_values() {
            waiter.wake();
        }
    }
}

struct Entry<T, E> {
    flight: Flight,
    shared: Arc<Shared<T, E>>,
}

type Shard<T, E> = Mutex<BTreeMap<ContentHash, Entry<T, E>>>;

/// Runs identical queries once and gives every caller the same `Arc<T>`.
///
/// The key is [`SealedSql::shareable_key`](crate::SealedSql::shareable_key), which is `None` for
/// partitions that must not come here (CP-105).
pub struct Coalescer<T, E> {
    shards: [Shard<T, E>; SHARDS],
    /// Source of generations and waiter numbers. Never repeats.
    fresh: AtomicU64,
}

impl<T, E> Default for Coalescer<T, E> {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(BTreeMap::new())),
            fresh: AtomicU64::new(1),
        }
    }
}

/// Outcome of [`Coalescer::join`].
#[must_use]
pub enum Join<T, E> {
    /// The memo had the result.
    Found(Arc<T>),
    Joined(Joined<T, E>),
}

#[must_use]
pub struct Joined<T, E> {
    pub waiter: Waiter<T, E>,
    /// `Some` for the call that started the flight. Run it in a task of its own: the first
    /// caller has no special role, and the query must survive if that caller leaves (CP-100).
    pub leader: Option<Leader<T, E>>,
}

impl<T, E> Coalescer<T, E> {
    fn shard(&self, key: &ContentHash) -> &Shard<T, E> {
        &self.shards[usize::from(key.0[0]) % SHARDS]
    }

    /// Joins the running flight for `key`, or starts one.
    ///
    /// `memo` runs under the lock, and only if a flight would start. A leader stores its result
    /// before it lands, so there is no moment at which a finished query could run again
    /// (CP-102). It must be a short in-memory lookup.
    pub fn join(
        self: &Arc<Self>,
        key: ContentHash,
        memo: impl FnOnce() -> Option<Arc<T>>,
    ) -> Join<T, E> {
        let fresh = self.fresh.fetch_add(1, Ordering::Relaxed);
        let mut shard = lock(self.shard(&key));
        let current = shard.get(&key).map(|entry| entry.flight);
        let (next, action) = step(current, FlightEvent::Join { fresh });
        let starts = matches!(action, FlightAction::Start { .. });
        if starts && let Some(result) = memo() {
            // Nothing was changed yet, so there is nothing to undo.
            return Join::Found(result);
        }
        let shared = match (shard.get_mut(&key), next) {
            (Some(entry), Some(flight)) if !starts => {
                entry.flight = flight;
                Arc::clone(&entry.shared)
            }
            (_, next) => {
                let shared = Arc::new(Shared {
                    generation: fresh,
                    signals: Mutex::new(Signals {
                        landing: None,
                        cancelled: false,
                        leader: None,
                        waiters: BTreeMap::new(),
                    }),
                });
                if let Some(flight) = next {
                    let shared = Arc::clone(&shared);
                    shard.insert(key, Entry { flight, shared });
                }
                shared
            }
        };
        drop(shard);
        let leader = starts.then(|| Leader {
            flights: Arc::clone(self),
            key,
            shared: Arc::clone(&shared),
            landed: false,
        });
        Join::Joined(Joined {
            waiter: Waiter {
                flights: Arc::clone(self),
                key,
                number: fresh,
                shared,
                done: false,
            },
            leader,
        })
    }

    /// Applies an event of an existing flight.
    fn apply(&self, key: &ContentHash, event: FlightEvent) -> FlightAction {
        let mut shard = lock(self.shard(key));
        let current = shard.get(key).map(|entry| entry.flight);
        let (next, action) = step(current, event);
        match next {
            Some(flight) => {
                if let Some(entry) = shard.get_mut(key) {
                    entry.flight = flight;
                }
            }
            None => {
                shard.remove(key);
            }
        }
        action
    }

    /// Flights that are running or being cancelled.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.shards.iter().map(|shard| lock(shard).len()).sum()
    }
}

/// The right and the duty to run one query. Dropping it without a result tells the waiters
/// `LeaderLost` and frees the key.
#[must_use = "dropping the leader fails its waiters"]
pub struct Leader<T, E> {
    flights: Arc<Coalescer<T, E>>,
    key: ContentHash,
    shared: Arc<Shared<T, E>>,
    landed: bool,
}

impl<T, E> Leader<T, E> {
    /// Runs `work` and publishes its result, unless every waiter leaves first. Then `work` is
    /// dropped at its next `await`, and the query must cancel itself on drop.
    ///
    /// `work` must store a success in the memo before it returns (CP-102).
    pub async fn run(self, work: impl Future<Output = Result<T, E>>) {
        let finished = {
            let mut work = pin!(work);
            poll_fn(|cx| {
                if self.poll_cancelled(cx).is_ready() {
                    return Poll::Ready(None);
                }
                work.as_mut().poll(cx).map(Some)
            })
            .await
        };
        // Without a result, `drop` lands the cancelled flight.
        if let Some(result) = finished {
            self.land(result);
        }
    }

    /// Ready once no waiter is left.
    pub fn poll_cancelled(&self, cx: &mut Context<'_>) -> Poll<()> {
        let mut signals = lock(&self.shared.signals);
        if signals.cancelled {
            return Poll::Ready(());
        }
        match &mut signals.leader {
            Some(waker) => waker.clone_from(cx.waker()),
            empty => *empty = Some(cx.waker().clone()),
        }
        Poll::Pending
    }

    /// Frees the key, then wakes every waiter with the result.
    pub fn land(mut self, result: Result<T, E>) {
        self.finish(match result {
            Ok(value) => Ok(Arc::new(value)),
            Err(error) => Err(FlightError::Failed(Arc::new(error))),
        });
    }

    fn finish(&mut self, landing: Landing<T, E>) {
        self.landed = true;
        let generation = self.shared.generation;
        self.flights
            .apply(&self.key, FlightEvent::Landed { generation });
        self.shared.publish(landing);
    }
}

impl<T, E> Drop for Leader<T, E> {
    fn drop(&mut self) {
        if !self.landed {
            self.finish(Err(FlightError::LeaderLost));
        }
    }
}

/// Resolves to the shared result. Dropping it leaves the flight.
#[must_use = "futures do nothing unless awaited"]
pub struct Waiter<T, E> {
    flights: Arc<Coalescer<T, E>>,
    key: ContentHash,
    number: u64,
    shared: Arc<Shared<T, E>>,
    done: bool,
}

impl<T, E> Future for Waiter<T, E> {
    type Output = Result<Arc<T>, FlightError<E>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut signals = lock(&this.shared.signals);
        if let Some(landing) = &signals.landing {
            this.done = true;
            return Poll::Ready(landing.clone());
        }
        signals
            .waiters
            .entry(this.number)
            .and_modify(|waker| waker.clone_from(cx.waker()))
            .or_insert_with(|| cx.waker().clone());
        Poll::Pending
    }
}

impl<T, E> Drop for Waiter<T, E> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        lock(&self.shared.signals).waiters.remove(&self.number);
        let generation = self.shared.generation;
        let left = self
            .flights
            .apply(&self.key, FlightEvent::Leave { generation });
        if matches!(left, FlightAction::Cancel { .. }) {
            self.shared.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row of the table in spec `08`, section 7.1.
    #[test]
    fn follows_the_transition_table() {
        use FlightAction as A;
        use FlightEvent as E;
        let flying = |generation, waiters| {
            Some(Flight::Flying {
                generation,
                waiters,
            })
        };
        let cancelling = |generation| Some(Flight::Cancelling { generation });
        let rows = [
            (
                None,
                E::Join { fresh: 7 },
                flying(7, 1),
                A::Start { generation: 7 },
            ),
            (
                flying(1, 1),
                E::Join { fresh: 7 },
                flying(1, 2),
                A::Wait { generation: 1 },
            ),
            (
                flying(1, 2),
                E::Leave { generation: 1 },
                flying(1, 1),
                A::None,
            ),
            (
                flying(1, 1),
                E::Leave { generation: 1 },
                cancelling(1),
                A::Cancel { generation: 1 },
            ),
            (flying(1, 3), E::Landed { generation: 1 }, None, A::None),
            (
                cancelling(1),
                E::Join { fresh: 7 },
                flying(7, 1),
                A::Start { generation: 7 },
            ),
            (cancelling(1), E::Landed { generation: 1 }, None, A::None),
            (
                flying(7, 1),
                E::Leave { generation: 1 },
                flying(7, 1),
                A::None,
            ),
            (
                flying(7, 1),
                E::Landed { generation: 1 },
                flying(7, 1),
                A::None,
            ),
            (None, E::Landed { generation: 1 }, None, A::None),
        ];
        for (flight, event, next, action) in rows {
            assert_eq!(step(flight, event), (next, action), "{flight:?} {event:?}");
        }
    }
}
