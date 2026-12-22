//! Slots: at most `limit` requests at a time, waiting ones in seeded order (FR-035).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use localrsi_types::id::{ContentHash, StepId};
use tokio::sync::oneshot;

/// Successful turns without an out-of-memory response before one slot comes back. One epoch.
const GROW_AFTER: u32 = 32;

/// Waiters of one generation run in seeded order, before any later generation. A plain seeded
/// order could keep one request waiting for ever.
type Key = (u64, [u8; 32], u64);

struct State {
    cap: u32,
    limit: u32,
    active: u32,
    successes: u32,
    /// How often the limit was halved.
    shrinks: u64,
    generation: u64,
    arrivals: u64,
    waiting: BTreeMap<Key, oneshot::Sender<Permit>>,
}

pub(crate) struct Admission {
    seed: u64,
    state: Mutex<State>,
}

pub(crate) struct Permit {
    admission: Arc<Admission>,
    shrinks: u64,
}

impl Admission {
    pub fn new(seed: u64, slots: u32) -> Arc<Self> {
        let slots = slots.max(1);
        Arc::new(Self {
            seed,
            state: Mutex::new(State {
                cap: slots,
                limit: slots,
                active: 0,
                successes: 0,
                shrinks: 0,
                generation: 0,
                arrivals: 0,
                waiting: BTreeMap::new(),
            }),
        })
    }

    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        f(&mut self.state.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub fn limit(&self) -> u32 {
        self.with(|state| state.limit)
    }

    pub fn active(&self) -> u32 {
        self.with(|state| state.active)
    }

    /// Cancel-safe: a dropped waiter gives its slot to the next one.
    pub async fn acquire(self: &Arc<Self>, step: StepId) -> Permit {
        let turn = self.with(|state| {
            if state.active < state.limit && state.waiting.is_empty() {
                state.active += 1;
                return Err(state.shrinks);
            }
            state.arrivals += 1;
            let order = ContentHash::of_parts(
                "localrsi.admission.v1",
                &[&self.seed.to_le_bytes(), &step.0],
            );
            let (sender, receiver) = oneshot::channel();
            let key = (state.generation + 1, order.0, state.arrivals);
            state.waiting.insert(key, sender);
            Ok(receiver)
        });
        let permit = |shrinks| Permit {
            admission: self.clone(),
            shrinks,
        };
        let receiver = match turn {
            Ok(receiver) => receiver,
            Err(shrinks) => return permit(shrinks),
        };
        self.wake();
        // The sender lives in `self.waiting` until it is used, so this cannot fail.
        receiver.await.unwrap_or_else(|_| {
            permit(self.with(|state| {
                state.active += 1;
                state.shrinks
            }))
        })
    }

    /// Hands free slots to waiters. Sends outside the lock: a refused permit locks again when it
    /// is dropped.
    fn wake(self: &Arc<Self>) {
        while let Some((sender, shrinks)) = self.with(|state| {
            // Callers that gave up.
            state.waiting.retain(|_, sender| !sender.is_closed());
            if state.active >= state.limit {
                return None;
            }
            let (key, sender) = state.waiting.pop_first()?;
            state.generation = key.0;
            state.active += 1;
            Some((sender, state.shrinks))
        }) {
            // On failure the permit comes back and its drop releases the slot.
            let _ = sender.send(Permit {
                admission: self.clone(),
                shrinks,
            });
        }
    }

    pub fn succeeded(self: &Arc<Self>) {
        self.with(|state| {
            if state.limit < state.cap {
                state.successes += 1;
                if state.successes >= GROW_AFTER {
                    state.successes = 0;
                    state.limit += 1;
                }
            }
        });
        self.wake();
    }
}

impl Permit {
    /// Halves the slots, down to one. When a server dies, every request it was serving fails.
    /// That is one incident, so only requests admitted after the last halving count.
    pub fn out_of_memory(&self) {
        self.admission.with(|state| {
            if state.shrinks == self.shrinks {
                state.shrinks += 1;
                state.limit = (state.limit / 2).max(1);
                state.successes = 0;
            }
        });
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.admission.with(|state| state.active -= 1);
        self.admission.wake();
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::time::timeout;

    use super::*;

    fn step(n: u32) -> StepId {
        StepId::derive(&[&n.to_le_bytes()])
    }

    async fn order(seed: u64) -> Vec<u32> {
        let admission = Admission::new(seed, 1);
        let first = admission.acquire(step(1000)).await;
        let done = Arc::new(Mutex::new(Vec::new()));
        let tasks: Vec<_> = (0..12)
            .map(|n| {
                let (admission, done) = (admission.clone(), done.clone());
                tokio::spawn(async move {
                    let _permit = admission.acquire(step(n)).await;
                    done.lock().unwrap().push(n);
                })
            })
            .collect();
        while admission.with(|state| state.waiting.len()) < 12 {
            tokio::task::yield_now().await;
        }
        drop(first);
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(admission.active(), 0);
        done.lock().unwrap().clone()
    }

    #[tokio::test]
    async fn fr_035_the_queue_is_in_seeded_order() {
        let first = order(1).await;
        assert_eq!(first, order(1).await);
        assert_ne!(first, order(2).await);
        assert_ne!(first, (0..12).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn fr_035_the_limit_halves_and_grows_back() {
        let admission = Admission::new(0, 5);
        let mut held = Vec::new();
        for n in 0..5 {
            held.push(admission.acquire(step(n)).await);
        }
        for permit in &held {
            permit.out_of_memory();
        }
        assert_eq!(admission.limit(), 2, "one incident");
        // Five are active and two are allowed.
        let wait = Duration::from_millis(20);
        held.truncate(2);
        assert!(timeout(wait, admission.acquire(step(9))).await.is_err());
        held.clear();
        for _ in 0..3 {
            let permit = timeout(wait, admission.acquire(step(9))).await.unwrap();
            permit.out_of_memory();
            assert_eq!(admission.limit(), 1, "never below one");
        }
        for _ in 0..GROW_AFTER * 10 {
            admission.succeeded();
        }
        assert_eq!(admission.limit(), 5, "never above the plan");
    }

    #[tokio::test]
    async fn a_cancelled_waiter_leaks_no_slot() {
        let admission = Admission::new(0, 1);
        let held = admission.acquire(step(0)).await;
        for n in 1..50 {
            let waiter = admission.acquire(step(n));
            assert!(timeout(Duration::ZERO, waiter).await.is_err());
        }
        let last = tokio::spawn({
            let admission = admission.clone();
            async move { admission.acquire(step(99)).await }
        });
        tokio::task::yield_now().await;
        drop(held);
        drop(last.await.unwrap());
        assert_eq!(admission.active(), 0);
        assert!(admission.with(|state| state.waiting.is_empty()));
    }
}
