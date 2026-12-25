//! Bounded pools (spec `08`, section 7.2) and the coalescing of queries (section 7.1).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use tokio::sync::oneshot;

/// Who is served first when a place gets free: Skeptics, then warm agents, then the others, each
/// in the order of arrival.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Priority {
    Skeptic,
    Warm,
    Usual,
}

struct Inner {
    free: usize,
    running: usize,
    arrivals: u64,
    waiting: BTreeMap<(Priority, u64), oneshot::Sender<Place>>,
}

/// A semaphore with priorities. An agent waits for a tool place in at most one queue, so none can
/// grow beyond the number of agents. Only those with a tool place enter the other pools, each with
/// as many queries as run at once (CP-109).
#[derive(Clone)]
pub(crate) struct Pool(Arc<Mutex<Inner>>);

/// One place. Dropping it serves the next in line.
pub(crate) struct Place(Option<Pool>);

impl Pool {
    pub(crate) fn new(places: usize) -> Self {
        Self(Arc::new(Mutex::new(Inner {
            free: places,
            running: 0,
            arrivals: 0,
            waiting: BTreeMap::new(),
        })))
    }

    /// The state is valid after each statement, so a poisoned lock is usable.
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Dropping the future leaves the queue.
    pub(crate) async fn enter(&self, priority: Priority) -> Place {
        loop {
            let turn = {
                let mut inner = self.lock();
                if inner.free > 0 {
                    inner.free -= 1;
                    inner.running += 1;
                    return Place(Some(self.clone()));
                }
                let (sender, turn) = oneshot::channel();
                inner.arrivals += 1;
                let arrival = inner.arrivals;
                inner.waiting.insert((priority, arrival), sender);
                turn
            };
            if let Ok(place) = turn.await {
                return place;
            }
        }
    }

    /// `(running, waiting)`.
    pub(crate) fn load(&self) -> (u32, u32) {
        let inner = self.lock();
        let waiting = inner
            .waiting
            .values()
            .filter(|sender| !sender.is_closed())
            .count();
        (inner.running as u32, waiting as u32)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let Some(pool) = self.0.take() else { return };
        loop {
            let next = {
                let mut inner = pool.lock();
                let next = inner.waiting.pop_first();
                if next.is_none() {
                    inner.free += 1;
                    inner.running -= 1;
                }
                next
            };
            let Some((_, sender)) = next else { return };
            match sender.send(Place(Some(pool.clone()))) {
                Ok(()) => return,
                // It has left the queue. Its place must not serve anyone by being dropped here.
                Err(mut place) => place.0 = None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn skeptics_go_first_and_nobody_is_forgotten() {
        let pool = Pool::new(1);
        let first = pool.enter(Priority::Usual).await;
        let served = Arc::new(Mutex::new(Vec::new()));
        let mut tasks = Vec::new();
        for (name, priority) in [
            ("a", Priority::Usual),
            ("b", Priority::Warm),
            ("gone", Priority::Skeptic),
            ("c", Priority::Skeptic),
        ] {
            let (pool, served) = (pool.clone(), served.clone());
            tasks.push(tokio::spawn(async move {
                let _place = pool.enter(priority).await;
                served.lock().unwrap().push(name);
            }));
            tokio::task::yield_now().await;
        }
        assert_eq!(pool.load(), (1, 4));
        tasks[2].abort();
        assert!((&mut tasks[2]).await.is_err());
        assert_eq!(pool.load(), (1, 3));
        drop(first);
        for (index, task) in tasks.into_iter().enumerate() {
            if index != 2 {
                task.await.unwrap();
            }
        }
        assert_eq!(*served.lock().unwrap(), ["c", "b", "a"]);
        assert_eq!(pool.load(), (0, 0));
    }

    /// A place that was sent to someone who then gave up is not lost.
    #[tokio::test]
    async fn an_unused_place_goes_on() {
        let pool = Pool::new(1);
        let first = pool.enter(Priority::Usual).await;
        let mut waits = Box::pin(pool.enter(Priority::Skeptic));
        assert!(futures_util::poll!(&mut waits).is_pending());
        drop(first);
        drop(waits);
        assert_eq!(pool.load(), (0, 0));
        drop(pool.enter(Priority::Usual).await);
    }
}
