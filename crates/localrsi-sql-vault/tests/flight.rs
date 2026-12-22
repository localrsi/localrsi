//! Concurrency and cancellation of the singleflight coalescer (spec `08`, section 7.1).
//!
//! The coalescer needs no runtime, so neither do these tests: tasks are threads that park.

use std::{
    collections::BTreeMap,
    future::Future,
    pin::pin,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
    thread::{self, Thread},
    time::Duration,
};

use localrsi_sql_vault::flight::{Coalescer, FlightError, Join, Joined, Leader, Waiter};
use localrsi_types::id::ContentHash;

type Flights = Arc<Coalescer<u64, String>>;

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut Context::from_waker(&waker)) {
            return output;
        }
        thread::park_timeout(Duration::from_secs(20));
    }
}

fn poll_once<F: Future + Unpin>(future: &mut F) -> Poll<F::Output> {
    std::pin::Pin::new(future).poll(&mut Context::from_waker(Waker::noop()))
}

/// SplitMix64, so that every run takes the same decisions.
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

fn key(n: u8) -> ContentHash {
    ContentHash([n; 32])
}

fn join(flights: &Flights, n: u8) -> Joined<u64, String> {
    match flights.join(key(n), || None) {
        Join::Joined(joined) => joined,
        Join::Found(_) => panic!("there is no memo"),
    }
}

/// Waits until a condition set by other threads holds.
fn until(condition: impl Fn() -> bool) {
    for _ in 0..200_000 {
        if condition() {
            return;
        }
        thread::sleep(Duration::from_micros(100));
    }
    panic!("the condition never held");
}

/// Pending until the flag is set. Does not register a waker, so it is only for work that is
/// polled again by its own thread.
async fn open(gate: &AtomicBool) {
    std::future::poll_fn(|cx| {
        if gate.load(Ordering::Acquire) {
            Poll::Ready(())
        } else {
            thread::sleep(Duration::from_micros(100));
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await;
}

/// 100 threads ask at the same time. Exactly one execution serves them all.
fn hundred_callers(
    outcome: Result<u64, String>,
    leaves: impl Fn(usize) -> bool + Sync,
) -> Vec<Result<Arc<u64>, FlightError<String>>> {
    const CALLERS: usize = 100;
    let flights = Flights::default();
    let executions = AtomicU32::new(0);
    let (joined, gone) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let gate = AtomicBool::new(false);
    let start = Barrier::new(CALLERS);
    let leaving = (0..CALLERS).filter(|caller| leaves(*caller)).count();
    let results = Mutex::new(Vec::new());
    thread::scope(|scope| {
        for caller in 0..CALLERS {
            let (flights, executions, gate) = (&flights, &executions, &gate);
            let (joined, gone, results) = (&joined, &gone, &results);
            let (start, leaves, outcome) = (&start, &leaves, &outcome);
            scope.spawn(move || {
                start.wait();
                let Joined { mut waiter, leader } = join(flights, 1);
                if let Some(leader) = leader {
                    scope.spawn(move || {
                        block_on(leader.run(async {
                            executions.fetch_add(1, Ordering::SeqCst);
                            open(gate).await;
                            outcome.clone()
                        }));
                    });
                }
                joined.fetch_add(1, Ordering::SeqCst);
                if leaves(caller) {
                    // Half of them leave after they registered a waker.
                    if caller % 2 == 0 {
                        assert!(poll_once(&mut waiter).is_pending());
                    }
                    until(|| joined.load(Ordering::SeqCst) == CALLERS);
                    drop(waiter);
                    gone.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                let result = block_on(waiter);
                results.lock().unwrap().push(result);
            });
        }
        until(|| joined.load(Ordering::SeqCst) == CALLERS);
        until(|| gone.load(Ordering::SeqCst) == leaving);
        assert_eq!(flights.in_flight(), 1);
        gate.store(true, Ordering::Release);
    });
    assert_eq!(executions.into_inner(), 1);
    assert_eq!(flights.in_flight(), 0, "an entry leaked");
    let results = results.into_inner().unwrap();
    assert_eq!(results.len(), CALLERS - leaving);
    results
}

#[test]
fn a_hundred_waiters_share_one_execution() {
    let results = hundred_callers(Ok(42), |_| false);
    let first = results[0].as_ref().unwrap();
    assert_eq!(**first, 42);
    for result in &results {
        // The same allocation, not an equal copy.
        assert!(Arc::ptr_eq(result.as_ref().unwrap(), first));
    }
}

#[test]
fn random_cancellations_do_not_disturb_the_rest() {
    for seed in 0..20 {
        let mut random = Random(seed);
        let mut leaves = [false; 100];
        for leave in &mut leaves {
            *leave = random.below(100) < 70;
        }
        // One survivor is enough to keep the query alive, whoever it is.
        leaves[random.below(100) as usize] = false;
        for result in hundred_callers(Ok(seed), |caller| leaves[caller]) {
            assert_eq!(*result.unwrap(), seed);
        }
    }
}

#[test]
fn an_error_reaches_every_waiter_and_is_not_kept() {
    let results = hundred_callers(Err("refused".to_owned()), |caller| caller % 3 == 0);
    let error = |result: &Result<Arc<u64>, FlightError<String>>| match result {
        Err(FlightError::Failed(error)) => Arc::clone(error),
        other => panic!("{other:?}"),
    };
    let first = error(&results[0]);
    assert_eq!(*first, "refused");
    assert!(
        results
            .iter()
            .all(|result| Arc::ptr_eq(&error(result), &first))
    );

    // The next caller starts over (CP-104).
    let flights = Flights::default();
    let failed = join(&flights, 1);
    failed.leader.unwrap().land(Err("refused".to_owned()));
    assert!(block_on(failed.waiter).is_err());
    let retry = join(&flights, 1);
    retry.leader.unwrap().land(Ok(5));
    assert_eq!(*block_on(retry.waiter).unwrap(), 5);
}

#[test]
fn a_panicking_leader_frees_its_key_and_its_waiters() {
    let flights = Flights::default();
    let first = join(&flights, 1);
    let others = (0..10)
        .map(|_| join(&flights, 1).waiter)
        .collect::<Vec<_>>();
    let leader = first.leader.unwrap();
    // `resume_unwind` unwinds like a panic, without the message.
    let crashed = thread::spawn(move || {
        block_on(leader.run(async { std::panic::resume_unwind(Box::new("crash")) }));
    });
    assert!(crashed.join().is_err());
    for waiter in others.into_iter().chain([first.waiter]) {
        assert!(matches!(block_on(waiter), Err(FlightError::LeaderLost)));
    }
    assert_eq!(flights.in_flight(), 0);

    // A task that is dropped before it ran is the same thing.
    let dropped = join(&flights, 1);
    drop(dropped.leader);
    assert!(matches!(
        block_on(dropped.waiter),
        Err(FlightError::LeaderLost)
    ));
    assert_eq!(flights.in_flight(), 0);
    assert!(join(&flights, 1).leader.is_some());
}

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[test]
fn the_query_is_cancelled_when_the_last_waiter_leaves() {
    let flights = Flights::default();
    let Joined { waiter, leader } = join(&flights, 1);
    let waiters = [waiter, join(&flights, 1).waiter, join(&flights, 1).waiter];
    let (started, stopped) = (AtomicBool::new(false), AtomicBool::new(false));
    thread::scope(|scope| {
        let (started, stopped) = (&started, &stopped);
        scope.spawn(move || {
            block_on(leader.unwrap().run(async move {
                let _guard = SetOnDrop(stopped);
                started.store(true, Ordering::SeqCst);
                // Never wakes by itself, so only the cancellation can end it.
                std::future::pending().await
            }));
        });
        until(|| started.load(Ordering::SeqCst));
        for waiter in waiters {
            assert!(!stopped.load(Ordering::SeqCst));
            drop(waiter);
        }
        until(|| stopped.load(Ordering::SeqCst));
    });
    assert_eq!(flights.in_flight(), 0);
}

/// CP-101: a new caller does not adopt a query that is being cancelled, and the end of the old
/// query does not touch the new one.
#[test]
fn a_new_flight_survives_the_end_of_a_cancelled_one() {
    let flights = Flights::default();
    let old = join(&flights, 1);
    drop(old.waiter);
    let mut new = join(&flights, 1);
    let new_leader = new.leader.take().expect("a new generation");
    old.leader.unwrap().land(Ok(1));
    assert_eq!(flights.in_flight(), 1);
    assert!(poll_once(&mut new.waiter).is_pending());
    let late = join(&flights, 1);
    assert!(late.leader.is_none());
    new_leader.land(Ok(2));
    assert_eq!(*block_on(new.waiter).unwrap(), 2);
    assert_eq!(*block_on(late.waiter).unwrap(), 2);
    assert_eq!(flights.in_flight(), 0);
}

/// CP-102: between "stored in the memo" and "landed" no caller can start a second execution.
#[test]
fn a_key_runs_once_however_the_callers_interleave() {
    const THREADS: usize = 8;
    const KEYS: u8 = 200;
    let flights = Flights::default();
    let memo = Mutex::new(BTreeMap::<ContentHash, Arc<u64>>::new());
    let executions: [AtomicU32; KEYS as usize] = std::array::from_fn(|_| AtomicU32::new(0));
    let start = Barrier::new(THREADS);
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                for n in 0..KEYS {
                    start.wait();
                    let look = || memo.lock().unwrap().get(&key(n)).cloned();
                    let value = match flights.join(key(n), look) {
                        Join::Found(value) => value,
                        Join::Joined(Joined { waiter, leader }) => {
                            if let Some(leader) = leader {
                                block_on(leader.run(async {
                                    executions[usize::from(n)].fetch_add(1, Ordering::SeqCst);
                                    let value = Arc::new(u64::from(n));
                                    memo.lock().unwrap().insert(key(n), value);
                                    Ok(u64::from(n))
                                }));
                            }
                            block_on(waiter).unwrap()
                        }
                    };
                    assert_eq!(*value, u64::from(n));
                }
            });
        }
    });
    for (n, count) in executions.iter().enumerate() {
        assert_eq!(count.load(Ordering::SeqCst), 1, "key {n}");
    }
    assert_eq!(flights.in_flight(), 0);
}

/// 10,000 random joins, leaves, polls and landings per seed, checked against a plain model.
#[test]
fn random_schedules_leave_nothing_behind() {
    struct Running {
        leader: Leader<u64, String>,
        flight: u64,
    }
    struct Waiting {
        waiter: Waiter<u64, String>,
        flight: u64,
    }
    for seed in 0..5 {
        let mut random = Random(seed);
        let flights = Flights::default();
        let mut running = Vec::<Running>::new();
        let mut waiting = Vec::<Waiting>::new();
        // Current flight of each key, and how each finished flight ended.
        let mut current = BTreeMap::<u8, u64>::new();
        let mut landed = BTreeMap::<u64, Result<u64, &str>>::new();
        let mut next = 0;
        for _ in 0..10_000 {
            match random.below(10) {
                0..=4 => {
                    let n = random.below(12) as u8;
                    let Joined { waiter, leader } = join(&flights, n);
                    let alive = current.get(&n).filter(|flight| {
                        !landed.contains_key(flight)
                            && waiting.iter().any(|waiting| waiting.flight == **flight)
                    });
                    assert_eq!(leader.is_none(), alive.is_some());
                    if let Some(leader) = leader {
                        next += 1;
                        current.insert(n, next);
                        running.push(Running {
                            leader,
                            flight: next,
                        });
                    }
                    waiting.push(Waiting {
                        waiter,
                        flight: current[&n],
                    });
                }
                5..=6 if !waiting.is_empty() => {
                    let at = random.below(waiting.len() as u64) as usize;
                    drop(waiting.swap_remove(at));
                }
                7..=8 if !waiting.is_empty() => {
                    let at = random.below(waiting.len() as u64) as usize;
                    let expected = landed.get(&waiting[at].flight).copied();
                    match (poll_once(&mut waiting[at].waiter), expected) {
                        (Poll::Pending, None) => continue,
                        (Poll::Ready(Ok(value)), Some(Ok(flight))) => assert_eq!(*value, flight),
                        (Poll::Ready(Err(FlightError::Failed(_))), Some(Err("failed"))) => {}
                        (Poll::Ready(Err(FlightError::LeaderLost)), Some(Err("lost"))) => {}
                        (got, expected) => panic!("{got:?} instead of {expected:?}"),
                    }
                    drop(waiting.swap_remove(at));
                }
                _ if !running.is_empty() => {
                    let at = random.below(running.len() as u64) as usize;
                    let Running { leader, flight } = running.swap_remove(at);
                    let abandoned = waiting.iter().all(|waiting| waiting.flight != flight);
                    let mut cx = Context::from_waker(Waker::noop());
                    assert_eq!(leader.poll_cancelled(&mut cx).is_ready(), abandoned);
                    let outcome = match random.below(3) {
                        0 => {
                            leader.land(Ok(flight));
                            Ok(flight)
                        }
                        1 => {
                            leader.land(Err("failed".to_owned()));
                            Err("failed")
                        }
                        _ => {
                            drop(leader);
                            Err("lost")
                        }
                    };
                    landed.insert(flight, outcome);
                }
                _ => {}
            }
        }
        waiting.clear();
        running.clear();
        assert_eq!(flights.in_flight(), 0, "seed {seed}");
    }
}
