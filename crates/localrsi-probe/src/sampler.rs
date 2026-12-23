//! One background thread for values that take longer than a sample may (P2-M1).

use std::{
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};

struct State<T> {
    value: T,
    /// When the last refresh was asked for.
    asked: Option<Instant>,
    /// From the request until the value is there. No request is made meanwhile.
    in_flight: bool,
    thread: bool,
}

/// The last value of a source, and the only thread that reads it. The thread starts with the
/// first request and lives as long as the process. A source that hangs costs that one thread.
pub struct Sampler<T: 'static> {
    state: Mutex<State<T>>,
    wake: Condvar,
    refresh: Duration,
}

impl<T: Copy + Send> Sampler<T> {
    pub const fn new(empty: T, refresh: Duration) -> Self {
        Self {
            state: Mutex::new(State {
                value: empty,
                asked: None,
                in_flight: false,
                thread: false,
            }),
            wake: Condvar::new(),
            refresh,
        }
    }

    /// The last value. Asks for a new one if that is `refresh` ago, and never waits for it.
    /// `source` is called once, on the thread, and makes the function that reads.
    pub fn latest<R: FnMut() -> T + 'static>(&'static self, source: fn() -> R) -> Option<T> {
        let mut state = self.state.lock().ok()?;
        let due = state.asked.is_none_or(|at| at.elapsed() > self.refresh);
        if due && !state.in_flight {
            state.asked = Some(Instant::now());
            state.in_flight = true;
            if state.thread {
                self.wake.notify_one();
            } else {
                state.thread = std::thread::Builder::new()
                    .name("host-sample".to_owned())
                    .spawn(move || self.serve(source()))
                    .is_ok();
                // Without a thread the value stays as it is until the next attempt.
                state.in_flight = state.thread;
            }
        }
        Some(state.value)
    }

    fn serve(&self, mut read: impl FnMut() -> T) {
        loop {
            let Ok(state) = self.state.lock() else { return };
            let Ok(state) = self.wake.wait_while(state, |state| !state.in_flight) else {
                return;
            };
            drop(state);
            let value = read();
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            state.value = value;
            state.in_flight = false;
        }
    }
}

/// A value that may fail to be read now and then, but not for long.
#[derive(Debug, Clone, Copy)]
pub struct Reading<T>(Option<(T, Instant)>);

impl<T: Copy> Reading<T> {
    pub const NONE: Self = Self(None);

    /// Keeps the old value after a failure.
    pub fn update(&mut self, value: Option<T>) {
        if let Some(value) = value {
            self.0 = Some((value, Instant::now()));
        }
    }

    /// `None` when the last success is longer ago than `max_age`.
    pub fn get(&self, max_age: Duration) -> Option<T> {
        self.0
            .filter(|(_, at)| at.elapsed() <= max_age)
            .map(|(value, _)| value)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::{AtomicU32, Ordering::SeqCst},
        thread::ThreadId,
    };

    use super::*;

    fn until(what: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !what() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn p2_m1_a_hanging_source_never_gets_a_second_thread() {
        type Value = (u32, Option<ThreadId>);
        static SAMPLER: Sampler<Value> = Sampler::new((0, None), Duration::ZERO);
        static THREADS: AtomicU32 = AtomicU32::new(0);
        static READS: AtomicU32 = AtomicU32::new(0);
        static HANGS: Mutex<()> = Mutex::new(());

        fn source() -> impl FnMut() -> Value {
            THREADS.fetch_add(1, SeqCst);
            || {
                let read = READS.fetch_add(1, SeqCst) + 1;
                drop(HANGS.lock());
                (read, Some(std::thread::current().id()))
            }
        }
        let sample = || SAMPLER.latest(source).unwrap();

        let hanging = HANGS.lock().unwrap();
        assert_eq!(sample(), (0, None));
        until(|| READS.load(SeqCst) == 1);
        // Each of these is due, because the refresh time is zero.
        let samplers: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(move || {
                    for _ in 0..2_000 {
                        assert_eq!(SAMPLER.latest(source), Some((0, None)));
                    }
                })
            })
            .collect();
        for sampler in samplers {
            sampler.join().unwrap();
        }
        assert_eq!((THREADS.load(SeqCst), READS.load(SeqCst)), (1, 1));

        // When the source answers again, the same thread goes on.
        drop(hanging);
        until(|| sample().0 == 1);
        let thread = sample().1.unwrap();
        until(|| sample().0 >= 5);
        assert_eq!(sample().1, Some(thread));
        assert_eq!(THREADS.load(SeqCst), 1);
    }

    #[test]
    fn a_young_value_is_not_read_again() {
        static SAMPLER: Sampler<u32> = Sampler::new(0, Duration::from_secs(3_600));
        fn source() -> impl FnMut() -> u32 {
            let mut reads = 0;
            move || {
                reads += 1;
                reads
            }
        }
        until(|| SAMPLER.latest(source) == Some(1));
        for _ in 0..100 {
            assert_eq!(SAMPLER.latest(source), Some(1));
        }
    }

    #[test]
    fn a_reading_outlives_a_failure_but_not_its_age() {
        let mut reading = Reading::NONE;
        reading.update(None);
        assert_eq!(reading.get(Duration::MAX), None);
        reading.update(Some(7));
        reading.update(None);
        assert_eq!(reading.get(Duration::from_secs(3_600)), Some(7));
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(reading.get(Duration::from_millis(1)), None);
    }
}
