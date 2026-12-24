//! What the memory governor counts as the swarm (`08` section 7.3, CQ-4; `11b`, P2-M2).
//!
//! `governed = max(ledger, resident - data plane)`. The second term has to stay honest in both
//! directions. Pages that the data plane gave back and the allocator kept are not growth of the
//! swarm, so they must not push it into Emergency. Memory that the swarm took must show, also
//! when it lies in such pages and the resident set does not move. [`Account`] does both with one
//! more value: the bytes that are allocated right now.
//!
//! The observatory on the terminal is no part of the swarm either. It counts its own bytes
//! (P2-H7), and they are treated like those of the fabric.

use std::sync::{Mutex, PoisonError};

use localrsi_data_fabric::DataPlane;
use localrsi_types::hardware::{HostPort, HostSample};

/// Held by every test of this crate that runs a swarm, or that holds as much memory as one. The
/// governor measures the process, and in a test process that is all tests at once: two swarms side
/// by side charge each other's allocations to themselves, and both stop.
#[cfg(test)]
pub(crate) static SWARM_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Memory of this process at one moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Footprint {
    /// Resident set. In an unoptimized build it is `heap`: there the code pages and stack frames
    /// are several times those of a release build and say nothing about the swarm, while the
    /// limits of section 7.3 are for release builds. Growth of the heap is governed in both.
    resident: u64,
    /// Bytes in live allocations.
    heap: u64,
}

impl Footprint {
    /// For a process that owned nothing yet: everything it holds when its source is open counts
    /// as data plane.
    pub const NOTHING: Self = Self {
        resident: 0,
        heap: 0,
    };

    pub fn now() -> Option<Self> {
        Self::of(localrsi_probe::sample_host().rss_bytes)
    }

    fn of(rss: Option<u64>) -> Option<Self> {
        let heap = localrsi_sandbox::live_heap_bytes();
        let resident = if cfg!(debug_assertions) {
            heap
        } else {
            Some(rss?)
        }?;
        Some(Self {
            resident,
            // Without a count the whole resident set may be live.
            heap: heap.unwrap_or(resident).min(resident),
        })
    }

    /// Resident without a live allocation in it: code, stacks, and heap pages the allocator keeps.
    const fn idle(self) -> u64 {
        self.resident.saturating_sub(self.heap)
    }
}

/// How much of the resident set is data plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Account {
    /// Idle bytes that were there before the source was opened. Never data plane.
    own_idle: u64,
    /// Live allocations that opening and sealing left behind beyond what the fabric reports, such
    /// as the context of `DataFusion`.
    opened_heap: u64,
    /// Idle pages that the data plane is known to have left: those of the opening, and those that
    /// appeared when it gave memory back. The rest of the idle pages is the swarm's.
    credit: u64,
    /// What the data plane gave back at the last call without idle pages to show for it.
    pending: u64,
    /// Idle pages beyond `own_idle`, live allocations and `held` at the last call.
    idle: u64,
    heap: u64,
    held: u64,
}

impl Account {
    const fn open(before: Footprint, after: Footprint, data_plane: u64) -> Self {
        let idle = after.idle().saturating_sub(before.idle());
        Self {
            own_idle: before.idle(),
            opened_heap: after
                .heap
                .saturating_sub(before.heap)
                .saturating_sub(data_plane),
            credit: idle,
            pending: 0,
            idle,
            heap: after.heap,
            held: data_plane,
        }
    }

    /// Data-plane part of `now`. `held` is what the fabric holds, `peak` the most it held since
    /// the last call.
    ///
    /// Idle pages are credited when they appear while the data plane gives memory back, and only as
    /// many as it gave back. When the system takes pages back, or somebody allocates in them, the
    /// credit for them is gone for good: idle pages that appear later are not those of the data
    /// plane, however much it once held (`11f`, P2-M2).
    fn settle(&mut self, now: Footprint, held: u64, peak: u64) -> u64 {
        let idle = now.idle().saturating_sub(self.own_idle);
        self.credit = self.credit.min(idle);
        let new = idle.saturating_sub(self.idle);
        let given_back = self.held.max(peak).max(held) - held;
        let matched = new.min(given_back);
        // `now` is read before `held`. What was given back in between shows as a drop of the live
        // allocations at the next call.
        let late = (new - matched)
            .min(self.pending)
            .min(self.heap.saturating_sub(now.heap));
        self.credit += matched + late;
        self.pending = given_back - matched;
        (self.idle, self.heap, self.held) = (idle, now.heap, held);
        self.opened_heap + held + self.credit
    }
}

/// Process and system values come from `localrsi-probe`, data-plane bytes from the fabric and the
/// observatory.
pub struct HostMonitor {
    data_plane: DataPlane,
    account: Mutex<Option<Account>>,
    /// What the tests before this one left in the process, such as the databases that all tests of
    /// TrapBench share. Always 0 outside of `cargo test`.
    of_other_tests: u64,
}

impl HostMonitor {
    /// `before` is the footprint of the process before it opened the source of `data_plane`.
    pub fn new(data_plane: DataPlane, before: Option<Footprint>) -> Self {
        let account = before.zip(Footprint::now()).map(|(before, after)| {
            let account = Account::open(before, after, data_plane.resident_bytes());
            tracing::debug!(?before, ?after, ?account, "memory of the opened source");
            account
        });
        let of_other_tests = before.filter(|_| cfg!(test)).map_or(0, |b| b.resident);
        Self {
            data_plane,
            account: Mutex::new(account),
            of_other_tests,
        }
    }
}

impl HostPort for HostMonitor {
    fn sample(&self) -> HostSample {
        let sample = localrsi_probe::sample_host();
        let now = Footprint::of(sample.rss_bytes);
        let observatory = localrsi_tui::resident_bytes();
        let held = observatory + self.data_plane.resident_bytes();
        let peak = observatory + self.data_plane.take_peak_bytes();
        let mut account = self.account.lock().unwrap_or_else(PoisonError::into_inner);
        let data_plane_bytes = match (account.as_mut(), now) {
            (Some(account), Some(now)) => account.settle(now, held, peak),
            _ => held,
        };
        tracing::trace!(?now, held, peak, data_plane_bytes, "host sample");
        without_battery_in_tests(HostSample {
            rss_bytes: now.map(|now| now.resident.saturating_sub(self.of_other_tests)),
            data_plane_bytes,
            ..sample
        })
    }

    fn limit_memo(&self, percent: u8) {
        self.data_plane.limit_memo(percent);
    }
}

/// Below 20% on battery a run pauses until the charge is back (`08` section 8.4). A test that runs
/// a swarm would then wait for hours, so an unoptimized build has no battery.
fn without_battery_in_tests(sample: HostSample) -> HostSample {
    if !cfg!(debug_assertions) {
        return sample;
    }
    HostSample {
        on_battery: None,
        battery_percent: None,
        ..sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1_000_000;

    fn at(resident: u64, heap: u64) -> Footprint {
        Footprint {
            resident: resident * MB,
            heap: heap * MB,
        }
    }

    /// What the governor sees: 20 MB of its own, then a source that left 5 MB of live
    /// allocations and 10 MB of idle pages behind.
    struct Process(Account);

    impl Process {
        fn new() -> Self {
            Self(Account::open(at(20, 6), at(35, 11), 0))
        }

        fn governed(&mut self, now: Footprint, held: u64, peak: u64) -> u64 {
            (now.resident - self.0.settle(now, held * MB, peak * MB)) / MB
        }
    }

    #[test]
    fn opening_a_source_is_not_growth_of_the_swarm() {
        let mut process = Process::new();
        assert_eq!(process.governed(at(35, 11), 0, 0), 20);
        assert_eq!(process.governed(at(41, 17), 0, 0), 26, "its own growth is");
    }

    /// P2-M2, the repro: a memo of 60 MB is emptied at level Soft and the allocator keeps the
    /// pages. The value went from 35 MB to 95 MB, past every mark, and the run paused.
    #[test]
    fn p2_m2_emptying_the_memo_never_raises_the_governed_value() {
        let mut process = Process::new();
        assert_eq!(process.governed(at(110, 86), 60, 60), 35);
        assert_eq!(process.governed(at(110, 56), 30, 60), 35, "half of it");
        assert_eq!(process.governed(at(110, 26), 0, 30), 35, "all of it");
        assert_eq!(process.governed(at(70, 26), 0, 0), 35, "pages went back");
        assert_eq!(process.governed(at(60, 26), 0, 0), 35);
        // The memo fills up again.
        assert_eq!(process.governed(at(90, 66), 40, 40), 35);
    }

    /// The other direction: what the swarm takes shows, also inside pages that the data plane
    /// left behind, where the resident set does not move.
    #[test]
    fn p2_m2_the_swarm_cannot_hide_in_pages_of_the_data_plane() {
        let mut process = Process::new();
        assert_eq!(process.governed(at(110, 86), 60, 60), 35);
        assert_eq!(process.governed(at(110, 26), 0, 60), 35);
        assert_eq!(process.governed(at(110, 41), 0, 0), 50);
        assert_eq!(process.governed(at(110, 66), 0, 0), 75);
    }

    /// A query between two samples leaves idle pages that only its peak explains.
    #[test]
    fn p2_m2_a_short_query_is_not_charged_to_the_swarm() {
        let mut process = Process::new();
        assert_eq!(process.governed(at(75, 11), 0, 40), 20);
        // Idle pages beyond everything the data plane ever held are somebody else's.
        assert_eq!(process.governed(at(85, 11), 0, 0), 30);
    }

    /// `11f`, P2-M2: the memo is emptied and the system takes the pages back. That is no growth.
    /// What the swarm then takes without telling the allocator is, at once and in full, although
    /// the data plane once held more than that.
    #[test]
    fn p2_m2_a_credit_that_was_used_up_does_not_come_back() {
        let mut process = Process::new();
        assert_eq!(process.governed(at(110, 86), 60, 60), 35);
        assert_eq!(process.governed(at(60, 26), 0, 60), 35, "emptied");
        assert_eq!(process.governed(at(60, 26), 0, 0), 35);
        assert_eq!(process.governed(at(85, 26), 0, 0), 60, "native growth");
        assert_eq!(process.governed(at(85, 26), 0, 0), 60, "and it stays");
        // The same after the pages were there for a while.
        let mut process = Process::new();
        process.governed(at(110, 86), 60, 60);
        assert_eq!(process.governed(at(110, 26), 0, 60), 35);
        assert_eq!(process.governed(at(60, 26), 0, 0), 35, "taken back later");
        assert_eq!(process.governed(at(85, 26), 0, 0), 60);
        // A query that runs meanwhile is credited for its own pages only.
        assert_eq!(process.governed(at(105, 26), 0, 10), 70);
    }

    /// The memory was given back between the two readings of one sample: `held` knows it already,
    /// the resident set does not.
    #[test]
    fn p2_m2_a_sample_in_the_middle_of_an_eviction_is_corrected_by_the_next() {
        let mut process = Process::new();
        assert_eq!(process.governed(at(110, 86), 60, 60), 35);
        process.governed(at(110, 86), 0, 60);
        assert_eq!(process.governed(at(110, 26), 0, 0), 35);
        // Only the next one, and only for allocations that are gone.
        let mut process = Process::new();
        process.governed(at(110, 86), 60, 60);
        process.governed(at(60, 26), 0, 60);
        assert_eq!(process.governed(at(80, 26), 0, 0), 55);
        assert_eq!(process.governed(at(80, 16), 0, 0), 55);
    }

    #[test]
    fn a_test_does_not_wait_for_the_charger() {
        let sample = without_battery_in_tests(HostSample {
            on_battery: Some(true),
            battery_percent: Some(5),
            free_disk_bytes: Some(1),
            ..HostSample::default()
        });
        let expected = HostSample {
            free_disk_bytes: Some(1),
            ..HostSample::default()
        };
        assert_eq!(sample, expected);
    }

    #[test]
    fn an_unoptimized_build_is_governed_by_its_heap() {
        let now = Footprint::of(Some(u64::MAX)).unwrap();
        assert_eq!(now.idle(), 0);
        assert!(now.heap > 0 && now.resident < u64::MAX);
    }
}
