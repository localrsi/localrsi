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
    /// What opening and sealing left behind beyond what the fabric reports: live allocations, such
    /// as the context of DataFusion, and idle pages.
    opened_heap: u64,
    opened_idle: u64,
    /// The most that the data plane has ever held.
    high: u64,
}

impl Account {
    const fn open(before: Footprint, after: Footprint, data_plane: u64) -> Self {
        Self {
            own_idle: before.idle(),
            opened_heap: after
                .heap
                .saturating_sub(before.heap)
                .saturating_sub(data_plane),
            opened_idle: after.idle().saturating_sub(before.idle()),
            high: data_plane,
        }
    }

    /// Data-plane part of `now`. `held` is what the fabric holds, `peak` the most it held since
    /// the last call.
    ///
    /// What the data plane once held and gave back is credited only as far as the process really
    /// has idle pages for it. When the system gets the pages back, or the swarm allocates in them,
    /// the credit goes down by as much.
    fn settle(&mut self, now: Footprint, held: u64, peak: u64) -> u64 {
        self.high = self.high.max(peak).max(held);
        let given_back = self.opened_idle + (self.high - held);
        let idle = now.idle().saturating_sub(self.own_idle);
        self.opened_heap + held + given_back.min(idle)
    }
}

/// Process and system values come from `localrsi-probe`, data-plane bytes from the fabric and the
/// observatory.
pub struct HostMonitor {
    data_plane: DataPlane,
    account: Mutex<Option<Account>>,
}

impl HostMonitor {
    /// `before` is the footprint of the process before it opened the source of `data_plane`.
    pub fn new(data_plane: DataPlane, before: Option<Footprint>) -> Self {
        let account = before.zip(Footprint::now()).map(|(before, after)| {
            let account = Account::open(before, after, data_plane.resident_bytes());
            tracing::debug!(?before, ?after, ?account, "memory of the opened source");
            account
        });
        Self {
            data_plane,
            account: Mutex::new(account),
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
            rss_bytes: now.map(|now| now.resident),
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
