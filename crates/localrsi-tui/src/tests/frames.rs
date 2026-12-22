use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use localrsi_types::{data::VaultIsolation, swarm::RunPhase};
use ratatui::{Terminal, backend::TestBackend};

use super::{read, support};
use crate::{
    app::{App, FrameStats, Machine, Tab},
    feed::Batch,
    view,
};

const BUDGET: Duration = Duration::from_millis(4);

/// 1,000 agents from `Scout` to `Report`. Each frame applies a new snapshot with its events and
/// draws, which is more than a real run asks for: snapshots come at 20 Hz.
#[tokio::test]
async fn frames_stay_far_below_the_budget() {
    let before = read(
        support::filled(RunPhase::Scout, VaultIsolation::Physical),
        false,
    )
    .await;
    let after = read(
        support::filled(RunPhase::Report, VaultIsolation::Physical),
        false,
    )
    .await;
    for (width, height) in [(80, 24), (120, 40), (200, 60)] {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        let mut times = Vec::new();
        for tab in Tab::ALL {
            let mut app = App::new(support::run_id(), true, Machine::default());
            app.on_store(before.clone());
            app.tab = tab;
            let mut sim = support::Sim::new(1_000);
            let mut phases = Vec::new();
            for _ in 0..80 {
                sim.step();
                if sim.snapshot.phase == RunPhase::Report {
                    app.on_store(after.clone());
                }
                let snapshot = Arc::new(sim.snapshot.clone());
                let batch = Batch {
                    events: std::mem::take(&mut sim.events),
                    ..Batch::default()
                };
                let start = Instant::now();
                app.on_snapshot(snapshot);
                app.on_events(&batch);
                terminal.draw(|frame| view::draw(frame, &mut app)).unwrap();
                times.push(start.elapsed());
                phases.push(app.snapshot.phase);
            }
            phases.dedup();
            assert_eq!(
                phases,
                [
                    RunPhase::Scout,
                    RunPhase::Challenge,
                    RunPhase::Freeze,
                    RunPhase::Gate,
                    RunPhase::Report
                ]
            );
        }
        times.sort();
        let at = |percent: usize| times[(times.len() - 1) * percent / 100];
        println!(
            "{width}x{height}: p50 {:?}, p95 {:?}, max {:?}",
            at(50),
            at(95),
            at(100)
        );
        // The median, because another process can take the core in any single frame.
        assert!(at(50) < BUDGET, "{width}x{height}: median {:?}", at(50));
    }
}

#[test]
fn frame_histogram_reports_upper_edges() {
    let mut stats = FrameStats::default();
    assert_eq!(stats.quantile(99), 64);
    (0..99).for_each(|_| stats.record(500));
    stats.record(3_000);
    assert_eq!(stats.quantile(50), 512);
    assert_eq!(stats.quantile(99), 512);
    assert_eq!(stats.quantile(100), 4_096);
    stats.record(u64::MAX);
    assert_eq!(stats.quantile(100), 64 << 11);
}
