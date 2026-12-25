//! The observatory on a made-up swarm of 1,000 agents. No model, database or network.
//!
//! `cargo run -p localrsi-tui --example observatory [read-only | panic]`
//!
//! `panic` crashes a task after two seconds, to check that the terminal comes back.

use std::{sync::Arc, time::Duration};

use localrsi_tui::{FleetContext, LiveView, run_with};
use localrsi_types::{control::SnapshotSource, data::VaultIsolation, swarm::RunPhase};
use tokio::sync::{broadcast, watch};

#[path = "../src/tests/support.rs"]
mod support;

use support::{FakeStore, Latest, Recorder, Sim};

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let store = Arc::new(FakeStore::default());
    *store.state() = support::filled(RunPhase::Scout, VaultIsolation::Physical);
    let mut sim = Sim::new(1_000);
    let (events, receiver) = broadcast::channel(1_024);
    let (snapshots, latest) = watch::channel(Arc::new(sim.snapshot.clone()));
    let source: Arc<dyn SnapshotSource> = Arc::new(Latest(latest));

    let state = Arc::clone(&store);
    tokio::spawn(async move {
        loop {
            // 20 Hz, the fastest rate of `08`, section 7.4. A run lasts a minute.
            for _ in 0..15 {
                tokio::time::sleep(Duration::from_millis(50)).await;
                snapshots.send_modify(|s| Arc::make_mut(s).at.0 += 50);
            }
            sim.step();
            {
                let mut state = state.state();
                if sim.snapshot.phase == RunPhase::Report && state.certificates.is_empty() {
                    let events = std::mem::take(&mut state.events);
                    *state = support::filled(RunPhase::Report, VaultIsolation::Physical);
                    state.events = events;
                }
                state.events.extend(sim.events.iter().cloned());
                let step = sim.snapshot.epoch.into();
                state.checkpoint = Some(support::checkpoint(step));
                if let Some(record) = &mut state.record {
                    record.last_seq = sim.snapshot.seq;
                    record.phase = sim.snapshot.phase;
                }
            }
            for event in sim.events.drain(..) {
                let _ = events.send(event);
            }
            snapshots.send_replace(Arc::new(sim.snapshot.clone()));
        }
    });
    if mode == "panic" {
        tokio::spawn(async {
            tokio::time::sleep(Duration::from_secs(2)).await;
            panic!("a task of the swarm failed");
        });
    }

    let live = (mode != "read-only").then(|| LiveView {
        events: receiver,
        snapshots: source,
        control: Arc::new(Recorder::default()),
        shutdown: Box::pin(std::future::pending()),
    });
    let fleet = FleetContext {
        hardware: Some(support::hardware("Apple M4 Max", 5)),
        plan: Some(support::plan()),
        project: Some(store.clone()),
    };
    run_with(support::run_id(), store, live, fleet).await
}
