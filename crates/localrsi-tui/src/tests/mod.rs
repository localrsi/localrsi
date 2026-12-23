//! Whole-screen tests on `TestBackend`, keys, feeds and frame time.

mod feeds;
mod frames;
mod keys;
mod reads;
mod screens;
mod support;

use std::sync::Arc;

use localrsi_types::{
    data::VaultIsolation,
    swarm::{RunPhase, SwarmEventKind},
    verify::CheckId,
};
use ratatui::{Terminal, backend::TestBackend};
use tokio::sync::watch;

use crate::{
    app::{App, Machine},
    feed::Batch,
    meter::Meter,
    model::StoreView,
    reader, view,
};

/// Polls `store` once through the production reader.
async fn read(store: support::State, read_only: bool) -> Arc<StoreView> {
    let store = Arc::new({
        let fake = support::FakeStore::default();
        *fake.state() = store;
        fake
    });
    let (out, mut view) = watch::channel(Arc::default());
    let task = tokio::spawn(reader::poll_store(
        support::run_id(),
        store.clone(),
        Some(store),
        read_only,
        out,
        Arc::new(Meter::default()),
    ));
    view.changed().await.unwrap();
    task.abort();
    view.borrow_and_update().clone()
}

/// A live run with 1,000 agents in `phase`, and everything else that the views can show.
async fn app_in(phase: RunPhase, isolation: VaultIsolation) -> App {
    let machine = Machine {
        hardware: Some(support::hardware("Apple M4 Max", 5)),
        plan: Some(support::plan()),
    };
    let mut app = App::new(support::run_id(), true, machine);
    let mut sim = support::Sim::new(1_000);
    while sim.snapshot.phase < phase {
        sim.step();
    }
    if phase == RunPhase::Scout {
        (0..30).for_each(|_| sim.step());
    }
    let last = sim.snapshot.seq;
    sim.events.extend((20..40u64).map(|n| {
        support::event(
            last + n,
            SwarmEventKind::Refuted {
                hypothesis_id: support::hypothesis(n),
                check: if n % 2 == 0 {
                    CheckId::RowCountCliff
                } else {
                    CheckId::SignReversal
                },
            },
        )
    }));
    app.on_snapshot(Arc::new(sim.snapshot));
    app.on_events(&Batch {
        events: sim.events,
        missed: 0,
        caught_up: true,
    });
    app.on_store(read(support::filled(phase, isolation), false).await);
    app
}

/// The screen as one string per row.
fn screen(app: &mut App, width: u16, height: u16) -> Vec<String> {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| view::draw(frame, app)).unwrap();
    let buffer = terminal.backend().buffer();
    buffer
        .content()
        .chunks(usize::from(width.max(1)))
        .map(|row| row.iter().map(|cell| cell.symbol()).collect())
        .collect()
}

fn text(app: &mut App, width: u16, height: u16) -> String {
    screen(app, width, height).join("\n")
}
