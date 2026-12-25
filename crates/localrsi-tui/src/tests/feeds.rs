use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use localrsi_types::{
    control::{CommandAck, SnapshotSource},
    data::VaultIsolation,
    swarm::{RunPhase, SwarmEvent, SwarmEventKind},
};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tokio::{
    sync::{broadcast, mpsc, oneshot, watch},
    task::JoinSet,
    time::timeout,
};

use super::support::{self, FakeStore, Latest, Recorder, Sim};
use crate::{
    HANDOVER, LiveView, ScreenThread, Shutdown,
    app::{App, Machine},
    attach,
    feed::{Batch, Follower},
    meter::Meter,
    until_over,
};

const PATIENCE: Duration = Duration::from_secs(10);

fn event(seq: u64) -> SwarmEvent {
    support::event(
        seq,
        SwarmEventKind::PhaseEntered {
            phase: RunPhase::Scout,
        },
    )
}

async fn collect(batches: &mut mpsc::Receiver<Batch>, until: u64) -> (Vec<u64>, u64) {
    let mut seen = Vec::new();
    let mut missed = 0;
    while seen.last().copied().unwrap_or(0) < until {
        let batch = timeout(PATIENCE, batches.recv()).await.unwrap().unwrap();
        missed += batch.missed;
        seen.extend(batch.events.iter().map(|e| e.seq));
    }
    (seen, missed)
}

#[tokio::test]
async fn a_slow_screen_loses_no_event_and_never_blocks_the_sender() {
    let store = Arc::new(FakeStore::default());
    let (sender, receiver) = broadcast::channel(16);
    let (out, mut batches) = mpsc::channel(1);
    let meter = Arc::new(Meter::default());
    let follower = Follower::new(support::run_id(), store.clone(), out, Arc::clone(&meter));
    let task = tokio::spawn(follower.run(Some(receiver)));
    // The screen reads nothing. `send` of a broadcast is synchronous, so this loop would show it.
    for seq in 1..=5_000 {
        store.state().events.push(event(seq));
        sender.send(event(seq)).unwrap();
        if seq % 100 == 0 {
            tokio::task::yield_now().await;
        }
    }
    let (seen, missed) = collect(&mut batches, 5_000).await;
    assert_eq!(seen, (1..=5_000).collect::<Vec<_>>());
    assert_eq!(missed, 0);
    // The owner ends. The rest comes from the store.
    drop(sender);
    store.state().events.push(event(5_001));
    assert_eq!(collect(&mut batches, 5_001).await.0, [5_001]);
    drop(batches);
    timeout(PATIENCE, task).await.unwrap().unwrap();
}

#[tokio::test]
async fn gaps_that_nobody_can_fill_are_counted() {
    let store = Arc::new(FakeStore::default());
    let (sender, receiver) = broadcast::channel(16);
    let (out, mut batches) = mpsc::channel(8);
    let follower = Follower::new(support::run_id(), store, out, Arc::default());
    tokio::spawn(follower.run(Some(receiver)));
    let mut foreign = event(3);
    foreign.run_id = localrsi_types::id::RunId([9; 16]);
    for event in [event(1), event(1), foreign, event(5)] {
        sender.send(event).unwrap();
    }
    assert_eq!(collect(&mut batches, 5).await, (vec![1, 5], 3));
}

#[tokio::test]
async fn a_failing_store_is_reported_and_recovers() {
    let store = Arc::new(FakeStore::default());
    *store.state() = support::filled(RunPhase::Scout, VaultIsolation::Physical);
    store.state().fail = true;
    let mut tasks = JoinSet::new();
    let meter = Arc::default();
    let mut inlets = attach(
        &mut tasks,
        support::run_id(),
        store.clone(),
        None,
        None,
        meter,
    );
    let mut app = App::new(support::run_id(), false, Machine::default());
    timeout(PATIENCE, inlets.store.changed())
        .await
        .unwrap()
        .unwrap();
    inlets.store.mark_changed();
    inlets.drain(&mut app);
    assert_eq!(app.store.error.as_deref(), Some("database is busy"));
    assert!(super::text(&mut app, 80, 24).contains("! store: database is busy"));
    store.state().fail = false;
    timeout(PATIENCE, inlets.store.changed())
        .await
        .unwrap()
        .unwrap();
    inlets.store.mark_changed();
    inlets.drain(&mut app);
    assert_eq!(app.store.error, None);
    assert_eq!(app.order.len(), 40);
    assert_eq!(app.snapshot.phase, RunPhase::Scout);
}

/// Key, queue, port, answer, banner; and a snapshot, through the production wiring.
#[tokio::test]
async fn commands_go_through_the_port_and_come_back() {
    let store = Arc::new(FakeStore::default());
    let (_events, receiver) = broadcast::channel(16);
    let mut sim = Sim::new(1_000);
    sim.step();
    let (_snapshots, latest) = watch::channel(Arc::new(sim.snapshot));
    let control = Arc::new(Recorder::default());
    let source = Arc::new(Latest(latest));
    let live = LiveView {
        events: receiver,
        snapshots: source.clone(),
        control: control.clone(),
        shutdown: Box::pin(std::future::pending()),
    };
    let mut tasks = JoinSet::new();
    let meter = Arc::default();
    let mut inlets = attach(
        &mut tasks,
        support::run_id(),
        store,
        Some(live),
        None,
        meter,
    );
    let mut app = App::new(support::run_id(), true, Machine::default());
    inlets.drain(&mut app);
    assert!(Arc::ptr_eq(&app.snapshot, &source.latest()));

    let mut sent = Vec::new();
    for c in ['p', '+', 'b', 'd'] {
        let key = KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);
        let envelope = app.on_key(key).unwrap();
        sent.push(envelope.clone());
        inlets.submit(&mut app, envelope);
    }
    let (id, ack) = timeout(PATIENCE, inlets.acks.recv())
        .await
        .unwrap()
        .unwrap();
    app.on_ack(id, ack);
    while app.waiting_commands() > 0 {
        tokio::task::yield_now().await;
        inlets.drain(&mut app);
    }
    assert_eq!(control.seen(), sent);
    assert_eq!(app.banner.as_ref().unwrap().text, "drain: applied");

    // The port is gone: the key answers at once instead of waiting.
    tasks.shutdown().await;
    let key = KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE);
    let envelope = app.on_key(key).unwrap();
    inlets.submit(&mut app, envelope);
    assert_eq!(app.waiting_commands(), 0);
    assert!(app.banner.as_ref().unwrap().text.contains("busy"));
}

#[tokio::test]
async fn a_full_command_queue_is_busy() {
    let (commands, _held) = mpsc::channel(1);
    let (_b, batches) = mpsc::channel(1);
    let (_s, store) = watch::channel(Arc::default());
    let (_a, acks) = mpsc::channel::<(u64, CommandAck)>(1);
    let inlets = crate::Inlets {
        snapshots: None,
        batches,
        store,
        commands,
        acks,
        meter: Arc::default(),
    };
    let mut app = App::new(support::run_id(), true, Machine::default());
    for waiting in [1, 1, 1] {
        let key = KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE);
        let envelope = app.on_key(key).unwrap();
        inlets.submit(&mut app, envelope);
        assert_eq!(app.waiting_commands(), waiting);
    }
}

/// `11f`: a run that is cancelled or fails ends its view, without a key and without a signal.
#[tokio::test]
async fn the_view_ends_when_its_owner_says_so() {
    /// Ends the thread that does not listen, also when the test fails.
    struct Released(Arc<AtomicBool>);
    impl Drop for Released {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let released = Released(Arc::default());
    // Draws until it is told to stop, like the real one, and counts as restored after that.
    let restored = Arc::new(AtomicBool::new(false));
    let screen = |ends: bool| {
        let (restored, released) = (Arc::clone(&restored), Arc::clone(&released.0));
        ScreenThread::start(move |stop| {
            let over = || released.load(Ordering::SeqCst) || (ends && stop.load(Ordering::SeqCst));
            while !over() {
                std::thread::sleep(Duration::from_millis(1));
            }
            restored.store(true, Ordering::SeqCst);
            Ok(())
        })
        .unwrap()
    };
    let (cancel, cancelled) = oneshot::channel::<()>();
    let leave: Shutdown = Box::pin(async move {
        let _ = cancelled.await;
    });
    let (thread, finished) = screen(true);
    let view = tokio::spawn(until_over(thread, finished, leave));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!view.is_finished(), "it draws until somebody ends it");
    let asked = Instant::now();
    cancel.send(()).unwrap();
    timeout(PATIENCE, view).await.unwrap().unwrap().unwrap();
    assert!(asked.elapsed() < HANDOVER);
    assert!(
        restored.load(Ordering::SeqCst),
        "the thread has ended first"
    );

    // It was over before the view began, and a terminal that is stalled does not hold it.
    restored.store(false, Ordering::SeqCst);
    let (thread, finished) = screen(false);
    let asked = Instant::now();
    let over = until_over(thread, finished, std::future::ready(()));
    timeout(PATIENCE, over).await.unwrap().unwrap();
    assert!(asked.elapsed() >= HANDOVER);
    assert!(!restored.load(Ordering::SeqCst), "it still draws");
    // No thread is left behind for the tests that come later.
    drop(released);
    let ended = async {
        while !restored.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    timeout(PATIENCE, ended).await.unwrap();
}
