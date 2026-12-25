//! What the viewer reads from the store, and how many bytes it says it holds (P2-H7), and what it
//! says about falsifiers (P2-M17).

use std::sync::Arc;

use localrsi_types::{
    data::VaultIsolation,
    num::PValue,
    store::{FalsifierMark, FindingRow},
    swarm::{HypothesisStatus, RunPhase, RunStatus, SwarmEventKind},
    verify::FalsifierKind,
};

use super::{
    read,
    support::{self, FakeStore, Random, State},
    text,
};
use crate::{
    app::{App, Machine, Tab},
    attach,
    meter::Meter,
    model::falsifier_label,
    reader::{MAX_FINDINGS, MIN_FINDINGS, Reader},
    resident_bytes,
};

fn p(n: u64) -> PValue {
    PValue::from_log10(-2.0 - n as f64 / 100.0).unwrap()
}

/// `count` findings in all statuses, in a run whose last event is number 1.
fn store(count: u64) -> Arc<FakeStore> {
    let store = FakeStore::default();
    *store.state() = State {
        record: Some(support::record(RunPhase::Scout, RunStatus::Running, 1)),
        hypotheses: (0..count)
            .map(|n| support::candidate(n, FindingRow::STATUSES[n as usize % 6], p(n)))
            .collect(),
        archive: support::archive(),
        ..State::default()
    };
    Arc::new(store)
}

/// The next event of the run gives finding `n` another status.
fn change(store: &FakeStore, n: u64, status: HypothesisStatus) {
    let mut state = store.state();
    state.hypotheses[n as usize].status = status;
    let record = state.record.as_mut().unwrap();
    record.last_seq += 1;
    let seq = record.last_seq;
    state.changed.insert(support::hypothesis(n), seq);
}

fn other_event(store: &FakeStore) {
    store.state().record.as_mut().unwrap().last_seq += 1;
}

async fn refresh(reader: &mut Reader) -> bool {
    let (changed, error) = reader.refresh().await;
    assert!(error.is_none(), "{error:?}");
    changed
}

/// The rows held are the best ones of the store, without a gap.
fn assert_best(reader: &Reader, store: &FakeStore) {
    let state = store.state();
    let place = |status| FindingRow::STATUSES.iter().position(|one| *one == status);
    let mut all: Vec<_> = state
        .hypotheses
        .iter()
        .map(|h| {
            let p = h.discovery.as_ref().unwrap().p.log10_p();
            (place(h.status), p, h.hypothesis_id)
        })
        .collect();
    all.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
    let held = &reader.view.findings;
    assert!((MIN_FINDINGS.min(all.len())..=MAX_FINDINGS).contains(&held.len()));
    for (row, truth) in held.iter().zip(&all) {
        assert_eq!((place(row.status), row.id), (truth.0, truth.2));
    }
    assert_eq!(reader.view.findings_total, all.len() as u64);
}

#[tokio::test]
async fn p2_h7_a_long_run_loads_2000_rows_and_counts_all() {
    let store = store(5_000);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    assert!(refresh(&mut reader).await);
    assert_eq!(reader.view.findings.len(), 2_000);
    assert_eq!(reader.view.findings_total, 5_000);
    assert_best(&reader, &store);
    let reads = store.state().reads;
    assert_eq!((reads.whole, reads.changes, reads.rows), (1, 0, 2_000));

    let mut app = App::new(support::run_id(), false, Machine::default());
    app.on_store(Arc::new(reader.view.clone()));
    app.tab = Tab::Findings;
    let screen = text(&mut app, 120, 40);
    assert!(screen.contains("best 2000 of 5000"), "{screen}");
}

#[tokio::test]
async fn p2_h7_an_unchanged_sequence_number_loads_nothing() {
    let store = store(3_000);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    refresh(&mut reader).await;
    let (before, held) = (store.state().reads, reader.view.clone());
    for _ in 0..3 {
        assert!(!refresh(&mut reader).await);
    }
    let after = store.state().reads;
    assert_eq!(after.run, before.run + 3);
    assert_eq!(
        support::Reads { run: 0, ..after },
        support::Reads { run: 0, ..before }
    );
    // An event about something else loads no row either, and keeps every shared part.
    other_event(&store);
    assert!(refresh(&mut reader).await);
    let last = store.state().reads;
    assert_eq!((last.rows, last.counts), (before.rows, before.counts));
    assert!(Arc::ptr_eq(&held.findings, &reader.view.findings));
    assert!(Arc::ptr_eq(&held.elites, &reader.view.elites));
}

#[tokio::test]
async fn p2_h7_a_changed_finding_is_picked_up_alone() {
    let store = store(1_000);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    refresh(&mut reader).await;
    let before = reader.view.clone();
    assert_eq!(before.findings[999].status, HypothesisStatus::Refuted);
    change(&store, 5, HypothesisStatus::Survived);
    assert!(refresh(&mut reader).await);
    let reads = store.state().reads;
    assert_eq!((reads.whole, reads.changes, reads.rows), (1, 1, 1_001));
    assert_best(&reader, &store);
    let row = |id| reader.view.findings.iter().find(|f| f.id == id).unwrap();
    assert_eq!(
        row(support::hypothesis(5)).status,
        HypothesisStatus::Survived
    );
    // All other rows are the ones from before and not copies.
    let shared = before.findings.iter().filter(|f| Arc::ptr_eq(f, row(f.id)));
    assert_eq!(shared.count(), 999);

    // A new one, from an epoch that has closed.
    store
        .state()
        .hypotheses
        .push(support::candidate(1_000, HypothesisStatus::Candidate, p(1)));
    change(&store, 1_000, HypothesisStatus::Candidate);
    refresh(&mut reader).await;
    assert_best(&reader, &store);
}

/// Rows leave the table and others take their place, over thousands of changes.
#[tokio::test]
async fn p2_h7_the_table_stays_exact_while_findings_move() {
    let store = store(5_000);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    refresh(&mut reader).await;
    let mut random = Random(7);
    for _ in 0..400 {
        for _ in 0..random.below(12) {
            let status = FindingRow::STATUSES[random.below(6) as usize];
            change(&store, random.below(5_000), status);
        }
        refresh(&mut reader).await;
        assert_best(&reader, &store);
    }
    let reads = store.state().reads;
    assert!(reads.whole < 20, "{reads:?}");
    // More at once than one answer holds.
    for n in 0..3_000 {
        change(&store, n, HypothesisStatus::Refuted);
    }
    refresh(&mut reader).await;
    assert_best(&reader, &store);
}

#[tokio::test]
async fn p2_h7_the_archive_is_read_only_after_an_epoch_close() {
    let store = store(100);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    refresh(&mut reader).await;
    assert_eq!(store.state().reads.archive, 1);
    let cells = reader.view.elites.len();
    for n in 0..5 {
        change(&store, n, HypothesisStatus::Refuted);
        store.state().archive.pop();
        refresh(&mut reader).await;
    }
    assert_eq!(store.state().reads.archive, 1);
    assert_eq!(reader.view.elites.len(), cells);
    store.state().epoch = 1;
    other_event(&store);
    refresh(&mut reader).await;
    assert_eq!(store.state().reads.archive, 2);
    assert_eq!(reader.view.elites.len(), cells - 5);
}

#[tokio::test]
async fn certificates_are_read_from_the_gate_on_and_once() {
    let store = store(10);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    refresh(&mut reader).await;
    assert_eq!(store.state().reads.certificates, 0);
    let gated = support::filled(RunPhase::Report, VaultIsolation::Physical);
    store.state().record = Some(support::record(RunPhase::Gate, RunStatus::Running, 2));
    refresh(&mut reader).await;
    store.state().certificates = gated.certificates;
    for _ in 0..3 {
        other_event(&store);
        refresh(&mut reader).await;
    }
    assert_eq!(store.state().reads.certificates, 2);
    assert_eq!(reader.view.certificates.len(), 8);
}

/// A failed pass is repeated from the same place.
#[tokio::test]
async fn p2_h7_a_change_is_not_lost_when_the_store_is_busy() {
    let store = store(50);
    let mut reader = Reader::new(support::run_id(), store.clone(), false);
    refresh(&mut reader).await;
    change(&store, 3, HypothesisStatus::Refuted);
    store.state().fail = true;
    assert!(reader.refresh().await.1.is_some());
    store.state().fail = false;
    assert!(refresh(&mut reader).await);
    assert_best(&reader, &store);
}

#[tokio::test]
async fn p2_h7_the_observatory_reports_its_own_bytes() {
    assert_eq!(resident_bytes(), 0);
    let meter = Meter::install();
    let store = store(5_000);
    store.state().events = (1..=600)
        .map(|seq| {
            let phase = RunPhase::Scout;
            support::event(seq, SwarmEventKind::PhaseEntered { phase })
        })
        .collect();
    let mut tasks = tokio::task::JoinSet::new();
    let mut inlets = attach(
        &mut tasks,
        support::run_id(),
        store,
        None,
        None,
        Arc::clone(&meter),
    );
    let mut app = App::new(support::run_id(), false, Machine::default());
    inlets.store.changed().await.unwrap();
    let view = inlets.store.borrow_and_update().clone();
    let rows = view.heap_bytes() as u64;
    // 2,000 rows with statements of about 80 bytes.
    assert!((300_000..2_000_000).contains(&rows), "{rows}");
    // The batches in the queue count until the screen has applied them.
    while inlets.batches.len() < 2 {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let waiting = resident_bytes();
    assert!(waiting > rows, "{waiting} {rows}");
    inlets.drain(&mut app);
    assert_eq!(resident_bytes(), rows);
    let screen = app.heap_bytes();
    assert!(screen > 600 * 40, "{screen}");
    println!("viewer: {rows} bytes from the store, {screen} bytes of the screen");
    meter.set_screen(screen);
    assert_eq!(resident_bytes(), rows + screen as u64);
    // Nothing is left of an observatory that has ended.
    tasks.shutdown().await;
    drop((inlets, meter));
    assert_eq!(resident_bytes(), 0);
}

/// Three findings that survived, with different knowledge about the same five falsifiers.
#[tokio::test]
async fn p2_m17_only_a_falsifier_that_ran_gets_a_tick() {
    use FalsifierMark::{NotApplicable, Pass, Unresolved};
    let mut state = support::filled(RunPhase::Scout, VaultIsolation::Physical);
    state.hypotheses.truncate(3);
    for (n, checks) in [
        (0, [Some(Pass); 5]),
        (
            1,
            [
                Some(Pass),
                Some(Pass),
                Some(NotApplicable),
                Some(NotApplicable),
                Some(Unresolved),
            ],
        ),
        (2, [None; 5]),
    ] {
        state.checks.insert(support::hypothesis(n), checks);
    }
    let mut app = App::new(support::run_id(), false, Machine::default());
    app.on_store(read(state, true).await);
    app.tab = Tab::Findings;
    let mut screens = Vec::new();
    for at in 0..3 {
        app.finding = at;
        screens.push(text(&mut app, 200, 40));
    }
    for marks in [" ✓✓✓✓✓ ", " ✓✓––? ", " ····· "] {
        assert!(screens[0].contains(marks), "{marks}\n{}", screens[0]);
    }
    for badge in [
        "✓ ETL  ✓ Simpson",
        "– Leakage not applicable",
        "– Baseline not applicable",
        "? Fragility unresolved",
    ] {
        assert!(screens[1].contains(badge), "{badge}\n{}", screens[1]);
    }
    for kind in FalsifierKind::ALL {
        let badge = format!("· {} no result", falsifier_label(kind));
        assert!(screens[2].contains(&badge), "{badge}\n{}", screens[2]);
    }
}
