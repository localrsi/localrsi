//! `11f`, H-4: every try that a provider may bill is written down before it is sent, whichever
//! router sends it.
#![allow(clippy::unwrap_used)]

mod common;

use std::{
    error::Error,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use common::*;
use localrsi_inference::{
    AttemptJournal, DollarBudgetGovernor, HybridPolicy, HybridRouter, ModelPricing, NanoUsd,
    NotRecorded, Router, RouterConfig, Work,
};
use localrsi_types::{
    error::InferenceError,
    id::StepId,
    inference::{InferenceBackend as _, PromptGuard},
};
use tokio::time::{Instant, sleep, sleep_until};

#[derive(Debug, Clone, PartialEq)]
struct Entry {
    step: StepId,
    most: NanoUsd,
    cost: Option<NanoUsd>,
    /// Requests that the servers had seen when it was written.
    sent: usize,
}

#[derive(Default)]
struct Journal {
    servers: Mutex<Vec<Arc<Model>>>,
    entries: Mutex<Vec<Entry>>,
    broken: AtomicBool,
    /// How long the disk takes to write a cost.
    slow_ms: AtomicU64,
}

impl Journal {
    fn entries(&self) -> Vec<Entry> {
        self.entries.lock().unwrap().clone()
    }

    fn costs(&self) -> Vec<Option<NanoUsd>> {
        self.entries().iter().map(|entry| entry.cost).collect()
    }
}

#[async_trait]
impl AttemptJournal for Journal {
    async fn reserve(
        &self,
        step: StepId,
        most: NanoUsd,
    ) -> Result<u64, Box<dyn Error + Send + Sync>> {
        if self.broken.load(Ordering::Relaxed) {
            return Err("the disk is full".into());
        }
        let servers = self.servers.lock().unwrap();
        let sent = servers.iter().map(|server| chats(server)).sum();
        let mut entries = self.entries.lock().unwrap();
        entries.push(Entry {
            step,
            most,
            cost: None,
            sent,
        });
        Ok(entries.len() as u64)
    }

    async fn settle(
        &self,
        attempt: u64,
        cost: NanoUsd,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let slow = self.slow_ms.load(Ordering::Relaxed);
        if slow > 0 {
            tokio::time::sleep(Duration::from_millis(slow)).await;
        }
        self.entries.lock().unwrap()[attempt as usize - 1].cost = Some(cost);
        Ok(())
    }
}

fn chats(server: &Model) -> usize {
    let seen = server.seen.lock().unwrap();
    seen.iter()
        .filter(|s| s.path.ends_with("completions"))
        .count()
}

/// One dollar per million tokens.
fn priced(governor: &Arc<DollarBudgetGovernor>) -> RouterConfig {
    let mut config = config();
    config.cost.governor = governor.clone();
    config.cost.pricing = Some(ModelPricing::per_million(1.0, None, 1.0).unwrap());
    config
}

async fn start(retries: bool) -> (Arc<Model>, Router, Arc<DollarBudgetGovernor>, Arc<Journal>) {
    let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
    let mut config = priced(&governor);
    if !retries {
        config.retry.attempts = 1;
    }
    let (server, router) = llama(8, config).await;
    let journal = Arc::new(Journal::default());
    journal.servers.lock().unwrap().push(server.clone());
    governor.record_in(journal.clone());
    (server, router, governor, journal)
}

/// The answer begins and never ends.
fn stuck() -> Reply {
    Reply::sse(vec![Step::Hang])
}

#[tokio::test]
async fn h4_a_retry_has_an_entry_of_its_own_before_it_is_sent() {
    let (server, router, governor, journal) = start(true).await;
    // The connection breaks after the request was read, so it may be billed.
    server.push(hang_up());
    server.push(stuck());
    let stream = router.complete(request(1)).await.unwrap();
    // This is what a crash would leave behind: both, and each with all that it can cost.
    let entries = journal.entries();
    assert_eq!(entries.len(), 2);
    let most = entries[0].most;
    assert!(most > NanoUsd::ZERO);
    for (sent, entry) in entries.iter().enumerate() {
        let expected = Entry {
            step: request(1).step_id,
            most,
            cost: None,
            sent,
        };
        assert_eq!(*entry, expected);
    }
    drop(stream);
    let cost = governor.step_cost(request(1).step_id);
    assert_eq!(cost, Some(NanoUsd(2 * most.0)));
}

#[tokio::test]
async fn h4_a_try_that_was_refused_is_released_before_the_next_one() {
    let (server, router, governor, journal) = start(true).await;
    server.push(Reply::json(503, &serde_json::json!({ "error": "busy" })));
    server.push(stuck());
    let stream = router.complete(request(1)).await.unwrap();
    assert_eq!(journal.costs(), [Some(NanoUsd::ZERO), None]);
    drop(stream);
    // The end of a stream is recorded too.
    server.push(Reply::say("four orders"));
    let answer = run(&router, request(2)).await.unwrap();
    assert_eq!(answer.text, "four orders");
    let cost = governor.step_cost(request(2).step_id);
    assert!(cost > Some(NanoUsd::ZERO));
    eventually("the bill is recorded", || journal.costs()[2] == cost).await;
}

#[tokio::test]
async fn h4_a_fallback_has_an_entry_beside_that_of_the_frontier() {
    let (cloud, frontier, governor, journal) = start(false).await;
    let (local, cheap) = llama(8, priced(&governor)).await;
    journal.servers.lock().unwrap().push(local.clone());
    let hybrid = HybridRouter::new(
        Arc::new(cheap),
        Arc::new(frontier),
        governor.clone(),
        HybridPolicy::default(),
    );
    cloud.push(hang_up());
    local.push(stuck());
    let routed = hybrid.complete(Work::skeptic(), request(1)).await.unwrap();
    assert_eq!((chats(&cloud), chats(&local)), (1, 1));
    assert_eq!(journal.costs(), [None, None]);
    assert_eq!(journal.entries()[1].sent, 1);
    drop(routed);
    let both: u64 = journal.entries().iter().map(|entry| entry.most.0).sum();
    let cost = governor.step_cost(request(1).step_id);
    assert_eq!(cost, Some(NanoUsd(both)));
}

#[tokio::test]
async fn h4_nothing_is_sent_that_could_not_be_recorded() {
    let (server, router, governor, journal) = start(true).await;
    journal.broken.store(true, Ordering::Relaxed);
    let error = router.complete(request(1)).await.err().unwrap();
    let InferenceError::Connect(cause) = &error else {
        panic!("{error}");
    };
    assert!(cause.downcast_ref::<NotRecorded>().is_some(), "{error}");
    assert_eq!(chats(&server), 0);
    assert_eq!(governor.step_cost(request(1).step_id), None);
    let budget = governor.snapshot();
    assert_eq!((budget.in_flight, budget.reserved_usd.get()), (0, 0.0));
    // It is no failure of the server, and a free model needs no entry.
    journal.broken.store(false, Ordering::Relaxed);
    run(&router, request(1)).await.unwrap();
    assert_eq!(journal.entries().len(), 1);
    let mut free = priced(&governor);
    free.cost.pricing = Some(ModelPricing::FREE);
    let (_server, router) = llama(8, free).await;
    run(&router, request(2)).await.unwrap();
    assert_eq!(journal.entries().len(), 1);
}

/// `11f` round 3, ARC-20: a refusal that costs nothing is settled before the next try, and a slow
/// disk kept the body for that try as long as it took. The body goes when its second is over, and
/// the entry is settled all the same.
#[tokio::test]
async fn arc_20_a_slow_settlement_does_not_keep_the_prompt() {
    let (server, router, _governor, journal) = start(true).await;
    let router = Arc::new(router);
    let busy = || Reply::json(503, &serde_json::json!({ "error": "busy" }));
    journal.slow_ms.store(1_800, Ordering::Relaxed);
    server.push(busy());
    let guard = Arc::new(());
    let copies = Arc::downgrade(&guard);
    let mut guarded = request(1);
    guarded.guard = PromptGuard::new(guard);
    let begun = Instant::now();
    let turn = tokio::spawn({
        let router = router.clone();
        async move { router.complete(guarded).await.err() }
    });
    sleep(Duration::from_millis(500)).await;
    assert_eq!(chats(&server), 1);
    assert_eq!(copies.strong_count(), 1, "there may be another try");
    sleep_until(begun + Duration::from_millis(1_100)).await;
    // If the whole process was stopped for a moment, both times are over at once.
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    assert_eq!(copies.strong_count(), 0, "a second after it was sent");
    assert_eq!(journal.costs(), [None], "the disk is not done");
    assert!(!turn.is_finished());

    let error = turn.await.unwrap().unwrap();
    assert!(
        matches!(error, InferenceError::Http { status: 503, .. }),
        "{error}"
    );
    assert!(begun.elapsed() >= Duration::from_millis(1_800));
    assert_eq!(journal.costs(), [Some(NanoUsd::ZERO)]);
    assert_eq!(chats(&server), 1, "nothing is left that could be sent");

    // If the disk is done in time, there is another try.
    journal.slow_ms.store(200, Ordering::Relaxed);
    server.push(busy());
    server.push(Reply::say("four orders"));
    let answer = run(&*router, request(2)).await.unwrap();
    assert_eq!(answer.text, "four orders");
    assert_eq!(chats(&server), 3);
    assert_eq!(journal.costs()[1], Some(NanoUsd::ZERO));
}

/// `11f` round 4, ARC-20: configuring `keep_body` above 1 s is clamped to 1 s, while shorter
/// caller-configured deadlines are preserved.
#[tokio::test]
async fn arc_20_keep_body_is_clamped_to_one_second() {
    let busy = || Reply::json(503, &serde_json::json!({ "error": "busy" }));

    // 1. Configured 1,500 ms is clamped to 1,000 ms under a 1.8 s delayed settlement.
    let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
    let mut config = priced(&governor);
    config.retry.keep_body = Duration::from_millis(1_500);
    let (server, router) = llama(8, config).await;
    let journal = Arc::new(Journal::default());
    journal.servers.lock().unwrap().push(server.clone());
    journal.slow_ms.store(1_800, Ordering::Relaxed);
    governor.record_in(journal.clone());
    let router = Arc::new(router);
    server.push(busy());
    let guard = Arc::new(());
    let copies = Arc::downgrade(&guard);
    let mut guarded = request(10);
    guarded.guard = PromptGuard::new(guard);
    let begun = Instant::now();
    let turn = tokio::spawn({
        let router = router.clone();
        async move { router.complete(guarded).await.err() }
    });
    sleep(Duration::from_millis(500)).await;
    assert_eq!(copies.strong_count(), 1, "still within the 1 s cap");
    sleep_until(begun + Duration::from_millis(1_100)).await;
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        copies.strong_count(),
        0,
        "1,500 ms keep_body must be clamped to 1,000 ms"
    );
    assert!(!turn.is_finished());
    let error = turn.await.unwrap().unwrap();
    assert!(matches!(error, InferenceError::Http { status: 503, .. }));
    assert_eq!(journal.costs(), [Some(NanoUsd::ZERO)]);

    // 2. Shorter configured deadline (400 ms) is preserved without rounding up to 1 s.
    let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
    let mut short = priced(&governor);
    short.retry.keep_body = Duration::from_millis(400);
    let (server, router) = llama(8, short).await;
    let journal = Arc::new(Journal::default());
    journal.servers.lock().unwrap().push(server.clone());
    journal.slow_ms.store(900, Ordering::Relaxed);
    governor.record_in(journal.clone());
    let router = Arc::new(router);
    server.push(busy());
    let guard = Arc::new(());
    let copies = Arc::downgrade(&guard);
    let mut guarded = request(11);
    guarded.guard = PromptGuard::new(guard);
    let begun = Instant::now();
    let turn = tokio::spawn({
        let router = router.clone();
        async move { router.complete(guarded).await.err() }
    });
    sleep(Duration::from_millis(150)).await;
    assert_eq!(copies.strong_count(), 1, "still within 400 ms");
    sleep_until(begun + Duration::from_millis(550)).await;
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        copies.strong_count(),
        0,
        "shorter 400 ms keep_body must be preserved"
    );
    assert!(!turn.is_finished());
    let error = turn.await.unwrap().unwrap();
    assert!(matches!(error, InferenceError::Http { status: 503, .. }));
    assert_eq!(journal.costs(), [Some(NanoUsd::ZERO)]);
}
