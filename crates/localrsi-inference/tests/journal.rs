//! `11f`, H-4: every try that a provider may bill is written down before it is sent, whichever
//! router sends it.
#![allow(clippy::unwrap_used)]

mod common;

use std::{
    error::Error,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use async_trait::async_trait;
use common::*;
use localrsi_inference::{
    AttemptJournal, DollarBudgetGovernor, HybridPolicy, HybridRouter, ModelPricing, NanoUsd,
    NotRecorded, Router, RouterConfig, Work,
};
use localrsi_types::{error::InferenceError, id::StepId, inference::InferenceBackend as _};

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
    ) -> Result<u32, Box<dyn Error + Send + Sync>> {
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
        Ok(entries.len() as u32)
    }

    async fn settle(
        &self,
        _: StepId,
        attempt: u32,
        cost: NanoUsd,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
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
