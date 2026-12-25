//! `11f`, H-4: a process dies while a router waits for the answer to its second or fourth try. The
//! routers, the ledger in `state.db` and the recovery are the real ones; only the model is a script
//! on loopback.

use std::collections::VecDeque;

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser as _;
use localrsi_swarm::{Stores, open_sqlite};
use localrsi_types::{
    error::StoreError,
    id::AgentId,
    inference::{ChatMessage, ChatRole, CompletionRequest, SamplingParams},
    num::FiniteF64,
    store::{Lease, NewRun, RunRecord, StepIntent, StepStart},
    swarm::{AgentPhase, AgentRole, AgentSnapshot, RunConfig, StepKind},
};
use serde_json::{Value, json};
use tokio::sync::watch;

use super::*;
use crate::{
    bench::b1::tests::app,
    cli::{BackendArgs, DiscoverArgs, ProviderArg},
    discover::swarm_config,
};

/// Tells the turn under test from what a router asks when it connects.
const PROMPT: &str = "How many orders were late?";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Act {
    /// Reads the request and closes the connection: it may be billed.
    Break,
    /// Refuses the request: it is not billed.
    Busy,
    /// Works on it until the client is gone.
    Hang,
}

#[derive(Clone)]
struct Script {
    acts: Arc<Mutex<VecDeque<(&'static str, Act)>>>,
    hanging: watch::Sender<bool>,
}

async fn chat(State(script): State<Script>, Json(body): Json<Value>) -> Response {
    let turn = body["messages"][0]["content"] == PROMPT;
    let act = turn.then(|| script.acts.lock().unwrap().pop_front());
    let Some(Some((model, act))) = act else {
        assert!(!turn, "a request that nobody expected");
        return Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "{\"probe_ok\": true}"}}]}))
        .into_response();
    };
    assert_eq!(body["model"], model);
    match act {
        // Ends the connection without an answer, and without a word on stderr.
        Act::Break => std::panic::resume_unwind(Box::new(())),
        Act::Busy => axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response(),
        Act::Hang => {
            script.hanging.send_replace(true);
            std::future::pending().await
        }
    }
}

async fn serve(script: Script) -> String {
    let models = || async { Json(json!({"object": "list", "data": [{"id": "cheap"}]})) };
    let server = axum::Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .with_state(script);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, server).await });
    endpoint
}

#[derive(clap::Parser)]
struct Discover {
    #[command(flatten)]
    args: DiscoverArgs,
}

pub struct Process {
    pub stores: Stores,
    pub lease: Lease,
}

impl Process {
    pub async fn start(app: &App) -> Self {
        let discover = Discover::try_parse_from(["discover", "data"]).unwrap();
        let config = swarm_config(app, &discover.args, "cheap".to_owned()).unwrap();
        let config = RunConfig::Discover {
            config: Box::new(config),
        };
        let config_hash = ContentHash::of_json("test", &config).unwrap();
        let run_id = RunId::derive(&[&config_hash.0]);
        let stores = open_sqlite(&app.project, run_id, app.clock.clone()).await;
        let stores = stores.unwrap();
        let new = NewRun {
            run_id,
            config,
            config_hash,
            code_version: "test".to_owned(),
        };
        stores.runs.create_run(&new).await.unwrap();
        let lease = stores.runs.acquire_lease(run_id, "test", 15_000).await;
        let lease = lease.unwrap();
        Self { stores, lease }
    }

    /// Reserves far less for the step than one try can cost, as the swarm's estimate may do.
    async fn begin(&self, step: StepId) -> Result<StepStart, StoreError> {
        let intent = StepIntent {
            step_id: step,
            agent: AgentSnapshot {
                agent_id: AgentId([1; 16]),
                role: AgentRole::Scout,
                island: 0,
                phase: AgentPhase::AwaitingModel,
                next_step: 0,
                tool_calls: 0,
                tokens_used: 0,
                target: None,
                transcript: vec![],
            },
            kind: StepKind::Model,
            input_hash: ContentHash([2; 32]),
            reserve_spend: MicroUsd(1),
            reserve_tokens: 1,
        };
        self.stores.runs.begin_step(&self.lease, &intent).await
    }

    async fn record(&self) -> RunRecord {
        self.stores.runs.run(self.lease.run_id).await.unwrap()
    }
}

fn request(step_id: StepId) -> CompletionRequest {
    CompletionRequest {
        schema_version: 1,
        step_id,
        model: "cheap".to_owned(),
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: Redacted::literal(PROMPT),
            tool_call_id: None,
        }],
        sampling: SamplingParams {
            temperature: FiniteF64::new(0.7).unwrap(),
            top_p: FiniteF64::new(0.9).unwrap(),
            max_tokens: 256,
            stop: vec![],
            seed: Some(1),
        },
        json_schema: None,
        token_logprobs: false,
        adapter: None,
        deadline_ms: 60_000,
        hint: None,
        guard: Default::default(),
    }
}

/// Plays `acts`, kills the process during the last one and recovers the run. Returns what the
/// governor of the dead process had counted, and what the run has paid after the recovery.
async fn crash(acts: &[(&'static str, Act)], hybrid: bool) -> (MicroUsd, MicroUsd) {
    let dir = tempfile::tempdir().unwrap();
    let mut app = app(&dir.path().join("p"));
    app.egress = localrsi_types::inference::EgressClass::Transcripts;
    let script = Script {
        acts: Arc::new(Mutex::new(acts.iter().copied().collect())),
        hanging: watch::channel(false).0,
    };
    let args = BackendArgs {
        provider: ProviderArg::Custom,
        ..BackendArgs::local(Some(serve(script.clone()).await))
    };
    let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
    // One micro-dollar per token, so nothing is rounded.
    let connect = async |name, per_million| {
        let cost = CostPolicy {
            governor: governor.clone(),
            pricing: Some(ModelPricing::per_million(per_million, None, per_million).unwrap()),
            tier: None,
        };
        one(&app, &args, name, None, 4, cost, None).await.unwrap()
    };
    let cheap = connect("cheap", 1.0).await;
    let backend = if hybrid {
        let frontier = connect("frontier", 3.0).await;
        let policy = HybridPolicy::default();
        HybridRouter::new(cheap, frontier, governor.clone(), policy).lane(Work::skeptic())
    } else {
        cheap
    };

    let process = Process::start(&app).await;
    let meter = GovernorMeter(governor.clone());
    meter.record_in(AttemptLedger::new(&process.stores, process.lease.clone()));
    let step = StepId::derive(&[b"a step"]);
    let begun = process.begin(step).await.unwrap();
    assert_eq!(begun, StepStart::Execute { attempt: 1 });
    let turn = tokio::spawn(async move { backend.complete(request(step)).await.map(drop) });
    let mut hanging = script.hanging.subscribe();
    hanging.wait_for(|hanging| *hanging).await.unwrap();
    assert!(script.acts.lock().unwrap().is_empty());
    let budget = governor.snapshot();
    let counted = budget.spent_usd.get() + budget.reserved_usd.get();
    turn.abort();
    assert!(turn.await.unwrap_err().is_cancelled());
    // `TurnEnded` was never written. Everything that the process knew is gone.
    drop((meter, governor));
    let before = process.record().await.spend;
    assert_eq!(
        (before.settled, before.reserved),
        (MicroUsd(0), MicroUsd(1))
    );
    drop(process);

    let process = Process::start(&app).await;
    let begun = process.begin(step).await.unwrap();
    assert_eq!(begun, StepStart::Execute { attempt: 2 });
    let after = process.record().await.spend;
    assert_eq!(after.reserved, MicroUsd(1), "of the next try");
    (MicroUsd((counted * 1e6).round() as u64), after.settled)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h4_a_billed_try_and_its_retry_are_both_paid_after_a_crash() {
    let (one, paid_one) = crash(&[("cheap", Act::Hang)], false).await;
    assert_eq!(paid_one, one);
    assert!(one.0 > 256);
    let (both, paid) = crash(&[("cheap", Act::Break), ("cheap", Act::Hang)], false).await;
    assert_eq!((both, paid), (MicroUsd(2 * one.0), MicroUsd(2 * one.0)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h4_the_frontier_and_its_fallback_are_both_paid_after_a_crash() {
    let (one, _) = crash(&[("cheap", Act::Hang)], false).await;
    let broke = ("frontier", Act::Break);
    let acts = [broke, broke, broke, ("cheap", Act::Hang)];
    let (all, paid) = crash(&acts, true).await;
    // Three tries at three times the price, and one more.
    assert_eq!((all, paid), (MicroUsd(10 * one.0), MicroUsd(10 * one.0)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h4_a_try_that_was_not_billed_is_not_paid_after_a_crash() {
    let (one, _) = crash(&[("cheap", Act::Hang)], false).await;
    let (counted, paid) = crash(&[("cheap", Act::Busy), ("cheap", Act::Hang)], false).await;
    assert_eq!((counted, paid), (one, one));
}
