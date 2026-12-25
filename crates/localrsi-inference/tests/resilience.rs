//! Retries, circuit breaker, out-of-memory answers and cancellation.
#![allow(clippy::unwrap_used)]

mod common;

use std::{
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

use common::*;
use futures_util::StreamExt;
use localrsi_inference::{CircuitOpen, CircuitState, Router, StopCause};
use localrsi_types::{
    error::{Classify, ErrorClass, InferenceError},
    inference::*,
};
use serde_json::json;
use tokio::time::timeout;

fn busy(status: u16) -> Reply {
    Reply::json(status, &json!({ "error": { "message": "overloaded" } }))
}

#[tokio::test]
async fn rejected_and_broken_requests_are_tried_again() {
    let (model, router) = llama(4, config()).await;
    for (n, first) in [busy(429), busy(503), busy(529), busy(502), hang_up()]
        .into_iter()
        .enumerate()
    {
        model.push(first);
        model.push(Reply::say("ok"));
        let answer = run(&router, request(n as u32)).await.unwrap();
        assert_eq!(answer.text, "ok");
        let chats = model.take_chats();
        assert_eq!(chats.len(), 2);
        assert_eq!(chats[0].body, chats[1].body, "the same request again");
        assert_eq!(router.recent_turns().last().unwrap().attempts, 2);
    }
}

#[tokio::test]
async fn retry_after_is_the_shortest_wait() {
    let (model, router) = llama(4, config()).await;
    model.push(busy(429).header("retry-after", "0.3"));
    model.push(Reply::say("ok"));
    let start = Instant::now();
    run(&router, request(1)).await.unwrap();
    assert!(start.elapsed() >= Duration::from_millis(300));

    // Too long to wait here. The caller learns how long, at once.
    model.push(busy(503).header("retry-after", "120"));
    let start = Instant::now();
    let error = run(&router, request(2)).await.unwrap_err();
    assert!(
        matches!(
            error,
            InferenceError::Saturated {
                retry_after_ms: 120_000
            }
        ),
        "{error}"
    );
    assert!(start.elapsed() < Duration::from_secs(5));
    // Not longer than the deadline either.
    model.push(busy(429).header("retry-after", "3"));
    let mut short = request(3);
    short.deadline_ms = 1000;
    let error = run(&router, short).await.unwrap_err();
    assert!(
        matches!(
            error,
            InferenceError::Saturated {
                retry_after_ms: 3000
            }
        ),
        "{error}"
    );
}

#[tokio::test]
async fn tries_are_limited_and_permanent_errors_get_one() {
    let (model, router) = llama(4, config()).await;
    for _ in 0..3 {
        model.push(busy(429));
    }
    let error = run(&router, request(1)).await.unwrap_err();
    assert!(matches!(error, InferenceError::Saturated { .. }));
    assert_eq!(model.take_chats().len(), 3);
    let too_long = json!({ "error": { "type": "exceed_context_size_error", "message": "too long",
        "n_prompt_tokens": 9000, "n_ctx": 2048 } });
    for (n, reply) in [
        busy(400),
        busy(401),
        busy(404),
        busy(307),
        Reply::json(400, &too_long),
    ]
    .into_iter()
    .enumerate()
    {
        model.push(reply);
        let error = run(&router, request(10 + n as u32)).await.unwrap_err();
        assert_eq!(error.class(), ErrorClass::Permanent, "{error}");
        assert_eq!(model.take_chats().len(), 1);
    }
    // None of these says that the server is down.
    assert_eq!(router.circuit(), CircuitState::Closed);
}

#[tokio::test]
async fn the_breaker_opens_checks_health_and_closes() {
    let mut config = config();
    config.retry.attempts = 1;
    config.breaker.open_min = Duration::from_millis(150);
    let (model, router) = llama(4, config).await;
    for n in 0..5 {
        assert_eq!(router.circuit(), CircuitState::Closed);
        model.push(busy(500));
        run(&router, request(n)).await.unwrap_err();
    }
    assert_eq!(router.circuit(), CircuitState::Open);
    model.take_chats();
    let error = run(&router, request(5)).await.unwrap_err();
    let InferenceError::Connect(cause) = &error else {
        panic!("{error}");
    };
    assert!(cause.downcast_ref::<CircuitOpen>().unwrap().retry_after_ms <= 150);
    assert!(
        model.take_chats().is_empty(),
        "an open breaker sends nothing"
    );

    // Half open, but the health check fails: open again, for twice as long.
    *model.healthy.lock().unwrap() = false;
    tokio::time::sleep(Duration::from_millis(160)).await;
    assert_eq!(router.circuit(), CircuitState::HalfOpen);
    let error = run(&router, request(6)).await.unwrap_err();
    assert!(
        matches!(error, InferenceError::Http { status: 503, .. }),
        "{error}"
    );
    assert_eq!(router.circuit(), CircuitState::Open);
    assert!(model.take_chats().is_empty());

    *model.healthy.lock().unwrap() = true;
    tokio::time::sleep(Duration::from_millis(310)).await;
    for n in 7..10 {
        assert_eq!(router.circuit(), CircuitState::HalfOpen);
        run(&router, request(n)).await.unwrap();
    }
    assert_eq!(router.circuit(), CircuitState::Closed);
}

#[tokio::test]
async fn a_dead_server_opens_the_breaker() {
    let mut config = config();
    config.retry.attempts = 5;
    let model = Arc::new(Model::new(Kind::Llama));
    // A server on its own runtime, so that dropping the runtime kills it.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let url = runtime.spawn(serve_raw(model.clone())).await.unwrap();
    let router = router(&model, &url, 4, config).await;
    runtime.shutdown_background();
    let error = run(&router, request(1)).await.unwrap_err();
    assert!(matches!(error, InferenceError::Connect(_)), "{error}");
    assert_eq!(router.circuit(), CircuitState::Open);
    assert!(router.health().await.is_err());
}

#[tokio::test]
async fn fr_035_out_of_memory_halves_the_slots_and_retries() {
    let (model, router) = llama(8, config()).await;
    assert_eq!(router.slots(), 8);
    model.push(Reply::json(
        500,
        &json!({ "error": { "message": "ggml_metal: Insufficient Memory" } }),
    ));
    model.push(Reply::say("ok"));
    assert_eq!(run(&router, request(1)).await.unwrap().text, "ok");
    assert_eq!(router.slots(), 4);
    // The same inside a stream. It has begun, so the caller must repeat it.
    model.push(Reply::sse(vec![
        content("a"),
        frame(&json!({ "error": { "message": "CUDA out of memory" } })),
    ]));
    let error = run(&router, request(2)).await.unwrap_err();
    assert_eq!(error.class(), ErrorClass::Transient);
    assert_eq!(router.slots(), 2);
    assert_eq!(router.circuit(), CircuitState::Closed);
}

#[tokio::test]
async fn fr_035_a_server_killed_under_load_is_one_incident() {
    let mut config = config();
    config.retry.attempts = 1;
    let (model, router) = llama(8, config).await;
    // All eight streams begin, then break at about the same time.
    for _ in 0..8 {
        model.push(Reply::sse(vec![content("a"), Step::Wait(150)]));
    }
    let turns = (0..8).map(|n| run(&router, request(n)));
    let results = futures_util::future::join_all(turns).await;
    assert!(results.iter().all(Result::is_err));
    assert_eq!(router.slots(), 4);
}

#[tokio::test]
async fn fr_035_slots_are_never_exceeded() {
    let (model, router) = llama(3, config()).await;
    let router = Arc::new(router);
    let tasks: Vec<_> = (0..24)
        .map(|n| {
            let router = router.clone();
            tokio::spawn(async move { run(&*router, request(n)).await.unwrap() })
        })
        .collect();
    let mut most = 0;
    while !tasks.iter().all(tokio::task::JoinHandle::is_finished) {
        assert!(router.active() <= 3);
        most = most.max(model.open.load(Ordering::SeqCst));
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    assert!((2..=3).contains(&most), "{most}");
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(router.active(), 0);
}

async fn open_streams_close(router: &Router, model: &Model) {
    eventually("slot is free", || router.active() == 0).await;
    eventually("connection is closed", || {
        model.open.load(Ordering::SeqCst) == 0
    })
    .await;
}

#[tokio::test]
async fn dropping_a_stream_cancels_it_everywhere() {
    let (model, router) = llama(1, config()).await;
    for n in 0..20 {
        model.push(Reply::sse(vec![
            content("some text to pass on "),
            Step::Hang,
        ]));
        let mut stream = router.complete(request(n)).await.unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        assert_eq!((router.active(), model.open.load(Ordering::SeqCst)), (1, 1));
        drop(stream);
        open_streams_close(&router, &model).await;
    }
    let turns = router.recent_turns();
    assert_eq!(turns.len(), 20);
    assert!(turns.iter().all(|turn| turn.stop == StopCause::Cancelled));
    assert_eq!(router.circuit(), CircuitState::Closed);
    // The only slot still works.
    assert!(run(&router, request(99)).await.is_ok());
}

#[tokio::test]
async fn dropping_the_call_before_the_response_cancels_it_too() {
    let (model, router) = llama(1, config()).await;
    // The server accepts the request and says nothing.
    let silent = Reply::sse(vec![]).after(600_000);
    for n in 0..5 {
        model.push(silent.clone());
        let result = timeout(Duration::from_millis(50), async {
            router.complete(request(n)).await.map(drop)
        });
        assert!(result.await.is_err());
        open_streams_close(&router, &model).await;
    }
    assert!(run(&router, request(99)).await.is_ok());
}

#[tokio::test]
async fn shutdown_ends_open_streams_and_new_calls() {
    let config = config();
    let shutdown = config.shutdown.clone();
    let (model, router) = llama(4, config).await;
    model.push(Reply::sse(vec![
        content("some text to pass on "),
        Step::Hang,
    ]));
    let mut stream = router.complete(request(1)).await.unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    shutdown.cancel();
    let mut last = None;
    while let Some(item) = stream.next().await {
        last = Some(item);
    }
    assert_eq!(last.unwrap().unwrap_err().class(), ErrorClass::Cancelled);
    let error = run(&router, request(2)).await.unwrap_err();
    assert_eq!(error.class(), ErrorClass::Cancelled);
    open_streams_close(&router, &model).await;
}

/// ARC-20: a prompt is not kept while the server is generating.
#[tokio::test]
async fn a_failure_after_the_body_was_dropped_is_not_retried() {
    let mut config = config();
    config.retry.keep_body = Duration::from_millis(100);
    let (model, router) = llama(4, config).await;
    model.push(busy(503));
    model.push(Reply::say("ok"));
    assert_eq!(run(&router, request(1)).await.unwrap().text, "ok");
    assert_eq!(model.take_chats().len(), 2);

    model.push(busy(503).after(300));
    model.push(Reply::say("not asked for"));
    let error = run(&router, request(2)).await.unwrap_err();
    assert!(
        matches!(error, InferenceError::Http { status: 503, .. }),
        "{error}"
    );
    assert_eq!(model.take_chats().len(), 1);
}

/// A request whose guard says whether a copy of its prompt is left.
fn guarded(n: u32) -> (CompletionRequest, impl Fn() -> bool) {
    let held = Arc::new(());
    let copies = Arc::downgrade(&held);
    let request = CompletionRequest {
        guard: PromptGuard::new(held),
        ..request(n)
    };
    (request, move || copies.strong_count() > 0)
}

/// `11f`, P2-M2: the time of the body began again with every answer. A quick refusal ended it, and
/// the wait for the next try, and then for a slot, kept the prompt for seconds.
#[tokio::test]
async fn arc_20_the_time_of_a_body_goes_on_between_two_tries() {
    let mut config = config();
    config.retry.keep_body = Duration::from_millis(400);
    let (model, router) = llama(1, config).await;
    let router = Arc::new(router);

    // The server asks for a longer wait than that. The caller hears of it at once, without a prompt.
    model.push(busy(429).header("retry-after", "3"));
    let (first, held) = guarded(1);
    let begun = Instant::now();
    let error = run(&*router, first).await.unwrap_err();
    assert!(
        matches!(
            error,
            InferenceError::Saturated {
                retry_after_ms: 3_000
            }
        ),
        "{error}"
    );
    assert!(!held() && begun.elapsed() < Duration::from_millis(300));
    assert_eq!(model.take_chats().len(), 1);

    // A shorter one is waited for here. Meanwhile somebody else takes the only slot and keeps it.
    model.push(busy(429).header("retry-after", "0.2"));
    model.push(Reply::say("slow").after(1_500));
    let (second, held) = guarded(2);
    let begun = Instant::now();
    let retried = tokio::spawn({
        let router = router.clone();
        async move { run(&*router, second).await }
    });
    eventually("the first try", || !model.seen.lock().unwrap().is_empty()).await;
    let other = tokio::spawn({
        let router = router.clone();
        async move { run(&*router, request(3)).await }
    });
    let error = retried.await.unwrap().unwrap_err();
    let waited = begun.elapsed();
    assert!(!held(), "nothing is left of the prompt");
    assert!(
        matches!(
            error,
            InferenceError::Saturated {
                retry_after_ms: 200
            }
        ),
        "{error}"
    );
    assert!(
        (Duration::from_millis(300)..Duration::from_millis(1_000)).contains(&waited),
        "{waited:?}"
    );
    assert_eq!(other.await.unwrap().unwrap().text, "slow");
    assert_eq!(model.take_chats().len(), 2, "one try, and the other turn");

    // Two quick refusals fit, and then the copy for the third try is the one that is sent.
    for _ in 0..2 {
        model.push(busy(503));
    }
    model.push(Reply::say("late").after(700));
    let (third, held) = guarded(4);
    let turn = tokio::spawn({
        let router = router.clone();
        async move { run(&*router, third).await }
    });
    eventually("the last try", || model.seen.lock().unwrap().len() == 3).await;
    eventually("the end of the prompt", || !held()).await;
    assert!(!turn.is_finished(), "nobody has waited for the answer");
    assert_eq!(turn.await.unwrap().unwrap().text, "late");
}
