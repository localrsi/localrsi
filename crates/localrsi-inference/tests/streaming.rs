//! Streams that are cut, late, malformed or endless, over a raw socket.
#![allow(clippy::unwrap_used)]

mod common;

use std::{fmt::Write as _, time::Duration};

use common::*;
use localrsi_inference::StopCause;
use localrsi_types::{
    error::{Classify, ErrorClass, InferenceError},
    inference::FinishReason,
};
use serde_json::json;

#[tokio::test]
async fn characters_and_frames_may_be_cut_anywhere() {
    let (model, router) = llama(4, config()).await;
    let text = "naïve 日本語 🎉 done";
    let mut wire = Vec::new();
    for step in [content(text), finish("stop"), usage(9, 3, 4), done()] {
        let Step::Send(bytes) = step else {
            unreachable!()
        };
        wire.extend(bytes);
    }
    for size in [1, 2, 3, 7] {
        // A pause after each piece of the first frame, so that pieces arrive alone.
        let steps = wire.chunks(size).enumerate().flat_map(|(at, piece)| {
            let pause = (at * size < 90 && at % 8 == 0).then_some(Step::Wait(1));
            [Some(Step::Send(piece.to_vec())), pause]
                .into_iter()
                .flatten()
        });
        model.push(Reply::sse(steps.collect()));
        let answer = run(&router, request(size as u32)).await.unwrap();
        assert_eq!(answer.text, text, "{size}");
        assert_eq!(answer.end.unwrap().1.cached_prompt_tokens, 3);
    }
}

#[tokio::test]
async fn the_ends_of_real_servers_are_all_accepted() {
    let (model, router) = llama(4, config()).await;
    let bare = Step::Send(b"data: [DONE]".to_vec());
    for (n, (steps, reason)) in [
        // No `[DONE]`.
        (
            vec![content("a"), finish("stop"), usage(5, 0, 1)],
            FinishReason::Stop,
        ),
        // No finish reason.
        (
            vec![content("a"), usage(5, 0, 1), done()],
            FinishReason::Stop,
        ),
        // No blank line at the end.
        (
            vec![content("a"), finish("length"), bare],
            FinishReason::Length,
        ),
        // Usage never comes and the connection stays open.
        (
            vec![content("a"), finish("stop"), Step::Hang],
            FinishReason::Stop,
        ),
        // Usage before the finish reason.
        (
            vec![usage(5, 0, 1), content("a"), finish("stop"), done()],
            FinishReason::Stop,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        model.push(Reply::sse(steps));
        let answer = run(&router, request(n as u32)).await.unwrap();
        assert_eq!(
            (answer.text.as_str(), answer.end.unwrap().0),
            ("a", reason),
            "{n}"
        );
    }
    let turns = router.recent_turns();
    let estimated: Vec<bool> = turns.iter().map(|turn| turn.usage_estimated).collect();
    assert_eq!(estimated, [false, false, true, true, false]);
}

#[tokio::test]
async fn a_server_that_ignores_stream_is_read_whole() {
    let (model, router) = llama(4, config()).await;
    model.push(Reply::json(
        200,
        &json!({ "choices": [{ "message": { "content": "whole" }, "finish_reason": "stop" }],
                 "usage": { "prompt_tokens": 5, "completion_tokens": 1 } }),
    ));
    assert_eq!(run(&router, request(1)).await.unwrap().text, "whole");
}

#[tokio::test]
async fn bad_frames_are_skipped_and_bad_streams_end_with_an_error() {
    let (model, router) = llama(4, config()).await;
    let junk = || Step::Send(b"data: {\"choices\":[{\"del\n\n".to_vec());
    model.push(Reply::sse(vec![
        Step::Send(b"\n\nhello\nid: 5\n: comment\n\n".to_vec()),
        junk(),
        content("still "),
        Step::Send(b"data: \xff\xfe\n\n".to_vec()),
        content("here"),
        finish("stop"),
        done(),
    ]));
    assert_eq!(run(&router, request(1)).await.unwrap().text, "still here");

    let endless = Step::Send(vec![b'x'; 64 * 1024]);
    for (n, steps) in [
        vec![junk(), junk(), junk(), junk()],
        vec![endless; 40],
        // The server died: there is no finish reason.
        vec![content("half")],
        vec![frame(
            &json!({ "error": { "code": 500, "message": "boom" } }),
        )],
    ]
    .into_iter()
    .enumerate()
    {
        model.push(Reply::sse(steps));
        let error = run(&router, request(10 + n as u32)).await.unwrap_err();
        assert_eq!(error.class(), ErrorClass::Transient, "{n}: {error}");
    }
    assert_eq!(router.active(), 0);
}

#[tokio::test]
async fn a_decode_loop_is_stopped_and_the_server_is_told() {
    let (model, router) = llama(4, config()).await;
    let mut steps = vec![content("Let me check. ")];
    steps.extend(vec![content("I will look at the orders table. "); 2000]);
    steps.push(Step::Hang);
    model.push(Reply::sse(steps));
    let answer = run(&router, request(1)).await.unwrap();
    let (reason, usage) = answer.end.unwrap();
    assert_eq!(reason, FinishReason::Length);
    assert!(usage.completion_tokens < 40, "{usage:?}");
    assert!(answer.text.len() < 2000);
    let report = &router.recent_turns()[0];
    let StopCause::DecodeLoop(found) = report.stop else {
        panic!("{report:?}");
    };
    assert_eq!((found.period, report.usage_estimated), (33, true));
    // The hanging response is over because the connection was closed.
    eventually("the server noticed", || {
        model.open.load(std::sync::atomic::Ordering::SeqCst) == 0
    })
    .await;
}

#[tokio::test]
async fn tables_and_arrays_are_not_decode_loops() {
    let (model, router) = llama(4, config()).await;
    let mut table = "| region | late | share |\n| --- | --- | --- |\n".to_owned();
    for n in 0..200 {
        writeln!(table, "| r{} | {} | 0.00 |", n % 5, n * 3).unwrap();
    }
    let rows: Vec<_> = (0..200)
        .map(|n| json!({ "id": n, "late": false, "x": null }))
        .collect();
    for (n, text) in [
        table,
        json!(rows).to_string(),
        json!(vec![0; 600]).to_string(),
    ]
    .into_iter()
    .enumerate()
    {
        let chars: Vec<char> = text.chars().collect();
        let mut steps: Vec<Step> = chars
            .chunks(5)
            .map(|piece| content(&piece.iter().collect::<String>()))
            .collect();
        steps.extend([finish("stop"), usage(5, 0, 900), done()]);
        model.push(Reply::sse(steps));
        let answer = run(&router, request(n as u32)).await.unwrap();
        assert_eq!(answer.text, text);
        assert_eq!(answer.end.unwrap().0, FinishReason::Stop);
    }
}

#[tokio::test]
async fn stalls_end_the_stream_and_the_deadline_ends_everything() {
    let mut config = config();
    config.timeouts.between_tokens = Duration::from_millis(100);
    config.timeouts.first_token = Duration::from_millis(200);
    let (model, router) = llama(4, config).await;

    model.push(Reply::sse(vec![content("a"), Step::Hang]));
    let error = run(&router, request(1)).await.unwrap_err();
    assert!(
        error.to_string().contains("no next token within 100 ms"),
        "{error}"
    );
    assert_eq!(error.class(), ErrorClass::Transient);

    // Comments show that the server is alive, not that it makes progress.
    let mut steps = Vec::new();
    for _ in 0..100 {
        steps.extend([Step::Send(b": keepalive 1/2\n\n".to_vec()), Step::Wait(20)]);
    }
    model.push(Reply::sse(steps));
    let error = run(&router, request(2)).await.unwrap_err();
    assert!(error.to_string().contains("no first token"), "{error}");

    // A steady stream that never ends.
    let mut steps = Vec::new();
    for n in 0..500 {
        steps.extend([content(&format!("{n} ")), Step::Wait(10)]);
    }
    model.push(Reply::sse(steps));
    let mut late = request(3);
    late.deadline_ms = 300;
    let error = run(&router, late).await.unwrap_err();
    assert!(matches!(error, InferenceError::Deadline), "{error}");
    assert_eq!(router.active(), 0);
}
