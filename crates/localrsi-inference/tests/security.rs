//! FR-038, FR-030: where requests may go, and what generated text may contain.
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::*;
use localrsi_inference::{ApiKey, ConnectOptions, ModelPricing, Router, connect};
use localrsi_types::{
    error::{Classify, ErrorClass, InferenceError},
    inference::*,
};
use serde_json::json;

const KEY: &str = "zq81plainlookingkey77";

fn keyed(egress: EgressClass) -> ConnectOptions {
    ConnectOptions {
        egress,
        api_key: Some(ApiKey::new(KEY.to_owned())),
        ..options(4)
    }
}

#[tokio::test]
async fn fr_038_remote_endpoints_need_consent() {
    for url in [
        "https://8.8.8.8/v1",
        "http://8.8.8.8/v1",
        "http://192.168.1.20:8080",
        "https://[2606:4700:4700::1111]/v1",
    ] {
        for egress in [EgressClass::None, EgressClass::Weights] {
            for kind in [
                BackendKind::RemoteApi,
                BackendKind::Vllm,
                BackendKind::ClusterShard,
            ] {
                let mut model = descriptor(Kind::Vllm, url);
                model.backend = kind;
                let error = connect(model, keyed(egress)).await.err().unwrap();
                assert!(
                    matches!(
                        error,
                        InferenceError::EgressDenied {
                            needed: EgressClass::Transcripts,
                            ..
                        }
                    ),
                    "{url} {egress:?}: {error}"
                );
                assert_eq!(error.class(), ErrorClass::Security);
            }
        }
    }
}

#[tokio::test]
async fn fr_038_loopback_is_not_enough_for_a_remote_model() {
    let model = Arc::new(Model::new(Kind::Ollama));
    let url = serve_axum(model.clone()).await;
    // Ollama forwards these to its own servers.
    let mut hosted = descriptor(Kind::Ollama, &url);
    hosted.backend_model = "gpt-oss:120b-cloud".to_owned();
    let error = connect(hosted, options(4)).await.err().unwrap();
    assert!(
        matches!(error, InferenceError::EgressDenied { .. }),
        "{error}"
    );
    let mut proxied = descriptor(Kind::Ollama, &url);
    proxied.backend = BackendKind::RemoteApi;
    let error = connect(proxied.clone(), options(4)).await.err().unwrap();
    assert!(
        matches!(error, InferenceError::EgressDenied { .. }),
        "{error}"
    );
    assert!(model.seen.lock().unwrap().is_empty(), "nothing was sent");

    // With consent it works, and no test request is charged to the user.
    let mut priced = config();
    priced.cost.pricing = Some(ModelPricing::FREE);
    let router = Router::connect(proxied, keyed(EgressClass::Transcripts), priced);
    let router = router.await.unwrap();
    assert!(model.take_chats().is_empty());
    run(&router, request(1)).await.unwrap();
    let chat = &model.take_chats()[0];
    assert_eq!(
        chat.header("authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    assert!(chat.header("x-session-id").is_none());
}

#[tokio::test]
async fn fr_030_generated_text_is_redacted_across_frames() {
    let (model, router) = llama(4, config()).await;
    model.push(Reply::sse(vec![
        content("the config says pass"),
        content("word=hun"),
        content("ter2hunter2 and "),
        content("nothing else"),
        frame(&json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "a",
            "function": { "name": "f", "arguments": "{\"password\":\"hunter2hunter2\"}" } }] } }] })),
        finish("stop"),
        done(),
    ]));
    let answer = run(&router, request(1)).await.unwrap();
    assert!(
        !answer.text.contains("hun") && answer.text.contains("nothing else"),
        "{answer:?}"
    );
    assert!(!answer.calls[0].2.contains("hunter2"), "{answer:?}");
    serde_json::from_str::<serde_json::Value>(&answer.calls[0].2).unwrap();
}

#[tokio::test]
async fn a_key_that_could_split_a_header_is_refused() {
    for key in ["", "a\r\nX-Evil: 1", "a b", "é"] {
        let mut options = options(4);
        options.api_key = Some(ApiKey::new(key.to_owned()));
        let result = connect(descriptor(Kind::Llama, "http://127.0.0.1:9"), options).await;
        assert!(
            matches!(result, Err(InferenceError::Unsupported { .. })),
            "{key:?}"
        );
    }
}

#[tokio::test]
async fn net_10_redirects_are_not_followed() {
    let other = Arc::new(Model::new(Kind::Llama));
    let target = serve_raw(other.clone()).await;
    let (model, router) = llama(4, config()).await;
    model.push(Reply::json(307, &json!({})).header("location", &target));
    let error = run(&router, request(1)).await.unwrap_err();
    assert!(
        matches!(error, InferenceError::Http { status: 307, .. }),
        "{error}"
    );
    assert!(other.seen.lock().unwrap().is_empty());
}
