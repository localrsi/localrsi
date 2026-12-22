//! FR-033 and FR-036: one suite over a stand-in for every supported server, served by `axum`.
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::*;
use localrsi_inference::{Dialect, KvCacheType, Router};
use localrsi_types::{error::InferenceError, id::AgentId, inference::*};
use serde_json::json;

const KINDS: [Kind; 6] = [
    Kind::Mlx,
    Kind::Llama,
    Kind::Vllm,
    Kind::Sglang,
    Kind::Ollama,
    Kind::Muse,
];

async fn connect(kind: Kind) -> (Arc<Model>, Router) {
    let model = Arc::new(Model::new(kind));
    let url = serve_axum(model.clone()).await;
    let router = router(&model, &url, 8, config()).await;
    (model, router)
}

#[tokio::test]
async fn fr_033_every_server_streams_text_tools_and_usage() {
    for kind in KINDS {
        let (model, router) = connect(kind).await;
        router.health().await.unwrap();
        let answer = run(&router, request(1)).await.unwrap();
        assert_eq!(
            answer.text, "one two three four five six seven eight nine ten",
            "{kind:?}"
        );
        let (reason, counts) = answer.end.unwrap();
        assert_eq!(
            (reason, counts.completion_tokens),
            (FinishReason::Stop, 10),
            "{kind:?}"
        );
        assert!(counts.prompt_tokens > 0);

        model.push(Reply::sse(vec![
            frame(&json!({ "choices": [{ "delta": { "tool_calls": [
                { "index": 0, "id": "c1", "type": "function",
                  "function": { "name": "sql", "arguments": "{\"q\":" } }] } }] })),
            frame(&json!({ "choices": [{ "delta": { "tool_calls": [
                { "index": 0, "function": { "arguments": "\"SELECT 1\"}" } }] } }] })),
            finish("tool_calls"),
            usage(30, 0, 5),
            done(),
        ]));
        let answer = run(&router, request(2)).await.unwrap();
        let call = (
            "c1".to_owned(),
            "sql".to_owned(),
            r#"{"q":"SELECT 1"}"#.to_owned(),
        );
        assert_eq!(answer.calls, [call], "{kind:?}");
        assert_eq!(answer.end.unwrap().0, FinishReason::ToolCall);

        let chats = model.take_chats();
        assert_eq!(chats[0].body["stream"], true);
        assert_eq!(chats[0].body["max_tokens"], 256);
        assert_eq!(router.active(), 0);
    }
}

#[tokio::test]
async fn fr_036_servers_are_told_apart_and_measured() {
    use SeedSupport::{DisablesBatching, Supported};
    // dialect, kv_4bit, prefix_cache, lora, logprobs, json, seed
    let expected = [
        (Dialect::MlxLm, true, true, true, false, DisablesBatching),
        // It has no adapter loaded, so none can be switched to.
        (Dialect::LlamaCpp, true, false, true, true, Supported),
        (Dialect::Vllm, true, true, true, true, Supported),
        (Dialect::Sglang, true, true, false, true, Supported),
        (Dialect::Ollama, false, false, false, true, Supported),
        (Dialect::MuseInference, false, false, false, true, Supported),
    ];
    for (kind, (dialect, prefix_cache, lora_hot_swap, token_logprobs, constrained_json, seed)) in
        KINDS.into_iter().zip(expected)
    {
        let (_, router) = connect(kind).await;
        assert_eq!(router.dialect(), dialect);
        assert_eq!(
            router.descriptor().capabilities,
            BackendCapabilities {
                batching: true,
                kv_4bit: false,
                prefix_cache,
                lora_hot_swap,
                token_logprobs,
                constrained_json,
                seed,
            },
            "{kind:?}"
        );
    }
}

#[tokio::test]
async fn fr_036_the_server_decides_not_the_configured_name() {
    let model = Arc::new(Model::new(Kind::Llama));
    let url = serve_axum(model.clone()).await;
    let wrong = descriptor(Kind::Mlx, &url);
    let router = Router::connect(wrong, options(8), config()).await.unwrap();
    assert_eq!(router.dialect(), Dialect::LlamaCpp);
    let found = router.descriptor();
    assert_eq!(found.backend, BackendKind::LlamaCpp);
    // Name, slots and context are the server's.
    assert_eq!(found.backend_model, "served");
    assert_eq!((found.context_tokens, router.slots()), (2048, 4));
}

#[tokio::test]
async fn fr_036_a_server_without_batching_gets_one_slot() {
    for kind in [Kind::Mlx, Kind::Vllm] {
        let model = Arc::new(Model::with(kind, 1));
        let url = serve_axum(model.clone()).await;
        let router = router(&model, &url, 8, config()).await;
        assert!(!router.descriptor().capabilities.batching, "{kind:?}");
        assert_eq!(router.slots(), 1);
    }
}

/// The 4-bit cache of Muse Glimmer: never on `mlx-lm`, and elsewhere only with evidence.
#[tokio::test]
async fn fr_036_four_bit_kv_needs_evidence() {
    let connect = async |kind, declared, props| {
        let mut model = Model::new(kind);
        model.props = props;
        let model = Arc::new(model);
        let url = serve_axum(model.clone()).await;
        let mut wanted = descriptor(kind, &url);
        wanted.capabilities.kv_4bit = true;
        let mut config = config();
        config.kv_cache = declared;
        let router = Router::connect(wanted, options(19), config).await.unwrap();
        (router.descriptor().capabilities.kv_4bit, router.slots())
    };
    use KvCacheType::{FourBit, Undeclared};
    // Planned for 4-bit, but nothing shows it: 19 slots become 5.
    assert_eq!(connect(Kind::Muse, Undeclared, json!({})).await, (false, 5));
    assert_eq!(connect(Kind::Muse, FourBit, json!({})).await, (true, 19));
    // `mlx-lm` loses batching with it, whatever the operator says.
    assert_eq!(connect(Kind::Mlx, FourBit, json!({})).await, (false, 5));
    assert_eq!(connect(Kind::Vllm, FourBit, json!({})).await, (false, 5));
    // `llama-server` allocated its 4 slots at start, so the count is safe either way.
    assert_eq!(connect(Kind::Llama, FourBit, json!({})).await, (true, 4));
    assert_eq!(
        connect(Kind::Llama, Undeclared, json!({})).await,
        (false, 4)
    );
    // What the server says beats the declaration.
    let f16 = json!({ "cache_type_k": "f16", "cache_type_v": "f16" });
    assert_eq!(connect(Kind::Llama, FourBit, f16).await, (false, 4));
    let q4 = json!({ "cache_type_k": "q4_0", "cache_type_v": "q4_0" });
    assert_eq!(connect(Kind::Llama, Undeclared, q4).await, (true, 4));
}

#[tokio::test]
async fn fr_036_a_seed_is_sent_only_where_batching_survives() {
    for (kind, sent) in [(Kind::Mlx, false), (Kind::Llama, true), (Kind::Vllm, true)] {
        let (model, router) = connect(kind).await;
        run(&router, request(1)).await.unwrap();
        let body = &model.take_chats()[0].body;
        assert_eq!(body.get("seed").is_some(), sent, "{kind:?}");
    }
}

#[tokio::test]
async fn token_traces_come_from_streams_and_whole_responses() {
    for kind in [Kind::Mlx, Kind::Llama, Kind::Vllm] {
        let (model, router) = connect(kind).await;
        let mut request = request(1);
        request.token_logprobs = true;
        let answer = run(&router, request).await.unwrap();
        assert_eq!(answer.tokens, (0..10).collect::<Vec<_>>(), "{kind:?}");
        assert_eq!(model.take_chats()[0].body["stream"], kind != Kind::Mlx);
    }
    let (_, router) = connect(Kind::Ollama).await;
    let mut request = request(1);
    request.token_logprobs = true;
    let error = run(&router, request).await.unwrap_err();
    assert!(matches!(error, InferenceError::Unsupported { .. }));
}

#[tokio::test]
async fn placement_hints_reach_the_server_in_its_own_form() {
    let agent = |n: u8| AgentId([n; 16]);
    let hinted = |n: u32, who: u8, last: u64| {
        let mut request = request(n);
        request.hint = Some(PlacementHint {
            affinity: agent(who),
            prefix: [1, 2, 3, last],
            warm: true,
        });
        request
    };
    let (model, router) = connect(Kind::Llama).await;
    for (n, who, last) in [(1, 1, 10), (2, 2, 20), (3, 1, 11), (4, 2, 21)] {
        run(&router, hinted(n, who, last)).await.unwrap();
    }
    let slots: Vec<_> = model
        .take_chats()
        .iter()
        .map(|chat| {
            assert_eq!(chat.body["cache_prompt"], true);
            chat.body["id_slot"].as_u64().unwrap()
        })
        .collect();
    assert_eq!(
        (slots[0], slots[1]),
        (slots[2], slots[3]),
        "each agent keeps its slot"
    );

    let (model, router) = connect(Kind::Vllm).await;
    run(&router, hinted(1, 1, 10)).await.unwrap();
    let chat = &model.take_chats()[0];
    assert_eq!(
        chat.header("x-session-id"),
        Some(agent(1).to_string().as_str())
    );
    assert_eq!(chat.header("x-localrsi-prefix"), Some("0000000000000002"));
    assert!(chat.body.get("id_slot").is_none());

    let report = &router.recent_turns()[0];
    assert_eq!(report.prefix, [1, 2, 3, 10]);
}

#[tokio::test]
async fn cached_tokens_feed_the_residency_estimate() {
    let (model, router) = connect(Kind::Vllm).await;
    let agent = AgentId([7; 16]);
    assert_eq!(router.residency_ms(agent), 0);
    for (n, prompt, cached) in [(1, 1000, 0), (2, 1100, 1000)] {
        let mut request = request(n);
        request.hint = Some(PlacementHint {
            affinity: agent,
            prefix: [1; 4],
            warm: false,
        });
        model.push(Reply::sse(vec![
            content("ok"),
            finish("stop"),
            usage(prompt, cached, 50),
            done(),
        ]));
        run(&router, request).await.unwrap();
    }
    let kv = router.kv_telemetry();
    assert_eq!(
        (kv.turns, kv.prompt_tokens, kv.cached_prompt_tokens),
        (2, 2100, 1000)
    );
    assert_eq!(kv.kv_clock, 1200);
    assert!((kv.hit_ratio - 1000.0 / 2100.0).abs() < 1e-9);
    assert!((1..=30_000).contains(&router.residency_ms(agent)));
}
