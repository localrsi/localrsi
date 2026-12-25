//! Cloud presets, the dollar cap and hybrid routing, against servers on loopback.
#![allow(clippy::unwrap_used)]

mod common;

use std::{
    collections::HashSet,
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

use common::*;
use futures_util::{StreamExt, future::join_all};
use localrsi_inference::{
    ApiKey, Arm, BanditPolicy, BudgetExhausted, CircuitState, ConnectOptions, CostSource,
    DollarBudgetGovernor, HybridPolicy, HybridRouter, ModelPricing, NanoUsd, ProviderConfig,
    ProviderPreset, RouteReason, Router, RouterConfig, Routing, Work, connect,
};
use localrsi_types::{
    error::{Classify, ErrorClass, InferenceError},
    inference::*,
    num::FiniteF64,
};
use serde_json::{Value, json};

/// No redaction pattern matches it.
const KEY: &str = "zq81plainlookingkey77";
const CLOUD: [ProviderPreset; 5] = [
    ProviderPreset::OpenRouter,
    ProviderPreset::Sarvam,
    ProviderPreset::OpenAi,
    ProviderPreset::Together,
    ProviderPreset::Fireworks,
];

fn keyed(egress: EgressClass) -> ConnectOptions {
    ConnectOptions {
        egress,
        api_key: Some(ApiKey::new(KEY.to_owned())),
        ..options(128)
    }
}

fn cloud_config(preset: ProviderPreset, cap: Option<f64>) -> RouterConfig {
    let mut config = config();
    config.provider = Some(ProviderConfig::new(preset));
    config.cost.governor = DollarBudgetGovernor::new(cap).unwrap();
    config
}

/// The preset's own descriptor and path, on a loopback server.
fn on_loopback(preset: ProviderPreset, model: &str, url: &str) -> ModelDescriptor {
    let mut descriptor = preset.descriptor("m", model, 32_000);
    let base = descriptor.endpoint.unwrap();
    let path = base.splitn(4, '/').nth(3).unwrap();
    descriptor.endpoint = Some(format!("{url}/{path}"));
    descriptor
}

async fn cloud(preset: ProviderPreset, model: &str, config: RouterConfig) -> (Arc<Model>, Router) {
    let server = Arc::new(Model::new(Kind::Muse));
    let url = serve_axum(server.clone()).await;
    let descriptor = on_loopback(preset, model, &url);
    let router = Router::connect(descriptor, keyed(EgressClass::Transcripts), config);
    let router = router.await.unwrap();
    assert!(server.take_chats().is_empty(), "connecting is free");
    (server, router)
}

/// OpenRouter repeats the finish reason in the chunk with the usage.
fn openrouter_answer(text: &str, cost: Value) -> Reply {
    Reply::sse(vec![
        Step::Send(b": OPENROUTER PROCESSING\n\n".to_vec()),
        content(text),
        finish("stop"),
        frame(
            &json!({ "choices": [{ "index": 0, "delta": { "content": "" }, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 1000, "completion_tokens": 50, "cost": cost, "is_byok": false,
                "prompt_tokens_details": { "cached_tokens": 800 } } }),
        ),
        done(),
    ])
}

fn usd(value: f64) -> NanoUsd {
    NanoUsd::from_usd(value).unwrap()
}

/// Costs `$0.256` at most for `request()`, whatever the prompt.
fn quarter() -> ModelPricing {
    ModelPricing::per_million(0.0, None, 1000.0).unwrap()
}

#[tokio::test]
async fn openrouter_gets_its_headers_and_routing_and_reports_the_cost() {
    let mut config = cloud_config(ProviderPreset::OpenRouter, Some(5.0));
    let provider = config.provider.as_mut().unwrap();
    provider.referer = Some("https://example.org/app".to_owned());
    provider.title = Some("My App".to_owned());
    provider.routing = Some(json!({ "order": ["anthropic"], "data_collection": "deny" }));
    let (server, router) = cloud(
        ProviderPreset::OpenRouter,
        "anthropic/claude-opus-5.6",
        config,
    )
    .await;
    server.push(openrouter_answer("ok", json!(0.001_234_567)));
    let answer = run(&router, request(1)).await.unwrap();
    assert_eq!(answer.text, "ok");

    let chat = &server.take_chats()[0];
    assert_eq!(chat.path, "/api/v1/chat/completions");
    let bearer = format!("Bearer {KEY}");
    for (name, value) in [
        ("authorization", Some(bearer.as_str())),
        ("http-referer", Some("https://example.org/app")),
        ("x-title", Some("My App")),
        ("api-subscription-key", None),
    ] {
        assert_eq!(chat.header(name), value, "{name}");
    }
    assert_eq!(chat.body["model"], "anthropic/claude-opus-5.6");
    assert_eq!(
        chat.body["provider"],
        json!({ "order": ["anthropic"], "data_collection": "deny",
            "max_price": { "prompt": 4.4, "completion": 22.0, "request": 0.0 } })
    );

    let turn = router.recent_turns().pop().unwrap();
    assert_eq!(
        (turn.cost, turn.cost_source),
        (NanoUsd(1_234_567), CostSource::Reported)
    );
    assert_eq!(turn.usage.cached_prompt_tokens, 800);
    let budget = router.governor().snapshot();
    assert_eq!(budget.spent_usd.get(), 0.001_234_567);
    assert_eq!(budget.reserved_usd, FiniteF64::ZERO);
    assert_eq!(budget.calls_by_tier.frontier, 1);
    // 800 tokens at $0.20 instead of $4.40.
    assert!((budget.cached_savings_usd.get() - 0.003_36).abs() < 1e-12);
    let json = serde_json::to_value(&budget).unwrap();
    assert!(json["remaining_usd"].is_f64() && json["schema_version"] == 1);
}

#[tokio::test]
async fn sarvam_and_openai_have_their_own_forms() {
    let config = cloud_config(ProviderPreset::Sarvam, Some(1.0));
    let (server, router) = cloud(ProviderPreset::Sarvam, "sarvam-105b", config).await;
    server.push(Reply::sse(vec![
        content("ok"),
        finish("stop"),
        usage(1000, 0, 100),
        done(),
    ]));
    run(&router, request(1)).await.unwrap();
    let chat = &server.take_chats()[0];
    assert_eq!(chat.path, "/v2/chat/completions");
    assert_eq!(chat.header("api-subscription-key"), Some(KEY));
    for absent in ["authorization", "http-referer", "x-title"] {
        assert_eq!(chat.header(absent), None, "{absent}");
    }
    assert!(chat.body.get("provider").is_none());
    let turn = router.recent_turns().pop().unwrap();
    // 1000 * 0.125 + 100 * 0.3125 micro-dollars.
    assert_eq!(
        (turn.cost, turn.cost_source),
        (NanoUsd(156_250), CostSource::Priced)
    );

    let config = cloud_config(ProviderPreset::OpenAi, None);
    let (server, router) = cloud(ProviderPreset::OpenAi, "gpt-6-luna", config).await;
    server.push(Reply::say("ok"));
    run(&router, request(1)).await.unwrap();
    let chat = &server.take_chats()[0];
    assert_eq!(chat.path, "/v1/chat/completions");
    assert_eq!(chat.body["max_completion_tokens"], 256);
    assert!(chat.body.get("max_tokens").is_none());
    assert!(chat.header("authorization").is_some() && chat.header("x-title").is_none());
}

#[tokio::test]
async fn fr_038_a_cloud_preset_never_connects_without_consent() {
    let server = Arc::new(Model::new(Kind::Llama));
    let url = serve_axum(server.clone()).await;
    for preset in CLOUD {
        for egress in [EgressClass::None, EgressClass::Weights] {
            // The real address, then a proxy that the descriptor calls a local server.
            let real = preset.descriptor("m", "a/b", 1000);
            let mut disguised = on_loopback(preset, "a/b", &url);
            disguised.backend = BackendKind::LlamaCpp;
            for model in [real, disguised] {
                let config = cloud_config(preset, None);
                let error = Router::connect(model, keyed(egress), config).await.err();
                let error = error.unwrap();
                assert!(
                    matches!(
                        error,
                        InferenceError::EgressDenied {
                            needed: EgressClass::Transcripts,
                            allowed
                        } if allowed == egress
                    ),
                    "{preset:?}: {error}"
                );
                assert_eq!(error.class(), ErrorClass::Security);
            }
            // Found by its host, without a word about providers.
            let mut plain = descriptor(Kind::Llama, preset.base_url().unwrap());
            plain.backend = BackendKind::Vllm;
            let error = connect(plain, keyed(egress)).await.err().unwrap();
            assert!(matches!(error, InferenceError::EgressDenied { .. }));
        }
        let mut keyless = keyed(EgressClass::Transcripts);
        keyless.api_key = None;
        let model = on_loopback(preset, "a/b", &url);
        let error = Router::connect(model, keyless, cloud_config(preset, None)).await;
        let error = error.err().unwrap().to_string();
        assert!(error.contains(preset.api_key_env().unwrap()), "{error}");
    }
    assert!(server.seen.lock().unwrap().is_empty(), "nothing was sent");
}

/// Collects every event with all of its fields.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<String>>);

impl tracing::field::Visit for Log {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
        let mut text = self.0.lock().unwrap();
        text.push_str(&format!("{}={value:?} ", field.name()));
    }
}

impl tracing::Subscriber for Log {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        span.record(&mut self.clone());
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, values: &tracing::span::Record<'_>) {
        values.record(&mut self.clone());
    }
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        event.record(&mut self.clone());
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn fr_030_a_cloud_key_is_in_no_error_and_no_log() {
    let log = Log::default();
    // Global, so it also sees the other tests, which use the same key. A callsite that another
    // thread registered a moment too early would stay silent without the second line.
    tracing::subscriber::set_global_default(log.clone()).unwrap();
    tracing::callsite::rebuild_interest_cache();
    for (preset, model) in [
        (ProviderPreset::OpenRouter, "anthropic/claude-opus-5.6"),
        (ProviderPreset::Sarvam, "sarvam-105b"),
    ] {
        let mut config = cloud_config(preset, Some(5.0));
        config.retry.attempts = 2;
        assert!(!format!("{config:?} {:?}", ApiKey::new(KEY.to_owned())).contains(KEY));
        let (server, router) = cloud(preset, model, config).await;
        let echo = json!({ "error": { "code": 500, "message":
            format!("upstream rejected api-subscription-key: {KEY} / Bearer {KEY}") } });
        let mut errors = Vec::new();
        for (n, status) in [401, 402, 403, 500, 502].into_iter().enumerate() {
            server.push(Reply::json(status, &echo));
            server.push(Reply::json(status, &echo));
            errors.push(run(&router, request(n as u32)).await.unwrap_err());
            server.script.lock().unwrap().clear();
        }
        server.push(Reply::sse(vec![content("a"), frame(&echo)]));
        errors.push(run(&router, request(9)).await.unwrap_err());
        for error in errors {
            let text = format!("{error} {error:?}");
            assert!(!text.contains(&KEY[..8]), "{text}");
            assert!(!BudgetExhausted::is_cause_of(&error), "{text}");
        }
    }
    let log = log.0.lock().unwrap();
    assert!(log.contains("connected") && log.contains("retry"), "{log}");
    assert!(!log.contains(&KEY[..8]), "{log}");
}

#[tokio::test]
async fn fifty_callers_never_overshoot_the_cap() {
    for (reported, most) in [(0.2, 4), (0.256, 3)] {
        let mut config = cloud_config(ProviderPreset::OpenRouter, Some(1.0));
        config.cost.pricing = Some(quarter());
        let (server, router) = cloud(ProviderPreset::OpenRouter, "a/b", config).await;
        for _ in 0..50 {
            let mut reply = openrouter_answer("ok", json!(reported));
            // Keeps the calls in flight together.
            reply.steps.insert(2, Step::Wait(100));
            server.push(reply);
        }
        let results = join_all((0..50).map(|n| run(&router, request(n)))).await;
        let answered = results.iter().filter(|result| result.is_ok()).count();
        // Three reservations of $0.256 fit into $1.
        assert_eq!(answered, 3);
        for error in results.into_iter().filter_map(Result::err) {
            assert!(BudgetExhausted::is_cause_of(&error), "{error}");
            assert_eq!(error.class(), ErrorClass::Permanent);
        }
        assert_eq!(server.take_chats().len(), 3, "the others sent nothing");

        // One at a time, what was reserved but not spent is used too.
        let mut sent = answered;
        for n in 50..60 {
            sent += usize::from(run(&router, request(n)).await.is_ok());
        }
        assert_eq!(sent, most);
        assert_eq!(server.take_chats().len(), most - 3);
        let budget = router.governor().snapshot();
        assert_eq!(budget.spent_usd.get(), reported * most as f64);
        assert!(budget.spent_usd <= budget.max_usd.unwrap());
        assert_eq!((budget.in_flight, budget.reserved_usd.get()), (0, 0.0));
        assert_eq!(budget.rejected, 60 - most as u64);
        assert_eq!(router.circuit(), CircuitState::Closed);
        assert_eq!(router.active(), 0);
    }
}

#[tokio::test]
async fn a_call_without_a_bill_is_charged_only_if_it_may_have_run() {
    let mut config = cloud_config(ProviderPreset::OpenRouter, Some(10.0));
    config.cost.pricing = Some(quarter());
    config.retry.attempts = 2;
    let (server, router) = cloud(ProviderPreset::OpenRouter, "a/b", config).await;
    let spent = || router.governor().snapshot().spent_usd.get();
    let last = || {
        let turn = router.recent_turns().pop().unwrap();
        (turn.cost, turn.cost_source)
    };

    // Refused twice.
    for _ in 0..2 {
        server.push(Reply::json(503, &json!({ "error": "busy" })));
    }
    run(&router, request(1)).await.unwrap_err();
    assert_eq!(
        (spent(), last()),
        (0.0, (NanoUsd::ZERO, CostSource::Nothing))
    );

    // The caller leaves in the middle.
    // Redaction holds a word back until it ends.
    server.push(Reply::sse(vec![
        content("some text to pass on "),
        Step::Hang,
    ]));
    let mut stream = router.complete(request(2)).await.unwrap();
    stream.next().await.unwrap().unwrap();
    assert_eq!(router.governor().snapshot().in_flight, 1);
    drop(stream);
    assert_eq!(
        (spent(), last()),
        (0.256, (usd(0.256), CostSource::UpperBound))
    );

    // No usage record. The answer is still good.
    server.push(Reply::sse(vec![content("a"), finish("stop"), done()]));
    run(&router, request(3)).await.unwrap();
    assert_eq!(spent(), 0.512);

    // An error after some output, but with a bill.
    server.push(Reply::sse(vec![
        content("a"),
        frame(&json!({ "choices": [], "usage": { "cost": 0.01 } })),
        frame(&json!({ "error": { "code": 502, "message": "upstream" } })),
    ]));
    run(&router, request(4)).await.unwrap_err();
    assert_eq!(last(), (usd(0.01), CostSource::Reported));
    let budget = router.governor().snapshot();
    assert_eq!(budget.spent_usd.get(), 0.522);
    assert_eq!(budget.unconfirmed_usd.get(), 0.512);
    assert_eq!(budget.reserved_usd.get(), 0.0);
}

#[tokio::test]
async fn h3_a_remote_model_needs_a_price_with_and_without_a_cap() {
    let server = Arc::new(Model::new(Kind::Muse));
    let url = serve_axum(server.clone()).await;
    for provider in [ProviderPreset::OpenRouter, ProviderPreset::Together] {
        for cap in [Some(1.0), None] {
            let model = on_loopback(provider, "some/new-model", &url);
            let config = cloud_config(provider, cap);
            let error = Router::connect(model, keyed(EgressClass::Transcripts), config).await;
            let error = error.err().unwrap();
            assert!(
                matches!(&error, InferenceError::Unsupported { capability }
                    if capability.contains("price is not known")),
                "{error}"
            );
        }
    }
    assert!(server.seen.lock().unwrap().is_empty());
}

/// `11f`, H-4a: a model that somebody sends a bill for gets no test request, whatever server it is
/// on. The first completion is one that the budget and the journal know about.
#[tokio::test]
async fn h4_a_billable_model_is_connected_without_a_completion() {
    let price = ModelPricing::per_million(0.5, None, 1.5).unwrap();
    for kind in [
        Kind::Ollama,
        Kind::Llama,
        Kind::Vllm,
        Kind::Sglang,
        Kind::Mlx,
    ] {
        for (hosted, priced) in [(true, true), (true, false), (false, true), (false, false)] {
            // Only Ollama passes a request on to a service, and only by the name of the model.
            if hosted && kind != Kind::Ollama {
                continue;
            }
            let server = Arc::new(Model::new(kind));
            let url = serve_axum(server.clone()).await;
            let mut model = descriptor(kind, &url);
            if hosted {
                "mock-model:cloud".clone_into(&mut model.backend_model);
            }
            let mut config = config();
            config.cost.pricing = Some(if priced { price } else { ModelPricing::FREE });
            // One micro-dollar.
            config.cost.governor = DollarBudgetGovernor::new(Some(0.000_001)).unwrap();
            let governor = config.cost.governor.clone();
            let allowed = ConnectOptions {
                egress: EgressClass::Transcripts,
                ..options(4)
            };
            let router = Router::connect(model, allowed, config).await.unwrap();
            let what = format!("{kind:?}, hosted: {hosted}, priced: {priced}");
            let asked = server.take_chats().len();
            assert_eq!(asked == 0, hosted || priced, "{what}: {asked}");
            assert_eq!(governor.snapshot().spent_usd.get(), 0.0);
            if priced {
                let refused = router.complete(request(1)).await;
                assert!(refused.is_err(), "{what}: more than the budget");
                assert!(server.take_chats().is_empty(), "{what}");
            }
        }
    }
}

struct Pair {
    local: Arc<Model>,
    cloud: Arc<Model>,
    frontier: Arc<Router>,
    governor: Arc<DollarBudgetGovernor>,
    hybrid: Arc<HybridRouter>,
}

/// A local `llama-server` and a frontier model at OpenRouter, with one budget.
async fn pair(cap: f64, policy: HybridPolicy) -> Pair {
    let mut config = cloud_config(ProviderPreset::OpenRouter, Some(cap));
    config.cost.pricing = Some(quarter());
    config.retry.attempts = 1;
    config.breaker.consecutive = 2;
    config.breaker.open_min = Duration::from_secs(60);
    let governor = config.cost.governor.clone();
    let mut local_config = common::config();
    local_config.cost.governor = governor.clone();
    let (local, cheap) = llama(8, local_config).await;
    let (cloud, frontier) = cloud(ProviderPreset::OpenRouter, "a/frontier", config).await;
    let frontier = Arc::new(frontier);
    let hybrid = HybridRouter::new(Arc::new(cheap), frontier.clone(), governor.clone(), policy);
    Pair {
        local,
        cloud,
        frontier,
        governor,
        hybrid,
    }
}

async fn turn(pair: &Pair, work: Work, n: u32) -> (Arm, RouteReason, String) {
    let routed = pair.hybrid.complete(work, request(n)).await.unwrap();
    let text = collect(routed.stream).await.unwrap().text;
    (routed.arm, routed.reason, text)
}

/// Audit H-4: whoever reserves dollars for a lane sees the price of the arm that it may use, and
/// the governor knows what the turn really cost.
#[tokio::test]
async fn h4_a_frontier_turn_is_priced_as_one() {
    let pair = pair(100.0, HybridPolicy::default()).await;
    let price = |work| pair.hybrid.lane(work).descriptor().price;
    assert_eq!(price(Work::scout(0)), TokenPrice::default());
    for work in [Work::skeptic(), Work::crossover(), Work::scout(2)] {
        assert_eq!(price(work), quarter().token_price(), "{work:?}");
    }
    let lane = pair.hybrid.lane(Work::skeptic());
    let mut named = lane.descriptor().clone();
    named.price = TokenPrice::default();
    // The rest names the model that takes every request in the end, so no step ID changes.
    assert_eq!(&named, pair.hybrid.backend(Arm::Cheap).descriptor());

    pair.cloud.push(openrouter_answer("deep", json!(0.02)));
    let stream = lane.complete(request(1)).await.unwrap();
    collect(stream).await.unwrap();
    assert_eq!(pair.governor.step_cost(request(1).step_id), Some(usd(0.02)));
    let stream = pair.hybrid.lane(Work::scout(0)).complete(request(2)).await;
    collect(stream.unwrap()).await.unwrap();
    assert_eq!(
        pair.governor.step_cost(request(2).step_id),
        Some(NanoUsd::ZERO)
    );
}

#[tokio::test]
async fn work_goes_to_the_arm_of_its_role_and_rung() {
    let pair = pair(100.0, HybridPolicy::default()).await;
    let high = [Work::crossover(), Work::scout(2), Work::skeptic()];
    for n in 0..100u32 {
        // 85 of 100 turns explore.
        let work = if n < 85 {
            Work::scout((n % 2) as u8)
        } else {
            high[n as usize % 3]
        };
        if n >= 85 {
            pair.cloud.push(openrouter_answer("deep", json!(0.02)));
        }
        let expected = if n < 85 {
            (Arm::Cheap, RouteReason::Exploratory)
        } else {
            (Arm::Frontier, RouteReason::HighValue)
        };
        let (arm, reason, _) = turn(&pair, work, n).await;
        assert_eq!((arm, reason), expected, "{work:?}");
    }
    assert_eq!(pair.local.take_chats().len(), 85);
    let sent = pair.cloud.take_chats();
    assert_eq!(sent.len(), 15);
    assert_eq!(sent[0].body["model"], "a/frontier");
    let snapshot = pair.hybrid.snapshot();
    assert_eq!((snapshot.cheap.turns, snapshot.frontier.turns), (85, 15));
    assert_eq!(snapshot.budget.calls_by_tier.local, 85);
    assert_eq!(snapshot.budget.calls_by_tier.frontier, 15);
    assert!((snapshot.budget.spent_usd.get() - 0.3).abs() < 1e-12);

    // Only the local model can trace tokens, and only it has the adapter.
    let mut traced = request(200);
    traced.token_logprobs = true;
    let routed = pair.hybrid.complete(Work::skeptic(), traced).await.unwrap();
    assert_eq!(
        (routed.arm, routed.reason),
        (Arm::Cheap, RouteReason::Requirement)
    );

    // The swarm sees an ordinary backend.
    pair.cloud.push(openrouter_answer("deep", json!(0.02)));
    let lane = pair.hybrid.lane(Work::crossover());
    assert_eq!(run(&*lane, request(201)).await.unwrap().text, "deep");
    let lane = pair.hybrid.lane(Work::scout(0));
    assert_ne!(run(&*lane, request(202)).await.unwrap().text, "deep");
}

#[tokio::test]
async fn an_open_breaker_sends_frontier_work_to_the_cheap_arm() {
    let pair = pair(100.0, HybridPolicy::default()).await;
    for n in 0..2 {
        pair.cloud
            .push(Reply::json(500, &json!({ "error": "down" })));
        let (arm, reason, _) = turn(&pair, Work::skeptic(), n).await;
        assert_eq!((arm, reason), (Arm::Cheap, RouteReason::Fallback));
    }
    assert_eq!(pair.frontier.circuit(), CircuitState::Open);
    assert_eq!(pair.cloud.take_chats().len(), 2);
    for n in 2..8 {
        let (arm, reason, _) = turn(&pair, Work::crossover(), n).await;
        assert_eq!((arm, reason), (Arm::Cheap, RouteReason::Fallback));
    }
    assert!(pair.cloud.take_chats().is_empty(), "the breaker is open");
    assert_eq!(pair.local.take_chats().len(), 8);
    assert_eq!(pair.hybrid.snapshot().fallbacks, 8);
    assert_eq!(pair.governor.snapshot().spent_usd, FiniteF64::ZERO);
}

#[tokio::test]
async fn a_wrong_key_is_not_hidden_by_the_cheap_arm() {
    let pair = pair(100.0, HybridPolicy::default()).await;
    pair.cloud
        .push(Reply::json(401, &json!({ "error": "no such key" })));
    let error = pair.hybrid.complete(Work::skeptic(), request(1)).await;
    assert!(matches!(
        error.err().unwrap(),
        InferenceError::Http { status: 401, .. }
    ));
    assert!(pair.local.take_chats().is_empty());
}

#[tokio::test]
async fn the_last_dollars_are_left_for_cheap_work() {
    // Reserve $0.10 of $1. A call may cost $0.256 and costs $0.2.
    let pair = pair(1.0, HybridPolicy::default()).await;
    let mut seen = Vec::new();
    for n in 0..6 {
        pair.cloud.push(openrouter_answer("deep", json!(0.2)));
        let (arm, reason, _) = turn(&pair, Work::skeptic(), n).await;
        seen.push((arm, reason));
    }
    let frontier = (Arm::Frontier, RouteReason::HighValue);
    assert_eq!(seen[..4], [frontier; 4]);
    // $0.20 is left: above the reserve, but not enough for the worst case.
    assert_eq!(seen[4..], [(Arm::Cheap, RouteReason::Fallback); 2]);
    assert_eq!(pair.cloud.take_chats().len(), 4);

    let rest = pair
        .governor
        .reserve(localrsi_inference::CostTier::Cheap, step(99), usd(0.15));
    drop(rest.unwrap());
    let (arm, reason, _) = turn(&pair, Work::skeptic(), 7).await;
    assert_eq!((arm, reason), (Arm::Cheap, RouteReason::BudgetReserve));
}

#[tokio::test]
async fn the_bandit_learns_reward_per_dollar_from_real_costs() {
    let policy = HybridPolicy {
        routing: Routing::Bandit(BanditPolicy::default()),
        ..HybridPolicy::default()
    };
    // The frontier costs $0.02 a turn, twenty times the floor of $0.001 of the free model.
    for (frontier_reward, frontier_wins) in [(0.9, true), (0.05, false)] {
        let pair = pair(1000.0, policy).await;
        let mut arms = Vec::new();
        for n in 0..120 {
            pair.cloud.push(openrouter_answer("deep", json!(0.02)));
            let (arm, reason, _) = turn(&pair, Work::crossover(), n).await;
            pair.cloud.script.lock().unwrap().clear();
            assert_eq!(reason, RouteReason::Bandit);
            let reward = match arm {
                Arm::Cheap => 0.01,
                Arm::Frontier => frontier_reward,
            };
            assert!(pair.hybrid.reward(step(n), FiniteF64::new(reward).unwrap()));
            assert!(!pair.hybrid.reward(step(n), FiniteF64::ZERO), "only once");
            arms.push(arm);
        }
        assert_eq!(arms.iter().collect::<HashSet<_>>().len(), 2);
        let share = arms.iter().filter(|arm| **arm == Arm::Frontier).count();
        assert_eq!(share > 60, frontier_wins, "{share} of 120");
        let snapshot = pair.hybrid.snapshot();
        let per_dollar = snapshot.frontier.reward_per_usd.get();
        assert!((per_dollar - frontier_reward / 0.02).abs() < 1e-6);
        // Exploring is never bandit work.
        let (arm, reason, _) = turn(&pair, Work::scout(0), 999).await;
        assert_eq!((arm, reason), (Arm::Cheap, RouteReason::Exploratory));
        assert!(!pair.hybrid.reward(step(999), FiniteF64::ZERO));
    }
}

/// `11f`, P2-M2: whoever limits the prompts in memory hears of the end of one when its last copy is
/// dropped: neither after a fixed time while a hybrid route keeps one for its fallback, nor later
/// than that.
#[tokio::test]
async fn p2_m2_the_copy_for_the_fallback_holds_the_guard() {
    let pair = pair(100.0, HybridPolicy::default()).await;
    let guarded = |n| {
        let held = Arc::new(());
        let copies = Arc::downgrade(&held);
        let request = CompletionRequest {
            guard: PromptGuard::new(held),
            ..request(n)
        };
        (request, move || copies.strong_count() > 0)
    };
    let freed = async |held: &(dyn Fn() -> bool + Sync)| {
        while held() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let arrived = async |model: &Model| {
        while model.take_chats().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };

    // The frontier needs 2.5 s to say that it is busy. The router lets go of its body after 1 s.
    let (first, held) = guarded(1);
    pair.cloud
        .push(Reply::json(503, &json!({ "error": "busy" })).after(2_500));
    pair.local.push(Reply::say("late").after(4_000));
    let hybrid = pair.hybrid.clone();
    let turn = tokio::spawn(async move { hybrid.complete(Work::skeptic(), first).await });
    arrived(&pair.cloud).await;
    tokio::time::sleep(Duration::from_millis(1_700)).await;
    assert!(held(), "the copy for the fallback is still here");
    arrived(&pair.local).await;
    assert!(held(), "and so is the body for a retry of the cheap model");
    let limit = Duration::from_secs(2);
    tokio::time::timeout(limit, freed(&held)).await.unwrap();
    assert!(!turn.is_finished(), "nobody has waited for the answer");
    let routed = turn.await.unwrap().unwrap();
    assert_eq!(routed.reason, RouteReason::Fallback);
}
