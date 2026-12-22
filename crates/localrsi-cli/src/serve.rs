//! `serve` (FR-094): an OpenAI-compatible endpoint over the local router, and the run API.
//!
//! Every route but `/healthz` needs the bearer token, on loopback too. The token is drawn at start
//! and printed to standard error once; it is compared in constant time.

use std::{net::SocketAddr, sync::Arc};

use axum::{
    Json, Router,
    extract::{Path, Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use localrsi_types::{
    id::{RunId, StepId},
    inference::{
        ChatMessage, ChatRole, CompletionChunk, CompletionRequest, FinishReason, InferenceBackend,
        SamplingParams,
    },
    num::FiniteF64,
    redact::{Redacted, Redactor},
    schema,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    app::{App, hex},
    cli::{BackendArgs, Exit, ProviderArg},
};

const TOKEN_VARIABLE: &str = "LOCALRSI_SERVE_TOKEN";
const MAX_TOKENS: u32 = 4096;

struct Served {
    /// BLAKE3 of the token. `blake3::Hash` compares in constant time.
    token: blake3::Hash,
    backend: Option<Arc<dyn InferenceBackend>>,
    runs: std::path::PathBuf,
    redactor: Arc<dyn Redactor>,
}

type Shared = Arc<Served>;

fn token() -> anyhow::Result<String> {
    if let Ok(token) = std::env::var(TOKEN_VARIABLE)
        && token.len() >= 32
    {
        return Ok(token);
    }
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)?;
    Ok(hex(&bytes))
}

pub async fn run(app: &App, bind: SocketAddr) -> anyhow::Result<Exit> {
    let token = token()?;
    let local = BackendArgs {
        provider: ProviderArg::Local,
        endpoint: std::env::var("LOCALRSI_ENDPOINT").ok(),
        api_key_env: None,
        max_dollars: None,
        hybrid_frontier: None,
    };
    let (hardware, plan) = crate::probe::detect().await?;
    let backend = match crate::model::connect(app, &local, None, Some(&hardware), Some(&plan)).await
    {
        Ok(backends) => Some(backends.primary),
        Err(error) => {
            app.note(format!(
                "no local model ({error:#}); /v1/chat/completions answers 503"
            ));
            None
        }
    };
    let state = Arc::new(Served {
        token: blake3::hash(token.as_bytes()),
        backend,
        runs: app.runs_dir(),
        redactor: app.redactor.clone(),
    });
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let address = listener.local_addr()?;
    // Standard error only, once: never into a log, a receipt or standard output.
    eprintln!("localrsi serve on http://{address}\nbearer token: {token}");
    let cancel = app.cancel.clone();
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async move { cancel.cancelled().await })
        .await?;
    Ok(Exit::Success)
}

fn router(state: Shared) -> Router {
    let guarded = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/api/runs", get(runs))
        .route("/api/runs/{id}/receipt", get(receipt))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize));
    Router::new()
        .route("/healthz", get(|| async { "ok" }))
        .merge(guarded)
        .with_state(state)
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({ "error": { "message": message } }))).into_response()
}

async fn authorize(
    State(state): State<Shared>,
    headers: HeaderMap,
    request: Request,
    next: Next,
) -> Response {
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or("");
    if blake3::hash(given.as_bytes()) == state.token {
        next.run(request).await
    } else {
        let mut response = error(StatusCode::UNAUTHORIZED, "a bearer token is required");
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            header::HeaderValue::from_static("Bearer"),
        );
        response
    }
}

async fn models(State(state): State<Shared>) -> Json<Value> {
    let data: Vec<Value> = state
        .backend
        .iter()
        .map(|backend| {
            let model = backend.descriptor();
            json!({ "id": model.id, "object": "model", "owned_by": "localrsi" })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

#[derive(Deserialize)]
struct ChatBody {
    messages: Vec<ChatLine>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Deserialize)]
struct ChatLine {
    role: String,
    content: String,
}

fn role(name: &str) -> Option<ChatRole> {
    match name {
        "system" | "developer" => Some(ChatRole::System),
        "user" => Some(ChatRole::User),
        "assistant" => Some(ChatRole::Assistant),
        "tool" => Some(ChatRole::Tool),
        _ => None,
    }
}

async fn chat(State(state): State<Shared>, body: Json<ChatBody>) -> Response {
    let Some(backend) = state.backend.clone() else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no local model is connected",
        );
    };
    let Json(body) = body;
    let mut messages = Vec::with_capacity(body.messages.len());
    for line in &body.messages {
        let Some(role) = role(&line.role) else {
            return error(StatusCode::BAD_REQUEST, "unknown message role");
        };
        messages.push(ChatMessage {
            role,
            content: Redacted::text(&*state.redactor, &line.content),
            tool_call_id: None,
        });
    }
    let finite = |value: Option<f64>, default: f64| {
        FiniteF64::new(value.unwrap_or(default))
            .ok()
            .filter(|v| v.get() >= 0.0)
    };
    let (Some(temperature), Some(top_p)) = (finite(body.temperature, 0.0), finite(body.top_p, 1.0))
    else {
        return error(
            StatusCode::BAD_REQUEST,
            "temperature and top_p must be finite",
        );
    };
    let model = backend.descriptor().clone();
    let request = CompletionRequest {
        schema_version: schema::COMPLETION_REQUEST,
        step_id: StepId::derive(&[b"serve", &rand_bytes()]),
        model: model.backend_model.clone(),
        messages,
        sampling: SamplingParams {
            temperature,
            top_p,
            max_tokens: body.max_tokens.unwrap_or(512).clamp(1, MAX_TOKENS),
            stop: Vec::new(),
            seed: body.seed,
        },
        json_schema: None,
        token_logprobs: false,
        adapter: None,
        deadline_ms: 300_000,
        hint: None,
    };
    let mut stream = match backend.complete(request).await {
        Ok(stream) => stream,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "the model did not answer"),
    };
    let mut text = String::new();
    let mut finish = FinishReason::Stop;
    let mut usage = localrsi_types::inference::TokenUsage::default();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(CompletionChunk::Text { delta }) => text.push_str(delta.get()),
            Ok(CompletionChunk::Finished {
                reason,
                usage: used,
            }) => {
                finish = reason;
                usage = used;
            }
            Ok(_) => {}
            Err(_) => return error(StatusCode::BAD_GATEWAY, "the model stopped answering"),
        }
    }
    let reason = match finish {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCall => "tool_calls",
    };
    Json(json!({
        "object": "chat.completion",
        "model": model.id,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": reason,
        }],
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        },
    }))
    .into_response()
}

fn rand_bytes() -> [u8; 16] {
    let mut bytes = [0u8; 16];
    // A failure leaves zeros; the step ID only has to be distinct for the cache.
    let _ = getrandom::fill(&mut bytes);
    bytes
}

async fn runs(State(state): State<Shared>) -> Response {
    let mut listed = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&state.runs) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.parse::<RunId>().is_err() {
                continue;
            }
            let receipt = std::fs::read(entry.path().join("receipt.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
            listed.push(json!({
                "run_id": name,
                "complete": receipt.is_some(),
                "certified": receipt.as_ref().and_then(|r| r.get("certified")).cloned(),
                "m_run": receipt.as_ref().and_then(|r| r.get("m_run")).cloned(),
            }));
        }
    }
    listed.sort_by(|a, b| a["run_id"].as_str().cmp(&b["run_id"].as_str()));
    Json(json!({ "runs": listed })).into_response()
}

async fn receipt(State(state): State<Shared>, Path(id): Path<String>) -> Response {
    // Parsing first keeps `..` and other paths out of the file name.
    let Ok(run) = id.parse::<RunId>() else {
        return error(StatusCode::BAD_REQUEST, "not a run ID");
    };
    match std::fs::read(state.runs.join(run.to_string()).join("receipt.json")) {
        Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
            Ok(value) => Json(value).into_response(),
            Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "the receipt is damaged"),
        },
        Err(_) => error(StatusCode::NOT_FOUND, "no receipt for this run"),
    }
}
