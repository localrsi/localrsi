//! Model servers on loopback. `Model` answers like one of the real servers; it is served either
//! by `axum` (another HTTP implementation than ours) or by a raw socket that can misbehave.
#![allow(dead_code, clippy::unwrap_used)]

use std::{
    collections::{HashSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

use futures_util::{StreamExt, stream};
use localrsi_inference::{ConnectOptions, Router, RouterConfig};
use localrsi_redact::ByteRedactor;
use localrsi_types::{
    error::InferenceError,
    id::StepId,
    inference::*,
    num::{FiniteF64, MicroUsd},
    redact::Redacted,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{OwnedSemaphorePermit, Semaphore},
    time::sleep,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Mlx,
    Llama,
    Vllm,
    Sglang,
    Ollama,
    Muse,
}

#[derive(Debug, Clone)]
pub enum Step {
    Send(Vec<u8>),
    Wait(u64),
    /// Never sends another byte.
    Hang,
}

#[derive(Debug, Clone)]
pub struct Reply {
    /// Before the response head. Only on the raw socket.
    pub delay_ms: u64,
    pub status: u16,
    pub headers: Vec<(&'static str, String)>,
    pub steps: Vec<Step>,
}

pub fn frame(value: &Value) -> Step {
    Step::Send(format!("data: {value}\n\n").into_bytes())
}

pub fn content(text: &str) -> Step {
    frame(&json!({ "choices": [{ "index": 0, "delta": { "content": text } }] }))
}

pub fn finish(reason: &str) -> Step {
    frame(&json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }] }))
}

pub fn usage(prompt: u32, cached: u32, completion: u32) -> Step {
    frame(&json!({ "choices": [], "usage": {
        "prompt_tokens": prompt, "completion_tokens": completion,
        "prompt_tokens_details": { "cached_tokens": cached } } }))
}

pub fn done() -> Step {
    Step::Send(b"data: [DONE]\n\n".to_vec())
}

impl Reply {
    pub fn sse(steps: Vec<Step>) -> Self {
        Self {
            delay_ms: 0,
            status: 200,
            headers: vec![("content-type", "text/event-stream".to_owned())],
            steps,
        }
    }

    pub fn json(status: u16, body: &Value) -> Self {
        Self {
            delay_ms: 0,
            status,
            headers: vec![("content-type", "application/json".to_owned())],
            steps: vec![Step::Send(body.to_string().into_bytes())],
        }
    }

    pub fn after(mut self, delay_ms: u64) -> Self {
        self.delay_ms = delay_ms;
        self
    }

    pub fn header(mut self, name: &'static str, value: &str) -> Self {
        self.headers.push((name, value.to_owned()));
        self
    }

    /// A complete short answer.
    pub fn say(text: &str) -> Self {
        Self::sse(vec![
            content(text),
            finish("stop"),
            usage(20, 10, 2),
            done(),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct Seen {
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

impl Seen {
    pub fn header(&self, name: &str) -> Option<&str> {
        let found = self.headers.iter().find(|(known, _)| known == name);
        found.map(|(_, value)| value.as_str())
    }
}

pub struct Model {
    pub kind: Kind,
    /// Sequences the engine decodes at once.
    pub parallel: u32,
    pub healthy: Mutex<bool>,
    /// Extra entries of `/props`.
    pub props: Value,
    pub llama_adapters: Value,
    /// Answers to the next chat requests, before the built-in ones.
    pub script: Mutex<VecDeque<Reply>>,
    pub seen: Mutex<Vec<Seen>>,
    prompts: Mutex<HashSet<String>>,
    engine: Arc<Semaphore>,
    /// Chat responses that are being sent.
    pub open: AtomicU32,
}

impl Model {
    pub fn new(kind: Kind) -> Self {
        Self::with(kind, 4)
    }

    pub fn with(kind: Kind, parallel: u32) -> Self {
        Self {
            kind,
            parallel,
            healthy: Mutex::new(true),
            props: json!({}),
            llama_adapters: json!([]),
            script: Mutex::default(),
            seen: Mutex::default(),
            prompts: Mutex::default(),
            engine: Arc::new(Semaphore::new(parallel as usize)),
            open: AtomicU32::new(0),
        }
    }

    pub fn push(&self, reply: Reply) {
        self.script.lock().unwrap().push_back(reply);
    }

    /// Chat requests since the last call.
    pub fn take_chats(&self) -> Vec<Seen> {
        let mut seen = std::mem::take(&mut *self.seen.lock().unwrap());
        seen.retain(|seen| seen.path.ends_with("/chat/completions"));
        seen
    }

    async fn answer(&self, seen: Seen) -> (Reply, Option<OwnedSemaphorePermit>) {
        self.seen.lock().unwrap().push(seen.clone());
        if seen.path.ends_with("/chat/completions") {
            let scripted = self.script.lock().unwrap().pop_front();
            if let Some(reply) = scripted {
                return (reply, None);
            }
            // `mlx_lm.server` runs a seeded request alone.
            let alone = self.kind == Kind::Mlx && seen.body.get("seed").is_some();
            let need = if alone { self.parallel } else { 1 };
            let engine = self.engine.clone().acquire_many_owned(need).await.unwrap();
            return (self.chat(&seen.body), Some(engine));
        }
        (self.control(&seen), None)
    }

    fn control(&self, seen: &Seen) -> Reply {
        let missing = || Reply::json(404, &json!({ "error": "not found" }));
        let ok = |body: Value| Reply::json(200, &body);
        let needs_name = || {
            if seen.body.get("lora_name").is_some() {
                ok(json!({ "success": true }))
            } else {
                Reply::json(
                    400,
                    &json!({ "error": { "message": "lora_name is required" } }),
                )
            }
        };
        let model = |owner: &str| {
            ok(json!({ "object": "list", "data": [
                { "id": "served", "object": "model", "owned_by": owner, "max_model_len": 4096 }] }))
        };
        match (seen.path.as_str(), self.kind) {
            ("/v1/models", Kind::Mlx) => ok(
                json!({ "object": "list", "data": [{ "id": "other/cached", "object": "model" }] }),
            ),
            ("/v1/models", Kind::Llama) => model("llamacpp"),
            ("/v1/models", Kind::Vllm) => model("vllm"),
            ("/v1/models", Kind::Sglang) => model("sglang"),
            ("/v1/models", Kind::Ollama) => ok(json!({ "object": "list", "data": [
                { "id": "m:latest", "owned_by": "library" }, { "id": "m", "owned_by": "library" }] })),
            ("/v1/models", Kind::Muse) => {
                ok(json!({ "object": "list", "data": [{ "id": "glimmer_1_5" }, { "id": "m" }] }))
            }
            ("/health", Kind::Mlx | Kind::Llama | Kind::Vllm | Kind::Sglang) => {
                if *self.healthy.lock().unwrap() {
                    ok(json!({ "status": "ok" }))
                } else {
                    Reply::json(
                        503,
                        &json!({ "error": { "code": 503, "message": "Loading model" } }),
                    )
                }
            }
            ("/api/version", Kind::Ollama) => ok(json!({ "version": "0.30.1" })),
            ("/props", Kind::Llama) => {
                let mut props = json!({ "total_slots": self.parallel,
                    "default_generation_settings": { "n_ctx": 2048 } });
                for (key, value) in self.props.as_object().unwrap() {
                    props[key] = value.clone();
                }
                ok(props)
            }
            ("/lora-adapters", Kind::Llama) => ok(self.llama_adapters.clone()),
            ("/v1/load_lora_adapter" | "/v1/unload_lora_adapter", Kind::Vllm)
            | ("/load_lora_adapter" | "/unload_lora_adapter", Kind::Sglang) => needs_name(),
            _ => missing(),
        }
    }

    fn chat(&self, body: &Value) -> Reply {
        if self.kind == Kind::Mlx && body.get("adapters").is_some_and(|a| !a.is_string()) {
            return Reply::json(400, &json!({ "error": "adapters must be a string" }));
        }
        let prompt = body["messages"].to_string();
        let prompt_tokens = prompt.len() as u32 / 4;
        let cached = if self.prompts.lock().unwrap().insert(prompt) {
            0
        } else {
            prompt_tokens / 16 * 16
        };
        let constrained = body.get("response_format").is_some() && self.kind != Kind::Mlx;
        let words: Vec<&str> = if constrained {
            vec!["{\"probe", "_ok\":", " true}"]
        } else {
            "one two three four five six seven eight nine ten"
                .split_inclusive(' ')
                .collect()
        };
        let logprobs = body["logprobs"] == true;
        let entry = |at: usize| match self.kind {
            Kind::Mlx => json!({ "id": at, "logprob": -0.25 }),
            Kind::Llama => json!({ "id": at, "token": "x", "logprob": -0.25, "top_logprobs": [] }),
            Kind::Vllm => json!({ "token": format!("token_id:{at}"), "logprob": -0.25 }),
            _ => json!({ "token": "x", "logprob": -0.25 }),
        };
        let mut counts =
            json!({ "prompt_tokens": prompt_tokens, "completion_tokens": words.len() });
        let mut last = json!({ "choices": [] });
        match self.kind {
            // Old builds report the cache only here.
            Kind::Llama => last["timings"] = json!({ "cache_n": cached }),
            Kind::Ollama | Kind::Muse => {}
            _ => counts["prompt_tokens_details"] = json!({ "cached_tokens": cached }),
        }
        last["usage"] = counts;
        if body["stream"] != true {
            let trace: Vec<Value> = (0..words.len()).map(entry).collect();
            last["choices"] = json!([{ "index": 0, "finish_reason": "stop",
                "message": { "role": "assistant", "content": words.concat() },
                "logprobs": if logprobs { json!({ "content": trace }) } else { Value::Null } }]);
            return Reply::json(200, &last);
        }
        let mut steps = Vec::new();
        if self.kind == Kind::Mlx {
            steps.push(Step::Send(b": keepalive 1/2\n\n".to_vec()));
        }
        steps.push(frame(
            &json!({ "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "" } }] }),
        ));
        for (at, word) in words.iter().enumerate() {
            let mut choice = json!({ "index": 0, "delta": { "content": word } });
            if logprobs && self.kind != Kind::Mlx {
                choice["logprobs"] = json!({ "content": [entry(at)] });
            }
            steps.extend([Step::Wait(4), frame(&json!({ "choices": [choice] }))]);
        }
        steps.extend([finish("stop"), frame(&last), done()]);
        Reply::sse(steps)
    }
}

/// Counts a response as open until it was sent or the client left.
struct Open(Arc<Model>);

impl Open {
    fn new(model: &Arc<Model>) -> Self {
        model.open.fetch_add(1, Ordering::SeqCst);
        Self(model.clone())
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, Ordering::SeqCst);
    }
}

pub async fn serve_axum(model: Arc<Model>) -> String {
    use axum::{
        body::{Body, Bytes},
        extract::Request,
        response::Response,
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().fallback(move |request: Request| {
        let model = model.clone();
        async move {
            let (head, body) = request.into_parts();
            let body = axum::body::to_bytes(body, 1 << 24).await.unwrap();
            let seen = Seen {
                path: head.uri.path().to_owned(),
                headers: head
                    .headers
                    .iter()
                    .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
                    .collect(),
                body: serde_json::from_slice(&body).unwrap_or_default(),
            };
            let (reply, engine) = model.answer(seen).await;
            sleep(Duration::from_millis(reply.delay_ms)).await;
            let mut response = Response::builder().status(reply.status);
            for (name, value) in reply.headers {
                response = response.header(name, value);
            }
            let state = (VecDeque::from(reply.steps), Open::new(&model), engine);
            let body = stream::unfold(state, |mut state| async move {
                loop {
                    match state.0.pop_front()? {
                        Step::Send(bytes) => {
                            return Some((Ok::<_, std::io::Error>(Bytes::from(bytes)), state));
                        }
                        Step::Wait(ms) => sleep(Duration::from_millis(ms)).await,
                        Step::Hang => std::future::pending().await,
                    }
                }
            });
            response.body(Body::from_stream(body)).unwrap()
        }
    });
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

/// HTTP/1.0 and a body that ends with the connection, like `mlx_lm.server`. A reply with status 0
/// closes the connection without an answer.
pub async fn serve_raw(model: Arc<Model>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            stream.set_nodelay(true).unwrap();
            let model = model.clone();
            tokio::spawn(async move {
                let _ = raw_connection(stream, model).await;
            });
        }
    });
    url
}

async fn raw_connection(mut stream: TcpStream, model: Arc<Model>) -> std::io::Result<()> {
    let mut input = Vec::new();
    let head_end = loop {
        if let Some(at) = input.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
        if stream.read_buf(&mut input).await? == 0 {
            return Ok(());
        }
    };
    let head = String::from_utf8(input[..head_end].to_vec()).unwrap();
    let mut lines = head.lines();
    let path = lines.next().unwrap().split(' ').nth(1).unwrap().to_owned();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.to_owned()))
        .collect();
    let length = headers.iter().find(|(name, _)| name == "content-length");
    let length: usize = length.map_or(0, |(_, value)| value.parse().unwrap());
    while input.len() < head_end + length {
        stream.read_buf(&mut input).await?;
    }
    let body = serde_json::from_slice(&input[head_end..]).unwrap_or_default();
    let _open = Open::new(&model);
    let (reply, _engine) = model
        .answer(Seen {
            path,
            headers,
            body,
        })
        .await;
    if reply.status == 0 {
        return Ok(());
    }
    let mut head = format!("HTTP/1.0 {} X\r\n", reply.status);
    for (name, value) in &reply.headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    let (mut input, mut output) = stream.split();
    let send = async {
        sleep(Duration::from_millis(reply.delay_ms)).await;
        output.write_all(format!("{head}\r\n").as_bytes()).await?;
        for step in reply.steps {
            match step {
                Step::Send(bytes) => output.write_all(&bytes).await?,
                Step::Wait(ms) => sleep(Duration::from_millis(ms)).await,
                Step::Hang => std::future::pending().await,
            }
        }
        Ok(())
    };
    // The client sends nothing more, so a readable socket means that it left.
    let mut byte = [0];
    tokio::select! {
        result = send => result,
        _ = input.read(&mut byte) => Ok(()),
    }
}

/// A closed answer without a byte.
pub fn hang_up() -> Reply {
    Reply {
        delay_ms: 0,
        status: 0,
        headers: vec![],
        steps: vec![],
    }
}

pub fn descriptor(kind: Kind, url: &str) -> ModelDescriptor {
    ModelDescriptor {
        id: "m".to_owned(),
        backend_model: "org/m".to_owned(),
        backend: match kind {
            Kind::Mlx => BackendKind::MlxLm,
            Kind::Llama => BackendKind::LlamaCpp,
            Kind::Vllm | Kind::Sglang => BackendKind::Vllm,
            Kind::Ollama => BackendKind::Ollama,
            Kind::Muse => BackendKind::MuseInference,
        },
        endpoint: Some(url.to_owned()),
        weights_hash: None,
        parameters_millions: 8000,
        context_tokens: 32_768,
        footprint: MemoryFootprint {
            weights_bytes: 1 << 30,
            kv_full_bytes_per_token: 144 * 1024,
            kv_window_bytes_per_token: 0,
            window_tokens: 0,
            fixed_bytes_per_slot: 0,
        },
        capabilities: BackendCapabilities {
            batching: true,
            kv_4bit: false,
            prefix_cache: false,
            lora_hot_swap: false,
            token_logprobs: false,
            constrained_json: false,
            seed: SeedSupport::Unsupported,
        },
        price: TokenPrice {
            prompt: MicroUsd(0),
            completion: MicroUsd(0),
        },
        license: "Apache-2.0".to_owned(),
        outputs_may_train: true,
    }
}

pub fn options(max_slots: u32) -> ConnectOptions {
    ConnectOptions {
        egress: EgressClass::None,
        api_key: None,
        max_slots,
        redactor: Arc::new(ByteRedactor),
    }
}

/// Short waits. The limits are still far above what a loaded machine needs for the happy path.
pub fn config() -> RouterConfig {
    let mut config = RouterConfig::default();
    config.retry.base = Duration::from_millis(2);
    config.retry.cap = Duration::from_millis(10);
    config.timeouts.usage = Duration::from_millis(200);
    config
}

pub async fn router(model: &Arc<Model>, url: &str, slots: u32, config: RouterConfig) -> Router {
    let router = Router::connect(descriptor(model.kind, url), options(slots), config);
    let router = router.await.unwrap();
    model.take_chats();
    router
}

/// A `llama-server` on a raw socket, connected.
pub async fn llama(slots: u32, config: RouterConfig) -> (Arc<Model>, Router) {
    let model = Arc::new(Model::with(Kind::Llama, slots));
    let url = serve_raw(model.clone()).await;
    let router = router(&model, &url, slots, config).await;
    (model, router)
}

pub fn step(n: u32) -> StepId {
    StepId::derive(&[b"test", &n.to_le_bytes()])
}

pub fn request(n: u32) -> CompletionRequest {
    CompletionRequest {
        schema_version: 1,
        step_id: step(n),
        model: "m".to_owned(),
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: Redacted::literal("How many orders were late?"),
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
        deadline_ms: 20_000,
        hint: None,
        guard: Default::default(),
    }
}

pub type Item = Result<CompletionChunk, InferenceError>;

#[derive(Debug, Default)]
pub struct Collected {
    pub text: String,
    pub tokens: Vec<u32>,
    pub calls: Vec<(String, String, String)>,
    pub end: Option<(FinishReason, TokenUsage)>,
}

/// Reads to the end and checks the stream contract: exactly one `Finished`, as the last item.
pub async fn collect(mut stream: CompletionStream) -> Result<Collected, InferenceError> {
    let mut all = Collected::default();
    while let Some(item) = stream.next().await {
        assert!(all.end.is_none(), "a chunk after `Finished`");
        match item? {
            CompletionChunk::Text { delta } => all.text.push_str(delta.get()),
            CompletionChunk::Tokens { trace } => all.tokens.extend(trace.tokens()),
            CompletionChunk::ToolCall {
                id,
                name,
                arguments_json,
            } => all.calls.push((id, name, arguments_json.into_inner())),
            CompletionChunk::Finished { reason, usage } => all.end = Some((reason, usage)),
        }
    }
    assert!(all.end.is_some(), "no `Finished`");
    Ok(all)
}

pub async fn run(
    router: &dyn InferenceBackend,
    request: CompletionRequest,
) -> Result<Collected, InferenceError> {
    collect(router.complete(request).await?).await
}

/// Polls instead of sleeping for a guess.
pub async fn eventually(what: &str, check: impl Fn() -> bool) {
    for _ in 0..1000 {
        if check() {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!("never happened: {what}");
}
