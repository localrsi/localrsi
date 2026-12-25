//! The startup test (FR-036): which server is this, and what can it really do?
//!
//! Every capability is measured with a request, never read off the server's name. A name can only
//! take a capability away, where the source of a server shows that it has a cost.
//!
//! A completion of a model that costs something, or that runs on a machine of somebody else, is
//! money before any budget and any journal exists (ARC-41c; `11f`, H-4a). Such a model is only asked
//! what a server answers for free, and what would need a completion stays off.

use std::{collections::VecDeque, time::Duration};

use localrsi_types::{
    id::StepId,
    inference::{
        BackendCapabilities, BackendKind, ChatMessage, ChatRole, CompletionChunk,
        CompletionRequest, ModelDescriptor, SamplingParams, SeedSupport,
    },
    num::FiniteF64,
    redact::Redacted,
};
use serde_json::{Value, json};
use tokio::time::{Instant, timeout};

use crate::{
    assemble::{Assembler, Progress},
    config::{KvCacheType, LoopPolicy, RouterConfig},
    connection::Connection,
    failure::{Failure, saturate},
    sse,
    wire::{Dialect, Target, chat_body},
};

/// Tokens per test request. Enough to see two streams overlap.
const SHORT: u32 = 24;
const ANSWER_MAX: usize = 1024 * 1024;
const SCHEMA: &str = r#"{"type":"object","properties":{"probe_ok":{"type":"boolean"}},"required":["probe_ok"],"additionalProperties":false}"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Logprobs {
    None,
    Stream,
    /// Only in a response without `stream`, as `mlx_lm.server` does it.
    Whole,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LlamaAdapter {
    pub id: u32,
    pub path: String,
}

#[derive(Debug, Clone)]
pub(crate) struct Measured {
    pub dialect: Dialect,
    /// Name to send.
    pub model: String,
    pub capabilities: BackendCapabilities,
    pub logprobs: Logprobs,
    /// Slots for which the server has already allocated its cache.
    pub slots: Option<u32>,
    pub context_tokens: Option<u32>,
}

struct Answer {
    text: String,
    traced: bool,
    cached_tokens: u32,
    first: Instant,
    end: Instant,
}

struct Prober<'a> {
    connection: &'a Connection,
    dialect: Dialect,
    model: String,
}

/// `billable` is what the bills of this model go by ([`crate::budget::Billing::is_billable`]), and
/// with it no completion is sent.
pub(crate) async fn measure(
    connection: &Connection,
    model: &ModelDescriptor,
    config: &RouterConfig,
    billable: bool,
) -> Result<Measured, Failure> {
    let list = connection.get("/v1/models").await?;
    // Some APIs have no model list. A key that is refused here is refused everywhere.
    if !matches!(list.status, 200 | 404 | 405) {
        return Err(connection.refusal(&list));
    }
    let list = list.json();
    if model.backend == BackendKind::RemoteApi {
        let name = model.backend_model.clone();
        return Ok(untested(Dialect::Generic, name, None, None));
    }
    let dialect = identify(connection, &list, model.backend).await?;
    let name = served_model(&list, model, dialect)?;
    let props = match dialect {
        Dialect::LlamaCpp => connection.get("/props").await?.json(),
        _ => Value::Null,
    };
    let context = match dialect {
        Dialect::LlamaCpp => props.pointer("/default_generation_settings/n_ctx"),
        _ => entry(&list, &name).and_then(|entry| entry.get("max_model_len")),
    };
    let context_tokens = context
        .and_then(Value::as_u64)
        .map(saturate)
        .filter(|n| *n > 0);
    let slots = props
        .get("total_slots")
        .and_then(Value::as_u64)
        .map(saturate);

    if billable {
        return Ok(untested(dialect, name, slots, context_tokens));
    }

    let prober = Prober {
        connection,
        dialect,
        model: name,
    };
    let long = long_prompt();
    let load = config.timeouts.model_load;
    // This one must work. The others only decide about features.
    prober.ask(&request(&long, None), true, load).await?;
    let again = prober.ask(&request(&long, None), true, load).await?;
    let batching = slots != Some(1) && prober.overlap(None).await? == Some(true);
    let (constrained_json, logprobs) = (prober.json().await?, prober.logprobs().await?);
    let capabilities = BackendCapabilities {
        batching,
        kv_4bit: kv_4bit(dialect, quantized_cache(&props), config.kv_cache, &again),
        prefix_cache: again.cached_tokens > 0,
        lora_hot_swap: prober.lora().await?,
        token_logprobs: logprobs != Logprobs::None,
        constrained_json,
        seed: prober.seed(batching).await?,
    };
    Ok(Measured {
        dialect,
        model: prober.model,
        capabilities,
        logprobs,
        slots,
        context_tokens,
    })
}

/// What is known without a completion. Services that are paid for run requests concurrently, unless
/// their server says that it has one slot.
fn untested(
    dialect: Dialect,
    model: String,
    slots: Option<u32>,
    context_tokens: Option<u32>,
) -> Measured {
    Measured {
        dialect,
        model,
        capabilities: BackendCapabilities {
            batching: slots != Some(1),
            ..none()
        },
        logprobs: Logprobs::None,
        slots,
        context_tokens,
    }
}

const fn none() -> BackendCapabilities {
    BackendCapabilities {
        batching: false,
        kv_4bit: false,
        prefix_cache: false,
        lora_hot_swap: false,
        token_logprobs: false,
        constrained_json: false,
        seed: SeedSupport::Unsupported,
    }
}

fn models(list: &Value) -> impl Iterator<Item = &Value> {
    let data = list.get("data").and_then(Value::as_array);
    data.into_iter().flatten()
}

fn text<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key)?.as_str()
}

fn entry<'a>(list: &'a Value, name: &str) -> Option<&'a Value> {
    models(list).find(|model| text(model, "id") == Some(name))
}

/// Servers share ports, so the operator's guess is only the last resort.
async fn identify(
    connection: &Connection,
    list: &Value,
    assumed: BackendKind,
) -> Result<Dialect, Failure> {
    let first = models(list).next();
    match first.and_then(|model| text(model, "owned_by")) {
        Some("llamacpp") => return Ok(Dialect::LlamaCpp),
        Some("vllm") => return Ok(Dialect::Vllm),
        Some("sglang") => return Ok(Dialect::Sglang),
        _ => {}
    }
    let glimmer = |id: &str| id.to_ascii_lowercase().contains("glimmer");
    let has = |reply: &Value, keys: &[&str]| keys.iter().any(|key| reply.get(key).is_some());
    // Paths that only one of the servers has. vLLM is last: others may add `/version` one day.
    for (path, keys, dialect) in [
        ("/api/version", &["version"][..], Dialect::Ollama),
        (
            "/props",
            &["total_slots", "default_generation_settings"],
            Dialect::LlamaCpp,
        ),
        ("/server_info", &["version", "model_path"], Dialect::Sglang),
        (
            "/get_server_info",
            &["version", "model_path"],
            Dialect::Sglang,
        ),
        ("/version", &["version"], Dialect::Vllm),
    ] {
        if has(&connection.get(path).await?.json(), keys) {
            return Ok(dialect);
        }
    }
    let unowned = first.is_none_or(|model| text(model, "owned_by").is_none());
    Ok(match first.and_then(|model| text(model, "id")) {
        // Before `mlx-lm`, which can list the same model from the download cache.
        Some(id) if glimmer(id) && assumed != BackendKind::MlxLm => Dialect::MuseInference,
        _ if unowned && text(list, "object") == Some("list") => Dialect::MlxLm,
        _ => Dialect::assumed(assumed),
    })
}

/// The name the server uses for this model.
fn served_model(
    list: &Value,
    model: &ModelDescriptor,
    dialect: Dialect,
) -> Result<String, Failure> {
    for name in [&model.backend_model, &model.id] {
        if entry(list, name).is_some() {
            return Ok(name.clone());
        }
    }
    // Entries with a parent are adapters.
    let base = |entry: &&Value| text(entry, "parent").is_none();
    let mut bases = models(list)
        .filter(base)
        .filter_map(|model| text(model, "id"));
    match (bases.next(), bases.next(), dialect) {
        // It lists the download cache and loads what a request names.
        (_, _, Dialect::MlxLm) | (None, _, _) => Ok(model.backend_model.clone()),
        // Started for one model, whose name is a file or an alias.
        (Some(only), None, Dialect::LlamaCpp | Dialect::Vllm | Dialect::Sglang) => {
            Ok(only.to_owned())
        }
        _ => Err(Failure::Status {
            status: 404,
            message: Redacted::literal("the endpoint does not serve this model"),
            retry_after: None,
        }),
    }
}

/// `Some` when the server says what its cache holds. `llama-server` does not today.
fn quantized_cache(props: &Value) -> Option<bool> {
    let of = |key: &str| {
        let settings = props.get("default_generation_settings");
        text(props, key).or_else(|| text(settings?, key))
    };
    let four_bit = |kind: &str| kind.starts_with("q4") || kind.starts_with("iq4");
    Some(four_bit(of("cache_type_k")?) && four_bit(of("cache_type_v")?))
}

/// PRD section 3.3. True only if the server can do it without losing batching, says so or was
/// started so by the operator, and answered from a reused cache.
fn kv_4bit(
    dialect: Dialect,
    reported: Option<bool>,
    declared: KvCacheType,
    reused: &Answer,
) -> bool {
    let possible = matches!(
        dialect,
        Dialect::LlamaCpp | Dialect::MuseInference | Dialect::Ollama
    );
    possible && reported.unwrap_or(declared == KvCacheType::FourBit) && !reused.text.is_empty()
}

fn long_prompt() -> String {
    // About 400 tokens. Servers cache whole blocks of up to 64.
    let lines =
        (1..=40).map(|n| format!("Row {n}: region {} sold {} units.\n", n % 7, n * 37 % 101));
    let mut text: String = lines.collect();
    text.push_str("Name one region from the rows above.");
    text
}

fn request(prompt: &str, seed: Option<u64>) -> CompletionRequest {
    let user = ChatMessage {
        role: ChatRole::User,
        // Fixed text of this file.
        content: Redacted::text(&localrsi_redact::ByteRedactor, prompt),
        tool_call_id: None,
    };
    CompletionRequest {
        schema_version: 1,
        step_id: StepId::derive(&[b"capability-test"]),
        model: String::new(),
        messages: vec![user],
        sampling: SamplingParams {
            temperature: FiniteF64::ZERO,
            top_p: FiniteF64::new(1.0).unwrap_or(FiniteF64::ZERO),
            max_tokens: SHORT,
            stop: Vec::new(),
            seed,
        },
        json_schema: None,
        token_logprobs: false,
        adapter: None,
        deadline_ms: 0,
        hint: None,
        guard: Default::default(),
    }
}

/// A refusal means "cannot". A dead server is an error of the whole test.
fn refused(result: Result<Answer, Failure>) -> Result<Option<Answer>, Failure> {
    match result {
        Ok(answer) => Ok(Some(answer)),
        Err(Failure::Status { .. } | Failure::Protocol(_) | Failure::Context { .. }) => Ok(None),
        Err(failure) => Err(failure),
    }
}

impl Prober<'_> {
    async fn ask(
        &self,
        request: &CompletionRequest,
        stream: bool,
        limit: Duration,
    ) -> Result<Answer, Failure> {
        let target = Target {
            dialect: self.dialect,
            model: &self.model,
            // Send what is being tested.
            capabilities: BackendCapabilities {
                constrained_json: true,
                seed: SeedSupport::Supported,
                ..none()
            },
            stream,
            slot: None,
            adapter: None,
            llama_adapters: &[],
            provider: &self.connection.provider,
        };
        let body = chat_body(request, &target)
            .map_err(|_| Failure::Protocol("the test request is invalid".to_owned()))?;
        let answer = self.exchange(body, stream, request.token_logprobs);
        timeout(limit, answer)
            .await
            .unwrap_or(Err(Failure::Stalled {
                waiting_for: "answer to a test request",
                limit,
            }))
    }

    async fn exchange(&self, body: Vec<u8>, stream: bool, trace: bool) -> Result<Answer, Failure> {
        let scrubber = &self.connection.scrubber;
        let context = self.connection.context_tokens;
        let mut assembler =
            Assembler::new(scrubber, LoopPolicy::default(), trace, body.len(), context);
        let mut response = self.connection.chat(body.into(), Vec::new()).await?;
        let mut parser = sse::Parser::default();
        let (mut chunks, mut events) = (VecDeque::new(), VecDeque::new());
        let (mut whole, mut received) = (Vec::new(), 0);
        let mut first = None;
        let long = |_| Failure::Protocol("a stream line is too long".to_owned());
        'read: while let Some(bytes) = response.body.chunk().await? {
            received += bytes.len();
            if received > ANSWER_MAX {
                return Err(Failure::Protocol("the answer is too long".to_owned()));
            }
            if !stream {
                whole.extend_from_slice(&bytes);
                continue;
            }
            parser.push(&bytes, &mut events).map_err(long)?;
            while let Some(event) = events.pop_front() {
                match assembler.event(&event, scrubber, &mut chunks)? {
                    Progress::Token => {
                        first.get_or_insert_with(Instant::now);
                    }
                    Progress::Done | Progress::Loop => break 'read,
                    Progress::Quiet => {}
                }
            }
        }
        if stream {
            parser.finish(&mut events).map_err(long)?;
            for event in events {
                assembler.event(&event, scrubber, &mut chunks)?;
            }
        } else {
            assembler.whole(&whole, scrubber, &mut chunks)?;
        }
        let end = Instant::now();
        let conclusion = assembler.conclude(scrubber, &mut chunks)?;
        let mut answer = Answer {
            text: String::new(),
            traced: false,
            cached_tokens: conclusion.usage.cached_prompt_tokens,
            first: first.unwrap_or(end),
            end,
        };
        for chunk in chunks {
            match chunk {
                CompletionChunk::Text { delta } => answer.text.push_str(delta.get()),
                CompletionChunk::Tokens { .. } => answer.traced = true,
                CompletionChunk::ToolCall { .. } | CompletionChunk::Finished { .. } => {}
            }
        }
        Ok(answer)
    }

    /// Runs two requests at once. `Some(true)` when each had its first token before the other
    /// one ended, `None` when they were refused. A busy machine can hide an overlap but not
    /// invent one, so there is a second chance.
    async fn overlap(&self, seed: Option<u64>) -> Result<Option<bool>, Failure> {
        let limit = Duration::from_secs(60);
        for round in 0..2 {
            let ask = |name: &str| {
                let prompt =
                    format!("Test {round}{name}. Write the numbers from 1 to 40 in words.");
                request(&prompt, seed)
            };
            let (a, b) = (ask("a"), ask("b"));
            let (a, b) = tokio::join!(self.ask(&a, true, limit), self.ask(&b, true, limit));
            let (Some(a), Some(b)) = (refused(a)?, refused(b)?) else {
                return Ok(None);
            };
            if a.first < b.end && b.first < a.end {
                return Ok(Some(true));
            }
        }
        Ok(Some(false))
    }

    async fn seed(&self, batching: bool) -> Result<SeedSupport, Failure> {
        // `mlx_lm.server` batches only requests without a seed (its `server.py`). A measurement
        // that says otherwise would cost all throughput, so it is not asked.
        if self.dialect == Dialect::MlxLm {
            return Ok(SeedSupport::DisablesBatching);
        }
        if !batching {
            let seeded = request("Say hello.", Some(7));
            let answer = refused(self.ask(&seeded, true, Duration::from_secs(60)).await)?;
            return Ok(match answer {
                Some(_) => SeedSupport::Supported,
                None => SeedSupport::Unsupported,
            });
        }
        Ok(match self.overlap(Some(7)).await? {
            Some(true) => SeedSupport::Supported,
            Some(false) => SeedSupport::DisablesBatching,
            None => SeedSupport::Unsupported,
        })
    }

    /// The prompt asks for something else, so only a real constraint gives this object.
    async fn json(&self) -> Result<bool, Failure> {
        let mut request = request("Write one sentence about the sea.", None);
        request.json_schema = Some(SCHEMA.to_owned());
        let answer = refused(self.ask(&request, true, Duration::from_secs(60)).await)?;
        Ok(answer.is_some_and(|answer| {
            let value: Value = serde_json::from_str(answer.text.trim()).unwrap_or_default();
            value.get("probe_ok").is_some_and(Value::is_boolean)
        }))
    }

    async fn logprobs(&self) -> Result<Logprobs, Failure> {
        let mut request = request("Say hello.", None);
        request.token_logprobs = true;
        for (stream, found) in [(true, Logprobs::Stream), (false, Logprobs::Whole)] {
            let answer = refused(self.ask(&request, stream, Duration::from_secs(60)).await)?;
            if answer.is_some_and(|answer| answer.traced) {
                return Ok(found);
            }
        }
        Ok(Logprobs::None)
    }

    /// Asks each server in a way that changes nothing on it: a request it understands but must
    /// refuse. A server without the feature answers 404, or ignores the field.
    async fn lora(&self) -> Result<bool, Failure> {
        let understood = |status: u16| matches!(status, 400 | 422);
        Ok(match self.dialect {
            Dialect::LlamaCpp => !llama_adapters(self.connection).await?.is_empty(),
            Dialect::Vllm => {
                let reply = self
                    .connection
                    .post("/v1/load_lora_adapter", &json!({}))
                    .await?;
                understood(reply.status)
            }
            Dialect::Sglang => {
                let reply = self
                    .connection
                    .post("/load_lora_adapter", &json!({}))
                    .await?;
                understood(reply.status)
            }
            Dialect::MlxLm => {
                let body = json!({
                    "model": self.model,
                    "messages": [{ "role": "user", "content": "Hi" }],
                    "max_tokens": 1,
                    "adapters": 0,
                });
                let reply = self.connection.post("/v1/chat/completions", &body).await?;
                understood(reply.status)
            }
            Dialect::MuseInference | Dialect::Ollama | Dialect::Generic => false,
        })
    }
}

/// `llama-server` takes adapters only at start, with `--lora`.
pub(crate) async fn llama_adapters(connection: &Connection) -> Result<Vec<LlamaAdapter>, Failure> {
    let list = connection.get("/lora-adapters").await?.json();
    let adapters = list.as_array().into_iter().flatten();
    Ok(adapters
        .filter_map(|adapter| {
            Some(LlamaAdapter {
                id: u32::try_from(adapter.get("id")?.as_u64()?).ok()?,
                path: text(adapter, "path").unwrap_or_default().to_owned(),
            })
        })
        .collect())
}
