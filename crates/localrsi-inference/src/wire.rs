//! JSON of `/v1/chat/completions`, and how the servers differ in it.
//!
//! | Server | Differences that matter here |
//! | :--- | :--- |
//! | `mlx_lm.server` | `adapters` names a directory. `seed` ends batching. Log-probabilities only without `stream`. No `response_format` |
//! | `llama-server` | `cache_prompt`, `id_slot`, `lora`. Log-probability entries have an `id` |
//! | vLLM | An adapter is a model name. `return_tokens_as_token_ids` |
//! | SGLang | An adapter is `base:name` |
//! | Ollama | Cached tokens and adapters are not controlled by the request |

use localrsi_types::{
    error::InferenceError,
    inference::{BackendCapabilities, BackendKind, ChatRole, CompletionRequest, SeedSupport},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{adapter::Handle, affinity::role_name, budget::NanoUsd, providers::Provider};

/// The server program behind an endpoint, found by asking it. [`BackendKind`] has no entry for
/// SGLang; its descriptor says `Vllm`, whose rules it shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    MlxLm,
    LlamaCpp,
    MuseInference,
    Vllm,
    Sglang,
    Ollama,
    /// Remote APIs and servers that name nothing. Gets standard fields only.
    Generic,
}

impl Dialect {
    #[must_use]
    pub const fn assumed(kind: BackendKind) -> Self {
        match kind {
            BackendKind::MlxLm => Self::MlxLm,
            BackendKind::LlamaCpp => Self::LlamaCpp,
            BackendKind::MuseInference => Self::MuseInference,
            BackendKind::Vllm => Self::Vllm,
            BackendKind::Ollama => Self::Ollama,
            _ => Self::Generic,
        }
    }

    #[must_use]
    pub const fn kind(self) -> Option<BackendKind> {
        match self {
            Self::MlxLm => Some(BackendKind::MlxLm),
            Self::LlamaCpp => Some(BackendKind::LlamaCpp),
            Self::MuseInference => Some(BackendKind::MuseInference),
            Self::Vllm | Self::Sglang => Some(BackendKind::Vllm),
            Self::Ollama => Some(BackendKind::Ollama),
            Self::Generic => None,
        }
    }
}

/// What the request body depends on besides the request.
pub(crate) struct Target<'a> {
    pub dialect: Dialect,
    pub model: &'a str,
    pub capabilities: BackendCapabilities,
    pub stream: bool,
    pub slot: Option<u32>,
    pub adapter: Option<&'a Handle>,
    /// Adapters that `llama-server` has loaded. It applies them unless told not to.
    pub llama_adapters: &'a [u32],
    pub provider: &'a Provider,
}

#[derive(Serialize)]
struct Body<'a> {
    model: String,
    messages: Vec<Message<'a>>,
    temperature: f64,
    top_p: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<Value>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    stop: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    return_tokens_as_token_ids: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    id_slot: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    lora: Vec<LoraScale>,
    #[serde(skip_serializing_if = "Option::is_none")]
    adapters: Option<&'a str>,
    /// OpenRouter.
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<&'a Value>,
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
}

#[derive(Serialize)]
struct LoraScale {
    id: u32,
    scale: f32,
}

pub(crate) fn chat_body(
    request: &CompletionRequest,
    target: &Target<'_>,
) -> Result<Vec<u8>, InferenceError> {
    let unsupported = |what: &str| InferenceError::Unsupported {
        capability: what.to_owned(),
    };
    // Without constrained decoding the caller parses the text (FR-034).
    let response_format = match &request.json_schema {
        Some(text) if target.capabilities.constrained_json => {
            let schema: Value = serde_json::from_str(text)
                .map_err(|_| unsupported("a `json_schema` that is not JSON"))?;
            Some(json!({
                "type": "json_schema",
                "json_schema": { "name": "action", "strict": true, "schema": schema },
            }))
        }
        _ => None,
    };
    let llama = target.dialect == Dialect::LlamaCpp;
    let logprobs = request.token_logprobs;
    let model = match target.adapter {
        Some(Handle::ModelName(name)) => name.clone(),
        Some(Handle::Suffix(name)) => format!("{}:{name}", target.model),
        _ => target.model.to_owned(),
    };
    let active = match target.adapter {
        Some(Handle::LlamaId(id)) => Some(*id),
        _ => None,
    };
    let (limit, renamed) = (
        request.sampling.max_tokens,
        target.provider.max_completion_tokens,
    );
    let body = Body {
        model,
        messages: request
            .messages
            .iter()
            .map(|message| Message {
                role: role_name(message.role),
                content: message.content.get(),
                tool_call_id: message
                    .tool_call_id
                    .as_deref()
                    .filter(|_| message.role == ChatRole::Tool),
            })
            .collect(),
        temperature: request.sampling.temperature.get(),
        top_p: request.sampling.top_p.get(),
        max_tokens: (!renamed).then_some(limit),
        max_completion_tokens: renamed.then_some(limit),
        stream: target.stream,
        stream_options: target.stream.then(|| json!({ "include_usage": true })),
        stop: &request.sampling.stop,
        seed: request
            .sampling
            .seed
            .filter(|_| target.capabilities.seed == SeedSupport::Supported),
        response_format,
        logprobs: logprobs.then_some(true),
        // `llama-server` takes 20 when this is missing, and sends nothing for 0.
        top_logprobs: (logprobs && llama).then_some(1),
        return_tokens_as_token_ids: (logprobs && target.dialect == Dialect::Vllm).then_some(true),
        cache_prompt: llama.then_some(true),
        id_slot: target.slot.filter(|_| llama),
        lora: target
            .llama_adapters
            .iter()
            .map(|&id| LoraScale {
                id,
                scale: if active == Some(id) { 1.0 } else { 0.0 },
            })
            .collect(),
        adapters: match target.adapter {
            Some(Handle::Directory(path)) => Some(path),
            _ => None,
        },
        provider: target.provider.routing.as_ref(),
    };
    serde_json::to_vec(&body).map_err(|_| unsupported("this request"))
}

/// One stream event, or a whole response. Every field may be missing or `null`.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Frame {
    pub choices: Option<Vec<Choice>>,
    pub usage: Option<Usage>,
    pub timings: Option<Timings>,
    pub error: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Choice {
    pub index: Option<u32>,
    delta: Option<Delta>,
    /// In place of `delta` when the response is not a stream.
    message: Option<Delta>,
    pub finish_reason: Option<String>,
    pub logprobs: Option<Logprobs>,
}

impl Choice {
    pub fn take_delta(&mut self) -> Delta {
        self.delta
            .take()
            .or_else(|| self.message.take())
            .unwrap_or_default()
    }
}

/// Reasoning has two names, and some servers send both. An alias would reject that as a
/// duplicate field.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Delta {
    pub content: Option<String>,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    pub tool_calls: Option<Vec<ToolDelta>>,
}

impl Delta {
    pub fn take_reasoning(&mut self) -> Option<String> {
        [self.reasoning_content.take(), self.reasoning.take()]
            .into_iter()
            .flatten()
            .find(|text| !text.is_empty())
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct ToolDelta {
    pub index: Option<u32>,
    pub id: Option<String>,
    pub function: Option<FunctionDelta>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct FunctionDelta {
    pub name: Option<String>,
    /// A string by the standard. Some servers send the object.
    pub arguments: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Logprobs {
    pub content: Option<Vec<TokenLogprob>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct TokenLogprob {
    id: Option<u32>,
    token: Option<String>,
    pub logprob: Option<f64>,
}

impl TokenLogprob {
    /// `id`, or `token_id:<n>` from vLLM.
    pub fn token_id(&self) -> Option<u32> {
        let text = || self.token.as_ref()?.strip_prefix("token_id:")?.parse().ok();
        self.id.or_else(text)
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    prompt_tokens_details: Option<PromptDetails>,
    /// DeepSeek.
    prompt_cache_hit_tokens: Option<u64>,
    /// OpenRouter: US dollars taken from the account. `Value`, because a strange cost must not
    /// lose the token counts.
    cost: Option<Value>,
    /// The upstream provider bills the user's own key, on top of `cost`.
    is_byok: Option<bool>,
    cost_details: Option<CostDetails>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct CostDetails {
    upstream_inference_cost: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PromptDetails {
    cached_tokens: Option<u64>,
}

impl Usage {
    pub fn cached_tokens(&self) -> Option<u64> {
        let details = self.prompt_tokens_details.as_ref();
        details
            .and_then(|details| details.cached_tokens)
            .or(self.prompt_cache_hit_tokens)
    }

    /// `None` also for a negative or non-finite cost: then the price list decides.
    pub fn cost(&self) -> Option<NanoUsd> {
        let dollars = |value: &Value| NanoUsd::from_usd(value.as_f64()?);
        let cost = dollars(self.cost.as_ref()?)?;
        if self.is_byok != Some(true) {
            return Some(cost);
        }
        let upstream = self.cost_details.as_ref()?.upstream_inference_cost.as_ref();
        Some(cost.saturating_add(dollars(upstream?)?))
    }
}

/// `llama-server`.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Timings {
    pub cache_n: Option<u64>,
}

#[cfg(test)]
pub(crate) mod tests {
    use localrsi_types::{
        id::StepId,
        inference::{ChatMessage, SamplingParams},
        num::FiniteF64,
        redact::Redacted,
    };

    use super::*;

    pub fn request() -> CompletionRequest {
        CompletionRequest {
            schema_version: 1,
            step_id: StepId::derive(&[b"wire"]),
            model: "m".to_owned(),
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: Redacted::literal("hi"),
                tool_call_id: None,
            }],
            sampling: SamplingParams {
                temperature: FiniteF64::ZERO,
                top_p: FiniteF64::new(1.0).unwrap(),
                max_tokens: 9,
                stop: vec![],
                seed: Some(5),
            },
            json_schema: Some(r#"{"type":"object"}"#.to_owned()),
            token_logprobs: true,
            adapter: None,
            deadline_ms: 1000,
            hint: None,
            guard: Default::default(),
        }
    }

    fn body(dialect: Dialect, all: bool, adapter: Option<&Handle>) -> Value {
        let target = Target {
            dialect,
            model: "base",
            capabilities: BackendCapabilities {
                batching: all,
                kv_4bit: all,
                prefix_cache: all,
                lora_hot_swap: all,
                token_logprobs: all,
                constrained_json: all,
                seed: if all {
                    SeedSupport::Supported
                } else {
                    SeedSupport::DisablesBatching
                },
            },
            stream: true,
            slot: Some(3),
            adapter,
            llama_adapters: if dialect == Dialect::LlamaCpp {
                &[0, 1]
            } else {
                &[]
            },
            provider: &Provider::default(),
        };
        serde_json::from_slice(&chat_body(&request(), &target).unwrap()).unwrap()
    }

    #[test]
    fn llama_cpp_gets_cache_slot_and_explicit_adapter_scales() {
        let base = body(Dialect::LlamaCpp, true, None);
        assert_eq!(base["cache_prompt"], true);
        assert_eq!(base["id_slot"], 3);
        assert_eq!(base["top_logprobs"], 1);
        assert_eq!(base["seed"], 5);
        assert_eq!(
            base["response_format"]["json_schema"]["schema"]["type"],
            "object"
        );
        // The base model must not run with an adapter that the server applies by default.
        assert_eq!(
            base["lora"],
            json!([{"id":0,"scale":0.0},{"id":1,"scale":0.0}])
        );
        let tuned = body(Dialect::LlamaCpp, true, Some(&Handle::LlamaId(1)));
        assert_eq!(
            tuned["lora"],
            json!([{"id":0,"scale":0.0},{"id":1,"scale":1.0}])
        );
    }

    #[test]
    fn fr_036_unmeasured_features_and_foreign_fields_are_not_sent() {
        for dialect in [
            Dialect::MlxLm,
            Dialect::Vllm,
            Dialect::Sglang,
            Dialect::Ollama,
            Dialect::MuseInference,
            Dialect::Generic,
        ] {
            let body = body(dialect, false, None);
            for field in [
                "seed",
                "response_format",
                "id_slot",
                "cache_prompt",
                "lora",
                "adapters",
            ] {
                assert!(body.get(field).is_none(), "{dialect:?} {field}");
            }
            assert_eq!(body["stream_options"]["include_usage"], true);
        }
    }

    #[test]
    fn each_server_names_adapters_its_own_way() {
        let name = || "localrsi-a".to_owned();
        let vllm = body(Dialect::Vllm, true, Some(&Handle::ModelName(name())));
        assert_eq!(vllm["model"], "localrsi-a");
        assert_eq!(vllm["return_tokens_as_token_ids"], true);
        let sglang = body(Dialect::Sglang, true, Some(&Handle::Suffix(name())));
        assert_eq!(sglang["model"], "base:localrsi-a");
        let mlx = body(
            Dialect::MlxLm,
            true,
            Some(&Handle::Directory("/a/b".to_owned())),
        );
        assert_eq!(
            (&mlx["model"], &mlx["adapters"]),
            (&json!("base"), &json!("/a/b"))
        );
    }

    #[test]
    fn a_schema_that_is_not_json_is_an_error() {
        let mut request = request();
        request.json_schema = Some("{".to_owned());
        let mut capabilities = crate::fake::capabilities();
        capabilities.constrained_json = true;
        let target = Target {
            dialect: Dialect::Generic,
            model: "base",
            capabilities,
            stream: true,
            slot: None,
            adapter: None,
            llama_adapters: &[],
            provider: &Provider::default(),
        };
        assert!(chat_body(&request, &target).is_err());
    }

    #[test]
    fn a_reported_cost_is_taken_only_if_it_makes_sense() {
        for (usage, nano) in [
            (r#"{"cost":0.00014}"#, Some(140_000)),
            (r#"{"cost":0}"#, Some(0)),
            // Not on the user's own key: the detail repeats what is in `cost`.
            (
                r#"{"cost":0.5,"is_byok":false,"cost_details":{"upstream_inference_cost":0.5}}"#,
                Some(500_000_000),
            ),
            (
                r#"{"cost":0.95,"is_byok":true,"cost_details":{"upstream_inference_cost":19}}"#,
                Some(19_950_000_000),
            ),
            (r#"{"cost":0.95,"is_byok":true}"#, None),
            (r#"{"cost":-1}"#, None),
            (r#"{"cost":"free"}"#, None),
            (r#"{"cost":null}"#, None),
            ("{}", None),
        ] {
            let parsed: Usage = serde_json::from_str(usage).unwrap();
            assert_eq!(parsed.cost(), nano.map(NanoUsd), "{usage}");
        }
    }
}
