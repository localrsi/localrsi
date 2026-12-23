//! Model backends from the command line: presets, keys, the dollar cap and hybrid routing.

use std::sync::Arc;

use async_trait::async_trait;
use futures_util::StreamExt;
use localrsi_inference::{
    ApiKey, ConnectOptions, CostPolicy, DollarBudgetGovernor, HybridPolicy, HybridRouter,
    ProviderConfig, ProviderPreset, Router, RouterConfig, Work,
};
use localrsi_swarm::Route;
use localrsi_types::{
    error::InferenceError,
    hardware::{HardwareProfile, TierPlan},
    id::ContentHash,
    inference::{
        BackendCapabilities, BackendKind, CompletionChunk, CompletionRequest, CompletionStream,
        EgressClass, InferenceBackend, LoraAdapterRef, MemoryFootprint, ModelDescriptor,
        SeedSupport, TokenPrice,
    },
    num::MicroUsd,
    redact::{Redacted, Redactor},
};
use serde::{Deserialize, Serialize};

use crate::{
    app::App,
    cli::{BackendArgs, Exit, ProviderArg},
    exit::refuse,
};

/// Context of a model whose server does not say.
const DEFAULT_CONTEXT: u32 = 32_768;
const MAX_LANES: u32 = 128;

/// The part of [`BackendArgs`] that a resumed or replayed run needs again. Holds the name of the
/// key's variable, never the key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendChoice {
    pub provider: String,
    pub endpoint: Option<String>,
    pub api_key_env: Option<String>,
    pub max_dollars: Option<f64>,
    pub hybrid_frontier: Option<String>,
    pub model: Option<String>,
}

impl BackendChoice {
    pub fn new(args: &BackendArgs, model: Option<&str>) -> Self {
        Self {
            provider: provider_name(args.provider).to_owned(),
            endpoint: args.endpoint.clone(),
            api_key_env: args.api_key_env.clone(),
            max_dollars: args.max_dollars,
            hybrid_frontier: args.hybrid_frontier.clone(),
            model: model.map(str::to_owned),
        }
    }

    pub fn args(&self) -> anyhow::Result<BackendArgs> {
        let provider = match self.provider.as_str() {
            "local" => ProviderArg::Local,
            "openrouter" => ProviderArg::Openrouter,
            "sarvam" => ProviderArg::Sarvam,
            "openai" => ProviderArg::Openai,
            "together" => ProviderArg::Together,
            "fireworks" => ProviderArg::Fireworks,
            "custom" => ProviderArg::Custom,
            other => anyhow::bail!("the run names an unknown provider `{other}`"),
        };
        Ok(BackendArgs {
            provider,
            endpoint: self.endpoint.clone(),
            api_key_env: self.api_key_env.clone(),
            max_dollars: self.max_dollars,
            hybrid_frontier: self.hybrid_frontier.clone(),
        })
    }
}

pub const fn provider_name(provider: ProviderArg) -> &'static str {
    match provider {
        ProviderArg::Local => "local",
        ProviderArg::Openrouter => "openrouter",
        ProviderArg::Sarvam => "sarvam",
        ProviderArg::Openai => "openai",
        ProviderArg::Together => "together",
        ProviderArg::Fireworks => "fireworks",
        ProviderArg::Custom => "custom",
    }
}

pub const fn preset(provider: ProviderArg) -> ProviderPreset {
    match provider {
        ProviderArg::Local => ProviderPreset::Local,
        ProviderArg::Openrouter => ProviderPreset::OpenRouter,
        ProviderArg::Sarvam => ProviderPreset::Sarvam,
        ProviderArg::Openai => ProviderPreset::OpenAi,
        ProviderArg::Together => ProviderPreset::Together,
        ProviderArg::Fireworks => ProviderPreset::Fireworks,
        ProviderArg::Custom => ProviderPreset::Custom,
    }
}

/// FR-038, before anything is resolved or read: a cloud preset always sends redacted
/// transcripts off this machine, so it needs that consent. `--endpoint` cannot change that.
pub fn check_egress(app: &App, args: &BackendArgs) -> anyhow::Result<()> {
    let preset = preset(args.provider);
    if preset.is_cloud() && app.egress < EgressClass::Transcripts {
        return Err(refuse(
            Exit::Policy,
            format!(
                "`--provider {}` sends redacted model input and output off this machine; \
                 add `--allow-egress transcripts` to allow it",
                provider_name(args.provider)
            ),
        ));
    }
    Ok(())
}

/// ARC-40: a priced model runs only under a cap.
pub fn max_spend(args: &BackendArgs) -> anyhow::Result<Option<MicroUsd>> {
    let Some(dollars) = args.max_dollars else {
        return Ok(None);
    };
    let micro = (dollars * 1e6).floor();
    if !(micro.is_finite() && micro >= 1.0 && micro <= u64::MAX as f64) {
        return Err(refuse(Exit::Usage, "--max-dollars is out of range"));
    }
    Ok(Some(MicroUsd(micro as u64)))
}

pub struct Backends {
    pub routes: Vec<Route>,
    pub primary: Arc<dyn InferenceBackend>,
}

/// Connects the model of a run. `model` is a catalog key, or the provider's model name.
pub async fn connect(
    app: &App,
    args: &BackendArgs,
    model: Option<&str>,
    hardware: Option<&HardwareProfile>,
    plan: Option<&TierPlan>,
) -> anyhow::Result<Backends> {
    connect_base(app, args, model, hardware, plan, None).await
}

/// [`connect`] for training. `weights` is the hash of the base weights on this machine
/// ([`crate::weights`]): no catalog or provider can supply it, and with it the router refuses
/// adapters of another base (`11e`, M-4).
pub async fn connect_base(
    app: &App,
    args: &BackendArgs,
    model: Option<&str>,
    hardware: Option<&HardwareProfile>,
    plan: Option<&TierPlan>,
    weights: Option<ContentHash>,
) -> anyhow::Result<Backends> {
    check_egress(app, args)?;
    let governor = DollarBudgetGovernor::new(args.max_dollars)
        .map_err(|_| refuse(Exit::Usage, "--max-dollars is not a valid amount"))?;
    let slots = plan.map_or(16, |plan| plan.slots).clamp(1, MAX_LANES);
    let name = model
        .map(str::to_owned)
        .or_else(|| plan.and_then(|plan| plan.swarm_model.clone()));
    let Some(name) = name else {
        return Err(refuse(
            Exit::NoBackend,
            "no model fits this machine and none was named: pass `--model`",
        ));
    };
    let cheap = one(app, args, &name, hardware, slots, &governor, weights).await?;
    let mut priced = is_priced(cheap.descriptor());
    let routes = match &args.hybrid_frontier {
        None => vec![route(&cheap, slots, 1_000, true)],
        Some(frontier) => {
            let frontier = one(app, args, frontier, hardware, slots, &governor, None).await?;
            priced |= is_priced(frontier.descriptor());
            let hybrid = HybridRouter::new(
                cheap.clone(),
                frontier,
                governor.clone(),
                HybridPolicy::default(),
            );
            let half = (slots / 2).max(1);
            vec![
                // Scouts on the cheap model; Skeptics and crossovers go to the frontier.
                route(&hybrid.lane(Work::scout(0)), half, 1_000, false),
                route(&hybrid.lane(Work::skeptic()), half, 4_000, true),
            ]
        }
    };
    if priced && args.max_dollars.is_none() {
        return Err(refuse(
            Exit::Usage,
            "this model is priced: a run needs `--max-dollars` (ARC-40)",
        ));
    }
    // Every priced backend holds a clone of `governor`, so the cap lives as long as the routes.
    Ok(Backends {
        routes,
        primary: cheap,
    })
}

fn route(backend: &Arc<dyn InferenceBackend>, slots: u32, cost: u32, falsify: bool) -> Route {
    Route {
        backend: backend.clone(),
        adapter: None,
        max_lanes: backend.slots().clamp(1, slots.max(1)),
        cost_milli: cost,
        falsify,
    }
}

fn is_priced(model: &ModelDescriptor) -> bool {
    model.price.prompt.0 > 0 || model.price.completion.0 > 0
}

async fn one(
    app: &App,
    args: &BackendArgs,
    name: &str,
    hardware: Option<&HardwareProfile>,
    slots: u32,
    governor: &Arc<DollarBudgetGovernor>,
    weights: Option<ContentHash>,
) -> anyhow::Result<Arc<dyn InferenceBackend>> {
    let preset = preset(args.provider);
    let mut descriptor = descriptor(args, preset, name, hardware)?;
    descriptor.weights_hash = weights.or(descriptor.weights_hash);
    let key_name = args
        .api_key_env
        .clone()
        .or_else(|| preset.api_key_env().map(str::to_owned));
    let api_key = match &key_name {
        Some(variable) => match std::env::var(variable) {
            Ok(value) if !value.trim().is_empty() => Some(ApiKey::new(value.trim().to_owned())),
            _ if preset.is_cloud() => {
                return Err(refuse(
                    Exit::NoBackend,
                    format!(
                        "`--provider {}` needs a key in ${variable}",
                        preset_name(preset)
                    ),
                ));
            }
            _ => None,
        },
        None => None,
    };
    let config = RouterConfig {
        seed: app.seed,
        project_dir: app.project.clone(),
        provider: Some(ProviderConfig::new(preset)),
        cost: CostPolicy {
            governor: governor.clone(),
            pricing: None,
            tier: None,
        },
        shutdown: app.cancel.child_token(),
        ..RouterConfig::default()
    };
    let options = ConnectOptions {
        egress: app.egress,
        api_key,
        max_slots: slots,
        redactor: app.redactor.clone(),
    };
    let router = Router::connect(descriptor, options, config).await?;
    Ok(Arc::new(router))
}

const fn preset_name(preset: ProviderPreset) -> &'static str {
    match preset {
        ProviderPreset::Local => "local",
        ProviderPreset::OpenRouter => "openrouter",
        ProviderPreset::Sarvam => "sarvam",
        ProviderPreset::OpenAi => "openai",
        ProviderPreset::Together => "together",
        ProviderPreset::Fireworks => "fireworks",
        ProviderPreset::Custom => "custom",
    }
}

fn descriptor(
    args: &BackendArgs,
    preset: ProviderPreset,
    name: &str,
    hardware: Option<&HardwareProfile>,
) -> anyhow::Result<ModelDescriptor> {
    if preset.is_cloud() {
        return Ok(preset.descriptor(name, name, DEFAULT_CONTEXT));
    }
    let endpoint = args
        .endpoint
        .clone()
        .or_else(|| hardware?.backends.iter().find_map(|b| b.endpoint.clone()));
    let Some(endpoint) = endpoint else {
        return Err(refuse(
            Exit::NoBackend,
            "no inference server was found on this machine: start one (see `localrsi probe`) \
             or pass `--endpoint`",
        ));
    };
    let known = localrsi_probe::catalog()
        .into_iter()
        .find(|model| model.id == name);
    let mut model = known.unwrap_or_else(|| generic(name));
    model.endpoint = Some(endpoint);
    if preset == ProviderPreset::Custom {
        model.backend = BackendKind::RemoteApi;
    }
    Ok(model)
}

/// A model that the catalog does not know. The capability test fills in what it can measure.
pub fn generic(name: &str) -> ModelDescriptor {
    ModelDescriptor {
        id: name.to_owned(),
        backend_model: name.to_owned(),
        backend: BackendKind::LlamaCpp,
        endpoint: None,
        weights_hash: None,
        parameters_millions: 0,
        context_tokens: DEFAULT_CONTEXT,
        footprint: MemoryFootprint {
            weights_bytes: 0,
            kv_full_bytes_per_token: 0,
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
        price: TokenPrice::default(),
        license: "NOASSERTION".to_owned(),
        outputs_may_train: false,
    }
}

/// A recorded run served under the descriptor of the model that recorded it, so every input hash
/// and step ID is the one of the original run (CP-20, FR-096). It makes no network call.
pub struct Recorded {
    descriptor: ModelDescriptor,
    inner: Arc<dyn InferenceBackend>,
    redactor: Arc<dyn Redactor>,
}

impl Recorded {
    pub fn new(
        descriptor: ModelDescriptor,
        inner: Arc<dyn InferenceBackend>,
        redactor: Arc<dyn Redactor>,
    ) -> Self {
        Self {
            descriptor,
            inner,
            redactor,
        }
    }
}

/// The swarm stores a turn's answer as its assistant message, and `transcripts.jsonl` carries that
/// message as `output` (`08`, section 2.6). The model said only `text`.
#[derive(Deserialize)]
struct Spoken {
    role: String,
    text: String,
}

/// The recorded text was redacted when it was stored, so redacting it again changes nothing.
fn spoken(redactor: &dyn Redactor, delta: Redacted<String>) -> Redacted<String> {
    match serde_json::from_str::<Spoken>(delta.get()) {
        Ok(Spoken { role, text }) if role == "assistant" => Redacted::text(redactor, &text),
        _ => delta,
    }
}

#[async_trait]
impl InferenceBackend for Recorded {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        self.inner.slots()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        self.inner.health().await
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let redactor = self.redactor.clone();
        let stream = self.inner.complete(request).await?;
        Ok(Box::pin(stream.map(move |chunk| match chunk {
            Ok(CompletionChunk::Text { delta }) => Ok(CompletionChunk::Text {
                delta: spoken(&*redactor, delta),
            }),
            other => other,
        })))
    }

    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        self.inner.load_adapter(adapter).await
    }

    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError> {
        self.inner.unload_adapter(adapter).await
    }
}
