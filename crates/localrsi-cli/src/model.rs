//! Model backends from the command line: presets, keys, prices, the dollar cap and hybrid routing.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use async_trait::async_trait;
use futures_util::StreamExt;
use localrsi_inference::{
    ApiKey, AttemptJournal, ConnectOptions, CostPolicy, DollarBudgetGovernor, HybridPolicy,
    HybridRouter, ModelPricing, NanoUsd, ProviderConfig, ProviderPreset, Router, RouterConfig,
    Work, catalog_price, is_ollama_cloud_model,
};
use localrsi_redact::net::{AddressClass, classify};
use localrsi_swarm::{AttemptLedger, Route, SpendMeter};
use localrsi_types::{
    error::InferenceError,
    hardware::{HardwareProfile, TierPlan},
    id::{ContentHash, RunId, StepId},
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_in: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_out: Option<f64>,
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
            price_in: args.price_in,
            price_out: args.price_out,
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
            price_in: self.price_in,
            price_out: self.price_out,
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

/// Whether the endpoint is certainly on this machine. A name that only the resolver knows is not.
fn is_here(endpoint: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(endpoint) else {
        // Refused later, by the check that says what is wrong with it.
        return true;
    };
    let host = url.host_str().unwrap_or_default();
    let address = host.trim_matches(['[', ']']).parse();
    host == "localhost" || address.is_ok_and(|ip| classify(ip) == AddressClass::Loopback)
}

/// Whether `model` runs on a machine of somebody else, as far as the flags tell: a cloud preset, a
/// model that `ollama` runs on its own servers, or an endpoint that is not on this machine. The
/// one rule for every price, so that no two of them can disagree (`11f`, H-3).
fn is_remote_or_hosted(args: &BackendArgs, model: &str) -> bool {
    preset(args.provider).is_cloud()
        || is_ollama_cloud_model(model)
        || !args.endpoint.as_deref().is_none_or(is_here)
}

/// `--price-in` and `--price-out`, the price of `model`.
fn stated_price(args: &BackendArgs, model: &str) -> anyhow::Result<Option<ModelPricing>> {
    let (Some(prompt), Some(completion)) = (args.price_in, args.price_out) else {
        return Ok(None);
    };
    let pricing = ModelPricing::per_million(prompt, None, completion)
        .map_err(|_| refuse(Exit::Usage, "--price-in or --price-out is out of range"))?;
    if pricing.is_free() && is_remote_or_hosted(args, model) {
        return Err(refuse(
            Exit::Usage,
            "a price of 0 is accepted only for a model on this machine: not for a cloud provider, \
             a `:cloud` model of Ollama or an `--endpoint` that is not on loopback",
        ));
    }
    Ok(Some(pricing))
}

/// What `name` costs, or `None` if nobody knows, which is not a price of zero (`11`, H-3).
fn listed_price(args: &BackendArgs, name: &str) -> Option<ModelPricing> {
    match preset(args.provider) {
        ProviderPreset::Local if is_remote_or_hosted(args, name) => None,
        preset => catalog_price(preset, name).map(|(pricing, _)| pricing),
    }
}

/// ARC-40, before anything is opened or sent: each model has a known price, and one that is not
/// free runs only under a cap. Returns whether any model costs something.
pub fn check_spend(args: &BackendArgs, model: &str) -> anyhow::Result<bool> {
    let unknown = |name: &str, hint: &str| {
        refuse(
            Exit::Usage,
            format!("the price of `{name}` is not known, and unknown is not free: {hint} (ARC-40)"),
        )
    };
    let price = stated_price(args, model)?.or_else(|| listed_price(args, model));
    let price = price.ok_or_else(|| {
        unknown(
            model,
            "pass `--price-in` and `--price-out`, in dollars per million tokens, and \
             `--max-dollars`",
        )
    })?;
    let mut priced = !price.is_free();
    if let Some(frontier) = &args.hybrid_frontier {
        let price = listed_price(args, frontier).ok_or_else(|| {
            unknown(
                frontier,
                "`--price-in` and `--price-out` are those of `--model`, so `--hybrid-frontier` \
                 takes only models of the built-in price table",
            )
        })?;
        priced |= !price.is_free();
    }
    if priced && args.max_dollars.is_none() {
        return Err(refuse(
            Exit::Usage,
            "this model is priced: a run needs `--max-dollars` (ARC-40)",
        ));
    }
    Ok(priced)
}

/// Only `discover` records what every turn cost, so only its cap survives a restart. Another run
/// that stopped after it may have paid for something would start at zero again (`11`, H-4).
pub fn refuse_restart(run_id: RunId) -> anyhow::Error {
    refuse(
        Exit::Policy,
        format!(
            "run {run_id} stopped before its end, and its dollars are not on record. To go on would \
             start `--max-dollars` again from zero. Start a new run, for example with another \
             `--seed`, or use a model without a price"
        ),
    )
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
    pub meter: Arc<dyn SpendMeter>,
}

/// The governor counts what was billed. The run store records it from here.
pub struct GovernorMeter(pub Arc<DollarBudgetGovernor>);

impl SpendMeter for GovernorMeter {
    fn carry_over(&self, spent: MicroUsd) {
        self.0.carry_over(NanoUsd(spent.0.saturating_mul(1_000)));
    }

    fn record_in(&self, attempts: AttemptLedger) {
        self.0.record_in(Arc::new(Journal(attempts)));
    }

    fn open_step(&self, step: StepId) -> MicroUsd {
        micros(self.0.open_step(step).unwrap_or_default())
    }

    fn step_cost(&self, step: StepId) -> MicroUsd {
        micros(self.0.step_cost(step).unwrap_or_default())
    }

    fn settle_step(&self, step: StepId) {
        self.0.settle_step(step);
    }
}

/// Rounded up, as every amount that is charged.
const fn micros(amount: NanoUsd) -> MicroUsd {
    MicroUsd(amount.0.div_ceil(1_000))
}

/// The tries of the routers, in the state of the run (`11f`, H-4).
struct Journal(AttemptLedger);

#[async_trait]
impl AttemptJournal for Journal {
    async fn reserve(
        &self,
        step: StepId,
        most: NanoUsd,
    ) -> Result<u32, Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.0.reserve(step, micros(most)).await?)
    }

    async fn settle(
        &self,
        step: StepId,
        attempt: u32,
        cost: NanoUsd,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.0.settle(step, attempt, micros(cost)).await?)
    }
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
    check_spend(args, &name)?;
    let cost = |pricing| CostPolicy {
        governor: governor.clone(),
        pricing,
        tier: None,
    };
    let stated = cost(stated_price(args, &name)?);
    let cheap = one(app, args, &name, hardware, slots, stated, weights).await?;
    let routes = match &args.hybrid_frontier {
        None => vec![route(&cheap, slots, 1_000, true)],
        Some(frontier) => {
            let frontier = one(app, args, frontier, hardware, slots, cost(None), None).await?;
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
    Ok(Backends {
        routes,
        primary: cheap,
        meter: Arc::new(GovernorMeter(governor)),
    })
}

fn route(backend: &Arc<dyn InferenceBackend>, slots: u32, cost: u32, falsify: bool) -> Route {
    Route {
        backend: backend.clone(),
        adapter: None,
        max_lanes: backend.slots().clamp(1, slots.max(1)),
        cost_milli: cost,
        falsify,
        // `check_spend` has passed, so a price of 0 is known to be 0.
        price: Some(backend.descriptor().price),
    }
}

async fn one(
    app: &App,
    args: &BackendArgs,
    name: &str,
    hardware: Option<&HardwareProfile>,
    slots: u32,
    cost: CostPolicy,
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
        cost,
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

/// What each step of a recorded run cost. A replay calls no model that could be billed, and its
/// budget has to move as it did then (NFR-029).
pub struct RecordedSpend {
    steps: HashMap<StepId, MicroUsd>,
    /// Steps that this replay has asked for.
    asked: Mutex<HashSet<StepId>>,
}

impl RecordedSpend {
    pub fn new(steps: HashMap<StepId, MicroUsd>) -> Self {
        Self {
            steps,
            asked: Mutex::default(),
        }
    }

    fn asked(&self) -> MutexGuard<'_, HashSet<StepId>> {
        self.asked.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl SpendMeter for RecordedSpend {
    fn carry_over(&self, _: MicroUsd) {}

    // A replay sends nothing that could be billed.
    fn record_in(&self, _: AttemptLedger) {}

    fn open_step(&self, step: StepId) -> MicroUsd {
        self.step_cost(step)
    }

    fn settle_step(&self, _: StepId) {}

    fn step_cost(&self, step: StepId) -> MicroUsd {
        let cost = self
            .steps
            .get(&step)
            .filter(|_| self.asked().contains(&step));
        cost.copied().unwrap_or(MicroUsd(0))
    }
}

/// A recorded run served under the descriptor of the model that recorded it, so every input hash
/// and step ID is the one of the original run (CP-20, FR-096). It makes no network call.
pub struct Recorded {
    descriptor: ModelDescriptor,
    inner: Arc<dyn InferenceBackend>,
    redactor: Arc<dyn Redactor>,
    spend: Arc<RecordedSpend>,
}

impl Recorded {
    pub fn new(
        descriptor: ModelDescriptor,
        inner: Arc<dyn InferenceBackend>,
        redactor: Arc<dyn Redactor>,
        spend: Arc<RecordedSpend>,
    ) -> Self {
        Self {
            descriptor,
            inner,
            redactor,
            spend,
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
        self.spend.asked().insert(request.step_id);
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

#[cfg(test)]
#[path = "attempt_tests.rs"]
mod attempts;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exit::exit_of;

    fn args(provider: ProviderArg, prices: Option<(f64, f64)>, cap: Option<f64>) -> BackendArgs {
        BackendArgs {
            provider,
            price_in: prices.map(|(prompt, _)| prompt),
            price_out: prices.map(|(_, completion)| completion),
            max_dollars: cap,
            ..BackendArgs::local(None)
        }
    }

    /// Audit H-3: only a server on this machine is free without anybody saying so.
    #[test]
    fn h3_an_unknown_price_is_not_a_price_of_zero() {
        use ProviderArg::{Custom, Fireworks, Local, Openai, Openrouter, Together};
        let check = |args: &BackendArgs, model: &str| {
            check_spend(args, model).map_err(|error| (exit_of(&error), error.to_string()))
        };
        for provider in [Openrouter, Openai, Together, Fireworks, Custom] {
            for cap in [Some(5.0), None] {
                let (exit, text) = check(&args(provider, None, cap), "a/new-model").unwrap_err();
                assert_eq!(exit, Exit::Usage);
                assert!(text.contains("--price-in"), "{text}");
            }
            let paid = Some((0.5, 1.5));
            assert_eq!(
                check(&args(provider, paid, Some(5.0)), "a/new-model"),
                Ok(true)
            );
            let (exit, text) = check(&args(provider, paid, None), "a/new-model").unwrap_err();
            assert_eq!(exit, Exit::Usage);
            assert!(text.contains("--max-dollars"), "{text}");
        }
        // The table has a price for these.
        assert_eq!(
            check(&args(Openai, None, Some(5.0)), "gpt-5.4-mini"),
            Ok(true)
        );
        assert!(check(&args(Openai, None, None), "gpt-5.4-mini").is_err());
        assert_eq!(check(&args(Openrouter, None, None), "a/b:free"), Ok(false));
        // Whoever runs the server may say that it is free. A cloud API is not theirs.
        assert_eq!(check(&args(Custom, Some((0.0, 0.0)), None), "m"), Ok(false));
        assert!(check(&args(Together, Some((0.0, 0.0)), Some(5.0)), "m").is_err());

        assert_eq!(check(&args(Local, None, None), "qwen"), Ok(false));
        assert!(check(&args(Local, None, None), "glm:cloud").is_err());
        let at = |url: &str| BackendArgs::local(Some(url.to_owned()));
        for url in [
            "http://127.0.0.1:8080",
            "http://localhost:1/v1",
            "http://[::1]:1",
        ] {
            assert_eq!(check(&at(url), "qwen"), Ok(false), "{url}");
        }
        for url in ["https://203.0.113.9/v1", "https://models.example/v1"] {
            assert!(check(&at(url), "qwen").is_err(), "{url}");
        }
    }

    /// `11f`, H-3: nobody can state that a model on a foreign machine is free. The server that a
    /// hosted model of Ollama is asked through is on loopback, and its name is what tells.
    #[test]
    fn h3_a_hosted_model_is_not_free_because_somebody_says_so() {
        use ProviderArg::{Custom, Local, Openrouter};
        let here = Some("http://127.0.0.1:11434");
        let foreign = Some("https://models.example/v1");
        let check = |provider, endpoint: Option<&str>, prices, model: &str| {
            let args = BackendArgs {
                endpoint: endpoint.map(str::to_owned),
                ..args(provider, Some(prices), Some(5.0))
            };
            check_spend(&args, model).map_err(|error| exit_of(&error))
        };
        let refused = [
            (Local, None, "gpt-oss:120b-cloud"),
            (Local, here, "glm:cloud"),
            (Custom, here, "glm:cloud"),
            (Local, foreign, "qwen"),
            (Local, Some("http://192.0.2.7:8080"), "qwen"),
            (Custom, foreign, "qwen"),
            (Openrouter, None, "a/new-model"),
            (Openrouter, here, "a/new-model"),
        ];
        for (provider, endpoint, model) in refused {
            let free = check(provider, endpoint, (0.0, 0.0), model);
            assert_eq!(free, Err(Exit::Usage), "{endpoint:?} {model}");
            // A price that is not zero is the operator's word, and the run has a cap.
            let priced = check(provider, endpoint, (0.0, 1.5), model);
            assert_eq!(priced, Ok(true), "{endpoint:?} {model}");
        }
        for (provider, endpoint) in [(Local, None), (Local, here), (Custom, here)] {
            let free = check(provider, endpoint, (0.0, 0.0), "qwen");
            assert_eq!(free, Ok(false), "{endpoint:?}");
        }
    }

    /// H-3 and H-4: the flags name the price of `--model`, never that of the frontier model.
    #[test]
    fn h3_the_frontier_needs_a_price_of_its_own() {
        let mut hybrid = args(ProviderArg::Openrouter, Some((0.1, 0.2)), Some(5.0));
        hybrid.hybrid_frontier = Some("a/new-frontier".to_owned());
        let refused = check_spend(&hybrid, "a/scout").unwrap_err();
        assert!(
            refused.to_string().contains("--hybrid-frontier"),
            "{refused}"
        );
        hybrid.hybrid_frontier = Some("anthropic/claude-opus-5.6".to_owned());
        assert!(check_spend(&hybrid, "a/scout").unwrap());
    }

    /// H-3: a resumed run goes on at the price it was started with, and an old launch record
    /// still reads.
    #[test]
    fn h3_the_price_is_kept_with_the_run() {
        let args = args(ProviderArg::Custom, Some((0.5, 1.5)), Some(5.0));
        let choice = BackendChoice::new(&args, Some("m"));
        let json = serde_json::to_string(&choice).unwrap();
        let read: BackendChoice = serde_json::from_str(&json).unwrap();
        let again = read.args().unwrap();
        assert_eq!((again.price_in, again.price_out), (Some(0.5), Some(1.5)));
        let old = r#"{"provider":"local","endpoint":null,"api_key_env":null,"max_dollars":null,
            "hybrid_frontier":null,"model":"m"}"#;
        let old: BackendChoice = serde_json::from_str(old).unwrap();
        assert_eq!((old.price_in, old.price_out), (None, None));
    }

    /// Audit H-4: the store counts micro-dollars, rounded up, and gives them back on a resume.
    #[test]
    fn h4_the_meter_is_the_governor() {
        let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
        let meter = GovernorMeter(governor.clone());
        let step = StepId::derive(&[b"a step"]);
        assert_eq!(meter.step_cost(step), MicroUsd(0));
        meter.carry_over(MicroUsd(999_000));
        let tier = localrsi_inference::CostTier::Frontier;
        assert!(governor.reserve(tier, step, NanoUsd(2_000_000)).is_err());
        let held = governor.reserve(tier, step, NanoUsd(1_000_000)).unwrap();
        held.settle(NanoUsd(1_001), NanoUsd::ZERO);
        assert_eq!(meter.step_cost(step), MicroUsd(2));
    }

    #[test]
    fn h4_a_replay_spends_what_was_recorded_once_it_asks() {
        let step = StepId::derive(&[b"a step"]);
        let spend = RecordedSpend::new(HashMap::from([(step, MicroUsd(7))]));
        assert_eq!(spend.step_cost(step), MicroUsd(0));
        spend.asked().insert(step);
        assert_eq!(spend.step_cost(step), MicroUsd(7));
    }
}
