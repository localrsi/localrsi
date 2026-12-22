//! Cloud APIs by name: address, key, headers, and the few fields that only one of them knows.
//!
//! A preset never grants anything. All of them are [`BackendKind::RemoteApi`], so a run without
//! [`EgressClass::Transcripts`](localrsi_types::inference::EgressClass::Transcripts) is refused
//! before a name is resolved into a connection.

use localrsi_types::{
    error::InferenceError,
    inference::{
        BackendCapabilities, BackendKind, MemoryFootprint, ModelDescriptor, SeedSupport, TokenPrice,
    },
};
use reqwest::Url;
use serde_json::{Map, Value, json};

use crate::{
    ApiKey,
    budget::{Billing, catalog_price},
};

const HEADER_MAX: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderPreset {
    /// A server of the user. The descriptor says which.
    Local,
    OpenRouter,
    Sarvam,
    OpenAi,
    Together,
    Fireworks,
    /// Any other OpenAI-compatible API. Bearer key, standard fields.
    Custom,
}

impl ProviderPreset {
    const CLOUD: [Self; 5] = [
        Self::OpenRouter,
        Self::Sarvam,
        Self::OpenAi,
        Self::Together,
        Self::Fireworks,
    ];

    #[must_use]
    pub const fn base_url(self) -> Option<&'static str> {
        match self {
            Self::OpenRouter => Some("https://openrouter.ai/api/v1"),
            Self::Sarvam => Some("https://api.sarvam.ai/v2"),
            Self::OpenAi => Some("https://api.openai.com/v1"),
            Self::Together => Some("https://api.together.ai/v1"),
            Self::Fireworks => Some("https://api.fireworks.ai/inference/v1"),
            Self::Local | Self::Custom => None,
        }
    }

    #[must_use]
    pub const fn api_key_env(self) -> Option<&'static str> {
        match self {
            Self::OpenRouter => Some("OPENROUTER_API_KEY"),
            Self::Sarvam => Some("SARVAM_API_KEY"),
            Self::OpenAi => Some("OPENAI_API_KEY"),
            Self::Together => Some("TOGETHER_API_KEY"),
            Self::Fireworks => Some("FIREWORKS_API_KEY"),
            Self::Local | Self::Custom => None,
        }
    }

    /// Always leaves the machine, whatever the address looks like.
    #[must_use]
    pub const fn is_cloud(self) -> bool {
        self.base_url().is_some()
    }

    /// The preset whose host is in `endpoint`.
    #[must_use]
    pub fn detect(endpoint: &str) -> Option<Self> {
        let url = Url::parse(endpoint).ok()?;
        let host = url.host_str()?;
        Self::CLOUD.into_iter().find(|preset| {
            let base = preset.base_url().and_then(|base| Url::parse(base).ok());
            base.is_some_and(|base| base.host_str() == Some(host))
        })
    }

    /// The key from the environment variable of this provider.
    #[must_use]
    pub fn api_key(self) -> Option<ApiKey> {
        self.api_key_from(|name| std::env::var(name).ok())
    }

    /// The same with another source than the environment.
    #[must_use]
    pub fn api_key_from(self, read: impl FnOnce(&str) -> Option<String>) -> Option<ApiKey> {
        let value = read(self.api_key_env()?)?;
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| ApiKey::new(trimmed.to_owned()))
    }

    /// Descriptor of a model of this provider, with the built-in price if there is one.
    /// `id` is the name used in this run and `backend_model` the provider's name.
    #[must_use]
    pub fn descriptor(self, id: &str, backend_model: &str, context_tokens: u32) -> ModelDescriptor {
        ModelDescriptor {
            id: id.to_owned(),
            backend_model: backend_model.to_owned(),
            backend: BackendKind::RemoteApi,
            endpoint: self.base_url().map(str::to_owned),
            weights_hash: None,
            parameters_millions: 0,
            context_tokens,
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
            price: catalog_price(self, backend_model)
                .map_or_else(TokenPrice::default, |(pricing, _)| pricing.token_price()),
            license: "LicenseRef-Provider-Terms".to_owned(),
            // Most providers forbid it. Whoever knows better can set it.
            outputs_may_train: false,
        }
    }
}

/// Provider side of a [`RouterConfig`](crate::RouterConfig).
#[derive(Debug, Clone)]
pub struct ProviderConfig {
    pub preset: ProviderPreset,
    /// `HTTP-Referer` for OpenRouter: the public page of the app that sends the requests.
    /// OpenRouter attributes usage only when it is set.
    pub referer: Option<String>,
    /// `X-Title` for OpenRouter.
    pub title: Option<String>,
    /// OpenRouter's `provider` object, e.g. `{"order": ["deepinfra"], "data_collection": "deny"}`.
    pub routing: Option<Value>,
}

impl ProviderConfig {
    #[must_use]
    pub fn new(preset: ProviderPreset) -> Self {
        Self {
            preset,
            referer: None,
            title: Some("localrsi".to_owned()),
            routing: None,
        }
    }

    fn check(&self) -> Result<(), InferenceError> {
        let refuse = |what: &str| {
            Err(InferenceError::Unsupported {
                capability: what.to_owned(),
            })
        };
        // A line break would start a new header.
        let sendable = |text: &String| {
            (1..=HEADER_MAX).contains(&text.len())
                && text.trim() == text
                && text.bytes().all(|b| b == b' ' || b.is_ascii_graphic())
        };
        if !self.title.iter().all(sendable) {
            return refuse("an app title that is empty, long or not visible ASCII");
        }
        let public = |text: &String| {
            sendable(text)
                && Url::parse(text).is_ok_and(|url| {
                    matches!(url.scheme(), "http" | "https")
                        && url.username().is_empty()
                        && url.password().is_none()
                })
        };
        if !self.referer.iter().all(public) {
            return refuse("an app URL that is not a plain http or https URL");
        }
        if self.routing.as_ref().is_some_and(|r| !r.is_object()) {
            return refuse("OpenRouter routing that is not a JSON object");
        }
        if self.routing.is_some() && self.preset != ProviderPreset::OpenRouter {
            return refuse("a `provider` object for any API but OpenRouter");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Auth {
    #[default]
    Bearer,
    /// The key alone, in this header.
    Header(&'static str),
}

/// What a connection and a request body need to know about the provider.
#[derive(Debug, Clone, Default)]
pub(crate) struct Provider {
    pub auth: Auth,
    /// Sent with every request.
    pub headers: Vec<(&'static str, String)>,
    pub routing: Option<Value>,
    /// OpenAI's reasoning models refuse `max_tokens`.
    pub max_completion_tokens: bool,
}

impl Provider {
    pub fn new(config: &ProviderConfig, billing: &Billing) -> Result<Self, InferenceError> {
        config.check()?;
        let mut provider = Self::default();
        match config.preset {
            ProviderPreset::Sarvam => provider.auth = Auth::Header("api-subscription-key"),
            ProviderPreset::OpenAi => provider.max_completion_tokens = true,
            ProviderPreset::OpenRouter => {
                for (name, value) in [
                    ("HTTP-Referer", &config.referer),
                    ("X-Title", &config.title),
                ] {
                    provider
                        .headers
                        .extend(value.clone().map(|value| (name, value)));
                }
                provider.routing = routing(config.routing.as_ref(), billing);
            }
            _ => {}
        }
        Ok(provider)
    }
}

/// Under a dollar cap OpenRouter must not pick an endpoint that costs more than what was
/// reserved. A lower limit of the user stays.
fn routing(chosen: Option<&Value>, billing: &Billing) -> Option<Value> {
    let Some(pricing) = billing.pricing.filter(|_| billing.governor.has_cap()) else {
        return chosen.cloned();
    };
    let mut routing: Map<String, Value> = chosen
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut limits = match routing.remove("max_price") {
        Some(Value::Object(limits)) => limits,
        _ => Map::new(),
    };
    for (name, ours) in [
        ("prompt", pricing.prompt.usd()),
        ("completion", pricing.completion.usd()),
        // A fee per request is not in the reservation.
        ("request", 0.0),
    ] {
        let theirs = limits.get(name).and_then(|limit| match limit {
            Value::String(text) => text.parse().ok(),
            limit => limit.as_f64(),
        });
        limits.insert(
            name.to_owned(),
            json!(theirs.map_or(ours, |limit: f64| limit.min(ours))),
        );
    }
    routing.insert("max_price".to_owned(), Value::Object(limits));
    Some(Value::Object(routing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{CostPolicy, DollarBudgetGovernor, ModelPricing};

    fn billing(cap: Option<f64>) -> Billing {
        let policy = CostPolicy {
            governor: DollarBudgetGovernor::new(cap).unwrap(),
            pricing: Some(ModelPricing::per_million(0.5, None, 2.0).unwrap()),
            tier: None,
        };
        let model = ProviderPreset::OpenRouter.descriptor("m", "a/b", 1000);
        Billing::new(&policy, ProviderPreset::OpenRouter, &model).unwrap()
    }

    #[test]
    fn presets_are_found_by_host_and_nothing_else() {
        for preset in ProviderPreset::CLOUD {
            assert_eq!(
                ProviderPreset::detect(preset.base_url().unwrap()),
                Some(preset)
            );
            assert!(preset.api_key_env().is_some());
        }
        for url in [
            "https://openrouter.ai.evil.example/api/v1",
            "https://evil.example/openrouter.ai",
            "http://127.0.0.1:8080",
            "nonsense",
        ] {
            assert_eq!(ProviderPreset::detect(url), None, "{url}");
        }
    }

    #[test]
    fn a_key_comes_from_the_variable_of_its_provider() {
        let key = ProviderPreset::Sarvam.api_key_from(|name| {
            assert_eq!(name, "SARVAM_API_KEY");
            Some(" k-1\n".to_owned())
        });
        assert_eq!(key.unwrap().expose(), "k-1");
        let blank = ProviderPreset::OpenAi.api_key_from(|_| Some(" ".to_owned()));
        assert!(blank.is_none());
        assert!(
            ProviderPreset::Custom
                .api_key_from(|_| unreachable!())
                .is_none()
        );
    }

    #[test]
    fn a_cap_limits_the_price_that_openrouter_may_choose() {
        assert_eq!(routing(None, &billing(None)), None);
        assert_eq!(
            routing(None, &billing(Some(1.0))).unwrap(),
            json!({ "max_price": { "prompt": 0.5, "completion": 2.0, "request": 0.0 } })
        );
        let chosen = json!({ "sort": "price", "max_price": { "prompt": "0.1", "completion": 9 } });
        assert_eq!(
            routing(Some(&chosen), &billing(Some(1.0))).unwrap(),
            json!({ "sort": "price",
                "max_price": { "prompt": 0.1, "completion": 2.0, "request": 0.0 } })
        );
        assert_eq!(routing(Some(&chosen), &billing(None)), Some(chosen));
    }

    #[test]
    fn values_that_could_split_a_header_are_refused() {
        let base = ProviderConfig::new(ProviderPreset::OpenRouter);
        assert!(base.check().is_ok());
        for title in ["", "a\r\nX-Evil: 1", " a", "é"] {
            let config = ProviderConfig {
                title: Some(title.to_owned()),
                ..base.clone()
            };
            assert!(config.check().is_err(), "{title:?}");
        }
        for referer in [
            "example.com",
            "https://u:p@example.com",
            "file:///etc",
            "https://a\n",
        ] {
            let config = ProviderConfig {
                referer: Some(referer.to_owned()),
                ..base.clone()
            };
            assert!(config.check().is_err(), "{referer:?}");
        }
        for (preset, value) in [
            (ProviderPreset::OpenRouter, json!([])),
            (ProviderPreset::OpenAi, json!({})),
        ] {
            let mut config = ProviderConfig::new(preset);
            config.routing = Some(value);
            assert!(config.check().is_err());
        }
    }
}
