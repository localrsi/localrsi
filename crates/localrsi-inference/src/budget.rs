//! Hard dollar cap for priced models, and what each call really cost.
//!
//! A call reserves the most it can cost before anything is sent, so calls in flight can never add
//! up to more than the cap. When it ends, the reservation is replaced by the real cost:
//!
//! | What is known at the end | Charged |
//! | :--- | :--- |
//! | The provider reports `usage.cost` | That amount |
//! | It reports token counts | Tokens times [`ModelPricing`], rounded up |
//! | Neither: cancelled, cut, broken off | The whole reservation, as `unconfirmed_usd` |
//! | It refused the request, or was never reached | Nothing |
//!
//! A model that is not on this machine needs a price before it is called at all: one that nobody
//! stated is unknown, not zero (`11`, H-3).
//!
//! Amounts are integers. A nano-dollar is needed because one token of a cheap model costs less
//! than a micro-dollar.

use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::{Arc, Mutex, PoisonError},
};

use localrsi_types::{
    error::InferenceError,
    id::StepId,
    inference::{CompletionRequest, ModelDescriptor, TokenPrice, TokenUsage},
    num::{FiniteF64, MicroUsd},
    redact::{Redacted, Redactor},
};
use serde::{Deserialize, Serialize};

use crate::{
    journal::{AttemptJournal, Recorded},
    providers::ProviderPreset,
};

const NANO: f64 = 1e9;
const MILLION: u128 = 1_000_000;
/// Steps without a call in flight whose cost [`DollarBudgetGovernor::step_cost`] still knows.
const STEPS_MAX: usize = 4096;
/// Tokens of the chat template: markers per message, and a default system prompt.
const TOKENS_PER_MESSAGE: u64 = 32;
const TOKENS_PER_REQUEST: u64 = 256;
/// Uncataloged models at or above this completion price per million tokens count as frontier.
const FRONTIER_FROM: NanoUsd = NanoUsd(4_000_000_000);

/// US dollars in units of 1e-9.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct NanoUsd(pub u64);

impl NanoUsd {
    pub const ZERO: Self = Self(0);

    /// To the nearest nano-dollar. `None` for a negative, non-finite or absurdly large amount.
    #[must_use]
    pub fn from_usd(usd: f64) -> Option<Self> {
        let nano = (usd * NANO).round();
        (nano >= 0.0 && nano < u64::MAX as f64).then_some(Self(nano as u64))
    }

    #[must_use]
    pub fn usd(self) -> f64 {
        self.0 as f64 / NANO
    }

    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }

    fn finite(self) -> FiniteF64 {
        FiniteF64::new(self.usd()).unwrap_or(FiniteF64::ZERO)
    }
}

impl fmt::Display for NanoUsd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "${:.6}", self.usd())
    }
}

/// An amount or a rate that is negative, not finite or too large.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidAmount;

impl fmt::Display for InvalidAmount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a dollar amount must be finite, not negative and below 18 billion")
    }
}

impl std::error::Error for InvalidAmount {}

/// Price per million tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ModelPricing {
    pub prompt: NanoUsd,
    pub cached_prompt: NanoUsd,
    pub completion: NanoUsd,
}

impl ModelPricing {
    pub const FREE: Self = Self::nano(0, 0, 0);

    const fn nano(prompt: u64, cached_prompt: u64, completion: u64) -> Self {
        Self {
            prompt: NanoUsd(prompt),
            cached_prompt: NanoUsd(cached_prompt),
            completion: NanoUsd(completion),
        }
    }

    /// Rates in US dollars per million tokens. Without a cached rate there is no discount.
    pub fn per_million(
        prompt: f64,
        cached_prompt: Option<f64>,
        completion: f64,
    ) -> Result<Self, InvalidAmount> {
        let rate = |usd| NanoUsd::from_usd(usd).ok_or(InvalidAmount);
        Ok(Self {
            prompt: rate(prompt)?,
            cached_prompt: rate(cached_prompt.unwrap_or(prompt))?,
            completion: rate(completion)?,
        })
    }

    #[must_use]
    pub fn is_free(&self) -> bool {
        *self == Self::FREE
    }

    /// Rounded up.
    #[must_use]
    pub fn cost(&self, usage: TokenUsage) -> NanoUsd {
        let cached = usage.cached_prompt_tokens.min(usage.prompt_tokens);
        price(&[
            ((usage.prompt_tokens - cached).into(), self.prompt),
            (cached.into(), self.cached_prompt),
            (usage.completion_tokens.into(), self.completion),
        ])
    }

    /// What the provider's prompt cache saved.
    #[must_use]
    pub fn savings(&self, usage: TokenUsage) -> NanoUsd {
        let cached = usage.cached_prompt_tokens.min(usage.prompt_tokens);
        let discount = self.prompt.0.saturating_sub(self.cached_prompt.0);
        NanoUsd((u128::from(cached) * u128::from(discount) / MILLION) as u64)
    }

    /// The most `request` can cost. No tokenizer makes more tokens than there are bytes, so this
    /// holds for every model, at about four times the likely prompt cost.
    #[must_use]
    pub fn upper_bound(&self, request: &CompletionRequest) -> NanoUsd {
        let mut prompt = TOKENS_PER_REQUEST;
        for message in &request.messages {
            let id = message.tool_call_id.as_ref().map_or(0, String::len);
            prompt += TOKENS_PER_MESSAGE + (message.content.get().len() + id) as u64;
        }
        prompt += request.json_schema.as_ref().map_or(0, String::len) as u64;
        price(&[
            (prompt, self.prompt.max(self.cached_prompt)),
            (request.sampling.max_tokens.into(), self.completion),
        ])
    }

    /// The form of [`ModelDescriptor`]. It has no cached rate and is rounded up.
    #[must_use]
    pub const fn token_price(&self) -> TokenPrice {
        TokenPrice {
            prompt: MicroUsd(self.prompt.0.div_ceil(1000)),
            completion: MicroUsd(self.completion.0.div_ceil(1000)),
        }
    }
}

impl From<TokenPrice> for ModelPricing {
    fn from(price: TokenPrice) -> Self {
        let nano = |micro: MicroUsd| micro.0.saturating_mul(1000);
        Self::nano(
            nano(price.prompt),
            nano(price.prompt),
            nano(price.completion),
        )
    }
}

fn price(parts: &[(u64, NanoUsd)]) -> NanoUsd {
    let total = parts.iter().fold(0u128, |sum, (tokens, rate)| {
        sum.saturating_add(u128::from(*tokens) * u128::from(rate.0))
    });
    NanoUsd(u64::try_from(total.div_ceil(MILLION)).unwrap_or(u64::MAX))
}

/// Groups calls in [`BudgetSnapshot::calls_by_tier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostTier {
    /// Costs nothing per token.
    Local,
    Cheap,
    Frontier,
}

struct Entry {
    provider: ProviderPreset,
    model: &'static str,
    pricing: ModelPricing,
    tier: CostTier,
}

const fn entry(
    provider: ProviderPreset,
    model: &'static str,
    tier: CostTier,
    (prompt, cached, completion): (u64, u64, u64),
) -> Entry {
    Entry {
        provider,
        model,
        pricing: ModelPricing::nano(prompt, cached, completion),
        tier,
    }
}

/// Nano-dollars per million tokens: prompt, cached prompt, completion. Read from the price pages on
/// 2026-12-22. Providers of one OpenRouter model differ by a factor of up to three, so those
/// entries are the highest listed standard price: a ceiling for the reservation, while the real
/// cost is reported. Where no cached rate was listed, it equals the prompt rate.
const CATALOG: &[Entry] = {
    use CostTier::{Cheap, Frontier};
    use ProviderPreset::{OpenAi, OpenRouter, Sarvam};
    const M: u64 = 1_000_000;
    &[
        entry(
            OpenRouter,
            "deepseek/deepseek-v4-flash",
            Cheap,
            (210 * M, 210 * M, 560 * M),
        ),
        entry(
            OpenRouter,
            "deepseek/deepseek-v4-flash-0731",
            Cheap,
            (220 * M, 220 * M, 660 * M),
        ),
        entry(
            OpenRouter,
            "google/gemini-3.8-flash",
            Cheap,
            (1350 * M, 1350 * M, 6750 * M),
        ),
        entry(
            OpenRouter,
            "google/gemini-3.6-flash",
            Cheap,
            (1350 * M, 1350 * M, 6750 * M),
        ),
        entry(
            OpenRouter,
            "anthropic/claude-haiku-5.5",
            Cheap,
            (110 * M, 110 * M, 550 * M),
        ),
        entry(
            OpenRouter,
            "openai/gpt-5.6-luna",
            Cheap,
            (400 * M, 40 * M, 2400 * M),
        ),
        entry(
            OpenRouter,
            "qwen/qwen3.8-27b",
            Cheap,
            (990 * M, 990 * M, 3200 * M),
        ),
        entry(
            OpenRouter,
            "mistralai/mistral-small-3.2-24b-instruct",
            Cheap,
            (112_500_000, 112_500_000, 300 * M),
        ),
        entry(
            OpenRouter,
            "deepseek/deepseek-r1-0528",
            Frontier,
            (1000 * M, 350 * M, 2625 * M),
        ),
        entry(
            OpenRouter,
            "google/gemini-3.1-pro-preview",
            Frontier,
            (3600 * M, 3600 * M, 21_600 * M),
        ),
        entry(
            OpenRouter,
            "google/gemini-4-neon",
            Frontier,
            (5400 * M, 5400 * M, 27_000 * M),
        ),
        entry(
            OpenRouter,
            "anthropic/claude-sonnet-5.6",
            Frontier,
            (2200 * M, 2200 * M, 11_000 * M),
        ),
        entry(
            OpenRouter,
            "anthropic/claude-opus-5.6",
            Frontier,
            (4400 * M, 200 * M, 22_000 * M),
        ),
        entry(
            OpenRouter,
            "openai/gpt-6.3-astra",
            Frontier,
            (16_000 * M, 800 * M, 80_000 * M),
        ),
        // It reports no cost, so these are the standard rates themselves. Prompts above 272,000
        // tokens cost twice as much, which a `context_tokens` below that rules out.
        entry(OpenAi, "gpt-6-luna", Cheap, (100 * M, 10 * M, 500 * M)),
        entry(OpenAi, "gpt-5.6-luna", Cheap, (200 * M, 20 * M, 1200 * M)),
        entry(OpenAi, "gpt-5.4-mini", Cheap, (750 * M, 75 * M, 4500 * M)),
        entry(OpenAi, "gpt-6.1-terra", Cheap, (1000 * M, 50 * M, 5000 * M)),
        entry(
            OpenAi,
            "gpt-6.2-sol",
            Frontier,
            (2000 * M, 100 * M, 10_000 * M),
        ),
        entry(
            OpenAi,
            "gpt-6.3-astra",
            Frontier,
            (8000 * M, 400 * M, 40_000 * M),
        ),
        // Listed in rupees. At 80 per dollar, which is dearer than the exchange rate.
        entry(
            Sarvam,
            "sarvam-105b",
            Cheap,
            (125 * M, 3_125_000, 312_500_000),
        ),
        entry(
            Sarvam,
            "deepseekv4.1-flash-1017",
            Cheap,
            (312_500_000, 6_250_000, 1_312_500_000),
        ),
        entry(Sarvam, "glm5.3", Frontier, (1575 * M, 250 * M, 4875 * M)),
    ]
};

/// Built-in price of a model at a provider. Everything is free at [`ProviderPreset::Local`], and
/// so are the `:free` variants of OpenRouter. `None` means "not known", never "free".
#[must_use]
pub fn catalog_price(provider: ProviderPreset, model: &str) -> Option<(ModelPricing, CostTier)> {
    if provider == ProviderPreset::Local {
        return Some((ModelPricing::FREE, CostTier::Local));
    }
    if provider == ProviderPreset::OpenRouter && model.ends_with(":free") {
        return Some((ModelPricing::FREE, CostTier::Cheap));
    }
    CATALOG
        .iter()
        .find(|entry| entry.provider == provider && entry.model == model)
        .map(|entry| (entry.pricing, entry.tier))
}

/// Cost side of a [`RouterConfig`](crate::RouterConfig).
#[derive(Debug, Clone, Default)]
pub struct CostPolicy {
    /// Give every router of a run the same one. The default has no cap and only counts.
    pub governor: Arc<DollarBudgetGovernor>,
    /// Overrides [`ModelDescriptor::price`] and [`catalog_price`].
    pub pricing: Option<ModelPricing>,
    /// Overrides the tier that follows from the price.
    pub tier: Option<CostTier>,
}

/// The price a router works with, decided when it connects.
#[derive(Debug, Clone)]
pub(crate) struct Billing {
    pub governor: Arc<DollarBudgetGovernor>,
    pub pricing: ModelPricing,
    tier: CostTier,
    remote: bool,
}

impl Billing {
    /// `remote`: `model` does not run on this machine.
    pub fn new(
        policy: &CostPolicy,
        provider: ProviderPreset,
        model: &ModelDescriptor,
        remote: bool,
    ) -> Result<Self, InferenceError> {
        let listed = if remote {
            // Not free only because nobody said what it costs.
            Some(provider)
                .filter(|provider| *provider != ProviderPreset::Local)
                .and_then(|provider| catalog_price(provider, &model.backend_model))
        } else {
            catalog_price(ProviderPreset::Local, &model.backend_model)
        };
        let stated = (model.price != TokenPrice::default()
            && listed.is_none_or(|(pricing, _)| pricing.token_price() != model.price))
        .then(|| ModelPricing::from(model.price));
        let pricing = policy
            .pricing
            .or(stated)
            .or(listed.map(|(pricing, _)| pricing))
            .ok_or_else(|| InferenceError::Unsupported {
                capability: "a remote model whose price is not known: set `CostPolicy::pricing`"
                    .to_owned(),
            })?;
        let tier = policy.tier.unwrap_or_else(|| match listed {
            Some((_, tier)) if stated.is_none() && policy.pricing.is_none() => tier,
            _ if pricing.is_free() => CostTier::Local,
            _ if pricing.completion < FRONTIER_FROM => CostTier::Cheap,
            _ => CostTier::Frontier,
        });
        Ok(Self {
            governor: policy.governor.clone(),
            pricing,
            tier,
            remote,
        })
    }

    /// Whether somebody may send a bill for a completion: the model has a price, or it runs on a
    /// machine that is not this one. Nothing may be sent to it outside of a reservation.
    pub fn is_billable(&self) -> bool {
        self.remote || !self.pricing.is_free()
    }

    pub fn upper_bound(&self, request: &CompletionRequest) -> NanoUsd {
        self.pricing.upper_bound(request)
    }

    /// The request has not left yet: until [`Bill::sent`], a drop charges nothing.
    pub fn reserve(&self, step: StepId, amount: NanoUsd) -> Result<Bill, BudgetExhausted> {
        let mut reservation = self.governor.reserve(self.tier, step, amount)?;
        reservation.sent = false;
        Ok(Bill {
            reservation,
            pricing: self.pricing,
        })
    }

    /// Writes the try down before it is sent. `None` when it is free, or when nobody keeps a
    /// journal.
    pub async fn record(
        &self,
        step: StepId,
        most: NanoUsd,
    ) -> Result<Option<Recorded>, InferenceError> {
        let journal = self.governor.journal().filter(|_| most > NanoUsd::ZERO);
        match journal {
            Some(journal) => Recorded::write(journal, step, most).await.map(Some),
            None => Ok(None),
        }
    }
}

/// Where the cost of a turn comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostSource {
    /// Nothing was billed.
    Nothing,
    /// `usage.cost` of the provider.
    Reported,
    /// Reported tokens times [`ModelPricing`].
    Priced,
    /// The provider said nothing, so the most it can be.
    UpperBound,
}

/// One request that has to be paid for. Once it is sent, dropping it charges the upper bound.
#[derive(Debug)]
pub(crate) struct Bill {
    reservation: Reservation,
    pricing: ModelPricing,
}

impl Bill {
    /// From here on, whoever gives up has to assume the worst.
    pub const fn sent(&mut self) {
        self.reservation.sent = true;
    }

    /// `usage` only if the server sent it.
    pub fn settle(
        self,
        usage: Option<TokenUsage>,
        reported: Option<NanoUsd>,
    ) -> (NanoUsd, CostSource) {
        let saved = usage.map_or(NanoUsd::ZERO, |usage| self.pricing.savings(usage));
        let (cost, source) = match (reported, usage) {
            (Some(cost), _) => (cost, CostSource::Reported),
            (None, Some(usage)) => (self.pricing.cost(usage), CostSource::Priced),
            (None, None) => return self.charge_all(),
        };
        self.reservation.settle(cost, saved);
        (cost, source)
    }

    pub fn charge_all(self) -> (NanoUsd, CostSource) {
        // `Drop` charges it.
        (self.reservation.amount, CostSource::UpperBound)
    }

    pub fn release(self) -> (NanoUsd, CostSource) {
        self.reservation.release();
        (NanoUsd::ZERO, CostSource::Nothing)
    }
}

/// The call was not sent: it could have cost more than what is left.
///
/// The frozen [`InferenceError`] has no variant for this. A router returns
/// [`InferenceError::Http`] with status 402, which is permanent, so nobody retries it;
/// [`BudgetExhausted::is_cause_of`] tells it from a 402 of the provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetExhausted {
    pub needed: NanoUsd,
    pub spent: NanoUsd,
    /// Held by calls in flight. Part of it comes back when they end.
    pub reserved: NanoUsd,
    pub cap: NanoUsd,
}

impl BudgetExhausted {
    const STATUS: u16 = 402;
    const TEXT: &str = "dollar budget exhausted";

    #[must_use]
    pub fn is_cause_of(error: &InferenceError) -> bool {
        matches!(error, InferenceError::Http { status: Self::STATUS, message }
            if message.get().starts_with(Self::TEXT))
    }

    pub(crate) fn into_error(self, redactor: &dyn Redactor) -> InferenceError {
        InferenceError::Http {
            status: Self::STATUS,
            message: Redacted::text(redactor, &self.to_string()),
        }
    }
}

impl fmt::Display for BudgetExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: this call may cost {}, and of {} already {} are spent and {} reserved",
            Self::TEXT,
            self.needed,
            self.cap,
            self.spent,
            self.reserved
        )
    }
}

impl std::error::Error for BudgetExhausted {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CallsByTier {
    pub local: u64,
    pub cheap: u64,
    pub frontier: u64,
}

/// Consistent view of the budget at one moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    pub schema_version: u32,
    pub max_usd: Option<FiniteF64>,
    pub spent_usd: FiniteF64,
    pub reserved_usd: FiniteF64,
    /// `None` without a cap.
    pub remaining_usd: Option<FiniteF64>,
    /// Part of `spent_usd` that is an upper bound, because no usage was received.
    pub unconfirmed_usd: FiniteF64,
    pub cached_savings_usd: FiniteF64,
    /// Finished calls. Requests that a server refused are not counted.
    pub calls_by_tier: CallsByTier,
    pub in_flight: u64,
    /// Calls that were not sent because of the cap.
    pub rejected: u64,
}

#[derive(Debug, Default)]
struct Ledger {
    spent: NanoUsd,
    reserved: NanoUsd,
    unconfirmed: NanoUsd,
    saved: NanoUsd,
    calls: CallsByTier,
    in_flight: u64,
    rejected: u64,
    /// Steps that are not over: somebody will ask what they cost.
    open: HashMap<StepId, OpenStep>,
    /// All others.
    steps: Recent<NanoUsd>,
}

/// A step that no number of other steps can push out (`11f`, H-4).
#[derive(Debug, Default)]
struct OpenStep {
    /// `None` until something was billed.
    cost: Option<NanoUsd>,
    /// Calls in flight, and routers between two tries.
    holds: u32,
    /// From [`DollarBudgetGovernor::open_step`] to [`DollarBudgetGovernor::settle_step`].
    kept: bool,
}

impl Ledger {
    fn open(&mut self, step: StepId) -> &mut OpenStep {
        let steps = &mut self.steps;
        self.open.entry(step).or_insert_with(|| OpenStep {
            cost: steps.remove(step),
            ..OpenStep::default()
        })
    }

    fn let_go(&mut self, step: StepId) {
        if self
            .open
            .get(&step)
            .is_some_and(|open| open.holds == 0 && !open.kept)
            && let Some(OpenStep {
                cost: Some(cost), ..
            }) = self.open.remove(&step)
        {
            self.steps.insert(step, cost);
        }
    }

    fn cost(&self, step: StepId) -> Option<NanoUsd> {
        match self.open.get(&step) {
            Some(open) => open.cost,
            None => self.steps.get(step).copied(),
        }
    }
}

/// Where tries are written down.
#[derive(Default)]
struct Journal(Mutex<Option<Arc<dyn AttemptJournal>>>);

impl fmt::Debug for Journal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Journal")
    }
}

/// Counts dollars for all routers that share it. One lock covers check and reservation, so
/// concurrent calls cannot both take the last cent.
///
/// The cap holds as long as no call costs more than its reservation, which is its token limit at
/// the known price. OpenRouter is told that price as `max_price` and refuses dearer endpoints.
/// Elsewhere an outdated price can break the cap by the difference; that is logged, and every
/// later priced call is refused.
#[derive(Debug, Default)]
pub struct DollarBudgetGovernor {
    cap: Option<NanoUsd>,
    ledger: Mutex<Ledger>,
    journal: Journal,
}

impl DollarBudgetGovernor {
    /// `None` is no cap. With `Some(0.0)` only free models may be called.
    pub fn new(max_dollars: Option<f64>) -> Result<Arc<Self>, InvalidAmount> {
        let cap = match max_dollars {
            Some(usd) => Some(NanoUsd::from_usd(usd).ok_or(InvalidAmount)?),
            None => None,
        };
        Ok(Arc::new(Self {
            cap,
            ledger: Mutex::default(),
            journal: Journal::default(),
        }))
    }

    /// From now on, every call that may cost something is in `journal` before it is sent, also a
    /// retry and a fallback (`11f`, H-4). Replaces an earlier journal.
    pub fn record_in(&self, journal: Arc<dyn AttemptJournal>) {
        *self
            .journal
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(journal);
    }

    fn journal(&self) -> Option<Arc<dyn AttemptJournal>> {
        let journal = self.journal.0.lock();
        journal.unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Counts `spent` dollars of an earlier process of the same run, so that a run that is resumed
    /// goes on under the cap it began with (`11`, H-4).
    pub fn carry_over(&self, spent: NanoUsd) {
        self.with(|ledger| ledger.spent = ledger.spent.saturating_add(spent));
    }

    fn with<T>(&self, f: impl FnOnce(&mut Ledger) -> T) -> T {
        f(&mut self.ledger.lock().unwrap_or_else(PoisonError::into_inner))
    }

    #[must_use]
    pub fn has_cap(&self) -> bool {
        self.cap.is_some()
    }

    /// `Some` when `amount` does not fit next to `held`. Free calls always fit.
    fn excess(&self, ledger: &Ledger, amount: NanoUsd, held: NanoUsd) -> Option<BudgetExhausted> {
        let cap = self.cap.filter(|_| amount > NanoUsd::ZERO)?;
        let total = u128::from(ledger.spent.0) + u128::from(held.0) + u128::from(amount.0);
        (total > u128::from(cap.0)).then_some(BudgetExhausted {
            needed: amount,
            spent: ledger.spent,
            reserved: ledger.reserved,
            cap,
        })
    }

    /// Fails when `amount` would not fit even after all calls in flight turned out to be free.
    /// Saves waiting for a slot.
    pub(crate) fn check(&self, amount: NanoUsd) -> Result<(), BudgetExhausted> {
        self.with(|ledger| match self.excess(ledger, amount, NanoUsd::ZERO) {
            Some(excess) => {
                ledger.rejected += 1;
                Err(excess)
            }
            None => Ok(()),
        })
    }

    /// Holds `amount` until the call ends.
    pub fn reserve(
        self: &Arc<Self>,
        tier: CostTier,
        step: StepId,
        amount: NanoUsd,
    ) -> Result<Reservation, BudgetExhausted> {
        self.with(|ledger| {
            if let Some(excess) = self.excess(ledger, amount, ledger.reserved) {
                ledger.rejected += 1;
                return Err(excess);
            }
            ledger.reserved = ledger.reserved.saturating_add(amount);
            ledger.in_flight += 1;
            ledger.open(step).holds += 1;
            Ok(())
        })?;
        Ok(Reservation {
            governor: self.clone(),
            tier,
            step,
            amount,
            open: true,
            sent: true,
        })
    }

    /// What a step has cost so far, over all tries and models. Known as long as the step has a
    /// call in flight, or is open, and then until 4,096 others were billed after it.
    #[must_use]
    pub fn step_cost(&self, step: StepId) -> Option<NanoUsd> {
        self.with(|ledger| ledger.cost(step))
    }

    /// The same, and from now on it is not forgotten before [`Self::settle_step`]: a retry can
    /// wait longer than 4,096 other steps take (`11f`, H-4).
    pub fn open_step(&self, step: StepId) -> Option<NanoUsd> {
        self.with(|ledger| {
            let open = ledger.open(step);
            open.kept = true;
            open.cost
        })
    }

    /// The cost of `step` was recorded elsewhere for good. Returns it.
    pub fn settle_step(&self, step: StepId) -> Option<NanoUsd> {
        self.with(|ledger| {
            let cost = ledger.cost(step);
            if let Some(open) = ledger.open.get_mut(&step) {
                open.kept = false;
            }
            ledger.let_go(step);
            cost
        })
    }

    /// Keeps the cost of `step` between two of its tries.
    pub(crate) fn hold_step(self: &Arc<Self>, step: StepId) -> StepHold {
        self.with(|ledger| ledger.open(step).holds += 1);
        StepHold {
            governor: self.clone(),
            step,
        }
    }

    /// Whether less than `share` of the cap is left. Never without a cap.
    #[must_use]
    pub fn is_below(&self, share: f64) -> bool {
        let Some(cap) = self.cap else {
            return false;
        };
        let used = self.with(|ledger| ledger.spent.saturating_add(ledger.reserved));
        cap.0.saturating_sub(used.0) as f64 <= share * cap.0 as f64
    }

    #[must_use]
    pub fn snapshot(&self) -> BudgetSnapshot {
        self.with(|ledger| {
            let used = ledger.spent.saturating_add(ledger.reserved);
            BudgetSnapshot {
                schema_version: 1,
                max_usd: self.cap.map(NanoUsd::finite),
                spent_usd: ledger.spent.finite(),
                reserved_usd: ledger.reserved.finite(),
                remaining_usd: self
                    .cap
                    .map(|cap| NanoUsd(cap.0.saturating_sub(used.0)).finite()),
                unconfirmed_usd: ledger.unconfirmed.finite(),
                cached_savings_usd: ledger.saved.finite(),
                calls_by_tier: ledger.calls,
                in_flight: ledger.in_flight,
                rejected: ledger.rejected,
            }
        })
    }
}

/// See [`DollarBudgetGovernor::hold_step`].
pub(crate) struct StepHold {
    governor: Arc<DollarBudgetGovernor>,
    step: StepId,
}

impl Drop for StepHold {
    fn drop(&mut self) {
        self.governor.with(|ledger| {
            let open = ledger.open(self.step);
            open.holds = open.holds.saturating_sub(1);
            ledger.let_go(self.step);
        });
    }
}

/// Dollars held for one call. A drop charges all of it: whoever gives up on a call without
/// knowing its cost has to assume the worst.
#[derive(Debug)]
#[must_use = "dropping it charges the whole amount"]
pub struct Reservation {
    governor: Arc<DollarBudgetGovernor>,
    tier: CostTier,
    step: StepId,
    amount: NanoUsd,
    open: bool,
    sent: bool,
}

impl Reservation {
    #[must_use]
    pub fn amount(&self) -> NanoUsd {
        self.amount
    }

    /// The call cost `cost`, and the prompt cache saved `saved`.
    pub fn settle(mut self, cost: NanoUsd, saved: NanoUsd) {
        if cost > self.amount && self.amount > NanoUsd::ZERO {
            tracing::warn!(step = %self.step, %cost, reserved = %self.amount,
                "a call cost more than its price allows; the known price is outdated");
        }
        self.close(Some(cost), saved, NanoUsd::ZERO);
    }

    /// The call was not billed.
    pub fn release(mut self) {
        self.close(None, NanoUsd::ZERO, NanoUsd::ZERO);
    }

    fn close(&mut self, cost: Option<NanoUsd>, saved: NanoUsd, unconfirmed: NanoUsd) {
        if !std::mem::replace(&mut self.open, false) {
            return;
        }
        let (tier, step, amount) = (self.tier, self.step, self.amount);
        self.governor.with(|ledger| {
            ledger.reserved = NanoUsd(ledger.reserved.0.saturating_sub(amount.0));
            ledger.in_flight = ledger.in_flight.saturating_sub(1);
            let open = ledger.open(step);
            open.holds = open.holds.saturating_sub(1);
            if let Some(cost) = cost {
                open.cost = Some(open.cost.unwrap_or_default().saturating_add(cost));
            }
            ledger.let_go(step);
            let Some(cost) = cost else {
                return;
            };
            ledger.spent = ledger.spent.saturating_add(cost);
            ledger.saved = ledger.saved.saturating_add(saved);
            ledger.unconfirmed = ledger.unconfirmed.saturating_add(unconfirmed);
            *match tier {
                CostTier::Local => &mut ledger.calls.local,
                CostTier::Cheap => &mut ledger.calls.cheap,
                CostTier::Frontier => &mut ledger.calls.frontier,
            } += 1;
        });
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let (cost, unconfirmed) = if self.sent {
            (Some(self.amount), self.amount)
        } else {
            (None, NanoUsd::ZERO)
        };
        self.close(cost, NanoUsd::ZERO, unconfirmed);
    }
}

/// Values of the last [`STEPS_MAX`] steps.
#[derive(Debug)]
pub(crate) struct Recent<V> {
    values: HashMap<StepId, (u64, V)>,
    /// Every key of `values` is in here with its number. Entries with another number are old.
    order: VecDeque<(u64, StepId)>,
    next: u64,
}

impl<V> Default for Recent<V> {
    fn default() -> Self {
        Self {
            values: HashMap::new(),
            order: VecDeque::new(),
            next: 0,
        }
    }
}

impl<V> Recent<V> {
    pub fn get(&self, step: StepId) -> Option<&V> {
        self.values.get(&step).map(|(_, value)| value)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.values.values().map(|(_, value)| value)
    }

    pub fn insert(&mut self, step: StepId, value: V) {
        self.next += 1;
        self.values.insert(step, (self.next, value));
        self.order.push_back((self.next, step));
        if self.order.len() > STEPS_MAX
            && let Some((number, oldest)) = self.order.pop_front()
            && self.values.get(&oldest).is_some_and(|(n, _)| *n == number)
        {
            self.values.remove(&oldest);
        }
    }

    pub fn remove(&mut self, step: StepId) -> Option<V> {
        self.values.remove(&step).map(|(_, value)| value)
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::inference::BackendKind;

    use super::*;

    fn step(n: u32) -> StepId {
        StepId::derive(&[&n.to_le_bytes()])
    }

    fn usage(prompt: u32, cached: u32, completion: u32) -> TokenUsage {
        TokenUsage {
            prompt_tokens: prompt,
            cached_prompt_tokens: cached,
            completion_tokens: completion,
        }
    }

    fn close(a: FiniteF64, b: f64) -> bool {
        (a.get() - b).abs() < 1e-12
    }

    #[test]
    fn amounts_are_exact_and_reject_nonsense() {
        assert_eq!(NanoUsd::from_usd(0.000_14), Some(NanoUsd(140_000)));
        assert_eq!(NanoUsd::from_usd(0.1 + 0.2), Some(NanoUsd(300_000_000)));
        for bad in [-1e-6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            assert_eq!(NanoUsd::from_usd(bad), None, "{bad}");
            assert!(DollarBudgetGovernor::new(Some(bad)).is_err());
            assert!(ModelPricing::per_million(1.0, Some(bad), 1.0).is_err());
        }
    }

    #[test]
    fn cached_tokens_have_their_own_rate_and_costs_round_up() {
        let pricing = ModelPricing::per_million(4.0, Some(0.2), 20.0).unwrap();
        // 200 * 4 + 800 * 0.2 + 50 * 20 micro-dollars.
        assert_eq!(pricing.cost(usage(1000, 800, 50)), NanoUsd(1_960_000));
        assert_eq!(pricing.savings(usage(1000, 800, 50)), NanoUsd(3_040_000));
        let tiny = ModelPricing::per_million(0.000_01, None, 0.0).unwrap();
        assert_eq!(tiny.cost(usage(1, 0, 0)), NanoUsd(1));
        assert_eq!(
            pricing.cost(usage(u32::MAX, u32::MAX, u32::MAX)).0,
            u64::from(u32::MAX) * 20_200
        );
    }

    #[test]
    fn the_upper_bound_covers_one_token_per_byte() {
        let request = crate::wire::tests::request();
        let bytes: usize = request.messages.iter().map(|m| m.content.get().len()).sum();
        let pricing = ModelPricing::per_million(4.0, Some(0.2), 20.0).unwrap();
        let worst = usage(bytes as u32, 0, request.sampling.max_tokens);
        assert!(pricing.upper_bound(&request) >= pricing.cost(worst));
        assert_eq!(ModelPricing::FREE.upper_bound(&request), NanoUsd::ZERO);
    }

    #[test]
    fn a_reservation_is_settled_released_or_charged_in_full() {
        let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
        let hold = |n, nano| governor.reserve(CostTier::Cheap, step(n), NanoUsd(nano));
        let first = hold(1, 600_000_000).unwrap();
        let refused = hold(2, 500_000_000).unwrap_err();
        assert_eq!(refused.reserved, NanoUsd(600_000_000));
        // It fits once the first call turns out cheap, so nobody has to give up for good.
        assert!(governor.check(NanoUsd(500_000_000)).is_ok());
        first.settle(NanoUsd(100_000_000), NanoUsd(5));
        hold(3, 900_000_000).unwrap().release();
        drop(hold(4, 300_000_000).unwrap());
        let snapshot = governor.snapshot();
        assert!(close(snapshot.spent_usd, 0.4) && close(snapshot.unconfirmed_usd, 0.3));
        assert!(close(snapshot.reserved_usd, 0.0) && close(snapshot.remaining_usd.unwrap(), 0.6));
        assert_eq!(snapshot.calls_by_tier.cheap, 2);
        assert_eq!((snapshot.in_flight, snapshot.rejected), (0, 1));
        assert_eq!(governor.step_cost(step(1)), Some(NanoUsd(100_000_000)));
        assert_eq!(governor.step_cost(step(3)), None);
        assert!(governor.check(NanoUsd(700_000_000)).is_err());
        assert!(!governor.is_below(0.5) && governor.is_below(0.6));
    }

    #[test]
    fn h4_a_resumed_run_goes_on_under_its_cap() {
        let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
        governor.carry_over(NanoUsd(900_000_000));
        let hold = |nano| governor.reserve(CostTier::Cheap, step(1), NanoUsd(nano));
        let refused = hold(200_000_000).unwrap_err();
        assert_eq!(refused.spent, NanoUsd(900_000_000));
        hold(100_000_000).unwrap().settle(NanoUsd(5), NanoUsd::ZERO);
        // What an earlier process spent belongs to no step of this one.
        assert_eq!(governor.step_cost(step(1)), Some(NanoUsd(5)));
        assert!(governor.is_below(0.2));
    }

    /// `11f`, H-4: the history has room for 4,096 steps. A step that waits for its next try while
    /// more than that many others are billed used to come back with a cost of 0.
    #[test]
    fn h4_an_open_step_outlives_any_number_of_others() {
        let governor = DollarBudgetGovernor::new(None).unwrap();
        let bill = |n, nano| {
            let held = governor.reserve(CostTier::Cheap, step(n), NanoUsd(nano));
            held.unwrap().settle(NanoUsd(nano), NanoUsd::ZERO);
        };
        let others = |from: u32| (from..from + 2 * STEPS_MAX as u32).for_each(|n| bill(n, 1));
        // Opened by the run, between two tries of a router, and with a call in flight.
        assert_eq!(governor.open_step(step(0)), None);
        bill(0, 700);
        let between = governor.hold_step(step(1));
        bill(1, 800);
        bill(2, 900);
        let running = governor.reserve(CostTier::Cheap, step(2), NanoUsd(50));
        bill(3, 1_000);
        others(10);
        assert_eq!(governor.step_cost(step(0)), Some(NanoUsd(700)));
        assert_eq!(governor.step_cost(step(1)), Some(NanoUsd(800)));
        assert_eq!(governor.step_cost(step(2)), Some(NanoUsd(900)));
        assert_eq!(governor.step_cost(step(3)), None, "it was over");
        bill(0, 70);
        bill(1, 80);
        drop(running);
        // Nobody needs these two any more, and the run has recorded the first one.
        drop(between);
        assert_eq!(governor.settle_step(step(0)), Some(NanoUsd(770)));
        assert_eq!(governor.step_cost(step(0)), Some(NanoUsd(770)));
        assert_eq!(governor.step_cost(step(1)), Some(NanoUsd(880)));
        assert_eq!(governor.step_cost(step(2)), Some(NanoUsd(950)));
        assert!(governor.with(|ledger| ledger.open.is_empty()));
        others(100_000);
        assert_eq!(governor.step_cost(step(0)), None);
        assert!(governor.with(|ledger| ledger.steps.values.len() <= STEPS_MAX));
        // A second turn of a step that is known goes on with its cost.
        bill(4, 5);
        assert_eq!(governor.open_step(step(4)), Some(NanoUsd(5)));
    }

    #[test]
    fn a_request_that_never_left_costs_nothing() {
        let governor = DollarBudgetGovernor::new(Some(1.0)).unwrap();
        let billing = Billing {
            remote: false,
            governor: governor.clone(),
            pricing: ModelPricing::FREE,
            tier: CostTier::Cheap,
        };
        drop(billing.reserve(step(1), NanoUsd(7)).unwrap());
        assert_eq!(governor.step_cost(step(1)), None);
        let mut bill = billing.reserve(step(1), NanoUsd(7)).unwrap();
        bill.sent();
        drop(bill);
        assert_eq!(governor.step_cost(step(1)), Some(NanoUsd(7)));
    }

    #[test]
    fn free_calls_run_after_the_cap_is_gone() {
        let governor = DollarBudgetGovernor::new(Some(0.0)).unwrap();
        assert!(
            governor
                .reserve(CostTier::Cheap, step(1), NanoUsd(1))
                .is_err()
        );
        let free = governor.reserve(CostTier::Local, step(2), NanoUsd::ZERO);
        free.unwrap().settle(NanoUsd::ZERO, NanoUsd::ZERO);
        assert_eq!(governor.snapshot().calls_by_tier.local, 1);
    }

    #[test]
    fn threads_cannot_overdraw() {
        let governor = DollarBudgetGovernor::new(Some(0.001)).unwrap();
        std::thread::scope(|scope| {
            for thread in 0..8u32 {
                let governor = &governor;
                scope.spawn(move || {
                    for n in 0..500 {
                        let id = step(thread * 1000 + n);
                        if let Ok(held) = governor.reserve(CostTier::Cheap, id, NanoUsd(700)) {
                            held.settle(NanoUsd(700), NanoUsd::ZERO);
                        }
                    }
                });
            }
        });
        let snapshot = governor.snapshot();
        // 1428 * 700 <= 1,000,000 < 1429 * 700.
        assert_eq!(snapshot.calls_by_tier.cheap, 1428);
        assert_eq!(snapshot.rejected, 4000 - 1428);
        assert!(snapshot.spent_usd <= snapshot.max_usd.unwrap());
    }

    #[test]
    fn h3_a_price_is_free_only_if_somebody_says_so() {
        let capped = CostPolicy {
            governor: DollarBudgetGovernor::new(Some(1.0)).unwrap(),
            ..CostPolicy::default()
        };
        let local = crate::fake::descriptor("m", BackendKind::Vllm);
        let billing = Billing::new(&capped, ProviderPreset::Local, &local, false).unwrap();
        assert_eq!(billing.pricing, ModelPricing::FREE);
        assert_eq!(billing.tier, CostTier::Local);

        let mut remote = crate::fake::descriptor("m", BackendKind::RemoteApi);
        // The cap makes no difference: without one, an unknown cost would only go unseen.
        for policy in [&capped, &CostPolicy::default()] {
            for provider in [
                ProviderPreset::Local,
                ProviderPreset::Custom,
                ProviderPreset::OpenRouter,
                ProviderPreset::Together,
            ] {
                assert!(Billing::new(policy, provider, &remote, true).is_err());
            }
        }
        let stated = CostPolicy {
            pricing: Some(ModelPricing::FREE),
            ..CostPolicy::default()
        };
        let billing = Billing::new(&stated, ProviderPreset::Custom, &remote, true).unwrap();
        assert_eq!(billing.pricing, ModelPricing::FREE);

        remote.price.completion = MicroUsd(9_000_000);
        let billing = Billing::new(&capped, ProviderPreset::Custom, &remote, true).unwrap();
        assert_eq!(billing.pricing.completion, NanoUsd(9_000_000_000));
        assert_eq!(billing.tier, CostTier::Frontier);
    }

    #[test]
    fn a_descriptor_from_the_catalog_keeps_the_cached_rate() {
        for entry in CATALOG {
            let model = entry.provider.descriptor("m", entry.model, 1000);
            let policy = CostPolicy::default();
            let billing = Billing::new(&policy, entry.provider, &model, true).unwrap();
            assert_eq!(billing.pricing, entry.pricing, "{}", entry.model);
            assert_eq!(billing.tier, entry.tier, "{}", entry.model);
            assert!(entry.pricing.cached_prompt <= entry.pricing.prompt);
        }
        let free = catalog_price(ProviderPreset::OpenRouter, "a/b:free").unwrap();
        assert!(free.0.is_free());
    }

    #[test]
    fn memory_is_bounded() {
        let mut recent = Recent::default();
        for n in 0..10_000 {
            recent.insert(step(n % 6000), n);
            if n % 3 == 0 {
                recent.remove(step(n % 6000));
            }
        }
        assert!(recent.values.len() <= STEPS_MAX && recent.order.len() <= STEPS_MAX);
        assert_eq!(recent.get(step(9_998 % 6000)), Some(&9_998));
    }
}
