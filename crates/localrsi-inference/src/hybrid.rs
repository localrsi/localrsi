//! Cheap models for breadth, a frontier model for the turns that decide something.
//!
//! | Work | Arm |
//! | :--- | :--- |
//! | Scout at rung 0 or 1 | Cheap |
//! | Crossover, finalist (rung 2), Skeptic | Frontier, or what the bandit picks |
//! | Any, with less than `cheap_reserve` of the budget left | Cheap |
//! | Any, when the frontier cannot answer now | Cheap |
//!
//! The shares of the arms follow from the mix of work. Nothing enforces them; what bounds the
//! cost is the [`DollarBudgetGovernor`].

use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use localrsi_types::{
    error::{Classify, ErrorClass, InferenceError},
    id::{ContentHash, StepId},
    inference::{
        CompletionRequest, CompletionStream, InferenceBackend, LoraAdapterRef, ModelDescriptor,
    },
    num::{FiniteF64, UnitF64},
    swarm::AgentRole,
};
use serde::{Deserialize, Serialize};
use tokio::time::Instant;

use crate::{
    budget::{BudgetSnapshot, DollarBudgetGovernor, NanoUsd, Recent},
    failure::millis,
};

/// First rung of the finalists (`08`, section 5.4).
const FINALIST_RUNG: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    Cheap,
    Frontier,
}

/// What a turn is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Work {
    pub role: AgentRole,
    pub rung: u8,
    /// Combines two archive entries into a new hypothesis.
    pub crossover: bool,
}

impl Work {
    #[must_use]
    pub const fn scout(rung: u8) -> Self {
        Self {
            role: AgentRole::Scout,
            rung,
            crossover: false,
        }
    }

    #[must_use]
    pub const fn crossover() -> Self {
        Self {
            role: AgentRole::Scout,
            rung: 0,
            crossover: true,
        }
    }

    #[must_use]
    pub const fn skeptic() -> Self {
        Self {
            role: AgentRole::Skeptic,
            rung: 0,
            crossover: false,
        }
    }

    #[must_use]
    pub const fn is_high_value(self) -> bool {
        self.crossover || self.rung >= FINALIST_RUNG || matches!(self.role, AgentRole::Skeptic)
    }
}

/// Discounted UCB1 on reward per dollar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BanditPolicy {
    /// Weight of an observation after one more. 0.99 remembers about 100 turns.
    pub discount: UnitF64,
    /// 2 is UCB1.
    pub exploration: FiniteF64,
    /// Least cost of a turn. It is the price of a lane: without one, a free model would have
    /// infinite reward per dollar and the frontier would never be used.
    pub cost_floor: NanoUsd,
}

impl Default for BanditPolicy {
    fn default() -> Self {
        Self {
            discount: UnitF64::new(0.99).unwrap_or(UnitF64::ONE),
            exploration: FiniteF64::new(2.0).unwrap_or(FiniteF64::ZERO),
            cost_floor: NanoUsd(1_000_000),
        }
    }
}

/// How high-value work picks its arm.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Routing {
    /// Always the frontier.
    #[default]
    ByRole,
    Bandit(BanditPolicy),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridPolicy {
    pub routing: Routing,
    /// Share of the cap that the frontier leaves for cheap work.
    pub cheap_reserve: UnitF64,
}

impl Default for HybridPolicy {
    fn default() -> Self {
        Self {
            routing: Routing::ByRole,
            cheap_reserve: UnitF64::new(0.1).unwrap_or(UnitF64::ZERO),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteReason {
    Exploratory,
    HighValue,
    Bandit,
    /// Only this arm has the adapter or the log-probabilities that the request needs.
    Requirement,
    /// The budget is nearly used up.
    BudgetReserve,
    /// The frontier could not take the request.
    Fallback,
}

pub struct Routed {
    pub stream: CompletionStream,
    pub arm: Arm,
    pub reason: RouteReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ArmSnapshot {
    /// Turns that this arm answered.
    pub turns: u64,
    /// Discounted number of rewarded turns.
    pub weight: FiniteF64,
    /// Discounted mean of reward per dollar.
    pub reward_per_usd: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridSnapshot {
    pub schema_version: u32,
    pub cheap: ArmSnapshot,
    pub frontier: ArmSnapshot,
    pub fallbacks: u64,
    pub budget: BudgetSnapshot,
}

#[derive(Debug, Clone, Copy, Default)]
struct Estimate {
    weight: f64,
    sum: f64,
}

/// Pure: the same observations in the same order give the same choices.
#[derive(Debug, Default)]
struct Bandit {
    /// Cheap, frontier.
    arms: [Estimate; 2],
    /// Largest recent reward per dollar. UCB1 expects rewards up to 1.
    scale: f64,
}

impl Bandit {
    /// `pending` are turns without a reward yet. They count as tries, so that many turns started
    /// at once do not all explore the same arm.
    fn choose(&self, policy: &BanditPolicy, pending: [usize; 2]) -> Arm {
        let tries = |at: usize| self.arms[at].weight + pending[at] as f64;
        let (cheap, frontier) = (tries(0), tries(1));
        if self.arms.iter().any(|arm| arm.weight <= 0.0) {
            // Something was never seen: take turns.
            return if frontier < cheap {
                Arm::Frontier
            } else {
                Arm::Cheap
            };
        }
        let total = (cheap + frontier).max(1.0).ln();
        let index = |at: usize| {
            let arm = &self.arms[at];
            let bonus = (policy.exploration.get().max(0.0) * total / tries(at)).sqrt();
            arm.sum / arm.weight + self.scale * bonus
        };
        if index(1) > index(0) {
            Arm::Frontier
        } else {
            Arm::Cheap
        }
    }

    fn observe(&mut self, policy: &BanditPolicy, arm: Arm, reward: FiniteF64, cost: NanoUsd) {
        let cost = cost.max(policy.cost_floor).max(NanoUsd(1));
        let value = reward.get() / cost.usd();
        if !value.is_finite() {
            return;
        }
        let discount = policy.discount.get();
        for arm in &mut self.arms {
            arm.weight *= discount;
            arm.sum *= discount;
        }
        self.scale = (self.scale * discount).max(value.abs());
        let arm = &mut self.arms[arm as usize];
        arm.weight += 1.0;
        arm.sum += value;
    }
}

#[derive(Default)]
struct State {
    bandit: Bandit,
    /// Arm of each high-value turn that waits for its reward.
    waiting: Recent<Arm>,
    turns: [u64; 2],
    fallbacks: u64,
}

/// Chooses between two connected backends for every turn. Both have passed their own egress
/// check, and both should share `governor`.
pub struct HybridRouter {
    cheap: Arc<dyn InferenceBackend>,
    frontier: Arc<dyn InferenceBackend>,
    governor: Arc<DollarBudgetGovernor>,
    policy: HybridPolicy,
    state: Mutex<State>,
}

/// Whether the other arm may help. A wrong key or an invalid request must be seen, not hidden.
fn can_fall_back(error: &InferenceError) -> bool {
    // 402: our own budget, or the credit at the provider.
    matches!(error, InferenceError::Http { status: 402, .. })
        || error.class() == ErrorClass::Transient
}

impl HybridRouter {
    #[must_use]
    pub fn new(
        cheap: Arc<dyn InferenceBackend>,
        frontier: Arc<dyn InferenceBackend>,
        governor: Arc<DollarBudgetGovernor>,
        policy: HybridPolicy,
    ) -> Arc<Self> {
        Arc::new(Self {
            cheap,
            frontier,
            governor,
            policy,
            state: Mutex::default(),
        })
    }

    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        f(&mut self.state.lock().unwrap_or_else(PoisonError::into_inner))
    }

    #[must_use]
    pub fn backend(&self, arm: Arm) -> &Arc<dyn InferenceBackend> {
        match arm {
            Arm::Cheap => &self.cheap,
            Arm::Frontier => &self.frontier,
        }
    }

    fn required(&self, request: &CompletionRequest) -> Option<Arm> {
        if let Some(adapter) = request.adapter.as_ref().filter(|a| a.version > 0) {
            let model = self.frontier.descriptor();
            let own = [&model.id, &model.backend_model].contains(&&adapter.base_model);
            return Some(if own { Arm::Frontier } else { Arm::Cheap });
        }
        let traced = self.frontier.descriptor().capabilities.token_logprobs;
        (request.token_logprobs && !traced).then_some(Arm::Cheap)
    }

    /// Notes high-value choices at once, so that turns started together see each other.
    fn choose(&self, work: Work, request: &CompletionRequest) -> (Arm, RouteReason) {
        if let Some(arm) = self.required(request) {
            return (arm, RouteReason::Requirement);
        }
        if !work.is_high_value() {
            return (Arm::Cheap, RouteReason::Exploratory);
        }
        if self.governor.is_below(self.policy.cheap_reserve.get()) {
            return (Arm::Cheap, RouteReason::BudgetReserve);
        }
        let Routing::Bandit(policy) = &self.policy.routing else {
            return (Arm::Frontier, RouteReason::HighValue);
        };
        let arm = self.with(|state| {
            let count = |arm| state.waiting.values().filter(|a| **a == arm).count();
            let pending = [count(Arm::Cheap), count(Arm::Frontier)];
            let arm = state.bandit.choose(policy, pending);
            state.waiting.insert(request.step_id, arm);
            arm
        });
        (arm, RouteReason::Bandit)
    }

    async fn send(
        &self,
        arm: Arm,
        mut request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let backend = self.backend(arm);
        request.model.clone_from(&backend.descriptor().id);
        let stream = backend.complete(request).await?;
        self.with(|state| state.turns[arm as usize] += 1);
        Ok(stream)
    }

    /// Runs `request` on the arm that fits `work`; its `model` is replaced. If the frontier fails
    /// before it answers, the cheap arm gets the request with the time that is left. A stream that
    /// breaks later is the caller's to retry.
    pub async fn complete(
        &self,
        work: Work,
        mut request: CompletionRequest,
    ) -> Result<Routed, InferenceError> {
        let begun = Instant::now();
        let step = request.step_id;
        // What the frontier has billed stays known until the cheap model is done.
        let _open = self.governor.hold_step(step);
        let (arm, mut reason) = self.choose(work, &request);
        if arm == Arm::Frontier {
            // The one place that keeps a second copy of a prompt, until the response starts. The
            // guard of the request goes with it. Without a way back there is nothing to keep.
            let kept = (reason != RouteReason::Requirement).then(|| request.clone());
            let deadline_ms = request.deadline_ms;
            let error = match self.send(arm, request).await {
                Ok(stream) => {
                    return Ok(Routed {
                        stream,
                        arm,
                        reason,
                    });
                }
                Err(error) => error,
            };
            let left = deadline_ms.saturating_sub(millis(begun.elapsed()));
            let kept = kept.filter(|_| can_fall_back(&error) && left > 0);
            let Some(copy) = kept else {
                self.with(|state| state.waiting.remove(step));
                return Err(error);
            };
            tracing::warn!(%step, %error, "the frontier model is not available; using the cheap one");
            request = copy;
            request.deadline_ms = left;
            reason = RouteReason::Fallback;
            self.with(|state| {
                state.fallbacks += 1;
                if state.waiting.get(step).is_some() {
                    state.waiting.insert(step, Arm::Cheap);
                }
            });
        }
        let sent = self.send(Arm::Cheap, request).await;
        let stream = sent.inspect_err(|_| {
            self.with(|state| state.waiting.remove(step));
        })?;
        Ok(Routed {
            stream,
            arm: Arm::Cheap,
            reason,
        })
    }

    /// Reward of a finished turn. Its cost comes from the governor. `false` when the bandit did
    /// not choose this turn, or already has its reward.
    pub fn reward(&self, step: StepId, delta_reward: FiniteF64) -> bool {
        let Some(arm) = self.with(|state| state.waiting.remove(step)) else {
            return false;
        };
        let cost = self.governor.step_cost(step).unwrap_or_default();
        self.observe(arm, delta_reward, cost);
        true
    }

    /// One observation from elsewhere, for example an earlier run.
    pub fn observe(&self, arm: Arm, delta_reward: FiniteF64, cost: NanoUsd) {
        if let Routing::Bandit(policy) = &self.policy.routing {
            self.with(|state| state.bandit.observe(policy, arm, delta_reward, cost));
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> HybridSnapshot {
        let budget = self.governor.snapshot();
        self.with(|state| {
            let finite = |value| FiniteF64::new(value).unwrap_or(FiniteF64::ZERO);
            let arm = |arm: Arm| {
                let seen = state.bandit.arms[arm as usize];
                ArmSnapshot {
                    turns: state.turns[arm as usize],
                    weight: finite(seen.weight),
                    reward_per_usd: finite(seen.sum / seen.weight),
                }
            };
            HybridSnapshot {
                schema_version: 1,
                cheap: arm(Arm::Cheap),
                frontier: arm(Arm::Frontier),
                fallbacks: state.fallbacks,
                budget,
            }
        })
    }

    /// A backend for one kind of work, for callers that know only [`InferenceBackend`].
    #[must_use]
    pub fn lane(self: &Arc<Self>, work: Work) -> Arc<dyn InferenceBackend> {
        let mut descriptor = self.cheap.descriptor().clone();
        if work.is_high_value() {
            let (price, frontier) = (&mut descriptor.price, self.frontier.descriptor().price);
            price.prompt = price.prompt.max(frontier.prompt);
            price.completion = price.completion.max(frontier.completion);
        }
        Arc::new(Lane {
            router: self.clone(),
            work,
            descriptor,
        })
    }
}

/// Describes itself as the cheap model: that one takes every request in the end, and it is the
/// one that adapters are trained for. Only the price is that of the dearer arm that `work` may
/// get, because whoever reserves dollars for a turn does so before an arm is chosen (`11`, H-4).
struct Lane {
    router: Arc<HybridRouter>,
    work: Work,
    descriptor: ModelDescriptor,
}

#[async_trait]
impl InferenceBackend for Lane {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        self.router.cheap.slots()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        self.router.cheap.health().await
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let routed = self.router.complete(self.work, request).await?;
        Ok(routed.stream)
    }

    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        self.router.cheap.load_adapter(adapter).await
    }

    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError> {
        self.router.cheap.unload_adapter(adapter).await
    }

    async fn restart(&self) -> Result<(), InferenceError> {
        self.router.cheap.restart().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(value: f64) -> FiniteF64 {
        FiniteF64::new(value).unwrap()
    }

    /// Plays `turns` turns where each arm has a fixed reward and cost. Returns frontier's share.
    fn play(bandit: &mut Bandit, turns: u32, cheap: (f64, u64), frontier: (f64, u64)) -> f64 {
        let policy = BanditPolicy::default();
        let mut chosen = 0;
        for _ in 0..turns {
            let arm = bandit.choose(&policy, [0, 0]);
            let (reward, cost) = match arm {
                Arm::Cheap => cheap,
                Arm::Frontier => frontier,
            };
            chosen += u32::from(arm == Arm::Frontier);
            bandit.observe(&policy, arm, number(reward), NanoUsd(cost));
        }
        f64::from(chosen) / f64::from(turns)
    }

    #[test]
    fn work_is_sorted_by_role_and_rung() {
        for work in [Work::scout(0), Work::scout(1)] {
            assert!(!work.is_high_value());
        }
        for work in [Work::scout(2), Work::crossover(), Work::skeptic()] {
            assert!(work.is_high_value());
        }
    }

    #[test]
    fn the_bandit_finds_the_better_reward_per_dollar_and_follows_a_change() {
        let (cent, tenth) = (10_000_000, 1_000_000);
        let mut bandit = Bandit::default();
        // Ten times the cost for forty times the reward.
        let share = play(&mut bandit, 300, (0.01, tenth), (0.4, cent));
        assert!(share > 0.8, "{share}");
        // Now both find the same, so the cheap one is worth more.
        play(&mut bandit, 300, (0.4, tenth), (0.4, cent));
        let share = play(&mut bandit, 300, (0.4, tenth), (0.4, cent));
        assert!(share < 0.2 && share > 0.0, "{share}");
    }

    #[test]
    fn a_free_model_is_not_infinitely_good() {
        let mut bandit = Bandit::default();
        // 0.01 per floor of $0.001 against 0.5 per $0.02.
        let share = play(&mut bandit, 300, (0.01, 0), (0.5, 20_000_000));
        assert!(share > 0.7, "{share}");
        assert!(bandit.scale.is_finite());
    }

    #[test]
    fn turns_that_start_together_explore_both_arms() {
        let policy = BanditPolicy::default();
        let mut bandit = Bandit::default();
        let mut pending = [0, 0];
        for _ in 0..10 {
            pending[bandit.choose(&policy, pending) as usize] += 1;
        }
        assert_eq!(pending, [5, 5]);
        bandit.observe(&policy, Arm::Cheap, number(-1.0), NanoUsd(1));
        assert_eq!(bandit.choose(&policy, [0, 0]), Arm::Frontier);
        bandit.observe(&policy, Arm::Frontier, number(f64::MAX), NanoUsd(1));
        assert_eq!(bandit.arms[1].weight, 0.0, "an overflow is not a reward");
    }
}
