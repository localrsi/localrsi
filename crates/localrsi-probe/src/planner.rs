//! PRD section 3 as a pure function. Integer arithmetic, so every platform gets the same plan.

use localrsi_types::{
    hardware::*,
    inference::{BackendKind, ModelDescriptor},
    schema,
};

use crate::catalog::QWEN3_30B_A3B;

const GIB: u64 = 1 << 30;
/// Context every slot is planned for.
const CONTEXT: u32 = 8_192;
/// More slots than this never help one server (PRD §3.4).
const MAX_SLOTS: u64 = 128;
/// Smaller models run the swarm only where nothing else fits.
const SWARM_MIN_PARAMETERS_MILLIONS: u32 = 8_000;
/// Planning assumption for machines without a GPU: one slot per 4 fast cores.
const CORES_PER_CPU_SLOT: u32 = 4;
/// Unsloth's published QLoRA need for Qwen3-30B-A3B.
const QWEN3_30B_A3B_SFT_BYTES: u64 = 17_500_000_000;

/// Implements [`TierPlanner`].
#[derive(Debug, Default)]
pub struct TablePlanner;

fn percent(bytes: u64, percent: u64) -> u64 {
    (u128::from(bytes) * u128::from(percent) / 100) as u64
}

/// `0.85 G - 1 GiB`.
pub(crate) fn inference_budget(ceiling: u64) -> u64 {
    percent(ceiling, 85).saturating_sub(GIB)
}

/// `0.80 G`.
pub(crate) fn training_budget(ceiling: u64) -> u64 {
    percent(ceiling, 80)
}

/// `(K_full C + K_win min(C, window)) q + S_fixed`.
pub(crate) fn slot_bytes(model: &ModelDescriptor, kv_4bit: bool) -> u64 {
    let shape = &model.footprint;
    let context = CONTEXT.min(model.context_tokens);
    let kv = shape
        .kv_full_bytes_per_token
        .saturating_mul(context.into())
        .saturating_add(
            shape
                .kv_window_bytes_per_token
                .saturating_mul(context.min(shape.window_tokens).into()),
        );
    // 4 bits plus the scale and bias of each group: 4.5 of 16 bits, or 9/32.
    let kv = if kv_4bit { kv / 32 * 9 } else { kv };
    kv.saturating_add(shape.fixed_bytes_per_slot)
}

/// `None` when the weights alone exceed the budget.
pub(crate) fn slots(model: &ModelDescriptor, budget: u64, kv_4bit: bool) -> Option<u64> {
    let free = budget.checked_sub(model.footprint.weights_bytes)?;
    Some(free / slot_bytes(model, kv_4bit).max(1))
}

/// PRD §3.3. The capability alone is not enough: `mlx-lm` stops batching with a quantized cache,
/// and vLLM is not assumed to have one.
fn plans_4bit_kv(model: &ModelDescriptor) -> bool {
    model.capabilities.kv_4bit && !matches!(model.backend, BackendKind::MlxLm | BackendKind::Vllm)
}

fn runs_locally(model: &ModelDescriptor) -> bool {
    !matches!(
        model.backend,
        BackendKind::RemoteApi
            | BackendKind::ClusterShard
            | BackendKind::Fake
            | BackendKind::Replay
    )
}

/// Peak GPU memory of one training step (PRD §3.1). `None` for tiers that do not train.
fn training_need(model: &ModelDescriptor, tier: ResearchTier, apple: bool) -> Option<u64> {
    // QLoRA GRPO needs about 1 GB per billion parameters.
    let grpo = u64::from(model.parameters_millions) * 1_000_000;
    let need = match tier {
        ResearchTier::Tier1Rft if model.id == QWEN3_30B_A3B => QWEN3_30B_A3B_SFT_BYTES,
        ResearchTier::Tier1Rft => percent(grpo, 82),
        ResearchTier::Tier2Grpo => grpo,
        ResearchTier::Tier3SelfPlay => percent(grpo, 115),
        ResearchTier::Tier0Gepa | ResearchTier::Tier4Cluster | ResearchTier::Tier5CloudBurst => {
            return None;
        }
    };
    // Safety factor for MLX.
    Some(if apple { percent(need, 150) } else { need })
}

fn is_tight(need: u64, budget: u64) -> bool {
    need > percent(budget, 90)
}

fn is_apple(profile: &HardwareProfile) -> bool {
    matches!(profile.accelerator, Accelerator::AppleGpu { .. })
}

/// Every model that can train at `tier`, in catalog order.
pub(crate) fn trainable(
    profile: &HardwareProfile,
    catalog: &[ModelDescriptor],
    tier: ResearchTier,
) -> Vec<TierAssignment> {
    let budget = gpu_ceiling(profile).map_or(0, training_budget);
    catalog
        .iter()
        .filter(|model| runs_locally(model))
        .filter_map(|model| {
            let need = training_need(model, tier, is_apple(profile))?;
            (need <= budget).then(|| TierAssignment {
                tier,
                model: model.id.clone(),
                estimated_peak_bytes: need,
                tight: is_tight(need, budget),
            })
        })
        .collect()
}

fn gpu_ceiling(profile: &HardwareProfile) -> Option<u64> {
    match profile.accelerator {
        Accelerator::None => None,
        Accelerator::AppleGpu { .. } | Accelerator::Nvidia { .. } => {
            profile.gpu_ceiling.map(|ceiling| ceiling.bytes)
        }
    }
}

struct Swarm<'a> {
    model: &'a ModelDescriptor,
    kv_4bit: bool,
    slots: u32,
}

/// The model with the most fp16 slots, among those large enough to be useful Scouts. On a GPU
/// this picks Muse Glimmer wherever its weights leave room, as PRD §3.5 does.
fn choose_swarm<'a>(
    profile: &HardwareProfile,
    catalog: &'a [ModelDescriptor],
    budget: u64,
) -> Option<Swarm<'a>> {
    let fitting = || {
        catalog.iter().filter_map(|model| {
            let effective = slots(model, budget, plans_4bit_kv(model))?;
            (runs_locally(model) && effective > 0)
                .then(|| (model, slots(model, budget, false).unwrap_or(0), effective))
        })
    };
    let on_cpu = gpu_ceiling(profile).is_none();
    let (model, full, effective) = if on_cpu {
        // Speed is the limit, so the smallest model.
        fitting().min_by_key(|(model, ..)| model.parameters_millions)?
    } else {
        fitting()
            .filter(|(model, ..)| model.parameters_millions >= SWARM_MIN_PARAMETERS_MILLIONS)
            .max_by_key(|(model, full, _)| (*full, model.parameters_millions))
            .or_else(|| fitting().max_by_key(|(model, ..)| model.parameters_millions))?
    };
    // A quantized cache costs accuracy, so only where fp16 leaves slots unused.
    let kv_4bit = plans_4bit_kv(model) && full < MAX_SLOTS;
    let cap = if on_cpu {
        u64::from(profile.performance_cores / CORES_PER_CPU_SLOT).max(1)
    } else {
        MAX_SLOTS
    };
    let slots = if kv_4bit { effective } else { full }.min(cap);
    Some(Swarm {
        model,
        kv_4bit,
        slots: slots as u32,
    })
}

fn gib(bytes: u64) -> String {
    let tenths = (u128::from(bytes) * 10 + u128::from(GIB / 2)) / u128::from(GIB);
    format!("{}.{} GiB", tenths / 10, tenths % 10)
}

/// The cheapest model that is larger than the assigned one and does not fit.
fn next_step<'a>(
    catalog: &'a [ModelDescriptor],
    assigned: Option<&str>,
    budget: u64,
    need: impl Fn(&ModelDescriptor) -> Option<u64>,
) -> Option<(&'a ModelDescriptor, u64)> {
    let size = catalog
        .iter()
        .find(|model| Some(model.id.as_str()) == assigned)
        .map_or(0, |model| model.parameters_millions);
    catalog
        .iter()
        .filter(|model| runs_locally(model) && model.parameters_millions > size)
        .filter_map(|model| Some((model, need(model)?)))
        .filter(|(_, need)| *need > budget)
        .min_by_key(|(_, need)| *need)
}

const TRAINING_TIERS: [ResearchTier; 3] = [
    ResearchTier::Tier1Rft,
    ResearchTier::Tier2Grpo,
    ResearchTier::Tier3SelfPlay,
];

impl TierPlanner for TablePlanner {
    fn plan(&self, profile: &HardwareProfile, catalog: &[ModelDescriptor]) -> TierPlan {
        let ceiling = gpu_ceiling(profile);
        // Without a GPU the model shares RAM with everything else: half of it is the ceiling.
        let inference_budget = inference_budget(ceiling.unwrap_or(profile.ram_bytes / 2));
        let training_budget = ceiling.map_or(0, training_budget);
        let swarm = choose_swarm(profile, catalog, inference_budget);

        let mut assignments = vec![];
        let mut blocked = vec![];

        let one_slot = |model: &ModelDescriptor| {
            Some(
                model
                    .footprint
                    .weights_bytes
                    .saturating_add(slot_bytes(model, plans_4bit_kv(model))),
            )
        };
        let assign_swarm = |tier| {
            swarm.as_ref().map(|swarm| {
                let need = one_slot(swarm.model).unwrap_or(u64::MAX);
                TierAssignment {
                    tier,
                    model: swarm.model.id.clone(),
                    estimated_peak_bytes: need,
                    tight: is_tight(need, inference_budget),
                }
            })
        };
        assignments.extend(assign_swarm(ResearchTier::Tier0Gepa));
        let swarm_model = swarm.as_ref().map(|swarm| swarm.model.id.clone());
        if let Some((model, need)) =
            next_step(catalog, swarm_model.as_deref(), inference_budget, one_slot)
        {
            let memory = if ceiling.is_some() {
                "GPU memory"
            } else {
                "RAM"
            };
            blocked.push(BlockedTier {
                tier: ResearchTier::Tier0Gepa,
                constraint: format!(
                    "{memory}: {} has {} of weights against an inference budget of {}",
                    model.id,
                    gib(model.footprint.weights_bytes),
                    gib(inference_budget)
                ),
                needed_bytes: Some(need),
                available_bytes: Some(inference_budget),
            });
        }

        for tier in TRAINING_TIERS {
            if ceiling.is_none() {
                blocked.push(BlockedTier {
                    tier,
                    constraint: "GPU: training needs Apple Silicon or an NVIDIA card".to_owned(),
                    needed_bytes: None,
                    available_bytes: None,
                });
                continue;
            }
            let size = |assignment: &TierAssignment| {
                catalog
                    .iter()
                    .find(|model| model.id == assignment.model)
                    .map(|model| model.parameters_millions)
            };
            let largest = trainable(profile, catalog, tier)
                .into_iter()
                .max_by_key(size);
            let need = |model: &ModelDescriptor| training_need(model, tier, is_apple(profile));
            let assigned = largest.as_ref().map(|assignment| assignment.model.as_str());
            if let Some((model, need)) = next_step(catalog, assigned, training_budget, need) {
                blocked.push(BlockedTier {
                    tier,
                    constraint: format!(
                        "GPU memory: training {} needs {} against a budget of {}",
                        model.id,
                        gib(need),
                        gib(training_budget)
                    ),
                    needed_bytes: Some(need),
                    available_bytes: Some(training_budget),
                });
            }
            assignments.extend(largest);
        }

        // Mode 4A only asks a machine to generate text. `RdmaStatus::blockers` covers Mode 4B.
        assignments.extend(assign_swarm(ResearchTier::Tier4Cluster));
        blocked.push(BlockedTier {
            tier: ResearchTier::Tier5CloudBurst,
            constraint: "Consent: rented GPUs need explicit egress consent and a spend cap"
                .to_owned(),
            needed_bytes: None,
            available_bytes: None,
        });

        TierPlan {
            schema_version: schema::TIER_PLAN,
            context_tokens: swarm
                .as_ref()
                .map_or(0, |swarm| CONTEXT.min(swarm.model.context_tokens)),
            kv_4bit: swarm.as_ref().is_some_and(|swarm| swarm.kv_4bit),
            slots: swarm.as_ref().map_or(0, |swarm| swarm.slots),
            swarm_model,
            inference_budget_bytes: inference_budget,
            training_budget_bytes: training_budget,
            assignments,
            blocked,
        }
    }
}

/// Checks a training job against the budget and against the memory that is free right now, before
/// anything is loaded. Returns the estimated peak.
///
/// It refuses early what cannot work. The measured step of FR-069 still decides what does.
pub fn training_preflight(
    profile: &HardwareProfile,
    model: &ModelDescriptor,
    tier: ResearchTier,
    host: &HostSample,
) -> Result<u64, BlockedTier> {
    let refuse = |constraint: String, needed_bytes, available_bytes| BlockedTier {
        tier,
        constraint,
        needed_bytes,
        available_bytes,
    };
    let Some(need) = training_need(model, tier, is_apple(profile)) else {
        return Err(refuse("Tier: it does not train a model".into(), None, None));
    };
    let Some(ceiling) = gpu_ceiling(profile) else {
        let constraint = "GPU: training needs Apple Silicon or an NVIDIA card".into();
        return Err(refuse(constraint, Some(need), None));
    };
    let budget = training_budget(ceiling);
    if need > budget {
        let constraint = format!(
            "GPU memory: training {} needs {} against a budget of {}",
            model.id,
            gib(need),
            gib(budget)
        );
        return Err(refuse(constraint, Some(need), Some(budget)));
    }
    // Unified memory: what other programs hold would have to be swapped out. An NVIDIA ceiling
    // is free memory already.
    if let Some(available) = host.available_bytes
        && is_apple(profile)
        && need > available
    {
        let constraint = format!(
            "Free memory: training {} needs {} and {} is available. Close other programs",
            model.id,
            gib(need),
            gib(available)
        );
        return Err(refuse(constraint, Some(need), Some(available)));
    }
    Ok(need)
}
