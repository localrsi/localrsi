//! `localrsi probe` (PRD section 2.3, FR-001 to FR-004).

use std::time::Instant;

use futures_util::StreamExt;
use localrsi_probe::{SystemProbe, TablePlanner};
use localrsi_types::{
    hardware::{Accelerator, HardwareProbe, HardwareProfile, ResearchTier, TierPlan, TierPlanner},
    id::StepId,
    inference::{ChatMessage, ChatRole, CompletionChunk, CompletionRequest, SamplingParams},
    num::FiniteF64,
    redact::Redacted,
    schema,
};
use serde::Serialize;

use crate::{app::App, cli::Exit};

const GIB: f64 = (1u64 << 30) as f64;

#[derive(Serialize)]
struct ProbeReport<'a> {
    schema_version: u32,
    hardware: &'a HardwareProfile,
    plan: &'a TierPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode: Option<Decode>,
}

#[derive(Debug, Clone, Serialize)]
struct Decode {
    model: String,
    completion_tokens: u32,
    seconds: f64,
    tokens_per_second: f64,
}

/// The profile of this machine and its plan, for the commands that need them.
pub async fn detect() -> anyhow::Result<(HardwareProfile, TierPlan)> {
    let profile = SystemProbe.profile().await?;
    let plan = TablePlanner.plan(&profile, &localrsi_probe::catalog());
    Ok((profile, plan))
}

pub async fn run(app: &App, bench: bool) -> anyhow::Result<Exit> {
    let (hardware, plan) = detect().await?;
    let decode = if bench {
        match decode(app, &hardware, &plan).await {
            Ok(decode) => Some(decode),
            Err(error) => {
                app.note(format!("decode benchmark skipped: {error:#}"));
                None
            }
        }
    } else {
        None
    };
    app.emit(&ProbeReport {
        schema_version: 1,
        hardware: &hardware,
        plan: &plan,
        decode: decode.clone(),
    })?;
    app.say(table(&hardware, &plan, decode.as_ref()));
    Ok(Exit::Success)
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB)
}

fn tier_name(tier: ResearchTier) -> &'static str {
    match tier {
        ResearchTier::Tier0Gepa => "Tier 0 (GEPA)",
        ResearchTier::Tier1Rft => "Tier 1 (RFT)",
        ResearchTier::Tier2Grpo => "Tier 2 (GRPO)",
        ResearchTier::Tier3SelfPlay => "Tier 3 (self-play)",
        ResearchTier::Tier4Cluster => "Tier 4 (cluster)",
        ResearchTier::Tier5CloudBurst => "Tier 5 (cloud burst)",
    }
}

fn table(hardware: &HardwareProfile, plan: &TierPlan, decode: Option<&Decode>) -> String {
    let chip = match &hardware.accelerator {
        Accelerator::AppleGpu { chip, gpu_cores } => format!("{chip}, {gpu_cores} GPU cores"),
        Accelerator::Nvidia { name, count, .. } => format!("{count} x {name}"),
        Accelerator::None => "no GPU".to_owned(),
    };
    let thunderbolt = match hardware.rdma.thunderbolt_generation {
        0 => "no Thunderbolt".to_owned(),
        generation => format!("Thunderbolt {generation} class"),
    };
    let mut lines = vec![format!(
        "Hardware    {chip}, {} unified, {} + {} cores, {thunderbolt}",
        gib(hardware.ram_bytes),
        hardware.performance_cores,
        hardware.efficiency_cores
    )];
    lines.push(match hardware.gpu_ceiling {
        Some(ceiling) => format!(
            "GPU ceiling {} ({})",
            gib(ceiling.bytes),
            if ceiling.measured {
                "measured"
            } else {
                "estimated from RAM"
            }
        ),
        None => "GPU ceiling none".to_owned(),
    });
    let backends: Vec<String> = hardware
        .backends
        .iter()
        .map(|backend| {
            let at = backend
                .endpoint
                .as_deref()
                .unwrap_or("installed, not running");
            format!("{:?} ({at})", backend.kind)
        })
        .collect();
    lines.push(format!(
        "Backends    {}",
        if backends.is_empty() {
            "none found".to_owned()
        } else {
            backends.join(", ")
        }
    ));
    lines.push(match &plan.swarm_model {
        Some(model) => format!(
            "Inference   {model}: {} slots at {} context{}, budget {}",
            plan.slots,
            plan.context_tokens,
            if plan.kv_4bit { " with 4-bit KV" } else { "" },
            gib(plan.inference_budget_bytes)
        ),
        None => "Inference   no catalog model fits this machine".to_owned(),
    });
    for assignment in &plan.assignments {
        lines.push(format!(
            "Supported   {} on {}, peak {}{}",
            tier_name(assignment.tier),
            assignment.model,
            gib(assignment.estimated_peak_bytes),
            if assignment.tight { " (tight)" } else { "" }
        ));
    }
    for blocked in &plan.blocked {
        lines.push(format!(
            "Blocked     {}: {}",
            tier_name(blocked.tier),
            blocked.constraint
        ));
    }
    lines.push(
        if hardware.rdma.thunderbolt_generation >= 5 && hardware.rdma.os_supported {
            "Cluster     Async LAN supported. RDMA possible over Thunderbolt 5".to_owned()
        } else {
            "Cluster     Async LAN supported. RDMA unavailable: needs Thunderbolt 5".to_owned()
        },
    );
    if let Some(decode) = decode {
        lines.push(format!(
            "Decode      {}: {:.1} tokens/s ({} tokens in {:.2} s)",
            decode.model, decode.tokens_per_second, decode.completion_tokens, decode.seconds
        ));
    }
    lines.join("\n")
}

/// One request of 128 tokens to the planned model on the first running server (`--bench`).
async fn decode(app: &App, hardware: &HardwareProfile, plan: &TierPlan) -> anyhow::Result<Decode> {
    let args = crate::cli::BackendArgs {
        provider: crate::cli::ProviderArg::Local,
        endpoint: None,
        api_key_env: None,
        max_dollars: None,
        hybrid_frontier: None,
    };
    let backends = crate::model::connect(app, &args, None, Some(hardware), Some(plan)).await?;
    let backend = backends.primary;
    let model = backend.descriptor().clone();
    let request = CompletionRequest {
        schema_version: schema::COMPLETION_REQUEST,
        step_id: StepId::derive(&[b"probe-bench"]),
        model: model.backend_model.clone(),
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: Redacted::literal("Count from one to one hundred in words."),
            tool_call_id: None,
        }],
        sampling: SamplingParams {
            temperature: FiniteF64::ZERO,
            top_p: FiniteF64::new(1.0)?,
            max_tokens: 128,
            stop: Vec::new(),
            seed: None,
        },
        json_schema: None,
        token_logprobs: false,
        adapter: None,
        deadline_ms: 120_000,
        hint: None,
    };
    let started = Instant::now();
    let mut stream = backend.complete(request).await?;
    let mut tokens = 0;
    while let Some(chunk) = stream.next().await {
        if let CompletionChunk::Finished { usage, .. } = chunk? {
            tokens = usage.completion_tokens;
        }
    }
    let seconds = started.elapsed().as_secs_f64().max(1e-9);
    Ok(Decode {
        model: model.id,
        completion_tokens: tokens,
        seconds,
        tokens_per_second: f64::from(tokens) / seconds,
    })
}
