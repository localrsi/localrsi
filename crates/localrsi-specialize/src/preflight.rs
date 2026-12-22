//! What a job needs before anything is loaded, and which exit code a refusal gets (`07`, N-13).

use localrsi_types::{
    error::{
        Classify, DataError, ErrorClass, InferenceError, SidecarError, SwarmError, TrainerError,
    },
    hardware::{ResearchTier, TierPlan},
    specialize::{PreflightReport, TrainMethod, TrainRequest},
};

/// The process exit code of `specialize` and `train` for an error (`01`, section 2.2).
///
/// Too little data is 4 and a machine that is too small is 5: the first needs more rows, the
/// second another machine.
#[must_use]
pub fn exit_code(error: &SwarmError) -> u8 {
    use localrsi_types::error::{ClusterError, VerifyError};
    match error {
        SwarmError::Config { .. } => 2,
        SwarmError::Verify(VerifyError::InsufficientData { .. })
        | SwarmError::Data(DataError::Split { .. }) => 4,
        SwarmError::Trainer(
            TrainerError::DoesNotFit { .. }
            | TrainerError::Unsupported { .. }
            | TrainerError::Sidecar(SidecarError::MemoryCeiling { .. }),
        )
        | SwarmError::Cluster(ClusterError::RdmaUnavailable { .. }) => 5,
        SwarmError::Inference(InferenceError::Connect(_)) => 6,
        other if other.class() == ErrorClass::Security => 3,
        _ => 1,
    }
}

/// The hardware tier a training method belongs to.
#[must_use]
pub fn tier_of(method: &TrainMethod) -> ResearchTier {
    match method {
        TrainMethod::Rft | TrainMethod::Dpo { .. } | TrainMethod::Distill { .. } => {
            ResearchTier::Tier1Rft
        }
        TrainMethod::Grpo { .. } => ResearchTier::Tier2Grpo,
        TrainMethod::SelfPlay { .. } => ResearchTier::Tier3SelfPlay,
    }
}

/// Refuses what cannot fit, from the plan alone and before any GPU job starts. Returns the
/// estimated peak. The measured step of FR-069 still decides what fits.
pub fn check_tier(plan: &TierPlan, tier: ResearchTier, model: &str) -> Result<u64, SwarmError> {
    let limit = plan.training_budget_bytes;
    let blocked = plan
        .blocked
        .iter()
        .filter(|b| b.tier == tier)
        .filter_map(|b| b.needed_bytes)
        .min();
    let Some(assigned) = plan.assignments.iter().find(|a| a.tier == tier) else {
        return Err(match blocked {
            Some(needed_bytes) => TrainerError::DoesNotFit {
                needed_bytes,
                limit_bytes: limit,
            },
            None => TrainerError::Unsupported {
                capability: format!("{tier:?} on this machine"),
            },
        }
        .into());
    };
    if assigned.estimated_peak_bytes > limit {
        return Err(TrainerError::DoesNotFit {
            needed_bytes: assigned.estimated_peak_bytes,
            limit_bytes: limit,
        }
        .into());
    }
    if assigned.model != model {
        // The plan names the largest model that fits. Another one is allowed, and the measured
        // step decides, unless the plan already says that it is too large.
        let named = plan
            .blocked
            .iter()
            .find(|b| b.tier == tier && b.constraint.split_whitespace().any(|word| word == model));
        if let Some(needed_bytes) = named.and_then(|b| b.needed_bytes) {
            return Err(TrainerError::DoesNotFit {
                needed_bytes,
                limit_bytes: limit,
            }
            .into());
        }
    }
    Ok(assigned.estimated_peak_bytes)
}

/// FR-069: the peak of one real step against the budget. `Err` carries the numbers for exit 5.
pub fn check_measured(
    request: &TrainRequest,
    report: &PreflightReport,
) -> Result<(), TrainerError> {
    let limit_bytes = request.memory_limit_bytes.min(report.limit_bytes);
    if report.peak_bytes > limit_bytes {
        return Err(TrainerError::DoesNotFit {
            needed_bytes: report.peak_bytes,
            limit_bytes,
        });
    }
    match report.max_command_buffer_ms {
        // FR-075. Close to 5 s the system stops the GPU job.
        Some(ms) if ms >= 2_000 => Err(TrainerError::Unsupported {
            capability: format!("Metal command buffers under 2,000 ms at this size (saw {ms} ms)"),
        }),
        _ => Ok(()),
    }
}

/// Half the micro-batch and twice the accumulation: the effective batch stays the same (TR-53).
/// `None` when one sequence is already the smallest batch.
#[must_use]
pub fn shrink(request: &TrainRequest) -> Option<TrainRequest> {
    let half = request.hyper.batch_size / 2;
    (half > 0).then(|| {
        let mut smaller = request.clone();
        smaller.hyper.gradient_accumulation =
            (request.hyper.batch_size * request.hyper.gradient_accumulation).div_ceil(half);
        smaller.hyper.batch_size = half;
        smaller
    })
}

#[cfg(test)]
mod tests {
    use localrsi_types::hardware::{BlockedTier, TierAssignment};

    use super::*;
    use crate::math::insufficient;

    fn plan() -> TierPlan {
        TierPlan {
            schema_version: 1,
            swarm_model: Some("qwen3-8b".into()),
            context_tokens: 8_192,
            kv_4bit: false,
            slots: 5,
            inference_budget_bytes: 11 << 30,
            training_budget_bytes: 10 << 30,
            assignments: vec![TierAssignment {
                tier: ResearchTier::Tier1Rft,
                model: "qwen3-8b".into(),
                estimated_peak_bytes: 9 << 30,
                tight: true,
            }],
            blocked: vec![
                BlockedTier {
                    tier: ResearchTier::Tier1Rft,
                    constraint: "GPU memory: training mistral-small-24b needs 27.5 GiB against a budget of 10.0 GiB".into(),
                    needed_bytes: Some(27 << 30),
                    available_bytes: Some(10 << 30),
                },
                BlockedTier {
                    tier: ResearchTier::Tier2Grpo,
                    constraint: "GPU memory".into(),
                    needed_bytes: Some(12 << 30),
                    available_bytes: Some(10 << 30),
                },
            ],
        }
    }

    #[test]
    fn n13_memory_is_5_and_too_little_data_is_4() {
        assert!(check_tier(&plan(), ResearchTier::Tier1Rft, "qwen3-8b").is_ok());
        assert!(check_tier(&plan(), ResearchTier::Tier1Rft, "qwen3-4b").is_ok());
        for (tier, model) in [
            (ResearchTier::Tier1Rft, "mistral-small-24b"),
            (ResearchTier::Tier2Grpo, "qwen3-8b"),
            (ResearchTier::Tier3SelfPlay, "qwen3-4b"),
        ] {
            let error = check_tier(&plan(), tier, model).unwrap_err();
            assert_eq!(exit_code(&error), 5, "{error}");
        }
        assert_eq!(exit_code(&insufficient("rft", 200, 12)), 4);
        assert_eq!(
            exit_code(&SwarmError::Config {
                reason: String::new()
            }),
            2
        );
        assert_eq!(exit_code(&DataError::IsolationTooWeak.into()), 3);
        assert_eq!(exit_code(&SwarmError::Cancelled), 1);
    }
}
