//! The routing table of `01` section 2.5, as pure functions.

use localrsi_types::{
    error::SwarmError,
    hardware::{ResearchTier, TierPlan},
    id::ContentHash,
    schema,
    specialize::{
        AuditIssueKind, DatasetAuditReport, SpecializeConfig, SpecializePlan,
        SpecializeRoute as Route, TaskKind,
    },
};

use crate::{math::config, preflight::check_tier};

/// TabPFN v2 limits.
pub(crate) const TABPFN_ROWS: usize = 10_000;
pub(crate) const TABPFN_FEATURES: usize = 500;

/// The frozen report has no field for modality. The auditor always reports its near-duplicate
/// scan for a data set with text columns, also when it is clean.
fn has_text(audit: &DatasetAuditReport) -> bool {
    matches!(audit.task, TaskKind::Extraction | TaskKind::Generation)
        || audit
            .issues
            .iter()
            .any(|i| i.kind == AuditIssueKind::NearDuplicates)
}

fn assigned(tiers: &TierPlan, tier: ResearchTier) -> Option<String> {
    tiers
        .assignments
        .iter()
        .find(|a| a.tier == tier)
        .map(|a| a.model.clone())
}

const fn tier(route: Route) -> Option<ResearchTier> {
    match route {
        Route::Gepa => Some(ResearchTier::Tier0Gepa),
        Route::Rft => Some(ResearchTier::Tier1Rft),
        Route::Grpo => Some(ResearchTier::Tier2Grpo),
        Route::Tabular => None,
    }
}

/// Rules from top to bottom; the first match wins. `--route` overrides them and is recorded.
pub(crate) fn choose(
    audit: &DatasetAuditReport,
    settings: &SpecializeConfig,
    tiers: &TierPlan,
) -> Result<SpecializePlan, SwarmError> {
    let text = has_text(audit);
    let (route, reason) = if let Some(route) = settings.route {
        if route == Route::Tabular
            && matches!(audit.task, TaskKind::Extraction | TaskKind::Generation)
        {
            return Err(config(
                "--route tabular needs a class or a number as target",
            ));
        }
        (route, "user_override".to_owned())
    } else if !text {
        (
            Route::Tabular,
            "tabular: features are numeric or categorical and the target is a column".to_owned(),
        )
    } else if audit.split.fit_rows < u64::from(settings.min_rft_examples) {
        (
            Route::Gepa,
            format!(
                "gepa: text input with {} labelled training examples, fewer than {}",
                audit.split.fit_rows, settings.min_rft_examples
            ),
        )
    } else if audit.task == TaskKind::Generation {
        (
            Route::Gepa,
            "gepa: free-form output has no deterministic verifier".to_owned(),
        )
    } else if assigned(tiers, ResearchTier::Tier1Rft).is_some() {
        (
            Route::Rft,
            format!(
                "rft: text input, {} examples, verifiable output, Tier 1 available",
                audit.split.fit_rows
            ),
        )
    } else {
        (
            Route::Gepa,
            "gepa: Tier 1 training is not available on this machine".to_owned(),
        )
    };
    let tier = tier(route);
    let model = tier.and_then(|tier| assigned(tiers, tier));
    if matches!(route, Route::Rft | Route::Grpo)
        && let Some(tier) = tier
    {
        // Only an override can get here without the tier: exit code 5, before anything starts.
        check_tier(tiers, tier, model.as_deref().unwrap_or_default())?;
    }
    Ok(SpecializePlan {
        schema_version: schema::SPECIALIZE_PLAN,
        audit_hash: audit_hash(audit)?,
        route,
        route_reason: reason,
        tier,
        model,
        metric: audit.primary_metric,
        // Needs the weights hash of the served model, so `specialize` fills it in.
        training: None,
    })
}

pub(crate) fn audit_hash(audit: &DatasetAuditReport) -> Result<ContentHash, SwarmError> {
    ContentHash::of_json("localrsi.receipt.v1", audit)
        .map_err(|e| localrsi_types::error::StoreError::Corrupt(e).into())
}

/// What is known once an RFT adapter exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RftEvidence {
    /// The adapter beat its base on Validation, with an interval above zero.
    pub certified: bool,
    /// The last epoch brought no gain on Validation.
    pub plateaued: bool,
}

/// Row 5 of the table: GRPO starts from an RFT adapter that stopped improving. `None` keeps RFT.
pub fn escalate(
    plan: &SpecializePlan,
    task: TaskKind,
    evidence: RftEvidence,
    tiers: &TierPlan,
) -> Option<SpecializePlan> {
    let model = assigned(tiers, ResearchTier::Tier2Grpo)?;
    (plan.route == Route::Rft
        && plan.route_reason != "user_override"
        && evidence.certified
        && evidence.plateaued
        && task != TaskKind::Generation)
        .then(|| SpecializePlan {
            route: Route::Grpo,
            route_reason: "grpo: RFT is certified and has plateaued, Tier 2 available".to_owned(),
            tier: Some(ResearchTier::Tier2Grpo),
            model: Some(model),
            ..plan.clone()
        })
}

#[cfg(test)]
mod tests {
    use localrsi_types::{
        hardware::TierAssignment,
        redact::Redacted,
        specialize::{AuditIssue, AuditSeverity, SplitSizes},
        verify::MetricKind,
    };

    use super::*;
    use crate::{audit::tests::settings, preflight::exit_code};

    fn report(task: TaskKind, text: bool, fit_rows: u64) -> DatasetAuditReport {
        let hash = ContentHash::of_parts("test", &[]);
        DatasetAuditReport {
            schema_version: 1,
            dataset_hash: hash,
            rows: fit_rows,
            task,
            issues: text
                .then(|| AuditIssue {
                    kind: AuditIssueKind::NearDuplicates,
                    severity: AuditSeverity::Info,
                    columns: vec!["body".into()],
                    rows_affected: 0,
                    metric: None,
                    remedy: Redacted::literal(""),
                })
                .into_iter()
                .collect(),
            split_hash: hash,
            split: SplitSizes {
                fit_rows,
                calibration_rows: 0,
                validation_rows: 0,
                vault_rows: 0,
                groups_shared: 0,
            },
            minority_fraction: None,
            primary_metric: MetricKind::Accuracy,
        }
    }

    fn tiers(list: &[ResearchTier]) -> TierPlan {
        TierPlan {
            schema_version: 1,
            swarm_model: None,
            context_tokens: 8_192,
            kv_4bit: false,
            slots: 1,
            inference_budget_bytes: 1 << 34,
            training_budget_bytes: 1 << 34,
            assignments: list
                .iter()
                .map(|tier| TierAssignment {
                    tier: *tier,
                    model: "qwen3-4b".into(),
                    estimated_peak_bytes: 1 << 30,
                    tight: false,
                })
                .collect(),
            blocked: vec![],
        }
    }

    #[test]
    fn fr065_every_row_of_the_table() {
        use ResearchTier::{Tier0Gepa, Tier1Rft, Tier2Grpo};
        let all = tiers(&[Tier0Gepa, Tier1Rft, Tier2Grpo]);
        let small = tiers(&[Tier0Gepa]);
        let cases = [
            (TaskKind::Binary, false, 5_000, &all, Route::Tabular),
            (TaskKind::Forecasting, false, 100, &small, Route::Tabular),
            (TaskKind::Multiclass, true, 199, &all, Route::Gepa),
            (TaskKind::Multiclass, true, 200, &all, Route::Rft),
            (TaskKind::Extraction, false, 300, &all, Route::Rft),
            (TaskKind::Generation, true, 5_000, &all, Route::Gepa),
            (TaskKind::Multiclass, true, 5_000, &small, Route::Gepa),
        ];
        for (task, text, rows, tiers, wanted) in cases {
            let plan = choose(&report(task, text, rows), &settings("y"), tiers).unwrap();
            assert_eq!(plan.route, wanted, "{}", plan.route_reason);
        }
    }

    #[test]
    fn fr065_override_is_recorded_and_still_needs_the_hardware() {
        let mut config = settings("y");
        config.route = Some(Route::Rft);
        let audit = report(TaskKind::Multiclass, true, 10);
        let plan = choose(&audit, &config, &tiers(&[ResearchTier::Tier1Rft])).unwrap();
        assert_eq!(
            (plan.route, plan.route_reason.as_str()),
            (Route::Rft, "user_override")
        );
        let error = choose(&audit, &config, &tiers(&[])).unwrap_err();
        assert_eq!(exit_code(&error), 5);
    }

    #[test]
    fn grpo_needs_a_certified_plateau_and_tier_2() {
        let both = tiers(&[ResearchTier::Tier1Rft, ResearchTier::Tier2Grpo]);
        let plan = choose(
            &report(TaskKind::Multiclass, true, 500),
            &settings("y"),
            &both,
        )
        .unwrap();
        let yes = RftEvidence {
            certified: true,
            plateaued: true,
        };
        assert_eq!(
            escalate(&plan, TaskKind::Multiclass, yes, &both)
                .unwrap()
                .route,
            Route::Grpo
        );
        for (evidence, tiers) in [
            (
                RftEvidence {
                    certified: false,
                    ..yes
                },
                &both,
            ),
            (
                RftEvidence {
                    plateaued: false,
                    ..yes
                },
                &both,
            ),
            (yes, &tiers(&[ResearchTier::Tier1Rft])),
        ] {
            assert!(escalate(&plan, TaskKind::Multiclass, evidence, tiers).is_none());
        }
    }
}
