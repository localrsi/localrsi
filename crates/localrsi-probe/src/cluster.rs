//! Which cluster mode a set of machines supports (PRD §3.6).

use localrsi_types::{cluster::ClusterMode, hardware::*, inference::ModelDescriptor};
use serde::{Deserialize, Serialize};

use crate::planner::TablePlanner;

/// Largest full mesh of direct cables.
const MAX_JACCL_NODES: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterAdvice {
    /// [`ClusterMode::JacclDataParallel`] when every machine is eligible, otherwise
    /// [`ClusterMode::AsyncLan`].
    pub mode: ClusterMode,
    /// Index of the machine with the largest training budget. It sets the tier.
    pub trainer: u32,
    /// What the trainer can train, by tier.
    pub training: Vec<TierAssignment>,
    /// The swarm model of the machine with the least inference memory.
    pub rollout_model: Option<String>,
    /// Why Mode B is not available. Empty when it is, but the cabling is only checked by
    /// `cluster jaccl plan`: Mode B needs a direct cable between every pair.
    pub jaccl_blockers: Vec<String>,
}

/// `None` for fewer than two machines.
#[must_use]
pub fn advise_cluster(
    nodes: &[HardwareProfile],
    catalog: &[ModelDescriptor],
) -> Option<ClusterAdvice> {
    if nodes.len() < 2 {
        return None;
    }
    let plans: Vec<TierPlan> = nodes
        .iter()
        .map(|node| TablePlanner.plan(node, catalog))
        .collect();
    // The first of equals, so the answer does not depend on iteration order.
    let (trainer, best) = plans
        .iter()
        .enumerate()
        .rev()
        .max_by_key(|(_, plan)| plan.training_budget_bytes)?;
    let smallest = plans
        .iter()
        .min_by_key(|plan| plan.inference_budget_bytes)?;

    let mut jaccl_blockers: Vec<String> = nodes
        .iter()
        .enumerate()
        .flat_map(|(i, node)| {
            let blockers = node.rdma.blockers.iter();
            blockers.map(move |blocker| format!("machine {}: {blocker}", i + 1))
        })
        .collect();
    if nodes.len() > MAX_JACCL_NODES {
        jaccl_blockers.push(format!(
            "{} machines: Mode B supports 2 to {MAX_JACCL_NODES}",
            nodes.len()
        ));
    }
    Some(ClusterAdvice {
        mode: if jaccl_blockers.is_empty() {
            ClusterMode::JacclDataParallel
        } else {
            ClusterMode::AsyncLan
        },
        trainer: u32::try_from(trainer).unwrap_or(u32::MAX),
        training: best
            .assignments
            .iter()
            .filter(|assignment| {
                matches!(
                    assignment.tier,
                    ResearchTier::Tier1Rft | ResearchTier::Tier2Grpo | ResearchTier::Tier3SelfPlay
                )
            })
            .cloned()
            .collect(),
        rollout_model: smallest.swarm_model.clone(),
        jaccl_blockers,
    })
}
