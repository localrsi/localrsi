//! What the views draw: compact copies of store documents, and sums over a snapshot.

use std::{cmp::Ordering, collections::BTreeMap, sync::Arc};

use localrsi_types::{
    cluster::ClusterNode,
    control::{AgentActivity, SwarmSnapshot},
    hardware::ResearchTier,
    id::{ContentHash, HypothesisId},
    num::PValue,
    specialize::{SpecializeRoute, TrainMethod, TrainingCheckpoint},
    store::RunRecord,
    swarm::{ArchiveCell, HypothesisCandidate, HypothesisStatus, RunConfig, method_tag},
    verify::{CheckId, FalsifierKind, VaultCertificate},
};

use crate::fmt::clean;

/// One row of the findings table.
#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub id: HypothesisId,
    /// `F-0007` after the freeze.
    pub code: Option<String>,
    pub island: u32,
    pub status: HypothesisStatus,
    pub statement: String,
    pub method: &'static str,
    pub p: Option<PValue>,
    pub effect: Option<f64>,
    pub n: u64,
}

impl From<&HypothesisCandidate> for Finding {
    fn from(source: &HypothesisCandidate) -> Self {
        let test = source.discovery.as_ref();
        Self {
            id: source.hypothesis_id,
            code: source.finding.as_deref().map(clean),
            island: source.island,
            status: source.status,
            statement: clean(source.claim.statement.get()),
            method: method_tag(&source.claim.test),
            p: test.map(|t| t.p),
            effect: test.and_then(|t| t.effect).map(|e| e.value.get()),
            n: test.map_or(0, |t| t.n),
        }
    }
}

/// `None` sorts last.
pub fn by_p(a: &Finding, b: &Finding) -> Ordering {
    let key = |f: &Finding| f.p.map_or(f64::INFINITY, PValue::log10_p);
    key(a).total_cmp(&key(b)).then(a.id.cmp(&b.id))
}

/// Closest to a certificate first.
#[must_use]
pub const fn status_rank(status: HypothesisStatus) -> u8 {
    match status {
        HypothesisStatus::Certified => 0,
        HypothesisStatus::Finalist => 1,
        HypothesisStatus::VaultRejected => 2,
        HypothesisStatus::Survived => 3,
        HypothesisStatus::Candidate => 4,
        HypothesisStatus::Refuted => 5,
        HypothesisStatus::Unsupported => 6,
        HypothesisStatus::Registered => 7,
        HypothesisStatus::Abandoned => 8,
        HypothesisStatus::Implicit => 9,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Elite {
    pub island: u32,
    pub niche: String,
    pub effect: u8,
    pub complexity: u8,
    pub score: f64,
    pub id: HypothesisId,
}

impl From<&ArchiveCell> for Elite {
    fn from(cell: &ArchiveCell) -> Self {
        Self {
            island: cell.key.island,
            niche: clean(&format!("{}/{}", cell.key.entity, cell.key.measure_family)),
            effect: cell.key.effect_band.min(9),
            complexity: cell.key.complexity_band.min(3),
            score: cell.score.get(),
            id: cell.elite,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GridAxis {
    #[default]
    Niche,
    Complexity,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GridRow {
    pub label: String,
    /// Best score per effect band.
    pub best: [Option<f64>; 10],
    pub top: (f64, HypothesisId),
}

/// The archive projected on two of its axes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Grid {
    pub rows: Vec<GridRow>,
    pub occupied: usize,
}

impl Grid {
    #[must_use]
    pub fn build(elites: &[Elite], island: Option<u32>, axis: GridAxis) -> Self {
        let mut rows: BTreeMap<String, GridRow> = BTreeMap::new();
        for elite in elites
            .iter()
            .filter(|e| island.is_none_or(|i| i == e.island))
        {
            let label = match axis {
                GridAxis::Niche => elite.niche.clone(),
                GridAxis::Complexity => format!("complexity {}", elite.complexity),
            };
            let row = rows.entry(label.clone()).or_insert_with(|| GridRow {
                label,
                best: [None; 10],
                top: (elite.score, elite.id),
            });
            if elite.score > row.top.0 {
                row.top = (elite.score, elite.id);
            }
            if let Some(slot) = row.best.get_mut(usize::from(elite.effect)) {
                *slot = Some(slot.map_or(elite.score, |s| s.max(elite.score)));
            }
        }
        let rows: Vec<GridRow> = rows.into_values().collect();
        let occupied = rows.iter().flat_map(|r| &r.best).flatten().count();
        Self { rows, occupied }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Freeze {
    pub hash: ContentHash,
    pub finalists: u64,
    pub m_run: u64,
}

/// Everything the poller reads, replaced as a whole.
#[derive(Debug, Clone, Default)]
pub struct StoreView {
    pub record: Option<RunRecord>,
    /// Without `Registered`, `Unsupported` and `Implicit`, which are only counted in M.
    pub findings: Vec<Finding>,
    /// Before the limit on rows.
    pub findings_total: usize,
    pub elites: Vec<Elite>,
    pub freeze: Option<Freeze>,
    /// Empty until the gate has committed all of them in one transaction.
    pub certificates: Vec<VaultCertificate>,
    pub checkpoint: Option<TrainingCheckpoint>,
    pub nodes: Vec<ClusterNode>,
    /// Built from the store when no live snapshot exists.
    pub snapshot: Option<Arc<SwarmSnapshot>>,
    pub error: Option<String>,
}

impl StoreView {
    #[must_use]
    pub fn certificate(&self, id: HypothesisId) -> Option<&VaultCertificate> {
        self.certificates.iter().find(|c| c.hypothesis_id == id)
    }
}

/// Tier whose algorithm this run trains with. `None` for `discover` and tabular models.
#[must_use]
pub fn active_tier(config: &RunConfig) -> Option<ResearchTier> {
    match config {
        RunConfig::Discover { .. } => None,
        RunConfig::Specialize { config } => match config.route? {
            SpecializeRoute::Gepa => Some(ResearchTier::Tier0Gepa),
            SpecializeRoute::Rft => Some(ResearchTier::Tier1Rft),
            SpecializeRoute::Grpo => Some(ResearchTier::Tier2Grpo),
            SpecializeRoute::Tabular => None,
        },
        RunConfig::Train { config } => Some(match config.method {
            TrainMethod::Rft | TrainMethod::Dpo { .. } | TrainMethod::Distill { .. } => {
                ResearchTier::Tier1Rft
            }
            TrainMethod::Grpo { .. } => ResearchTier::Tier2Grpo,
            TrainMethod::SelfPlay { .. } => ResearchTier::Tier3SelfPlay,
        }),
    }
}

#[must_use]
pub const fn tier_label(tier: ResearchTier) -> &'static str {
    match tier {
        ResearchTier::Tier0Gepa => "Tier 0 GEPA",
        ResearchTier::Tier1Rft => "Tier 1 RFT",
        ResearchTier::Tier2Grpo => "Tier 2 GRPO",
        ResearchTier::Tier3SelfPlay => "Tier 3 self-play",
        ResearchTier::Tier4Cluster => "Tier 4 cluster",
        ResearchTier::Tier5CloudBurst => "Tier 5 cloud",
    }
}

#[must_use]
pub const fn falsifier_of(check: CheckId) -> FalsifierKind {
    match check {
        CheckId::RowCountCliff
        | CheckId::MissingPartition
        | CheckId::NullSpike
        | CheckId::DuplicateSurge => FalsifierKind::EtlOutage,
        CheckId::SignReversal | CheckId::Confounded => FalsifierKind::SimpsonParadox,
        CheckId::AvailabilityTime
        | CheckId::WindowOverlap
        | CheckId::SingleFeaturePower
        | CheckId::Determinism
        | CheckId::Missingness
        | CheckId::Identity
        | CheckId::EntityOverlap
        | CheckId::Tautology => FalsifierKind::Leakage,
        CheckId::BelowBaseline | CheckId::TrivialTask => FalsifierKind::NaiveBaseline,
        CheckId::OutlierDriven | CheckId::Underpowered | CheckId::WindowSensitive => {
            FalsifierKind::Fragility
        }
    }
}

#[must_use]
pub const fn falsifier_label(kind: FalsifierKind) -> &'static str {
    match kind {
        FalsifierKind::EtlOutage => "ETL",
        FalsifierKind::SimpsonParadox => "Simpson",
        FalsifierKind::Leakage => "Leakage",
        FalsifierKind::NaiveBaseline => "Baseline",
        FalsifierKind::Fragility => "Fragility",
    }
}

/// Sums over the agent cells. Computed once per snapshot, not per frame.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Totals {
    pub scouts: u32,
    pub skeptics: u32,
    /// Scouts that ever took a turn in rung 0, 1 and 2.
    pub reached: [u32; 3],
    pub by_activity: [u32; 16],
    /// Per position in `SwarmSnapshot::islands`.
    pub pruned: Vec<u32>,
    pub lanes: u32,
    pub lanes_busy: u32,
    pub tokens_per_second: u32,
    /// Mean over routes, weighted by lanes.
    pub cache_hit_milli: Option<u32>,
}

impl Totals {
    #[must_use]
    pub fn of(snapshot: &SwarmSnapshot) -> Self {
        let mut totals = Self {
            pruned: vec![0; snapshot.islands.len()],
            ..Self::default()
        };
        for cell in &snapshot.agents {
            if let Some(slot) = totals.by_activity.get_mut(cell.activity as usize) {
                *slot += 1;
            }
            if cell.skeptic {
                totals.skeptics += 1;
                continue;
            }
            totals.scouts += 1;
            if cell.rung > 0 || cell.activity != AgentActivity::Parked {
                for slot in totals.reached.iter_mut().take(usize::from(cell.rung) + 1) {
                    *slot += 1;
                }
            }
            if cell.activity == AgentActivity::Pruned {
                let island = snapshot
                    .islands
                    .iter()
                    .position(|i| i.island == u32::from(cell.island));
                if let Some(slot) = island.and_then(|i| totals.pruned.get_mut(i)) {
                    *slot += 1;
                }
            }
        }
        let mut weighted = 0u64;
        for route in &snapshot.routes {
            totals.lanes = totals.lanes.saturating_add(route.lanes);
            totals.lanes_busy = totals.lanes_busy.saturating_add(route.lanes_busy);
            totals.tokens_per_second = totals
                .tokens_per_second
                .saturating_add(route.tokens_per_second);
            weighted += u64::from(route.lanes) * u64::from(route.cache_hit_milli.min(1_000));
        }
        totals.cache_hit_milli = weighted
            .checked_div(u64::from(totals.lanes))
            .map(|v| v as u32);
        totals
    }

    #[must_use]
    pub fn activity(&self, activity: AgentActivity) -> u32 {
        self.by_activity
            .get(activity as usize)
            .copied()
            .unwrap_or(0)
    }
}
