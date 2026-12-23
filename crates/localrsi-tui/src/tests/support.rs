//! A made-up swarm, for the tests and for `examples/observatory.rs`. Deterministic: every value
//! follows from the seed and the number of steps.
#![allow(dead_code)]

use std::{
    collections::HashMap,
    future::{Future, ready},
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use localrsi_types::{
    cluster::*,
    control::*,
    data::{QueryLimits, TableRef, VaultIsolation},
    error::{LocalRsiError, StoreError},
    hardware::*,
    id::*,
    inference::{EgressClass, LoraAdapterRef},
    num::{FiniteF64, MicroUsd, PValue, UnitF64},
    program::{CompiledProgram, ProgramHealth},
    redact::Redacted,
    sandbox::SandboxLimits,
    schema,
    specialize::{TrainMetrics, TrainingCheckpoint},
    store::*,
    swarm::*,
    time::UnixMillis,
    verify::*,
};

pub const START: i64 = 1_760_000_000_000;

pub fn run_id() -> RunId {
    RunId::derive(&[b"observatory"])
}

pub fn hash(n: u64) -> ContentHash {
    ContentHash::of_parts("fake", &[&n.to_le_bytes()])
}

pub fn hypothesis(n: u64) -> HypothesisId {
    HypothesisId::derive(&[&n.to_le_bytes()])
}

fn finite(v: f64) -> FiniteF64 {
    FiniteF64::new(v).unwrap_or_default()
}

fn unit(v: f64) -> UnitF64 {
    UnitF64::new(v).unwrap_or_default()
}

pub fn test_result(p: PValue, effect: f64) -> TestResult {
    TestResult {
        test: StatTest::WelchT,
        direction: Direction::TwoSided,
        n: 18_204,
        nulls_dropped: 0,
        statistic: finite(5.1),
        df: Some(finite(812.0)),
        p,
        effect: Some(Effect {
            kind: EffectKind::MeanDifference,
            value: finite(effect),
            ci95_low: finite(effect - 0.1),
            ci95_high: finite(effect + 0.1),
            relative: None,
            standardized: Some(finite(effect)),
        }),
        warnings: vec![],
        input_hash: hash(1),
    }
}

pub fn claim(statement: Redacted<String>) -> Claim {
    Claim {
        statement,
        lineage: ClaimLineage {
            entity: TableRef {
                schema: None,
                name: "orders".to_owned(),
            },
            entity_key: vec!["order_id".to_owned()],
            measure: "refund_rate".to_owned(),
            features: vec!["region".to_owned()],
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal("select 1"),
            transform: None,
            shape: SampleShape::GroupedMoments,
        },
        test: StatTest::WelchT,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Absolute { value: finite(0.1) },
    }
}

const STATEMENTS: [&str; 4] = [
    "Refund rate is higher for orders shipped from the Leipzig warehouse after the carrier change",
    "Weekend sign-ups convert to paid plans less often than weekday sign-ups",
    "Average basket value rises with the number of saved payment methods",
    "Umsatz pro Kunde sinkt nach der 售后 Umstellung in der Region Süd",
];

pub fn candidate(n: u64, status: HypothesisStatus, p: PValue) -> HypothesisCandidate {
    let statement = STATEMENTS
        .get(n as usize % STATEMENTS.len())
        .copied()
        .unwrap_or_default();
    HypothesisCandidate {
        schema_version: schema::HYPOTHESIS,
        hypothesis_id: hypothesis(n),
        finding: matches!(
            status,
            HypothesisStatus::Finalist
                | HypothesisStatus::Certified
                | HypothesisStatus::VaultRejected
        )
        .then(|| format!("F-{n:04}")),
        run_id: run_id(),
        author: AgentId::derive(&[&n.to_le_bytes()]),
        island: n as u32 % 8,
        parents: vec![],
        registration: Registration {
            hypothesis_id: hypothesis(n),
            claim_hash: hash(n),
        },
        claim: claim(Redacted::literal(statement)),
        discovery: Some(test_result(p, 0.42)),
        status,
    }
}

pub fn certificate(
    n: u64,
    isolation: VaultIsolation,
    p: PValue,
    verdict: VaultVerdict,
) -> VaultCertificate {
    let check = |falsifier, verdict| FalsifierResult {
        falsifier,
        applicable: true,
        verdict,
        metrics: Default::default(),
        explanation: Redacted::literal("-"),
        query_receipts: vec![],
    };
    VaultCertificate {
        schema_version: schema::VAULT_CERTIFICATE,
        run_id: run_id(),
        hypothesis_id: hypothesis(n),
        claim_hash: hash(n),
        freeze_hash: hash(900),
        split_hash: hash(901),
        isolation,
        correction: Correction::BenjaminiHochberg,
        alpha: unit(0.05),
        m_run: 12_345,
        m_prior: 6_789,
        look: 2,
        alpha_look: unit(0.0125),
        denominator: 19_134,
        rank: 1,
        discovery: test_result(p, 0.42),
        vault: Some(test_result(p, 0.40)),
        p_used: p,
        p_adjusted: PValue::from_log10((p.log10_p() + 2.0).min(0.0)).unwrap_or(p),
        vault_checks: vec![
            check(FalsifierKind::EtlOutage, Verdict::Pass),
            check(
                FalsifierKind::SimpsonParadox,
                Verdict::Unresolved {
                    reason: "one stratum".to_owned(),
                },
            ),
        ],
        query_receipt: hash(902),
        verdict,
    }
}

pub fn archive() -> Vec<ArchiveCell> {
    let areas = [
        "orders/refund_rate",
        "orders/basket_value",
        "users/conversion",
        "users/retention",
        "tickets/reply_time",
        "sessions/length",
    ];
    let mut random = Random(7);
    let mut cells = Vec::new();
    for n in 0..160 {
        let area = areas.get(n % areas.len()).copied().unwrap_or_default();
        let (entity, measure) = area.split_once('/').unwrap_or_default();
        cells.push(ArchiveCell {
            schema_version: schema::ARCHIVE_CELL,
            run_id: run_id(),
            key: CellKey {
                island: random.below(8) as u32,
                entity: entity.to_owned(),
                measure_family: measure.to_owned(),
                method: "welch_t".to_owned(),
                effect_band: random.below(8) as u8,
                complexity_band: random.below(4) as u8,
            },
            elite: hypothesis(n as u64),
            score: finite(random.below(1_000) as f64 / 1_000.0),
            visits: 1,
        });
    }
    cells
}

pub fn hardware(chip: &str, thunderbolt: u8) -> HardwareProfile {
    HardwareProfile {
        schema_version: schema::HARDWARE_PROFILE,
        os: "macos".to_owned(),
        os_version: "27.3".to_owned(),
        arch: "aarch64".to_owned(),
        performance_cores: 12,
        efficiency_cores: 4,
        ram_bytes: 128_000_000_000,
        free_disk_bytes: 900_000_000_000,
        accelerator: Accelerator::AppleGpu {
            chip: chip.to_owned(),
            gpu_cores: 40,
        },
        gpu_ceiling: Some(MemoryCeiling {
            bytes: 96_000_000_000,
            measured: true,
        }),
        rdma: RdmaStatus {
            thunderbolt_generation: thunderbolt,
            os_supported: true,
            enabled: Some(thunderbolt >= 5),
            devices: vec!["rdma_en2".to_owned()],
            blockers: if thunderbolt >= 5 {
                vec![]
            } else {
                vec!["Thunderbolt 5 is required".to_owned()]
            },
        },
        backends: vec![],
    }
}

pub fn plan() -> TierPlan {
    TierPlan {
        schema_version: schema::TIER_PLAN,
        swarm_model: Some("qwen3-8b-4bit".to_owned()),
        context_tokens: 32_768,
        kv_4bit: true,
        slots: 32,
        inference_budget_bytes: 80_000_000_000,
        training_budget_bytes: 76_000_000_000,
        assignments: vec![TierAssignment {
            tier: ResearchTier::Tier2Grpo,
            model: "qwen3-14b".to_owned(),
            estimated_peak_bytes: 61_000_000_000,
            tight: false,
        }],
        blocked: vec![BlockedTier {
            tier: ResearchTier::Tier5CloudBurst,
            constraint: "needs consent and a spend cap".to_owned(),
            needed_bytes: None,
            available_bytes: None,
        }],
    }
}

pub fn node(name: &str, role: NodeRole, state: NodeState, version: u64) -> ClusterNode {
    ClusterNode {
        schema_version: schema::CLUSTER_NODE,
        node_id: NodeId::derive(&[name.as_bytes()]),
        name: name.to_owned(),
        role,
        state,
        address: "10.0.0.2:7979".to_owned(),
        certificate_fingerprint: hash(3),
        hardware: hardware("Apple M4 Max", if version > 5 { 5 } else { 4 }),
        slots: 16,
        adapter_version: version,
        logprob_drift: Some(finite(0.01 * (10 - version.min(9)) as f64)),
        link_bytes_per_second: 1_150_000_000,
        last_heartbeat: UnixMillis(START),
    }
}

pub fn nodes() -> Vec<ClusterNode> {
    vec![
        node("studio", NodeRole::Coordinator, NodeState::Ready, 9),
        node("mini-1", NodeRole::RolloutWorker, NodeState::Ready, 9),
        node("mini-2", NodeRole::RolloutWorker, NodeState::Syncing, 8),
        node("mbp-old", NodeRole::RolloutWorker, NodeState::Lost, 3),
    ]
}

pub fn checkpoint(step: u64) -> TrainingCheckpoint {
    let x = step as f64;
    TrainingCheckpoint {
        schema_version: schema::TRAINING_CHECKPOINT,
        job_id: TrainingJobId::derive(&[b"job"]),
        step,
        adapter: LoraAdapterRef {
            schema_version: schema::ADAPTER_REF,
            adapter_hash: hash(4),
            version: 9,
            base_model: "qwen3-14b".to_owned(),
            base_weights_hash: hash(5),
            rank: 16,
            target_modules: vec!["q_proj".to_owned()],
            size_bytes: 30_000_000,
            path: "adapters/9".to_owned(),
        },
        skeptic_adapter: None,
        optimizer_hash: hash(6),
        rng_hash: hash(7),
        data_cursor: step,
        metrics: TrainMetrics {
            loss: Some(finite(2.0 / (1.0 + x))),
            reward_mean: Some(finite((x / 5.0).sin() * 0.2 + x * 0.01)),
            kl: Some(finite(0.008)),
            zero_variance_groups: Some(unit(0.12)),
            invalid_action_rate: Some(unit(0.03)),
            tokens_per_second: Some(finite(412.0)),
            active_memory_bytes: Some(58_000_000_000),
            ..TrainMetrics::default()
        },
        path: "checkpoints/9".to_owned(),
    }
}

pub fn record(phase: RunPhase, status: RunStatus, last_seq: u64) -> RunRecord {
    RunRecord {
        run: NewRun {
            run_id: run_id(),
            config: RunConfig::Discover {
                config: Box::new(SwarmConfig {
                    schema_version: schema::SWARM_CONFIG,
                    seed: 7,
                    trajectories: 1_000,
                    islands: 8,
                    migration_interval: 10,
                    skeptics_per_candidate: 2,
                    archive_max_cells: 2_048,
                    split: SplitPreference::Auto,
                    min_isolation: VaultIsolation::Physical,
                    correction: Correction::BenjaminiHochberg,
                    alpha: unit(0.05),
                    max_finalists: 64,
                    agent: AgentLimits::default(),
                    query: QueryLimits::default(),
                    sandbox: SandboxLimits::default(),
                    budget: BudgetSpec::default(),
                    egress: EgressClass::None,
                    model: "qwen3-8b-4bit".to_owned(),
                    focus: None,
                    control: ControlPolicy::default(),
                }),
            },
            config_hash: hash(8),
            code_version: "0.1.0".to_owned(),
        },
        phase,
        status,
        dataset_fingerprint: None,
        split_hash: Some(hash(901)),
        freeze_hash: (phase > RunPhase::Freeze).then(|| hash(900)),
        m_run: 12_345,
        spend: SpendSummary::default(),
        last_seq,
    }
}

pub fn event(seq: u64, kind: SwarmEventKind) -> SwarmEvent {
    SwarmEvent {
        schema_version: schema::SWARM_EVENT,
        run_id: run_id(),
        seq,
        at: UnixMillis(START + seq as i64 * 250),
        kind,
    }
}

// ---------------------------------------------------------------- simulation

pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % limit.max(1)
    }
}

/// 1,000 Scouts through the rungs, then Skeptics, freeze, gate and report.
pub struct Sim {
    pub snapshot: SwarmSnapshot,
    pub events: Vec<SwarmEvent>,
    random: Random,
    steps: u32,
}

impl Sim {
    pub fn new(agents: usize) -> Self {
        let islands = (0..8)
            .map(|island| IslandView {
                island,
                share_milli: 125,
                ..IslandView::default()
            })
            .collect();
        let route = |route, model: &str, lanes| RouteView {
            route,
            model: model.to_owned(),
            breaker: BreakerState::Closed,
            lanes,
            lanes_busy: 0,
            tokens_per_second: 0,
            cache_hit_milli: 870,
        };
        let cells = (0..agents)
            .map(|n| AgentCell {
                island: n as u8 % 8,
                ..AgentCell::default()
            })
            .collect();
        let snapshot = SwarmSnapshot {
            schema_version: schema::SWARM_SNAPSHOT,
            run_id: run_id(),
            seq: 0,
            at: UnixMillis(START),
            phase: RunPhase::Scout,
            status: RunStatus::Running,
            epoch: 0,
            m_run: 0,
            candidates: 0,
            survived: 0,
            refuted: 0,
            near_rejections: 0,
            tokens: 0,
            spend: MicroUsd(1_230_000),
            diversity_milli: 640,
            governed_bytes: 7_200_000,
            memory: MemoryLevel::Normal,
            islands,
            routes: vec![
                route(0, "qwen3-8b-4bit@studio", 12),
                route(1, "qwen3-8b-4bit@mini-1", 4),
            ],
            pools: PoolView::default(),
            agents: cells,
        };
        Self {
            snapshot,
            events: vec![],
            random: Random(42),
            steps: 0,
        }
    }

    fn emit(&mut self, kind: SwarmEventKind) {
        self.snapshot.seq += 1;
        self.snapshot.at.0 += 5;
        self.events.push(event(self.snapshot.seq, kind));
    }

    /// One snapshot later. About 80 steps from `Scout` to `Report`.
    pub fn step(&mut self) {
        self.steps += 1;
        let r = &mut self.random;
        let s = &mut self.snapshot;
        s.epoch = self.steps / 2;
        s.m_run += 150;
        s.tokens += 48_000;
        s.governed_bytes = 7_200_000 + r.below(32_000_000);
        s.memory = if s.governed_bytes > 35_000_000 {
            MemoryLevel::Soft
        } else {
            MemoryLevel::Normal
        };
        s.pools = PoolView {
            sql_running: r.below(5) as u32,
            sql_waiting: r.below(9) as u32,
            sql_coalesced: s.pools.sql_coalesced + r.below(3),
            sandbox_running: r.below(3) as u32,
            verifier_running: r.below(6) as u32,
        };
        for route in &mut s.routes {
            route.lanes_busy = r.below(u64::from(route.lanes) + 1) as u32;
            route.tokens_per_second = 200 + r.below(90) as u32;
        }
        let mut advanced = Vec::new();
        for (n, cell) in s.agents.iter_mut().enumerate() {
            if r.below(4) != 0 {
                continue;
            }
            cell.activity = match cell.activity {
                AgentActivity::Parked => AgentActivity::Ready,
                AgentActivity::Ready => AgentActivity::Generating,
                AgentActivity::Generating => AgentActivity::AwaitSql,
                AgentActivity::AwaitSql => AgentActivity::AwaitVerify,
                AgentActivity::AwaitVerify => AgentActivity::AtRung,
                AgentActivity::AtRung if cell.rung == 2 => AgentActivity::Finished,
                AgentActivity::AtRung if r.below(3) == 0 => {
                    cell.rung += 1;
                    AgentActivity::Ready
                }
                AgentActivity::AtRung => AgentActivity::Pruned,
                done => done,
            };
            cell.step = cell.step.saturating_add(1);
            if r.below(16) == 0 {
                advanced.push((n, cell.island, cell.step));
            }
        }
        for island in &mut s.islands {
            let mine = |c: &&AgentCell| u32::from(c.island) == island.island;
            let done = |c: &&AgentCell| {
                matches!(c.activity, AgentActivity::Pruned | AgentActivity::Finished)
            };
            island.live = s.agents.iter().filter(mine).filter(|c| !done(c)).count() as u32;
            island.active = s
                .agents
                .iter()
                .filter(mine)
                .filter(|c| c.activity == AgentActivity::Generating)
                .count() as u32;
            island.cells += r.below(2) as u32;
            island.mean_reward_milli = 200 + r.below(500) as u32;
            island.share_milli = 60 + r.below(130) as u32;
        }
        let phase = match self.steps {
            0..50 => RunPhase::Scout,
            50..60 => RunPhase::Challenge,
            60..65 => RunPhase::Freeze,
            65..75 => RunPhase::Gate,
            _ => RunPhase::Report,
        };
        if s.phase != phase {
            s.phase = phase;
            self.emit(SwarmEventKind::PhaseEntered { phase });
        }
        for (n, island, step) in advanced {
            self.emit(SwarmEventKind::AgentAdvanced {
                agent_id: AgentId::derive(&[&n.to_le_bytes()]),
                role: AgentRole::Scout,
                island: island.into(),
                phase: AgentPhase::AwaitingModel,
                step: step.into(),
            });
        }
        if self.steps.is_multiple_of(10) {
            self.emit(SwarmEventKind::Migrated {
                from: self.steps / 10 % 8,
                to: (self.steps / 10 + 3) % 8,
                elites: vec![hypothesis(1), hypothesis(2)],
            });
        }
    }
}

// ---------------------------------------------------------------- stores

#[derive(Default)]
pub struct State {
    pub record: Option<RunRecord>,
    pub events: Vec<SwarmEvent>,
    pub hypotheses: Vec<HypothesisCandidate>,
    pub archive: Vec<ArchiveCell>,
    pub agents: Vec<AgentSnapshot>,
    pub frozen: Option<FrozenFinalists>,
    pub certificates: Vec<VaultCertificate>,
    pub checkpoint: Option<TrainingCheckpoint>,
    pub nodes: Vec<ClusterNode>,
    pub fail: bool,
    /// Epochs closed so far.
    pub epoch: u32,
    /// Event that last changed a finding. 0 if it is not here.
    pub changed: HashMap<HypothesisId, u64>,
    /// What the falsifiers found. No result if it is not here.
    pub checks: HashMap<HypothesisId, [Option<FalsifierMark>; 5]>,
    pub reads: Reads,
}

/// How often each query ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Reads {
    pub run: u32,
    /// Findings without `changed_after`.
    pub whole: u32,
    /// Findings with `changed_after`.
    pub changes: u32,
    /// Rows that both have returned.
    pub rows: usize,
    pub counts: u32,
    pub archive: u32,
    pub certificates: u32,
}

fn findings(state: &mut State, after: Option<u64>, limit: u32) -> Vec<FindingRow> {
    let place = |status| FindingRow::STATUSES.iter().position(|one| *one == status);
    let mut rows: Vec<FindingRow> = state
        .hypotheses
        .iter()
        .filter(|h| place(h.status).is_some())
        .filter(|h| {
            let changed = state.changed.get(&h.hypothesis_id).copied().unwrap_or(0);
            after.is_none_or(|after| changed > after)
        })
        .map(|h| FindingRow {
            hypothesis_id: h.hypothesis_id,
            finding: h.finding.clone(),
            island: h.island,
            status: h.status,
            statement: h.claim.statement.clone(),
            test: h.claim.test,
            p: h.discovery.as_ref().map(|t| t.p),
            effect: h.discovery.as_ref().and_then(|t| t.effect).map(|e| e.value),
            n: h.discovery.as_ref().map_or(0, |t| t.n),
            checks: state
                .checks
                .get(&h.hypothesis_id)
                .copied()
                .unwrap_or_default(),
        })
        .collect();
    rows.sort_by(|a, b| {
        let p = |r: &FindingRow| r.p.map_or(f64::INFINITY, PValue::log10_p);
        place(a.status)
            .cmp(&place(b.status))
            .then(p(a).total_cmp(&p(b)))
            .then(a.hypothesis_id.cmp(&b.hypothesis_id))
    });
    rows.truncate(limit as usize);
    match after {
        None => state.reads.whole += 1,
        Some(_) => state.reads.changes += 1,
    }
    state.reads.rows += rows.len();
    rows
}

/// Reads answer from [`State`]. Writes are refused, so a view that wrote would be found.
#[derive(Default)]
pub struct FakeStore(Mutex<State>);

impl FakeStore {
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn read<T>(&self, get: impl FnOnce(&mut State) -> T) -> Result<T, StoreError> {
        let mut state = self.state();
        if state.fail {
            Err(StoreError::Busy)
        } else {
            Ok(get(&mut state))
        }
    }
}

fn refused<T>() -> Result<T, StoreError> {
    Err(LocalRsiError::NotImplemented {
        feature: "write through the observatory",
    }
    .into())
}

type Answer<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What `#[async_trait]` expands to. This crate does not depend on it.
macro_rules! answers {
    ($($name:ident $([$($life:lifetime)+])? ($($arg:ident: $kind:ty),*) -> $out:ty
        = |$me:ident| $body:expr;)*) => {$(
        fn $name<'me, $($($life,)+)? 'out>(&'me self, $($arg: $kind),*)
            -> Answer<'out, Result<$out, StoreError>>
        where
            'me: 'out,
            $($($life: 'out,)+)?
            Self: 'out,
        {
            let $me = self;
            $(let _ = &$arg;)*
            Box::pin(ready($body))
        }
    )*};
}

impl RunStore for FakeStore {
    answers! {
        run(run_id: RunId) -> RunRecord = |me| me
            .read(|s| {
                s.reads.run += 1;
                s.record.clone()
            })
            .and_then(|r| r.ok_or(StoreError::NotFound { entity: "run".to_owned() }));
        agents(run_id: RunId) -> Vec<AgentSnapshot> = |me| me.read(|s| s.agents.clone());
        hypotheses(run_id: RunId, status: Option<HypothesisStatus>) -> Vec<HypothesisCandidate>
            = |me| me.read(|s| s
                .hypotheses
                .iter()
                .filter(|h| status.is_none_or(|wanted| wanted == h.status))
                .cloned()
                .collect());
        findings(run_id: RunId, changed_after: Option<u64>, limit: u32) -> Vec<FindingRow>
            = |me| me.read(|s| findings(s, changed_after, limit));
        finding_counts(run_id: RunId) -> Vec<(HypothesisStatus, u64)> = |me| me.read(|s| {
            s.reads.counts += 1;
            let of = |status| s.hypotheses.iter().filter(|h| h.status == status).count();
            FindingRow::STATUSES.map(|status| (status, of(status) as u64)).to_vec()
        });
        closed_epoch(run_id: RunId) -> u32 = |me| me.read(|s| s.epoch);
        archive(run_id: RunId) -> Vec<ArchiveCell> = |me| me.read(|s| {
            s.reads.archive += 1;
            s.archive.clone()
        });
        frozen(run_id: RunId) -> Option<FrozenFinalists> = |me| me.read(|s| s.frozen.clone());
        certificates(run_id: RunId) -> Vec<VaultCertificate>
            = |me| me.read(|s| {
                s.reads.certificates += 1;
                s.certificates.clone()
            });
        latest_checkpoint(run_id: RunId) -> Option<TrainingCheckpoint>
            = |me| me.read(|s| s.checkpoint.clone());
        events(run_id: RunId, after: u64, limit: u32) -> Vec<SwarmEvent> = |me| me.read(|s| {
            let start = s.events.partition_point(|e| e.seq <= after);
            s.events.iter().skip(start).take(limit as usize).cloned().collect()
        });

        create_run['a](run: &'a NewRun) -> RunRecord = |_me| refused();
        acquire_lease['a](run_id: RunId, owner: &'a str, ttl_ms: u64) -> Lease = |_me| refused();
        renew_lease['a](lease: &'a Lease, ttl_ms: u64) -> Lease = |_me| refused();
        release_lease(lease: Lease) -> () = |_me| refused();
        advance_phase['a](lease: &'a Lease, from: RunPhase, to: RunPhase) -> () = |_me| refused();
        set_status['a](lease: &'a Lease, status: RunStatus) -> () = |_me| refused();
        seal['a](lease: &'a Lease, dataset: ContentHash, split: ContentHash) -> ()
            = |_me| refused();
        put_agents['a 'b](lease: &'a Lease, agents: &'b [AgentSnapshot]) -> () = |_me| refused();
        begin_step['a 'b](lease: &'a Lease, intent: &'b StepIntent) -> StepStart
            = |_me| refused();
        commit_step['a](lease: &'a Lease, commit: StepCommit) -> () = |_me| refused();
        register_hypothesis['a 'b 'c](
            lease: &'a Lease, hypothesis: HypothesisId, claim: &'b Claim,
            implicit: &'c [HypothesisId]
        ) -> Registration = |_me| refused();
        put_hypothesis['a 'b](lease: &'a Lease, hypothesis: &'b HypothesisCandidate) -> ()
            = |_me| refused();
        offer_elite['a 'b](lease: &'a Lease, cell: &'b ArchiveCell) -> bool = |_me| refused();
        put_receipt['a 'b](lease: &'a Lease, receipt: &'b StoredReceipt) -> () = |_me| refused();
        receipt(hash: ContentHash) -> StoredReceipt = |_me| refused();
        blob(hash: ContentHash) -> Vec<u8> = |_me| refused();
        freeze['a 'b](lease: &'a Lease, frozen: &'b FrozenFinalists) -> ContentHash
            = |_me| refused();
        put_certification['a 'b](lease: &'a Lease, certification: &'b Certification) -> ()
            = |_me| refused();
        put_checkpoint['a 'b](lease: &'a Lease, checkpoint: &'b TrainingCheckpoint) -> ()
            = |_me| refused();
        put_batch['a 'b](lease: &'a Lease, batch: &'b RolloutBatch) -> bool = |_me| refused();
        ready_batches['a](lease: &'a Lease, oldest_accepted: u64, limit: u32)
            -> Vec<RolloutBatch> = |_me| refused();
        consume_batches['a 'b](lease: &'a Lease, batches: &'b [BatchId], optimizer_step: u64) -> ()
            = |_me| refused();
    }
}

impl ProjectStore for FakeStore {
    answers! {
        nodes() -> Vec<ClusterNode> = |me| me.read(|s| s.nodes.clone());
        put_program['a](program: &'a CompiledProgram) -> () = |_me| refused();
        program(id: ProgramId) -> ProgramRecord = |_me| refused();
        record_program_run(id: ProgramId, at: UnixMillis, health: ProgramHealth) -> ()
            = |_me| refused();
        put_adapter['a](job: TrainingJobId, adapter: &'a LoraAdapterRef) -> () = |_me| refused();
        promote_adapter(adapter: ContentHash, receipt: ContentHash) -> () = |_me| refused();
        active_adapter['a](base_model: &'a str) -> Option<LoraAdapterRef> = |_me| refused();
        put_node['a](node: &'a ClusterNode) -> () = |_me| refused();
        revoke_node(id: NodeId) -> () = |_me| refused();
    }
}

/// Records what it gets and accepts all of it.
#[derive(Default)]
pub struct Recorder(pub Mutex<Vec<CommandEnvelope>>);

impl Recorder {
    pub fn seen(&self) -> Vec<CommandEnvelope> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ControlPort for Recorder {
    fn submit<'me, 'out>(&'me self, envelope: CommandEnvelope) -> Answer<'out, CommandAck>
    where
        'me: 'out,
        Self: 'out,
    {
        let mut seen = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        seen.push(envelope);
        let lsn = seen.len() as u64;
        Box::pin(ready(CommandAck::Applied { lsn }))
    }
}

/// The newest snapshot, as `localrsi-swarm` hands it out.
pub struct Latest(pub tokio::sync::watch::Receiver<Arc<SwarmSnapshot>>);

impl SnapshotSource for Latest {
    fn latest(&self) -> Arc<SwarmSnapshot> {
        Arc::clone(&self.0.borrow())
    }
}

/// A store as it looks after the gate, or during `Scout`.
pub fn filled(phase: RunPhase, isolation: VaultIsolation) -> State {
    let p =
        |v| PValue::new(v).unwrap_or(PValue::from_log10(-1.0).unwrap_or_else(|_| unreachable!()));
    let gated = phase > RunPhase::Gate;
    let mut hypotheses = Vec::new();
    for n in 0..40u64 {
        let status = match n {
            0..5 if gated => HypothesisStatus::Certified,
            5..8 if gated => HypothesisStatus::VaultRejected,
            0..12 => HypothesisStatus::Survived,
            12..20 => HypothesisStatus::Candidate,
            _ => HypothesisStatus::Refuted,
        };
        let value = if n == 0 {
            3.75e-7
        } else {
            1e-6 * 1.7f64.powi(n as i32)
        };
        hypotheses.push(candidate(n, status, p(value.min(0.05))));
    }
    let certificates = if gated {
        (0..8)
            .map(|n| match n {
                0 => certificate(n, isolation, p(3.75e-7), VaultVerdict::Certified),
                1..5 => certificate(n, isolation, p(1e-5 * n as f64), VaultVerdict::Certified),
                _ => certificate(n, isolation, p(0.21), VaultVerdict::NotSignificant),
            })
            .collect()
    } else {
        vec![]
    };
    State {
        record: Some(record(phase, RunStatus::Running, 1)),
        hypotheses,
        archive: archive(),
        certificates,
        checkpoint: Some(checkpoint(30)),
        nodes: nodes(),
        ..State::default()
    }
}
