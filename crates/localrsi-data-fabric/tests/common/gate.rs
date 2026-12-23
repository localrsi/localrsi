//! A run that has reached the gate, as the stores would show it.

use localrsi_types::cluster::*;
use localrsi_types::{
    async_trait,
    data::*,
    error::StoreError,
    id::{BatchId, ContentHash, HypothesisId, RunId},
    inference::EgressClass,
    num::{FiniteF64, PValue, UnitF64},
    redact::Redacted,
    sandbox::{SandboxLimits, TransformSpec},
    specialize::*,
    store::*,
    swarm::*,
    verify::*,
};

pub const RUN: RunId = RunId([1; 16]);

fn hash(n: u8) -> ContentHash {
    ContentHash([n; 32])
}

fn text(raw: &str) -> Redacted<String> {
    Redacted::text(&localrsi_redact::ByteRedactor, raw)
}

/// Code between a query and its test.
pub fn transform(source: &str) -> TransformSpec {
    TransformSpec {
        schema_version: 1,
        source: text(source),
        code_hash: hash(7),
        engine: "monty=0".to_owned(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    }
}

/// A finalist that measures `sql` on the vault.
pub fn finalist(number: u8, sql: &str, shape: SampleShape, checks: &[(&str, &str)]) -> Finalist {
    let queries = checks.iter().map(|(key, sql)| EvidenceQuery {
        key: (*key).to_owned(),
        falsifier: FalsifierKind::EtlOutage,
        sql: text(sql),
    });
    Finalist {
        finding: format!("F-{number:04}"),
        registration: Registration {
            hypothesis_id: HypothesisId([number; 16]),
            claim_hash: hash(number),
        },
        claim: Claim {
            statement: text("a differs from b"),
            lineage: ClaimLineage {
                entity: TableRef {
                    schema: None,
                    name: "orders".to_owned(),
                },
                entity_key: vec!["id".to_owned()],
                measure: "amount".to_owned(),
                features: Vec::new(),
                event_time: None,
                window: None,
            },
            measurement: Measurement {
                sql: text(sql),
                transform: None,
                shape,
            },
            test: StatTest::WelchT,
            direction: Direction::Greater,
            min_effect: MinEffect::Absolute {
                value: FiniteF64::ZERO,
            },
        },
        discovery: TestResult {
            test: StatTest::WelchT,
            direction: Direction::Greater,
            n: 60,
            nulls_dropped: 0,
            statistic: FiniteF64::ZERO,
            df: None,
            p: PValue::new(0.001).unwrap(),
            effect: None,
            warnings: Vec::new(),
            input_hash: hash(5),
        },
        falsification_hash: hash(6),
        vault_checks: EvidencePlan {
            claim_hash: hash(number),
            queries: queries.collect(),
        },
    }
}

pub fn frozen(report: &VaultSplitReport, finalists: Vec<Finalist>) -> FrozenFinalists {
    FrozenFinalists {
        schema_version: 1,
        run_id: RUN,
        split_hash: report.split_hash,
        vault_fingerprint: report.vault_fingerprint,
        correction: Correction::BenjaminiHochberg,
        alpha: UnitF64::new(0.05).unwrap(),
        m_run: 100,
        screen: DiscoveryScreen {
            max_finalists: 64,
            p_threshold: UnitF64::new(0.05).unwrap(),
        },
        finalists,
    }
}

fn freeze_hash(frozen: &FrozenFinalists) -> ContentHash {
    ContentHash::of_json("localrsi.freeze.v1", frozen).unwrap()
}

fn config() -> SwarmConfig {
    SwarmConfig {
        schema_version: 1,
        seed: 7,
        trajectories: 1,
        islands: 1,
        migration_interval: 1,
        skeptics_per_candidate: 1,
        archive_max_cells: 1,
        split: SplitPreference::Auto,
        min_isolation: VaultIsolation::Rewriter,
        correction: Correction::BenjaminiHochberg,
        alpha: UnitF64::ZERO,
        max_finalists: 64,
        agent: AgentLimits::default(),
        query: QueryLimits {
            max_rows: 1,
            max_result_bytes: 1,
            timeout_ms: 1,
        },
        sandbox: SandboxLimits::default(),
        budget: BudgetSpec::default(),
        egress: EgressClass::None,
        model: "none".to_owned(),
        focus: None,
        control: ControlPolicy::default(),
    }
}

/// What is on disk.
#[derive(Clone)]
pub struct Disk {
    record: RunRecord,
    frozen: Option<FrozenFinalists>,
    charge: Option<(ContentHash, VaultCharge)>,
}

impl Disk {
    pub fn ready(frozen: FrozenFinalists) -> Self {
        let freeze = freeze_hash(&frozen);
        let charge = VaultCharge {
            m_run: frozen.m_run,
            m_prior: 0,
            uses_prior: 0,
            ledger_new: true,
        };
        Self {
            record: RunRecord {
                run: NewRun {
                    run_id: RUN,
                    config: RunConfig::Discover {
                        config: Box::new(config()),
                    },
                    config_hash: hash(8),
                    code_version: "test".to_owned(),
                },
                phase: RunPhase::Gate,
                status: RunStatus::Running,
                dataset_fingerprint: Some(hash(9)),
                split_hash: Some(frozen.split_hash),
                freeze_hash: Some(freeze),
                m_run: frozen.m_run,
                spend: SpendSummary::default(),
                last_seq: 0,
            },
            frozen: Some(frozen),
            charge: Some((freeze, charge)),
        }
    }
}

fn unused<T>() -> Result<T, StoreError> {
    Err(StoreError::NotFound {
        entity: "anything else".to_owned(),
    })
}

#[async_trait]
impl VaultLedger for Disk {
    async fn charge(&self, _: &VaultClaim) -> Result<VaultCharge, StoreError> {
        // `open` reads the ledger. It must never be the one that charges it.
        panic!("the ticket charged the ledger")
    }
    async fn find(&self, freeze_hash: ContentHash) -> Result<Option<VaultCharge>, StoreError> {
        Ok(self
            .charge
            .filter(|(hash, _)| *hash == freeze_hash)
            .map(|(_, charge)| charge))
    }
}

#[async_trait]
impl RunStore for Disk {
    async fn run(&self, _: RunId) -> Result<RunRecord, StoreError> {
        Ok(self.record.clone())
    }
    async fn frozen(&self, _: RunId) -> Result<Option<FrozenFinalists>, StoreError> {
        Ok(self.frozen.clone())
    }

    async fn create_run(&self, _: &NewRun) -> Result<RunRecord, StoreError> {
        unused()
    }
    async fn acquire_lease(&self, _: RunId, _: &str, _: u64) -> Result<Lease, StoreError> {
        unused()
    }
    async fn renew_lease(&self, _: &Lease, _: u64) -> Result<Lease, StoreError> {
        unused()
    }
    async fn release_lease(&self, _: Lease) -> Result<(), StoreError> {
        unused()
    }
    async fn advance_phase(&self, _: &Lease, _: RunPhase, _: RunPhase) -> Result<(), StoreError> {
        unused()
    }
    async fn set_status(&self, _: &Lease, _: RunStatus) -> Result<(), StoreError> {
        unused()
    }
    async fn seal(&self, _: &Lease, _: ContentHash, _: ContentHash) -> Result<(), StoreError> {
        unused()
    }
    async fn agents(&self, _: RunId) -> Result<Vec<AgentSnapshot>, StoreError> {
        unused()
    }
    async fn put_agents(&self, _: &Lease, _: &[AgentSnapshot]) -> Result<(), StoreError> {
        unused()
    }
    async fn begin_step(&self, _: &Lease, _: &StepIntent) -> Result<StepStart, StoreError> {
        unused()
    }
    async fn commit_step(&self, _: &Lease, _: StepCommit) -> Result<(), StoreError> {
        unused()
    }
    async fn register_hypothesis(
        &self,
        _: &Lease,
        _: HypothesisId,
        _: &Claim,
        _: &[HypothesisId],
    ) -> Result<Registration, StoreError> {
        unused()
    }
    async fn put_hypothesis(&self, _: &Lease, _: &HypothesisCandidate) -> Result<(), StoreError> {
        unused()
    }
    async fn hypotheses(
        &self,
        _: RunId,
        _: Option<HypothesisStatus>,
    ) -> Result<Vec<HypothesisCandidate>, StoreError> {
        unused()
    }
    async fn offer_elite(&self, _: &Lease, _: &ArchiveCell) -> Result<bool, StoreError> {
        unused()
    }
    async fn archive(&self, _: RunId) -> Result<Vec<ArchiveCell>, StoreError> {
        unused()
    }
    async fn put_receipt(&self, _: &Lease, _: &StoredReceipt) -> Result<(), StoreError> {
        unused()
    }
    async fn receipt(&self, _: ContentHash) -> Result<StoredReceipt, StoreError> {
        unused()
    }
    async fn blob(&self, _: ContentHash) -> Result<Vec<u8>, StoreError> {
        unused()
    }
    async fn freeze(&self, _: &Lease, _: &FrozenFinalists) -> Result<ContentHash, StoreError> {
        unused()
    }
    async fn put_certification(&self, _: &Lease, _: &Certification) -> Result<(), StoreError> {
        unused()
    }
    async fn certificates(&self, _: RunId) -> Result<Vec<VaultCertificate>, StoreError> {
        unused()
    }
    async fn put_checkpoint(&self, _: &Lease, _: &TrainingCheckpoint) -> Result<(), StoreError> {
        unused()
    }
    async fn latest_checkpoint(&self, _: RunId) -> Result<Option<TrainingCheckpoint>, StoreError> {
        unused()
    }
    async fn put_batch(&self, _: &Lease, _: &RolloutBatch) -> Result<bool, StoreError> {
        unused()
    }
    async fn ready_batches(
        &self,
        _: &Lease,
        _: u64,
        _: u32,
    ) -> Result<Vec<RolloutBatch>, StoreError> {
        unused()
    }
    async fn consume_batches(&self, _: &Lease, _: &[BatchId], _: u64) -> Result<(), StoreError> {
        unused()
    }
    async fn events(&self, _: RunId, _: u64, _: u32) -> Result<Vec<SwarmEvent>, StoreError> {
        unused()
    }
}
