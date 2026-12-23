//! The Sealed Vault opens once, for the frozen finalists that were charged, and for nothing else
//! (spec `03`, section 5.2; spec `04`, sections 3.9 and 3.11).

use std::{
    borrow::Cow,
    future::Future,
    pin::pin,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    task::{Context, Poll, Waker},
};

use localrsi_sql_vault::{GateTicket, MemoCache, SealPolicy, SealedSql, SealedVault, VaultTicket};
use localrsi_types::cluster::*;
use localrsi_types::{
    async_trait, columns,
    data::*,
    error::{DataError, RedactError, StoreError},
    id::{BatchId, ContentHash, HypothesisId, RunId},
    inference::EgressClass,
    num::{FiniteF64, PValue, UnitF64},
    redact::{Redacted, RedactionReport, RedactionStream, Redactor},
    sandbox::SandboxLimits,
    specialize::*,
    store::*,
    swarm::*,
    verify::*,
};

/// The fakes never wait.
fn now<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("a fake waited"),
    }
}

fn hash(n: u8) -> ContentHash {
    ContentHash([n; 32])
}

const RUN: RunId = RunId([1; 16]);

fn report() -> VaultSplitReport {
    VaultSplitReport {
        split_hash: hash(1),
        vault_fingerprint: hash(2),
        lineage: hash(3),
        isolation: VaultIsolation::Rewriter,
        discovery_rows: 60,
        vault_rows: 40,
        quarantined_rows: 0,
    }
}

fn finalist() -> Finalist {
    let text = Redacted::literal;
    Finalist {
        finding: "F-0001".to_owned(),
        registration: Registration {
            hypothesis_id: HypothesisId([1; 16]),
            claim_hash: hash(4),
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
                sql: text("SELECT 1"),
                transform: None,
                shape: SampleShape::GroupedValues,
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
            claim_hash: hash(4),
            queries: Vec::new(),
        },
    }
}

fn frozen() -> FrozenFinalists {
    FrozenFinalists {
        schema_version: 1,
        run_id: RUN,
        split_hash: hash(1),
        vault_fingerprint: hash(2),
        correction: Correction::BenjaminiHochberg,
        alpha: UnitF64::new(0.05).unwrap(),
        m_run: 100,
        screen: DiscoveryScreen {
            max_finalists: 64,
            p_threshold: UnitF64::new(0.05).unwrap(),
        },
        finalists: vec![finalist()],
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
struct Disk {
    record: RunRecord,
    frozen: Option<FrozenFinalists>,
    charge: Option<(ContentHash, VaultCharge)>,
}

impl Disk {
    fn ready(frozen: FrozenFinalists) -> Self {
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
                split_hash: Some(hash(1)),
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

struct FakeVault {
    report: VaultSplitReport,
    reads: Arc<AtomicU32>,
}

#[async_trait]
impl SealedVault for FakeVault {
    fn report(&self) -> &VaultSplitReport {
        &self.report
    }
    async fn evaluate(
        self: Box<Self>,
        _: &FrozenFinalists,
        _: &[Option<StatTest>],
    ) -> Result<Vec<VaultEvidence>, DataError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Ok(Vec::new())
    }
    async fn open_comparison(
        self: Box<Self>,
        _: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Err(DataError::IsolationTooWeak)
    }
}

#[derive(Default)]
struct Counters {
    opened: Arc<AtomicU32>,
    reads: Arc<AtomicU32>,
}

impl Counters {
    fn seen(&self) -> (u32, u32) {
        (
            self.opened.load(Ordering::SeqCst),
            self.reads.load(Ordering::SeqCst),
        )
    }

    fn ticket(&self, found: VaultSplitReport) -> Box<dyn VaultTicket> {
        let (opened, reads) = (Arc::clone(&self.opened), Arc::clone(&self.reads));
        Box::new(GateTicket::new(report(), move |permit| async move {
            assert_eq!(permit.charge().m_run, 100);
            opened.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeVault {
                report: found,
                reads,
            }) as Box<dyn SealedVault>)
        }))
    }
}

fn reason<T>(result: Result<T, DataError>) -> String {
    match result {
        Err(DataError::Split { reason }) => reason,
        Err(other) => panic!("wrong error: {other}"),
        Ok(_) => panic!("the vault opened"),
    }
}

#[test]
fn a_charged_freeze_opens_the_vault_for_one_read() {
    let disk = Disk::ready(frozen());
    let counters = Counters::default();
    let ticket = counters.ticket(report());
    assert_eq!(*ticket.report(), report());
    assert_eq!(counters.seen(), (0, 0), "a ticket holds no resource");
    let vault = now(ticket.open(RUN, &disk, &disk)).unwrap();
    assert_eq!(counters.seen(), (1, 0));
    now(vault.evaluate(&frozen(), &[Some(StatTest::WelchT)])).unwrap();
    assert_eq!(counters.seen(), (1, 1));
    // `ticket` and `vault` are gone. A second use does not compile; see the crate documentation.
}

/// Each condition of `VaultTicket::open` alone keeps the vault closed, before any resource
/// exists.
#[test]
fn every_missing_condition_keeps_the_vault_closed() {
    type Change = fn(&mut Disk);
    let changes: [(&str, Change); 15] = [
        ("phase gate", |disk| disk.record.phase = RunPhase::Freeze),
        ("phase gate", |disk| disk.record.phase = RunPhase::Report),
        ("phase gate", |disk| disk.record.run.run_id = RunId([2; 16])),
        ("no freeze", |disk| disk.frozen = None),
        ("no freeze", |disk| disk.record.freeze_hash = None),
        ("does not match", |disk| {
            disk.record.freeze_hash = Some(hash(0))
        }),
        ("does not match", |disk| {
            disk.frozen.as_mut().unwrap().finalists[0].finding = "F-0002".to_owned();
        }),
        ("does not match", |disk| {
            let mut other = frozen();
            other.run_id = RunId([2; 16]);
            *disk = Disk {
                record: disk.record.clone(),
                ..Disk::ready(other.clone())
            };
            disk.record.freeze_hash = Some(freeze_hash(&other));
        }),
        ("another split", |disk| {
            let mut other = frozen();
            other.split_hash = hash(0);
            *disk = Disk::ready(other);
        }),
        ("another split", |disk| {
            let mut other = frozen();
            other.vault_fingerprint = hash(0);
            *disk = Disk::ready(other);
        }),
        ("another split", |disk| {
            disk.record.split_hash = Some(hash(0))
        }),
        ("no finalists", |disk| {
            let mut other = frozen();
            other.finalists.clear();
            *disk = Disk::ready(other);
        }),
        ("not charged", |disk| disk.charge = None),
        ("not charged", |disk| {
            disk.charge.as_mut().unwrap().0 = hash(0)
        }),
        ("number of tests", |disk| {
            disk.charge.as_mut().unwrap().1.m_run = 1
        }),
    ];
    for (at, (expected, change)) in changes.into_iter().enumerate() {
        let mut disk = Disk::ready(frozen());
        change(&mut disk);
        let counters = Counters::default();
        let result = now(counters.ticket(report()).open(RUN, &disk, &disk));
        let reason = reason(result);
        assert!(reason.contains(expected), "case {at}: {reason}");
        assert_eq!(counters.seen(), (0, 0), "case {at}");
    }
}

#[test]
fn an_open_vault_answers_only_the_frozen_question() {
    let disk = Disk::ready(frozen());
    let counters = Counters::default();
    let open = |found| now(counters.ticket(found).open(RUN, &disk, &disk));

    let mut other = frozen();
    other.finalists.push(finalist());
    let vault = open(report()).unwrap();
    let two = [Some(StatTest::WelchT); 2];
    assert!(reason(now(vault.evaluate(&other, &two))).contains("not frozen"));
    // The tests are chosen before it opens, one per finalist (P2-M4).
    let vault = open(report()).unwrap();
    assert!(reason(now(vault.evaluate(&frozen(), &two))).contains("one test per finalist"));

    let comparison = FrozenComparison {
        run_id: RUN,
        split_hash: hash(1),
        vault_fingerprint: hash(2),
        candidate: hash(3),
        baseline: hash(4),
        table: TableRef {
            schema: None,
            name: "orders".to_owned(),
        },
        feature_columns: Vec::new(),
        label_column: "status".to_owned(),
        group_columns: Vec::new(),
        subgroup_columns: Vec::new(),
        metric: MetricKind::Accuracy,
        bootstrap_resamples: 1,
        seed: 1,
    };
    let vault = open(report()).unwrap();
    assert!(reason(now(vault.open_comparison(&comparison))).contains("finalists"));

    // The opener brought another vault than the ticket names.
    let mut wrong = report();
    wrong.vault_rows += 1;
    assert!(reason(open(wrong)).contains("not the one"));
    assert_eq!(counters.seen().1, 0, "nothing was read");
}

// ---------------------------------------------------------------- memo

struct Identity;

impl Redactor for Identity {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        (Cow::Borrowed(input), RedactionReport::default())
    }
    fn redact_json(&self, _: &str) -> Result<(String, RedactionReport), RedactError> {
        Err(RedactError::InvalidJson { offset: 0 })
    }
    fn stream(&self) -> Box<dyn RedactionStream> {
        panic!("not used")
    }
}

fn policy() -> SealPolicy {
    let column = |name: &str| ColumnSchema {
        name: name.to_owned(),
        logical_type: LogicalType::Int,
        nullable: false,
        access: ColumnAccess::Clear,
        null_fraction: None,
        distinct_estimate: None,
    };
    let table = TableRef {
        schema: None,
        name: "users".to_owned(),
    };
    let catalog = SchemaCatalog {
        schema_version: 1,
        source_name: "test".to_owned(),
        dialect: SqlDialect::DataFusion,
        tables: vec![TableSchema {
            table: table.clone(),
            columns: vec![column("id")],
            primary_key: vec!["id".to_owned()],
            row_estimate: 1,
        }],
        dataset_fingerprint: hash(7),
    };
    let split = VaultSplitSpec {
        schema_version: 1,
        seed: 7,
        rule: SplitRule::Entity {
            salt: "a1".to_owned(),
        },
        tables: vec![TableSplit {
            table,
            class: TableClass::Entity {
                column: "id".to_owned(),
            },
        }],
    };
    let fold = |k: u8| InnerFold::Entity {
        low: 15 * k,
        high: 15 * k + 15,
    };
    let inner = InnerSplit {
        schema_version: 1,
        split_hash: ContentHash::of_json("localrsi.split.v1", &split).unwrap(),
        folds: (0..4).map(fold).collect(),
    };
    SealPolicy::compile(&catalog, &split, Some(&inner)).unwrap()
}

fn result(sealed: &SealedSql) -> QueryResult {
    QueryResult {
        schema: Arc::new(columns::prediction_schema()),
        batches: Vec::new(),
        receipt: QueryReceipt {
            schema_version: 1,
            sealed_hash: sealed.receipt().sealed_hash,
            split_hash: sealed.receipt().split_hash,
            partition: sealed.receipt().partition,
            result_hash: hash(1),
            rows: 0,
            bytes: 0,
            truncated: false,
            elapsed_us: 5,
            cache: CacheOutcome::Miss,
        },
    }
}

/// VLT-42 and CP-105: no result of the vault or of the inner holdout is ever kept.
#[test]
fn the_memo_never_holds_holdout_results() {
    let policy = policy();
    let memo = MemoCache::new(1 << 20);
    let sql = Redacted::text(&Identity, "SELECT count(*) FROM users");
    let seal = |partition| policy.seal(sql.get(), partition, 10).unwrap();
    for partition in [Partition::SealedVault, Partition::InnerHoldout { fold: 0 }] {
        let sealed = seal(partition);
        memo.insert(&sealed, &result(&sealed));
        assert!(memo.get(&sealed).is_none(), "{partition:?}");
        assert_eq!(memo.bytes(), 0, "{partition:?}");
    }
    let (discovery, fit) = (seal(Partition::Discovery), seal(Partition::Fit { fold: 0 }));
    memo.insert(&discovery, &result(&discovery));
    assert_eq!(
        memo.get(&discovery).unwrap().receipt.cache,
        CacheOutcome::Memory
    );
    assert!(memo.get(&fit).is_none());
    // A result that belongs to other SQL is not stored under this one.
    memo.insert(&fit, &result(&discovery));
    assert!(memo.get(&fit).is_none());
}
