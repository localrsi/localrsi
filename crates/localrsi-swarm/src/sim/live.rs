//! Whole runs of the public path, `discover`, on real SQLite files. The model, the data, the
//! sandbox, the verifier and the Vault behind the ticket are fakes that answer from memory.

use std::{
    borrow::Cow,
    collections::HashMap,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

use async_trait::async_trait;
use futures_util::StreamExt;
use localrsi_sql_vault::{GateTicket, SealedVault};
use localrsi_types::{
    columns::prediction_schema,
    control::{CommandAck, CommandActor, CommandEnvelope, CommandRefusal, ControlCommand},
    data::*,
    error::*,
    hardware::{HostPort, HostSample, ThermalState},
    id::{ContentHash, HypothesisId, RunId},
    inference::*,
    num::{FiniteF64, MicroUsd, PValue},
    program::{PredictionSpec, ProgramInput},
    redact::{RedactionReport, RedactionStream, Redactor},
    sandbox::{SandboxLimits, TransformSpec},
    schema,
    store::{FalsifierMark, FindingRow, NewRun},
    swarm::*,
    time::{Clock, UnixMillis},
    verify::*,
};
use tempfile::TempDir;
use tokio::sync::{broadcast, oneshot};
use tokio_util::sync::CancellationToken;

use super::content::Dice;
use crate::{
    AttemptLedger, Gate, Route, SpendMeter, Stores, command_channel, compile_program,
    core::arena::{AgentSlot, Archetype},
    discover::{Deps, check, drive},
    frame::{
        Batches, Cell, Frame,
        tests::{frame, words},
    },
    gate::freeze_hash,
    open_sqlite,
    program::{Executed, Runner, complete, program_from_yaml, program_to_yaml, run as execute},
    runtime::{
        action::{self, Action},
        brief::tests::{redacted, result as test_result},
        engine::{Engines, Failed, Served, Shared},
        pool::Priority,
        prompt::Levels,
        turn::{self, TurnJob},
    },
    search::island::tests::source,
    snapshot_channel,
    store::access::receipt_hash,
};

const TABLES: usize = 6;
const HOLDOUT: u64 = 0x5A;

pub(crate) struct WallClock;

impl Clock for WallClock {
    fn now(&self) -> UnixMillis {
        UnixMillis(std::time::UNIX_EPOCH.elapsed().unwrap().as_millis() as i64)
    }
}

struct CalmHost;

impl HostPort for CalmHost {
    fn sample(&self) -> HostSample {
        HostSample {
            rss_bytes: Some(20 << 20),
            data_plane_bytes: 0,
            available_bytes: Some(8 << 30),
            swap_used_bytes: Some(0),
            free_disk_bytes: Some(100 << 30),
            thermal: Some(ThermalState::Nominal),
            on_battery: None,
            battery_percent: None,
        }
    }

    fn limit_memo(&self, _percent: u8) {}
}

fn hash(text: &str) -> ContentHash {
    ContentHash::of_parts("test", &[text.as_bytes()])
}

/// Two groups whose means differ in some of the measurements, and in most of those on both sides.
fn moments(sql: ContentHash, holdout: bool) -> [Moments; 2] {
    let real = Dice::of(1, 1, &sql.0).chance(5_000);
    let repeats = Dice::of(1, HOLDOUT, &sql.0).chance(7_500);
    let mean = |mean: f64| Moments {
        n: 400,
        mean: FiniteF64::new(mean).unwrap(),
        variance: FiniteF64::new(1.0).unwrap(),
    };
    let difference = if real && (!holdout || repeats) {
        0.8
    } else {
        0.01
    };
    [mean(10.0 + difference), mean(10.0)]
}

pub(crate) fn receipt(sql: ContentHash, partition: Partition, rows: u64) -> QueryReceipt {
    QueryReceipt {
        schema_version: schema::QUERY_RECEIPT,
        sealed_hash: sql,
        split_hash: hash("split"),
        partition,
        result_hash: ContentHash::of_parts("result", &[&sql.0]),
        rows,
        bytes: 100,
        truncated: false,
        elapsed_us: 100,
        cache: CacheOutcome::Miss,
    }
}

/// Batches cannot be made in this crate, so the receipt stands for the rows.
pub(crate) fn rows(receipt: QueryReceipt) -> QueryResult {
    QueryResult {
        schema: Arc::new(prediction_schema()),
        batches: vec![],
        receipt,
    }
}

pub(crate) struct FakeData {
    pub(crate) schema: VisibleSchema,
    pub(crate) ontology: OntologyGraph,
    pub(crate) queries: AtomicU32,
    pub(crate) breach: Option<Broken>,
}

/// What a source must never do, from its 20th query on.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Broken {
    /// A statement that writes has come through the guard.
    Write,
    VaultRows,
}

impl FakeData {
    fn new() -> Arc<Self> {
        Arc::new(Self::build(None))
    }

    fn build(breach: Option<Broken>) -> Self {
        let chain: Vec<_> = (1..TABLES).map(|table| (table, table / 2, 0.9)).collect();
        let (schema, ontology) = source(TABLES, 4, &chain);
        Self {
            schema,
            ontology,
            queries: AtomicU32::new(0),
            breach,
        }
    }
}

#[async_trait]
impl DataSource for FakeData {
    fn scope(&self) -> AccessScope {
        AccessScope::Discovery
    }

    fn isolation(&self) -> VaultIsolation {
        VaultIsolation::Physical
    }

    fn catalog(&self) -> &SchemaCatalog {
        panic!("no agent may ask for the full catalog")
    }

    fn schema(&self) -> &VisibleSchema {
        &self.schema
    }

    fn ontology(&self) -> &OntologyGraph {
        &self.ontology
    }

    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        let asked = self.queries.fetch_add(1, Ordering::Relaxed);
        let sealed = hash(request.sql.get());
        match self.breach.filter(|_| asked >= 20) {
            Some(Broken::Write) => {
                let kind = QueryFailure::WriteAttempt;
                return Err(DataError::Execute { kind });
            }
            Some(Broken::VaultRows) => return Ok(rows(receipt(sealed, Partition::SealedVault, 2))),
            None => {}
        }
        if Dice::of(1, 2, &sealed.0).chance(500) {
            return Err(DataError::Execute {
                kind: QueryFailure::DivisionByZero,
            });
        }
        tokio::task::yield_now().await;
        Ok(rows(receipt(sealed, Partition::Discovery, 2)))
    }

    async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        let sql = request.sql.get();
        let sealed_hash = hash(sql);
        let tables = self.schema.tables.iter().map(|table| &table.table);
        Ok(QueryFingerprint {
            schema_version: schema::QUERY_FINGERPRINT,
            sealed_hash,
            memo_key: ContentHash::of_parts("memo", &[&sealed_hash.0]),
            tables: tables
                .filter(|table| sql.contains(&table.name))
                .cloned()
                .collect(),
            canonical_sql: request.sql.clone(),
            predicate_shape: Dice::of(1, 3, &sealed_hash.0).bits(),
            grouping: 7,
            sketch: Dice::of(1, 4, &sealed_hash.0).bits(),
            complexity: 2,
            roles: QueryRoles::default(),
            parts: None,
        })
    }
}

/// Reads what [`rows`] stands for.
pub(crate) struct FakeBatches;

#[async_trait]
impl Batches for FakeBatches {
    fn read(&self, result: &QueryResult) -> Frame {
        let holdout = result.receipt.partition == Partition::SealedVault;
        let [a, b] = moments(result.receipt.sealed_hash, holdout);
        let row = |name: &str, m: Moments| {
            vec![
                words(name),
                Cell::Int(m.n as i64),
                Cell::Float(m.mean.get()),
                Cell::Float(m.variance.get()),
            ]
        };
        frame(
            &["grp", "n", "mean", "variance"],
            &[&row("a", a), &row("b", b)],
        )
    }

    async fn transform(
        &self,
        spec: &TransformSpec,
        _: &SandboxLimits,
        input: &QueryResult,
    ) -> Option<Result<QueryResult, SandboxError>> {
        if Dice::of(1, 8, &spec.code_hash.0).chance(1_000) {
            return Some(Err(SandboxError::WorkerCrashed));
        }
        Some(Ok(input.clone()))
    }
}

/// Answers from the prompt alone, so a repeated turn gets the same text.
struct FakeModel {
    descriptor: ModelDescriptor,
    calls: AtomicU32,
    /// Fails the first attempt of some steps in each process.
    flaky: bool,
    seen: Mutex<HashMap<localrsi_types::id::StepId, u32>>,
    crowd: Option<Crowd>,
    sticky: Option<Arc<Sticky>>,
}

/// No call gets its first token before `size` calls are in flight.
struct Crowd {
    size: u32,
    /// The headers of the answer come with the first token, as some servers do it.
    late_headers: bool,
    here: tokio::sync::watch::Sender<u32>,
    /// Keeps the prompts of its calls until this is `false`, as a hybrid route does for a fallback.
    keeps: Option<tokio::sync::watch::Receiver<bool>>,
}

/// A transport that still has the body for a while when its call is over.
#[derive(Default)]
struct Sticky {
    calls: AtomicU32,
    bodies: Arc<AtomicU32>,
    most: AtomicU32,
}

impl Sticky {
    const KEEPS: std::time::Duration = std::time::Duration::from_millis(100);

    fn keep(&self, request: &CompletionRequest) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (body, bodies) = (request.clone(), Arc::clone(&self.bodies));
        let now = bodies.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        tokio::spawn(async move {
            tokio::time::sleep(Self::KEEPS).await;
            bodies.fetch_sub(1, Ordering::SeqCst);
            drop(body);
        });
    }
}

impl Crowd {
    fn wait(&self) -> impl Future<Output = ()> + Send + use<> {
        let (mut here, size) = (self.here.subscribe(), self.size);
        async move { drop(here.wait_for(|here| *here >= size).await) }
    }
}

impl FakeModel {
    fn new(descriptor: ModelDescriptor, flaky: bool) -> Self {
        Self {
            descriptor,
            calls: AtomicU32::new(0),
            flaky,
            seen: Mutex::default(),
            crowd: None,
            sticky: None,
        }
    }
}

pub(crate) fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "fake-1b".to_owned(),
        backend_model: "fake".to_owned(),
        backend: BackendKind::Fake,
        endpoint: None,
        weights_hash: Some(hash("weights")),
        parameters_millions: 1_000,
        context_tokens: 32_768,
        footprint: MemoryFootprint {
            weights_bytes: 0,
            kv_full_bytes_per_token: 0,
            kv_window_bytes_per_token: 0,
            window_tokens: 0,
            fixed_bytes_per_slot: 0,
        },
        capabilities: BackendCapabilities {
            batching: true,
            kv_4bit: false,
            prefix_cache: true,
            lora_hot_swap: true,
            token_logprobs: false,
            constrained_json: true,
            seed: SeedSupport::Supported,
        },
        price: TokenPrice::default(),
        license: "MIT".to_owned(),
        outputs_may_train: true,
    }
}

fn answer(request: &CompletionRequest) -> String {
    let text: String = request
        .messages
        .iter()
        .map(|message| message.content.get().as_str())
        .collect();
    let mut dice = Dice::of(1, 5, &hash(&text).0);
    let table = dice.below(TABLES as u32);
    let (measure, feature, limit) = (dice.below(4), dice.below(4), dice.below(40));
    if text.contains("You examine one claim") {
        return if dice.chance(5_000) {
            r#"{"action":"check","check":{"falsifier":"fragility"}}"#.to_owned()
        } else {
            r#"{"action":"answer","summary":"nothing found"}"#.to_owned()
        };
    }
    match dice.below(100) {
        0..25 => format!(
            r#"{{"action":"query","sql":"SELECT m{table:03}_{measure} FROM t{table:03} LIMIT {limit}"}}"#
        ),
        25..90 => format!(
            r#"{{"action":"claim","claim":{{"statement":"In t{table:03}, group a is higher by 0.8","table":"t{table:03}","measure":"m{table:03}_{measure}","features":["m{table:03}_{feature}"],"sql":"SELECT m{table:03}_{feature} > {limit} AS grp, COUNT(*) AS n, AVG(m{table:03}_{measure}) AS mean, VAR_SAMP(m{table:03}_{measure}) AS variance FROM t{table:03} GROUP BY 1","test":"welch_t","direction":"greater"}}}}"#
        ),
        90..95 => "I am not sure what to do.".to_owned(),
        _ => r#"{"action":"answer","summary":"done"}"#.to_owned(),
    }
}

#[async_trait]
impl InferenceBackend for FakeModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        self.crowd.as_ref().map_or(8, |crowd| crowd.size)
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(sticky) = &self.sticky {
            sticky.keep(&request);
        }
        let tries = {
            let mut seen = self.seen.lock().unwrap();
            let tries = seen.entry(request.step_id).or_default();
            *tries += 1;
            *tries
        };
        if self.flaky && tries == 1 && Dice::of(1, 6, &request.step_id.0).chance(50) {
            return Err(InferenceError::Connect("connection reset".into()));
        }
        let prompt = request
            .messages
            .iter()
            .map(|message| message.content.get().len() as u32 / 4)
            .sum();
        let text = answer(&request);
        let usage = TokenUsage {
            prompt_tokens: prompt,
            cached_prompt_tokens: prompt / 2,
            completion_tokens: text.len() as u32 / 4,
        };
        let chunks = [
            Ok(CompletionChunk::Text {
                delta: redacted(&text),
            }),
            Ok(CompletionChunk::Finished {
                reason: FinishReason::Stop,
                usage,
            }),
        ];
        let chunks = futures_util::stream::iter(chunks);
        let Some(crowd) = &self.crowd else {
            return Ok(chunks.boxed());
        };
        let kept = crowd.keeps.clone().map(|keeps| (request.clone(), keeps));
        // ARC-20: no backend keeps a prompt while it generates.
        drop(request);
        crowd.here.send_modify(|here| *here += 1);
        if let Some((copy, mut keeps)) = kept {
            drop(keeps.wait_for(|keeps| !keeps).await);
            drop(copy);
        }
        if crowd.late_headers {
            crowd.wait().await;
            return Ok(chunks.boxed());
        }
        let first = futures_util::stream::once(crowd.wait()).filter_map(async |()| None);
        Ok(first.chain(chunks).boxed())
    }

    async fn load_adapter(&self, _: &LoraAdapterRef) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn unload_adapter(&self, _: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

/// Simple formulas with the right monotony. Statistics belong to `localrsi-verifier`.
#[derive(Default)]
pub(crate) struct FakeVerifier {
    /// Refuses to certify this many times.
    broken: AtomicU32,
    /// Finds no receipt for any number.
    doubtful: AtomicBool,
}

fn tested(sample: &TestSample) -> TestResult {
    let TestSample::Moments { a, b } = sample else {
        panic!("only one shape is asked for")
    };
    let difference = a.mean.get() - b.mean.get();
    let error = (a.variance.get() / a.n as f64 + b.variance.get() / b.n as f64).sqrt();
    let log10_p = -(difference / error).powi(2) / 4.6;
    TestResult {
        n: a.n + b.n,
        nulls_dropped: 0,
        ..test_result(log10_p.min(-0.01), difference)
    }
}

impl Verifier for FakeVerifier {
    fn check_roles(
        &self,
        _: &Claim,
        _: &QueryFingerprint,
        _: &VisibleSchema,
        _: &OntologyGraph,
    ) -> Result<(), VerifyError> {
        Ok(())
    }

    fn independence_query(
        &self,
        _: &Claim,
        _: &QueryFingerprint,
        _: &VisibleSchema,
        _: &OntologyGraph,
    ) -> Result<Option<EvidenceQuery>, VerifyError> {
        Ok(None)
    }

    fn check_independence(&self, _: &QueryResult) -> Result<(), VerifyError> {
        Ok(())
    }

    fn test(
        &self,
        _: &Registration,
        _: &Claim,
        sample: &TestSample,
    ) -> Result<TestResult, VerifyError> {
        Ok(tested(sample))
    }

    fn plan_evidence(
        &self,
        claim: &Claim,
        _: &QueryFingerprint,
        schema: &VisibleSchema,
        _: &OntologyGraph,
        proposals: &[CheckSpec],
    ) -> Result<EvidencePlan, VerifyError> {
        assert_eq!(schema.tables.len(), TABLES);
        let query = |(at, falsifier): (usize, FalsifierKind)| EvidenceQuery {
            key: format!("{at}"),
            falsifier,
            sql: redacted(&format!(
                "SELECT {at}, {} FROM {}",
                claim.lineage.measure, claim.lineage.entity
            )),
        };
        let kinds = FalsifierKind::ALL
            .into_iter()
            .chain(proposals.iter().map(|proposal| proposal.falsifier));
        let claim_hash = crate::runtime::turn::claim_hash(claim).unwrap();
        Ok(EvidencePlan {
            claim_hash,
            queries: kinds.enumerate().map(query).collect(),
        })
    }

    fn falsify(
        &self,
        registration: &Registration,
        _: &Claim,
        evidence: &EvidenceSet,
    ) -> Result<FalsificationReport, VerifyError> {
        let mut report = crate::runtime::brief::tests::report(
            registration.hypothesis_id,
            registration.claim_hash,
        );
        // With a proposal, the claim has a second chance to fail.
        let mut dice = Dice::of(evidence.len() as u64, 7, &registration.claim_hash.0);
        if dice.chance(2_500) {
            report.results[4].verdict = Verdict::Reject {
                check: CheckId::OutlierDriven,
            };
            report.survived = false;
        }
        Ok(report)
    }

    fn ground(
        &self,
        text: &str,
        _: Option<HypothesisId>,
        values: &[GroundedValue],
        names: &[String],
    ) -> Result<GroundingReport, VerifyError> {
        assert!(!names.is_empty(), "the names of the visible schema");
        // The statement cites 0.8, which is the effect of a real difference.
        let known = !self.doubtful.load(Ordering::Relaxed)
            && values
                .iter()
                .any(|value| (value.value.get() - 0.8).abs() < 1e-9);
        Ok(GroundingReport {
            schema_version: schema::GROUNDING_REPORT,
            text_hash: hash(text),
            citations: vec![],
            grounded: u64::from(known),
            total: 1,
        })
    }

    fn reward(
        &self,
        _: &TrajectoryOutcome,
        _: &RewardPolicy,
    ) -> Result<RewardBreakdown, VerifyError> {
        panic!("discovery computes no reward")
    }

    fn skeptic_reward(&self, _: &SkepticOutcome) -> Result<SkepticReward, VerifyError> {
        panic!("discovery computes no reward")
    }

    fn vault_tests(
        &self,
        frozen: &FrozenFinalists,
        _: u64,
        _: u64,
    ) -> Result<Vec<Option<StatTest>>, VerifyError> {
        Ok(frozen
            .finalists
            .iter()
            .map(|f| Some(f.claim.test))
            .collect())
    }

    /// Bonferroni, which is short.
    fn certify(&self, input: &CertificationInput<'_>) -> Result<Certification, VerifyError> {
        if self.broken.load(Ordering::Relaxed) > 0 {
            self.broken.fetch_sub(1, Ordering::Relaxed);
            return Err(VerifyError::DegenerateVariance);
        }
        let frozen = input.frozen;
        let look = input.uses_prior as u32 + 1;
        let alpha_look =
            localrsi_types::num::UnitF64::new(frozen.alpha.get() / 2f64.powi(look as i32)).unwrap();
        let denominator = (frozen.m_run + input.m_prior).min(64);
        let certificates: Vec<VaultCertificate> = frozen
            .finalists
            .iter()
            .zip(input.evidence)
            .enumerate()
            .map(|(at, (finalist, evidence))| {
                let vault = tested(evidence.sample.as_ref().unwrap());
                let log10 = (vault.p.log10_p() + (denominator as f64).log10()).min(0.0);
                let p_adjusted = PValue::from_log10(log10).unwrap();
                let certified = p_adjusted.p() <= alpha_look.get();
                VaultCertificate {
                    schema_version: schema::VAULT_CERTIFICATE,
                    run_id: frozen.run_id,
                    hypothesis_id: finalist.registration.hypothesis_id,
                    claim_hash: finalist.registration.claim_hash,
                    freeze_hash: input.freeze_hash,
                    split_hash: frozen.split_hash,
                    isolation: input.isolation,
                    correction: frozen.correction,
                    alpha: frozen.alpha,
                    m_run: frozen.m_run,
                    m_prior: input.m_prior,
                    look,
                    alpha_look,
                    denominator,
                    rank: at as u64 + 1,
                    discovery: finalist.discovery.clone(),
                    p_used: vault.p,
                    vault: Some(vault),
                    p_adjusted,
                    vault_checks: vec![],
                    query_receipt: evidence.receipt.sealed_hash,
                    verdict: if certified {
                        VaultVerdict::Certified
                    } else {
                        VaultVerdict::NotSignificant
                    },
                }
            })
            .collect();
        let certified = certificates
            .iter()
            .filter(|one| one.verdict == VaultVerdict::Certified)
            .count() as u64;
        Ok(Certification {
            summary: CertificationSummary {
                schema_version: schema::CERTIFICATION_SUMMARY,
                freeze_hash: input.freeze_hash,
                correction: frozen.correction,
                alpha: frozen.alpha,
                m_run: frozen.m_run,
                m_prior: input.m_prior,
                look,
                alpha_look,
                denominator,
                finalists: certificates.len() as u64,
                certified,
                certified_full_m: certified,
                detectable_effect: (certified == 0).then(|| FiniteF64::new(0.3).unwrap()),
            },
            certificates,
        })
    }
}

fn split() -> VaultSplitReport {
    VaultSplitReport {
        split_hash: hash("split"),
        vault_fingerprint: hash("vault"),
        lineage: hash("lineage"),
        isolation: VaultIsolation::Physical,
        discovery_rows: 600,
        vault_rows: 400,
        quarantined_rows: 0,
    }
}

struct FakeVault(VaultSplitReport);

#[async_trait]
impl SealedVault for FakeVault {
    fn report(&self) -> &VaultSplitReport {
        &self.0
    }

    async fn evaluate(
        self: Box<Self>,
        frozen: &FrozenFinalists,
        tests: &[Option<StatTest>],
    ) -> Result<Vec<VaultEvidence>, DataError> {
        assert_eq!(tests.len(), frozen.finalists.len());
        let evidence = |finalist: &Finalist| {
            assert!(
                finalist
                    .vault_checks
                    .queries
                    .iter()
                    .all(|query| query.falsifier.reruns_on_vault())
            );
            assert_eq!(finalist.vault_checks.queries.len(), 2);
            let sealed = hash(finalist.claim.measurement.sql.get());
            let [a, b] = moments(sealed, true);
            VaultEvidence {
                hypothesis_id: finalist.registration.hypothesis_id,
                claim_hash: finalist.registration.claim_hash,
                sample: Some(TestSample::Moments { a, b }),
                checks: EvidenceSet::new(),
                receipt: receipt(sealed, Partition::SealedVault, 2),
            }
        };
        Ok(frozen.finalists.iter().map(evidence).collect())
    }

    async fn open_comparison(
        self: Box<Self>,
        _: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError> {
        panic!("discovery compares no models")
    }
}

/// One project directory. Each [`Site::start`] is a new process as far as the files can tell.
struct Site {
    dir: PathBuf,
    /// Removes the directory at the end, if this process made it.
    _made: Option<TempDir>,
    config: SwarmConfig,
    openings: Arc<AtomicU32>,
    verifier: Arc<FakeVerifier>,
    model: Arc<FakeModel>,
    lanes: u32,
}

struct Started {
    deps: Deps,
    gate: Gate,
    stores: Stores,
    run: RunId,
    control: Arc<dyn localrsi_types::control::ControlPort>,
    view: Arc<dyn localrsi_types::control::SnapshotSource>,
    events: broadcast::Receiver<SwarmEvent>,
}

impl Site {
    fn new(trajectories: u32) -> Self {
        let made = tempfile::tempdir().unwrap();
        Self {
            dir: made.path().to_owned(),
            _made: Some(made),
            ..Self::at(PathBuf::new(), trajectories)
        }
    }

    fn at(dir: PathBuf, trajectories: u32) -> Self {
        let config = SwarmConfig {
            trajectories,
            ..super::mirror::config()
        };
        Self {
            dir,
            _made: None,
            config,
            openings: Arc::default(),
            verifier: Arc::default(),
            model: Arc::new(FakeModel::new(descriptor(), true)),
            lanes: 8,
        }
    }

    async fn start(&self) -> Started {
        let config = RunConfig::Discover {
            config: Box::new(self.config.clone()),
        };
        let config_hash = ContentHash::of_json("localrsi.config.v1", &config).unwrap();
        let run = RunId::derive(&[&config_hash.0]);
        let clock: Arc<dyn Clock> = Arc::new(WallClock);
        // The process before may need a moment to let go of its lock.
        let stores = loop {
            match open_sqlite(&self.dir, run, clock.clone()).await {
                Err(StoreError::LeaseHeld { .. }) => {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await
                }
                stores => break stores.unwrap(),
            }
        };
        let new = NewRun {
            run_id: run,
            config,
            config_hash,
            code_version: "test".to_owned(),
        };
        let record = stores.runs.create_run(&new).await.unwrap();
        let lease = stores
            .runs
            .acquire_lease(run, "test", 15_000)
            .await
            .unwrap();
        if record.phase == RunPhase::Connect {
            stores
                .runs
                .advance_phase(&lease, RunPhase::Connect, RunPhase::Seal)
                .await
                .unwrap();
        }
        stores
            .runs
            .seal(&lease, hash("dataset"), split().split_hash)
            .await
            .unwrap();
        let openings = Arc::clone(&self.openings);
        let ticket = GateTicket::new(split(), move |_permit| {
            openings.fetch_add(1, Ordering::Relaxed);
            async { Ok(Box::new(FakeVault(split())) as Box<dyn SealedVault>) }
        });
        let gate = Gate::new(
            Box::new(ticket),
            stores.clone(),
            lease.clone(),
            self.verifier.clone(),
        );
        let (events, observer) = broadcast::channel(1 << 16);
        let (snapshots, view) = snapshot_channel(run);
        let (control, commands) = command_channel();
        let route = Route {
            backend: self.model.clone(),
            adapter: None,
            max_lanes: self.lanes,
            cost_milli: 1_000,
            falsify: true,
            price: None,
        };
        let deps = Deps {
            stores: stores.clone(),
            lease,
            discovery: DiscoveryHandle::new(FakeData::new()).unwrap(),
            routes: vec![route],
            meter: None,
            batches: Arc::new(FakeBatches),
            verifier: self.verifier.clone(),
            redactor: Arc::new(localrsi_redact::ByteRedactor),
            clock,
            host: Arc::new(CalmHost),
            nonce_key: [7; 32],
            events,
            snapshots,
            commands,
        };
        Started {
            deps,
            gate,
            stores,
            run,
            control,
            view,
            events: observer,
        }
    }

    fn file(&self, run: RunId, name: &str) -> String {
        std::fs::read_to_string(self.dir.join("runs").join(run.to_string()).join(name)).unwrap()
    }
}

fn command(id: u64, command: ControlCommand) -> CommandEnvelope {
    CommandEnvelope {
        schema_version: schema::CONTROL_COMMAND,
        command_id: id,
        actor: CommandActor::Tui,
        command,
    }
}

/// Events of one process, which have no gap and no repetition.
fn received(events: &mut broadcast::Receiver<SwarmEvent>) -> Vec<SwarmEvent> {
    let mut all: Vec<SwarmEvent> = Vec::new();
    while let Ok(event) = events.try_recv() {
        assert!(
            all.last().is_none_or(|last| last.seq + 1 == event.seq),
            "{event:?}"
        );
        all.push(event);
    }
    all
}

/// `11b`, P2-H6: SYS-7 with the real swarm showed that the permit of a prompt builder was held until
/// the first token, so eight calls were in flight, however many lanes there were (section 2.3).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p2_h6_a_slow_first_token_does_not_hold_the_other_lanes() {
    for late_headers in [false, true] {
        let here = tokio::sync::watch::Sender::new(0);
        let mut calls = here.subscribe();
        let model = FakeModel {
            crowd: Some(Crowd {
                size: 24,
                late_headers,
                here,
                keeps: None,
            }),
            ..FakeModel::new(descriptor(), false)
        };
        let site = Site {
            model: Arc::new(model),
            lanes: 24,
            ..Site::new(64)
        };
        let Started { deps, gate, .. } = site.start().await;
        let cancel = CancellationToken::new();
        let run = tokio::spawn(drive(site.config.clone(), deps, gate, cancel.clone()));
        let all = calls.wait_for(|calls| *calls >= 24);
        let all = tokio::time::timeout(std::time::Duration::from_secs(25), all).await;
        assert!(all.is_ok(), "late headers: {late_headers}");
        drop(all);
        cancel.cancel();
        let stopped = run.await.unwrap();
        assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
    }
}

/// Counts the prompts that are made.
struct Counting(Arc<AtomicU32>);

impl Redactor for Counting {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        // The first words of each prompt.
        if input.starts_with("You are one of many") || input.starts_with("You examine one claim") {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        localrsi_redact::ByteRedactor.redact_str(input)
    }

    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError> {
        localrsi_redact::ByteRedactor.redact_json(raw)
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        localrsi_redact::ByteRedactor.stream()
    }
}

/// CP-36a, NFR-011: the next prompt was made after a lane had become free, and the lane was empty
/// meanwhile, for longer with each turn of the agent. Now it is made while all lanes are busy: two,
/// and not one for each agent that waits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cp_36a_the_next_prompt_is_made_while_the_lanes_are_busy() {
    let (kept, keeps) = tokio::sync::watch::channel(true);
    let model = FakeModel {
        crowd: Some(Crowd {
            size: 2,
            late_headers: true,
            here: tokio::sync::watch::Sender::new(0),
            keeps: Some(keeps),
        }),
        ..FakeModel::new(descriptor(), false)
    };
    let site = Site {
        model: Arc::new(model),
        lanes: 2,
        ..Site::new(32)
    };
    let Started { mut deps, gate, .. } = site.start().await;
    let made = Arc::new(AtomicU32::new(0));
    deps.redactor = Arc::new(Counting(Arc::clone(&made)));
    let config = site.config.clone();
    let run =
        tokio::spawn(async move { drive(config, deps, gate, CancellationToken::new()).await });
    let counts = || {
        let calls = site.model.calls.load(Ordering::Relaxed);
        (calls, made.load(Ordering::SeqCst))
    };
    let limit = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while counts() != (2, 4) && std::time::Instant::now() < limit {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert_eq!(counts(), (2, 4), "calls, and prompts");
    kept.send_replace(false);
    run.await.unwrap().unwrap();
    // Those that were made for nothing are few.
    let (calls, made) = counts();
    println!("{made} prompts for {calls} calls");
    assert!(
        calls > 100 && made < calls + calls / 4,
        "{made} for {calls}"
    );
}

/// `11f`, P2-M2: the permit of a prompt builder went back after 1 s, although a hybrid route kept the
/// prompt for its fallback. It goes back with the last copy, however long that takes, and then at
/// once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p2_m2_a_kept_prompt_keeps_its_permit() {
    let here = tokio::sync::watch::Sender::new(0);
    let mut calls = here.subscribe();
    let (kept, keeps) = tokio::sync::watch::channel(true);
    let model = FakeModel {
        crowd: Some(Crowd {
            size: 25,
            late_headers: true,
            here,
            keeps: Some(keeps),
        }),
        ..FakeModel::new(descriptor(), false)
    };
    let site = Site {
        model: Arc::new(model),
        lanes: 24,
        ..Site::new(64)
    };
    let Started { deps, gate, .. } = site.start().await;
    let cancel = CancellationToken::new();
    let run = tokio::spawn(drive(site.config.clone(), deps, gate, cancel.clone()));
    let seconds = std::time::Duration::from_secs;
    let mut wait_for = async |count: u32| {
        let all = calls.wait_for(|calls| *calls >= count);
        tokio::time::timeout(seconds(25), all)
            .await
            .unwrap()
            .map(|calls| *calls)
    };
    assert_eq!(wait_for(8).await.unwrap(), 8);
    tokio::time::sleep(std::time::Duration::from_millis(1_600)).await;
    assert_eq!(wait_for(8).await.unwrap(), 8, "eight prompts are in memory");
    // No call has an answer yet, and none gets one: only 24 lanes are there for a crowd of 25.
    kept.send_replace(false);
    assert_eq!(wait_for(24).await.unwrap(), 24);
    cancel.cancel();
    let stopped = run.await.unwrap();
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
}

/// `11f`, P2-M2: the end of a turn gave its permit back also when the transport still had the body of
/// the call. With 24 lanes and quick answers there were more than eight prompts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn arc_20_a_body_that_outlives_its_call_keeps_the_permit() {
    let sticky = Arc::new(Sticky::default());
    let model = FakeModel {
        sticky: Some(Arc::clone(&sticky)),
        ..FakeModel::new(descriptor(), false)
    };
    let site = Site {
        model: Arc::new(model),
        lanes: 24,
        ..Site::new(64)
    };
    let Started { deps, gate, .. } = site.start().await;
    let cancel = CancellationToken::new();
    let run = tokio::spawn(drive(site.config.clone(), deps, gate, cancel.clone()));
    let done = async {
        while sticky.calls.load(Ordering::SeqCst) < 48 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    let done = tokio::time::timeout(std::time::Duration::from_secs(25), done).await;
    assert!(done.is_ok(), "no permit is lost");
    assert_eq!(sticky.most.load(Ordering::SeqCst), 8);
    cancel.cancel();
    let stopped = run.await.unwrap();
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
}

/// `10b`: the reducer kept 64 answers and forgot the oldest, so an old boost that was sent again
/// was applied again. The answers are durable now, also across a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn astra_10b_a_command_is_answered_once_however_old_it_is() {
    let site = Site::new(64);
    let boost = |id, epochs| {
        command(
            id,
            ControlCommand::BoostIsland {
                island: 1,
                factor_milli: 2_000,
                epochs,
            },
        )
    };
    let conflict = CommandAck::Refused {
        reason: CommandRefusal::Conflict,
    };
    let Started {
        deps,
        gate,
        run,
        control,
        view,
        stores,
        ..
    } = site.start().await;
    let steering = tokio::spawn(async move {
        while view.latest().phase != RunPhase::Scout {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        let paused = control.submit(command(1, ControlCommand::Pause)).await;
        assert!(matches!(paused, CommandAck::Applied { .. }), "{paused:?}");
        let first = control.submit(boost(2, 4)).await;
        assert!(matches!(first, CommandAck::Scheduled { .. }), "{first:?}");
        for id in 100..200 {
            let lanes = 1 + id as u32 % 8;
            let set = command(id, ControlCommand::SetLlmConcurrency { lanes });
            let ack = control.submit(set).await;
            assert!(!matches!(ack, CommandAck::Refused { .. }), "{ack:?}");
        }
        assert_eq!(control.submit(boost(2, 4)).await, first);
        assert_eq!(control.submit(boost(2, 5)).await, conflict);
        let other = CommandEnvelope {
            actor: CommandActor::Signal,
            ..boost(2, 5)
        };
        let other = control.submit(other).await;
        assert!(
            matches!(other, CommandAck::Scheduled { .. }) && other != first,
            "another sender has its own IDs: {other:?}"
        );
        let drained = command(300, ControlCommand::DrainGracefully);
        control.submit(drained).await;
        first
    });
    let stopped = drive(site.config.clone(), deps, gate, CancellationToken::new()).await;
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
    let first = steering.await.unwrap();
    let boosts = |events: Vec<localrsi_types::swarm::SwarmEvent>| {
        let of_two = |event: &&SwarmEvent| {
            matches!(
                event.kind,
                SwarmEventKind::OperatorCommand {
                    command_id: 2,
                    actor: CommandActor::Tui,
                    ..
                }
            )
        };
        events.iter().filter(of_two).count()
    };
    assert_eq!(boosts(stores.runs.events(run, 0, 10_000).await.unwrap()), 1);
    drop(stores);

    // Another process, whose reducer is rebuilt from the log.
    let Started {
        deps,
        gate,
        control,
        view,
        stores,
        ..
    } = site.start().await;
    let steering = tokio::spawn(async move {
        while view.latest().phase != RunPhase::Scout {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        assert_eq!(control.submit(boost(2, 4)).await, first);
        assert_eq!(control.submit(boost(2, 5)).await, conflict);
        control
            .submit(command(301, ControlCommand::DrainGracefully))
            .await;
    });
    let stopped = drive(site.config.clone(), deps, gate, CancellationToken::new()).await;
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
    steering.await.unwrap();
    assert_eq!(boosts(stores.runs.events(run, 0, 10_000).await.unwrap()), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fr_040_a_run_goes_from_profile_to_report() {
    let site = Site::new(24);
    let Started {
        deps,
        gate,
        stores,
        run,
        view,
        mut events,
        control,
    } = site.start().await;
    let receipt = drive(site.config.clone(), deps, gate, CancellationToken::new())
        .await
        .unwrap();

    let record = stores.runs.run(run).await.unwrap();
    assert_eq!(
        (record.phase, record.status),
        (RunPhase::Report, RunStatus::Completed)
    );
    assert_eq!(record.spend.reserved, MicroUsd(0));
    let summary = receipt.certification.as_ref().unwrap();
    assert!(
        summary.finalists > 2 && summary.certified > 0 && summary.certified < summary.finalists,
        "{summary:?}"
    );
    assert_eq!(
        (receipt.certified.len() + receipt.rejected.len()) as u64,
        summary.finalists
    );
    assert_eq!(
        receipt.receipt_hash,
        crate::report::hash_of(&receipt).unwrap()
    );
    assert_eq!(
        site.openings.load(Ordering::Relaxed),
        1,
        "the Vault opens once"
    );

    // M is the number of hypotheses, and the ledger has the same number.
    let frozen = stores.runs.frozen(run).await.unwrap().unwrap();
    let all = stores.control.hypothesis_ids(run).await.unwrap();
    assert_eq!(
        (record.m_run, receipt.m_run, frozen.m_run),
        (all.len() as u64, all.len() as u64, all.len() as u64)
    );
    let charge = stores
        .vault_ledger
        .find(freeze_hash(&frozen).unwrap())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (charge.m_run, charge.m_prior, charge.uses_prior),
        (frozen.m_run, 0, 0)
    );
    assert!(receipt.vault_ledger_new);

    let seen = received(&mut events);
    let place = |wanted: fn(&SwarmEventKind) -> bool| {
        seen.iter().position(|event| wanted(&event.kind)).unwrap()
    };
    let frozen_at = place(|event| matches!(event, SwarmEventKind::FinalistsFrozen { .. }));
    let certified_at = place(|event| matches!(event, SwarmEventKind::Certified { .. }));
    let last_turn = seen
        .iter()
        .rposition(|event| matches!(event.kind, SwarmEventKind::StepCompleted { .. }))
        .unwrap();
    assert!(
        last_turn < frozen_at && frozen_at < certified_at,
        "no agent runs after the freeze"
    );
    assert_eq!(
        seen.last().unwrap().seq,
        stores.runs.run(run).await.unwrap().last_seq
    );
    let view = view.latest();
    assert_eq!(
        (view.phase, view.status, view.m_run),
        (RunPhase::Report, RunStatus::Completed, frozen.m_run)
    );
    let late = control.submit(command(9, ControlCommand::Pause)).await;
    assert_eq!(
        late,
        CommandAck::Refused {
            reason: CommandRefusal::Busy
        },
        "nobody listens after the end"
    );

    // The files.
    let stored: RunReceipt = serde_json::from_str(&site.file(run, "receipt.json")).unwrap();
    assert_eq!(stored, receipt);
    let report = site.file(run, "report.md");
    assert!(
        report.contains("Vault isolation          physical"),
        "{report}"
    );
    assert_eq!(
        report
            .matches(
                "
### F-"
            )
            .count() as u64,
        summary.certified
    );
    assert_eq!(
        report.matches("> In t").count() as u64,
        summary.certified,
        "grounded statements are quoted"
    );
    let grounding = stores.grounding(run).await.unwrap();
    assert_eq!(
        (grounding.cited, grounding.grounded),
        (summary.certified, summary.certified),
        "one receipt per certified finding"
    );
    assert!(
        report.contains("## Finalists that the Vault rejected")
            && report.contains("refuted: outlier driven")
    );
    let transcript = site.file(run, "transcripts.jsonl");
    let lines: Vec<serde_json::Value> = transcript
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines[0]["record"], "header");
    let of = |kind: &str| lines.iter().filter(|line| line["record"] == kind).count() as u64;
    let totals = stores.control.totals(run).await.unwrap();
    assert_eq!((of("step"), of("epoch")), (totals.turns, totals.epochs));
    assert!(
        lines
            .iter()
            .filter(|line| line["record"] == "step")
            .all(|line| line["output"].is_string() || line["error"].is_object())
    );

    observers_read_what_was_written(&stores, run).await;
    a_finding_becomes_a_program(&stores, run, &receipt).await;

    // A second start returns the same receipt and runs nothing.
    let calls = site.model.calls.load(Ordering::Relaxed);
    drop(stores);
    let again = site.start().await;
    let repeated = drive(
        site.config.clone(),
        again.deps,
        again.gate,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    assert_eq!(repeated, receipt);
    assert_eq!(
        (
            site.openings.load(Ordering::Relaxed),
            site.model.calls.load(Ordering::Relaxed)
        ),
        (1, calls)
    );
}

/// P2-H7 and P2-M17: the short rows of a viewer say what the documents say, and every change of a
/// finding has an event that brings it back.
async fn observers_read_what_was_written(stores: &Stores, run: RunId) {
    let last = stores.runs.run(run).await.unwrap().last_seq;
    let read = async |after| stores.runs.findings(run, after, 10_000).await.unwrap();
    let rows = read(None).await;
    assert_eq!(read(Some(0)).await, rows);
    assert_eq!(read(Some(last)).await, []);
    let mut counts = stores.runs.finding_counts(run).await.unwrap();
    let mut skipped = 0;
    for status in FindingRow::STATUSES {
        let whole = stores.runs.hypotheses(run, Some(status)).await.unwrap();
        let counted = counts.iter().position(|(one, _)| *one == status);
        let counted = counted.map_or(0, |at| counts.swap_remove(at).1);
        assert_eq!(counted, whole.len() as u64, "{status:?}");
        for one in whole {
            let row = rows.iter().find(|r| r.hypothesis_id == one.hypothesis_id);
            let row = row.unwrap();
            let test = one.discovery.as_ref().unwrap();
            assert_eq!(
                (row.status, row.island, &row.finding, &row.statement),
                (status, one.island, &one.finding, &one.claim.statement)
            );
            assert_eq!(
                (row.test, row.p, row.n, row.effect),
                (
                    one.claim.test,
                    Some(test.p),
                    test.n,
                    test.effect.map(|effect| effect.value)
                )
            );
            let (_, _, report) = stores.control.evidence(one.hypothesis_id).await.unwrap();
            for (mark, result) in row.checks.iter().zip(&report.results) {
                let first = match (&result.verdict, result.applicable) {
                    (Verdict::Reject { .. }, _) => FalsifierMark::Reject,
                    (Verdict::Unresolved { .. }, _) => FalsifierMark::Unresolved,
                    (Verdict::Pass, true) => FalsifierMark::Pass,
                    (Verdict::Pass, false) => FalsifierMark::NotApplicable,
                };
                skipped += usize::from(first == FalsifierMark::NotApplicable);
                assert!([Some(first), Some(FalsifierMark::Reject)].contains(mark));
            }
        }
    }
    assert!(counts.is_empty() && !rows.is_empty() && skipped > 0);
    let epochs = stores.control.epochs(run).await.unwrap();
    assert_eq!(
        stores.runs.closed_epoch(run).await.unwrap(),
        epochs.last().unwrap().0
    );
}

/// FR-085: what the Vault certified compiles, and the program measures the same again. What it
/// rejected does not compile.
async fn a_finding_becomes_a_program(stores: &Stores, run: RunId, receipt: &RunReceipt) {
    let certificates = stores.runs.certificates(run).await.unwrap();
    let passed = |one: &&VaultCertificate| one.verdict == VaultVerdict::Certified;
    let candidates = async |status| stores.runs.hypotheses(run, status).await.unwrap();
    let certified = candidates(Some(HypothesisStatus::Certified)).await;
    let rejected = candidates(Some(HypothesisStatus::VaultRejected)).await;
    assert_eq!(
        (certified.len(), rejected.len()),
        (receipt.certified.len(), receipt.rejected.len())
    );
    let of = |candidate: &HypothesisCandidate| {
        certificates
            .iter()
            .find(|one| one.hypothesis_id == candidate.hypothesis_id)
            .unwrap()
    };
    let source = FakeData::new();
    let runner = Runner {
        source: source.clone(),
        batches: Arc::new(FakeBatches),
        verifier: Arc::new(FakeVerifier::default()),
        predictions: stores.predictions.clone(),
        clock: Arc::new(WallClock),
    };
    let discovery = DiscoveryHandle::new(source).unwrap();
    for candidate in &certified {
        let certificate = of(candidate);
        let program = compile_program(candidate, certificate, receipt).unwrap();
        let yaml = program_to_yaml(&program).unwrap();
        // As another process would make it, from the stored documents.
        let again: RunReceipt =
            serde_json::from_str(&serde_json::to_string(receipt).unwrap()).unwrap();
        assert_eq!(
            program_to_yaml(&compile_program(candidate, certificate, &again).unwrap()).unwrap(),
            yaml
        );
        assert_eq!(program_from_yaml(&yaml).unwrap(), program);

        let effect = PredictionSpec {
            target: "effect_1d".to_owned(),
            node: "test".to_owned(),
            field: "effect".to_owned(),
            horizon_ms: 86_400_000,
            outcome_query: redacted("SELECT AVG(m000_1) AS actual FROM t000 WHERE m000_0 < $as_of"),
            half_width: FiniteF64::new(0.1).unwrap(),
            coverage: localrsi_types::num::UnitF64::new(0.8).unwrap(),
            min_coverage: localrsi_types::num::UnitF64::new(0.7).unwrap(),
            window: 10,
        };
        // Its fake rows have no names of their own, and two of them have no deciles.
        let program = complete(&program, &discovery, Some(effect), |_| Frame::default())
            .await
            .unwrap();
        let typed = |input: &ProgramInput| {
            input
                .columns
                .iter()
                .all(|column| column.logical_type == LogicalType::Float)
        };
        assert!(program.body.inputs.iter().all(typed) && program.body.drift.is_empty());
        stores.project.put_program(&program).await.unwrap();
        let Executed::Ran(done) = execute(&program, WallClock.now(), &runner).await.unwrap() else {
            panic!("it drifted")
        };
        let measured = done.prediction.unwrap().draft.point.get();
        assert!((measured - certificate.discovery.effect.unwrap().value.get()).abs() < 1e-9);
        assert_eq!(
            done.fired,
            [format!(
                "alert_{}",
                program.finding.to_lowercase().replace('-', "_")
            )]
        );
    }

    let refused = |candidate, certificate: &VaultCertificate, receipt: &RunReceipt| {
        compile_program(candidate, certificate, receipt)
            .unwrap_err()
            .to_string()
    };
    let uncertified = "program is not certified for this data source";
    assert_eq!(
        refused(&rejected[0], of(&rejected[0]), receipt),
        uncertified
    );
    // Raising the verdict by hand does not help: the receipt does not list that certificate.
    let raised = VaultCertificate {
        verdict: VaultVerdict::Certified,
        ..of(&rejected[0]).clone()
    };
    assert_eq!(refused(&rejected[0], &raised, receipt), uncertified);
    let listed = RunReceipt {
        certified: vec![receipt_hash(&raised).unwrap()],
        ..receipt.clone()
    };
    assert!(
        refused(&rejected[0], &raised, &listed).contains("hash"),
        "nor does changing the receipt"
    );
    // A certificate speaks for its own claim only.
    let other = certificates
        .iter()
        .filter(passed)
        .find(|one| one.hypothesis_id != certified[0].hypothesis_id)
        .unwrap();
    assert!(refused(&certified[0], other, receipt).contains("hash"));
}

/// A sentence whose numbers have no receipt is left out, and the template says the same without it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fr_049_report_from_templates() {
    let site = Site::new(16);
    site.verifier.doubtful.store(true, Ordering::Relaxed);
    let Started {
        stores,
        deps,
        gate,
        run,
        ..
    } = site.start().await;
    let receipt = drive(site.config.clone(), deps, gate, CancellationToken::new())
        .await
        .unwrap();
    let certified = receipt.certified.len();
    assert!(certified > 0);
    let report = site.file(run, "report.md");
    assert_eq!(report.matches("\n### F-").count(), certified, "{report}");
    assert_eq!(
        report
            .matches("its numbers could not be matched to receipts")
            .count(),
        certified
    );
    // `11e`, P2-M6: nor are the tables printed, because nothing grounds them.
    assert_eq!(report.matches("NOT GROUNDED").count(), certified);
    assert!(!report.contains("\n| Discovery | "), "{report}");
    // The rate counts what the block took out, or it would always be 1.
    let grounding = stores.grounding(run).await.unwrap();
    assert_eq!((grounding.cited, grounding.grounded), (certified as u64, 0));
    // Everything that the model says in words.
    for said in [
        "group a is higher",
        "I am not sure",
        "nothing found",
        "done",
    ] {
        assert!(!report.contains(said), "{said}: {report}");
    }
}

/// The money for the search is gone long before the agents are done. What they found until then is
/// frozen, examined and reported.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fr_050_budget_still_reports() {
    const TOKENS: u64 = 150_000;
    let mut site = Site::new(24);
    site.config.budget.max_tokens = Some(TOKENS);
    let Started {
        deps,
        gate,
        stores,
        run,
        ..
    } = site.start().await;
    let receipt = drive(site.config.clone(), deps, gate, CancellationToken::new())
        .await
        .unwrap();
    let record = stores.runs.run(run).await.unwrap();
    assert_eq!(
        (record.phase, record.status),
        (RunPhase::Report, RunStatus::Completed)
    );
    println!(
        "budget: {} of {TOKENS} tokens, M {}",
        receipt.usage_total_tokens, receipt.m_run
    );
    assert!(
        (TOKENS / 2..=TOKENS).contains(&receipt.usage_total_tokens),
        "{}",
        receipt.usage_total_tokens
    );
    assert_eq!(receipt.usage_total_tokens, record.spend.tokens);
    let summary = receipt.certification.as_ref().unwrap();
    assert!(
        summary.finalists > 0
            && summary.m_run == stores.control.hypothesis_ids(run).await.unwrap().len() as u64
    );
    let stopped = stores.runs.agents(run).await.unwrap();
    assert!(
        stopped
            .iter()
            .any(|agent| agent.phase == AgentPhase::BudgetExhausted),
        "{stopped:?}"
    );
    assert!(
        site.file(run, "report.md")
            .contains("## Certified findings")
    );
}

/// SQL-61 and NFR-013: the layers behind the SQL guard have failed. No agent can mend that, so the
/// run stops at once and says so. With a sound source it goes on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_breach_of_the_data_layer_stops_the_run() {
    for broken in [Broken::Write, Broken::VaultRows] {
        let site = Site::new(24);
        let Started {
            mut deps,
            gate,
            stores,
            run,
            view,
            ..
        } = site.start().await;
        let data = Arc::new(FakeData::build(Some(broken)));
        deps.discovery = DiscoveryHandle::new(data.clone()).unwrap();
        let stopped = drive(site.config.clone(), deps, gate, CancellationToken::new()).await;
        match (broken, &stopped) {
            (
                Broken::Write,
                Err(SwarmError::Data(DataError::Execute {
                    kind: QueryFailure::WriteAttempt,
                })),
            )
            | (Broken::VaultRows, Err(SwarmError::Data(DataError::IsolationTooWeak))) => {}
            _ => panic!("{broken:?}: {stopped:?}"),
        }
        // The queries that were under way at that moment, and none after them.
        let asked = data.queries.load(Ordering::Relaxed);
        assert!((21..=28).contains(&asked), "{asked}");
        let record = stores.runs.run(run).await.unwrap();
        assert_eq!(
            (record.phase, record.status),
            (RunPhase::Scout, RunStatus::Failed)
        );
        assert_eq!(view.latest().status, RunStatus::Failed);
        assert_eq!(site.openings.load(Ordering::Relaxed), 0);
        drop(stores);

        let Started { deps, gate, .. } = site.start().await;
        let receipt = drive(site.config.clone(), deps, gate, CancellationToken::new())
            .await
            .unwrap();
        assert!(receipt.certification.unwrap().certified > 0);
    }
}

/// What the tools of a run work with, on an empty store. The site has to stay alive meanwhile.
pub(crate) async fn engines() -> (impl Sized, Arc<Engines>, Arc<FakeData>) {
    let site = Site::new(8);
    let Started { deps, stores, .. } = site.start().await;
    let data = FakeData::new();
    let header = crate::core::state::tests::header(1, 8, 2, TABLES, 4);
    let engines = Arc::new(Engines {
        store: stores.control.clone(),
        levels: Levels::new(&data.schema, &data.ontology, &header.space, None),
        header: Arc::new(header),
        served: vec![],
        meter: None,
        discovery: DiscoveryHandle::new(data.clone()).unwrap(),
        batches: deps.batches,
        verifier: deps.verifier,
        redactor: deps.redactor,
        limits: QueryLimits::default(),
        sandbox_limits: SandboxLimits::default(),
        shared: Shared::default(),
    });
    (site, engines, data)
}

/// 64 agents want the same rows at once. One query runs, and everybody gets its result.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cp_102_no_second_execution() {
    let (_site, engines, data) = engines().await;
    // All places are taken, so the first flight is still open when the last caller arrives.
    let mut places = Vec::new();
    while engines.shared.sql.load().0 < 4 {
        places.push(engines.shared.sql.enter(Priority::Usual).await);
    }
    // Not one of the texts that the fake source refuses.
    let sql = redacted("SELECT m000_1 FROM t000 LIMIT 8");
    let callers: Vec<_> = (0..64)
        .map(|_| {
            let (engines, sql) = (engines.clone(), sql.clone());
            tokio::spawn(async move { engines.fetch(&sql, Priority::Usual).await })
        })
        .collect();
    while engines.shared.coalesced.load(Ordering::Relaxed) < 63 {
        tokio::task::yield_now().await;
    }
    assert_eq!(data.queries.load(Ordering::Relaxed), 0);
    drop(places);
    let mut receipts = Vec::new();
    for caller in callers {
        match caller.await.unwrap() {
            Ok(answer) => receipts.push(answer.data.result.receipt.clone()),
            Err(failed) => panic!("{failed:?}"),
        }
    }
    assert_eq!(data.queries.load(Ordering::Relaxed), 1);
    assert!(receipts.iter().all(|receipt| *receipt == receipts[0]));
}

/// CP-11: the prompt is ready before its grant is on the disk, and it waits in this process. Without
/// the grant nobody ever sees it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cp_11_no_request_leaves_before_its_grant_is_durable() {
    let (_site, mut engines, _) = engines().await;
    let model = Arc::new(FakeModel::new(descriptor(), false));
    let served = Served::new(model.clone(), None);
    Arc::get_mut(&mut engines).unwrap().served.push(served);
    let slot = AgentSlot::vacant();
    let job = TurnJob::new(slot.key(0), &slot);
    let calls = || model.calls.load(Ordering::SeqCst);
    let turn = |granted| {
        let (engines, job) = (engines.clone(), job.clone());
        let started = Arc::new(AtomicU32::new(0));
        let count = started.clone();
        let turn = tokio::spawn(async move {
            let started = move |_| {
                count.fetch_add(1, Ordering::SeqCst);
            };
            let told = turn::Told {
                started,
                call_ended: drop,
            };
            turn::run(
                &engines,
                &job,
                &CancellationToken::new(),
                granted,
                None,
                told,
            )
            .await
        });
        (turn, started)
    };
    let long = std::time::Duration::from_millis(100);

    let (go, granted) = oneshot::channel();
    let (waits, started) = turn(granted);
    tokio::time::sleep(long).await;
    assert!(!waits.is_finished());
    assert_eq!((calls(), started.load(Ordering::SeqCst)), (0, 0));
    go.send(()).unwrap();
    let (outcome, _) = waits.await.unwrap().unwrap();
    assert!(outcome.usage.completion > 0, "{outcome:?}");
    assert_eq!((calls(), started.load(Ordering::SeqCst)), (1, 1));

    // The agent has ended while its grant was written.
    let (go, granted) = oneshot::channel();
    let (gone, started) = turn(granted);
    tokio::time::sleep(long).await;
    drop(go);
    assert!(gone.await.unwrap().is_none());
    assert_eq!((calls(), started.load(Ordering::SeqCst)), (1, 0));
}

/// NFR-011: the end of a call is told before its answer is read, so the lane has its next call by
/// then. Only a few answers wait like that, or their texts would add up.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nfr_011_the_end_of_a_call_comes_before_its_answer() {
    let (_site, mut engines, _) = engines().await;
    let model = Arc::new(FakeModel::new(descriptor(), false));
    let set = Arc::get_mut(&mut engines).unwrap();
    set.served.push(Served::new(model, None));
    Arc::make_mut(&mut set.header).routes[0].lane_cache = false;
    let slot = AgentSlot::vacant();
    let job = TurnJob::new(slot.key(0), &slot);
    let turn = async || {
        let (tell, told) = std::sync::mpsc::channel();
        let ended = turn::Told {
            started: |_| {},
            call_ended: move |event| tell.send(event).unwrap(),
        };
        let (go, granted) = oneshot::channel();
        go.send(()).unwrap();
        let cancel = CancellationToken::new();
        let turn = turn::run(&engines, &job, &cancel, granted, None, ended).await;
        (turn.unwrap().0, told.try_recv().ok())
    };
    let (outcome, told) = turn().await;
    match told {
        Some(crate::core::event::ControlEvent::CallEnded {
            key,
            usage,
            decode_ms,
        }) => assert_eq!(
            (key, usage, decode_ms),
            (job.key, outcome.usage, outcome.decode_ms)
        ),
        other => panic!("{other:?}"),
    }
    let places = engines.shared.readers.available_permits() as u32;
    assert_eq!(places as usize, turn::READERS, "given back");
    let busy = engines.shared.readers.try_acquire_many(places).unwrap();
    let (outcome, told) = turn().await;
    assert!(outcome.usage.completion > 0 && told.is_none(), "{told:?}");
    drop(busy);
}

/// CP-36a: a turn uses the messages that were made ahead of it. If something went wrong with them, it
/// makes them itself, as if nobody had tried.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cp_36a_messages_that_failed_ahead_of_a_turn_do_not_fail_it() {
    let (_site, mut engines, _) = engines().await;
    let model = Arc::new(FakeModel::new(descriptor(), false));
    let set = Arc::get_mut(&mut engines).unwrap();
    set.served.push(Served::new(model, None));
    let slot = AgentSlot::vacant();
    let job = TurnJob::new(slot.key(0), &slot);
    let turn = async |ahead| {
        let told = turn::Told {
            started: |_| {},
            call_ended: |_| {},
        };
        let (go, granted) = oneshot::channel();
        go.send(()).unwrap();
        let cancel = CancellationToken::new();
        let turn = turn::run(&engines, &job, &cancel, granted, ahead, told).await;
        let outcome = turn.unwrap().0;
        (outcome.usage.prompt, format!("{:?}", outcome.result))
    };
    let made = |messages| {
        let (tell, made) = oneshot::channel();
        assert!(tell.send(messages).is_ok());
        Some(made)
    };
    let alone = turn(None).await;
    let own = turn::messages(&engines, job.text).await.unwrap();
    assert_eq!(turn(made(Ok(own.clone()))).await, alone);
    // They are not made a second time.
    let marked = own[..1].iter().cloned().map(|message| ChatMessage {
        content: redacted("You examine one claim"),
        ..message
    });
    assert_ne!(turn(made(Ok(marked.collect()))).await, alone);

    let failed = Failed::new(ErrorClass::Permanent, crate::core::event::Cause::Other);
    assert_eq!(turn(made(Err(failed))).await, alone);
    let (stopped, never) = oneshot::channel();
    drop(stopped);
    assert_eq!(turn(Some(never)).await, alone);
}

/// MT-04: the groups of one query are written together, and each of them counts once, whatever is
/// known already and however many there are.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mt_04_the_groups_of_a_query_count_once_each() {
    let site = Site::new(8);
    let Started {
        deps, stores, run, ..
    } = site.start().await;
    let (_other, engines, _) = engines().await;
    let claim = a_claim(&engines);
    let group = |n: u32| HypothesisId::derive(&[b"group", &n.to_le_bytes()]);
    let claims = [b"one", b"two", b"six"].map(|name| HypothesisId::derive(&[name]));
    // 1, then 5 of which one is new, then 60 of which 53 are new, with one twice and a claim.
    let mut groups = [
        (0..1).collect::<Vec<_>>(),
        (0..2).collect(),
        (0..55).collect(),
    ]
    .map(|numbers| numbers.into_iter().map(group).collect::<Vec<_>>());
    groups[1].extend([group(0), group(1), group(0)]);
    groups[2].extend([group(54), claims[0], claims[1]]);
    for ((hypothesis, groups), m) in claims.iter().zip(&groups).zip([2, 4, 58]) {
        for _again in 0..2 {
            let registered =
                stores
                    .runs
                    .register_hypothesis(&deps.lease, *hypothesis, &claim, groups);
            registered.await.unwrap();
            let tally = stores.control.tally(run).await.unwrap();
            assert_eq!((tally.m_run, tally.rows), (m, m));
        }
    }
    assert_eq!(stores.control.tally(run).await.unwrap().claims, 3);
}

pub(crate) fn a_claim(engines: &Engines) -> Claim {
    let text = r#"{"action":"claim","claim":{"statement":"In t000, group a is higher by 0.8","table":"t000","measure":"m000_1","features":["m000_2"],"sql":"SELECT m000_2 > 3 AS grp, COUNT(*) AS n, AVG(m000_1) AS mean, VAR_SAMP(m000_1) AS variance FROM t000 GROUP BY 1","test":"welch_t","direction":"greater"}}"#;
    let (seed, schema) = (engines.header.seed, engines.discovery.schema());
    let archetype = Archetype::HypothesisScout;
    match action::parse(text, archetype, seed, schema, &*engines.redactor) {
        Ok(Action::Claim(claim)) => *claim,
        _ => panic!("this is a claim"),
    }
}

/// A reader that keeps its snapshot for an hour does not hold up the writer, and keeps what it has.
#[test]
fn cp_115_reader_never_blocks() {
    let run = RunId::derive(&[b"reader"]);
    let (writer, view) = snapshot_channel(run);
    let kept = view.latest();
    let (done, wait) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for _ in 0..10_000 {
            writer.update(|snapshot| snapshot.seq += 1);
        }
        done.send(writer).unwrap();
    });
    let writer = wait
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("the writer waits for the reader");
    assert_eq!((kept.seq, view.latest().seq), (0, 10_000));
    assert!(writer.is_watched());
    drop(view);
    assert!(
        !writer.is_watched(),
        "and nobody builds snapshots for no one"
    );
}

/// 0.7 cents per call, whatever the price of the route says.
struct FakeMeter {
    model: Arc<FakeModel>,
    carried: Mutex<Vec<MicroUsd>>,
}

const CALL: u64 = 7_000;

impl SpendMeter for FakeMeter {
    fn carry_over(&self, spent: MicroUsd) {
        self.carried.lock().unwrap().push(spent);
    }

    fn step_cost(&self, step: localrsi_types::id::StepId) -> MicroUsd {
        let tries = self.model.seen.lock().unwrap().get(&step).copied();
        MicroUsd(u64::from(tries.unwrap_or(0)) * CALL)
    }

    fn record_in(&self, _: AttemptLedger) {}

    fn open_step(&self, step: localrsi_types::id::StepId) -> MicroUsd {
        self.step_cost(step)
    }

    fn settle_step(&self, _: localrsi_types::id::StepId) {}
}

/// The most that one try can cost, and more than the reservation of a step.
const MOST: u64 = 1_000_000;

/// A router inside of a process that dies. Each request is tried twice, and the second try is
/// still in flight when that happens. Counts nothing itself.
struct Dying {
    model: Arc<FakeModel>,
    /// What the first try did cost, if that is known.
    first: Option<MicroUsd>,
    attempts: std::sync::OnceLock<AttemptLedger>,
    in_flight: tokio::sync::watch::Sender<usize>,
    carried: Mutex<Vec<MicroUsd>>,
}

#[async_trait]
impl InferenceBackend for Dying {
    fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }

    fn slots(&self) -> u32 {
        self.model.slots()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let (ledger, step) = (self.attempts.get().unwrap(), request.step_id);
        let first = ledger.reserve(step, MicroUsd(MOST)).await.unwrap();
        if let Some(cost) = self.first {
            ledger.settle(first, cost).await.unwrap();
        }
        assert!(ledger.reserve(step, MicroUsd(MOST)).await.unwrap() > first);
        self.in_flight.send_modify(|count| *count += 1);
        std::future::pending().await
    }

    async fn load_adapter(&self, _: &LoraAdapterRef) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn unload_adapter(&self, _: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

impl SpendMeter for Dying {
    fn carry_over(&self, spent: MicroUsd) {
        self.carried.lock().unwrap().push(spent);
    }

    fn record_in(&self, attempts: AttemptLedger) {
        assert!(self.attempts.set(attempts).is_ok(), "once per process");
    }

    fn open_step(&self, _: localrsi_types::id::StepId) -> MicroUsd {
        MicroUsd(0)
    }

    fn step_cost(&self, _: localrsi_types::id::StepId) -> MicroUsd {
        MicroUsd(0)
    }

    fn settle_step(&self, _: localrsi_types::id::StepId) {}
}

/// `11f`, H-4: SQLite had one reservation per step, and a router can bill a step several times. A
/// billed try, its retry and a crash before the end of the turn then left one of them unpaid.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h4_every_try_of_a_lost_turn_counts_against_the_cap() {
    // The first try was billed, or it was refused without a bill.
    for (first, per_turn) in [(None, 2 * MOST), (Some(MicroUsd(0)), MOST)] {
        let mut site = Site::new(24);
        site.config.budget.max_spend = Some(MicroUsd(1_000 * MOST));
        let mut priced = descriptor();
        priced.price.completion = MicroUsd(1);
        site.model = Arc::new(FakeModel::new(priced, false));
        let dying = || {
            Arc::new(Dying {
                model: site.model.clone(),
                first,
                attempts: std::sync::OnceLock::new(),
                in_flight: tokio::sync::watch::channel(0).0,
                carried: Mutex::default(),
            })
        };
        let mut spent = 0;
        // All lanes are busy. After a crash the steps that were open run one at a time (CP-122).
        for lanes in [8, 1] {
            let router = dying();
            let mut started = site.start().await;
            started.deps.meter = Some(router.clone());
            started.deps.routes[0].backend = router.clone();
            let run = tokio::spawn(drive(
                site.config.clone(),
                started.deps,
                started.gate,
                CancellationToken::new(),
            ));
            let mut busy = router.in_flight.subscribe();
            busy.wait_for(|count| *count == lanes).await.unwrap();
            let carried = router.carried.lock().unwrap().clone();
            let before = (spent > 0).then_some(MicroUsd(spent));
            assert_eq!(carried, Vec::from_iter(before));
            // The process dies.
            run.abort();
            assert!(run.await.unwrap_err().is_cancelled());
            let open = started.stores.control.attempts(started.run).await.unwrap();
            assert_eq!(open.len(), lanes);
            assert!(open.iter().all(|(_, most)| *most == per_turn), "{open:?}");
            spent += lanes as u64 * per_turn;
        }
        // The next one counts all of it before its first call, and pays it.
        let meter = dying();
        let mut started = site.start().await;
        started.deps.meter = Some(meter.clone());
        let receipt = drive(
            site.config.clone(),
            started.deps,
            started.gate,
            CancellationToken::new(),
        );
        let receipt = receipt.await.unwrap();
        assert_eq!(*meter.carried.lock().unwrap(), [MicroUsd(spent)]);
        // These calls were free, so nothing is added and nothing is counted twice.
        assert_eq!(receipt.spend, MicroUsd(spent));
        let record = started.stores.runs.run(started.run).await.unwrap();
        assert_eq!(record.spend.settled, MicroUsd(spent));
        assert_eq!(record.spend.reserved, MicroUsd(0));
        let open = started.stores.control.attempts(started.run).await.unwrap();
        assert_eq!(open, []);
    }
}

/// How the turns of [`Billed`] end.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Fate {
    /// Its thread is busy for so many milliseconds, so neither a cancel nor an abort reaches it.
    Busy(u64),
    /// The first two turns break something in their own task.
    Panics,
    /// The first turn of each step fails and has cost this. The next one never ends.
    FailsFirst(u64),
    /// Answers, for nothing.
    Free,
}

/// A router that sends two requests for each turn, both of which can be billed.
struct Billed {
    model: Arc<FakeModel>,
    fate: Fate,
    attempts: std::sync::OnceLock<AttemptLedger>,
    costs: Mutex<HashMap<localrsi_types::id::StepId, u64>>,
    /// Turns whose requests are on the way.
    sent: tokio::sync::watch::Sender<usize>,
    carried: Mutex<Vec<MicroUsd>>,
}

impl Billed {
    fn new(model: &Arc<FakeModel>, fate: Fate) -> Arc<Self> {
        Arc::new(Self {
            model: model.clone(),
            fate,
            attempts: std::sync::OnceLock::new(),
            costs: Mutex::default(),
            sent: tokio::sync::watch::channel(0).0,
            carried: Mutex::default(),
        })
    }

    async fn send(&self, step: localrsi_types::id::StepId) {
        let ledger = self.attempts.get().unwrap();
        for _ in 0..2 {
            ledger.reserve(step, MicroUsd(MOST)).await.unwrap();
            *self.costs.lock().unwrap().entry(step).or_default() += MOST;
        }
        self.sent.send_modify(|count| *count += 1);
    }
}

#[async_trait]
impl InferenceBackend for Billed {
    fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }

    fn slots(&self) -> u32 {
        self.model.slots()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let step = request.step_id;
        let first = self.costs.lock().unwrap().insert(step, 0).is_none();
        match self.fate {
            Fate::Busy(ms) => {
                self.send(step).await;
                std::thread::sleep(std::time::Duration::from_millis(ms));
                std::future::pending().await
            }
            Fate::Panics if *self.sent.borrow() < 2 => {
                self.send(step).await;
                panic!("planted");
            }
            Fate::FailsFirst(cost) if first => {
                let ledger = self.attempts.get().unwrap();
                ledger.reserve(step, MicroUsd(cost)).await.unwrap();
                self.costs.lock().unwrap().insert(step, cost);
                Err(InferenceError::Protocol {
                    reason: "cut".to_owned(),
                })
            }
            Fate::FailsFirst(_) => {
                self.send(step).await;
                std::future::pending().await
            }
            Fate::Panics | Fate::Free => self.model.complete(request).await,
        }
    }

    async fn load_adapter(&self, _: &LoraAdapterRef) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn unload_adapter(&self, _: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

impl SpendMeter for Billed {
    fn carry_over(&self, spent: MicroUsd) {
        self.carried.lock().unwrap().push(spent);
    }

    fn record_in(&self, attempts: AttemptLedger) {
        assert!(self.attempts.set(attempts).is_ok(), "once per process");
    }

    fn open_step(&self, step: localrsi_types::id::StepId) -> MicroUsd {
        self.step_cost(step)
    }

    fn step_cost(&self, step: localrsi_types::id::StepId) -> MicroUsd {
        let costs = self.costs.lock().unwrap();
        MicroUsd(costs.get(&step).copied().unwrap_or(0))
    }

    fn settle_step(&self, _: localrsi_types::id::StepId) {}
}

/// A site whose requests cost a micro-dollar per token, with two lanes.
fn priced_site() -> Site {
    let mut site = Site::new(24);
    site.config.budget.max_spend = Some(MicroUsd(1_000_000 * MOST));
    let mut priced = descriptor();
    priced.price.completion = MicroUsd(1);
    site.model = Arc::new(FakeModel::new(priced, false));
    site.lanes = 2;
    site
}

/// `11f`, H-4: the reaper charged one reservation, whatever the router had sent, and a task that
/// died charged nothing at all. Both read the journal now, whether or not the task reacts to its
/// abort.
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn h4_a_reaped_or_broken_turn_pays_for_every_try() {
    let run = async |fate: Fate| {
        let site = priced_site();
        let router = Billed::new(&site.model, fate);
        let mut started = site.start().await;
        started.deps.meter = Some(router.clone());
        started.deps.routes[0].backend = router.clone();
        let control = started.control.clone();
        let run = tokio::spawn(drive(
            site.config.clone(),
            started.deps,
            started.gate,
            CancellationToken::new(),
        ));
        if fate != Fate::Panics {
            let mut sent = router.sent.subscribe();
            sent.wait_for(|count| *count == 2).await.unwrap();
            let freeze = command(1, ControlCommand::TriggerEarlyFreeze);
            let ack = control.submit(freeze).await;
            assert!(!matches!(ack, CommandAck::Refused { .. }), "{ack:?}");
        }
        let receipt = run.await.unwrap().unwrap();
        let turns = *router.sent.borrow() as u64;
        assert!(turns >= 2, "{fate:?}");
        assert_eq!(receipt.spend, MicroUsd(turns * 2 * MOST), "{fate:?}");
        let record = started.stores.runs.run(started.run).await.unwrap();
        assert_eq!(record.spend.settled, receipt.spend, "{fate:?}");
        assert_eq!(record.spend.reserved, MicroUsd(0), "{fate:?}");
        let open = started.stores.control.attempts(started.run).await.unwrap();
        assert_eq!(open, [], "{fate:?}");
    };
    // The task comes back between its abort and the last moment, and after that moment.
    tokio::join!(
        run(Fate::Busy(2_500)),
        run(Fate::Busy(4_500)),
        run(Fate::Panics)
    );
}

/// `11f`, H-4: a step that a crash quarantines had a failed turn before the one that was in flight.
/// Its cost was in the memory of the agent only, was lost there, and did not fit in 32 bits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h4_a_quarantined_step_pays_for_all_of_its_turns() {
    const FAILED: u64 = 5_000_000_000;
    let mut site = priced_site();
    // As many as lanes, so that the breaker of the route stays closed.
    site.config.trajectories = 2;
    site.config.agent.max_step_attempts = 1;
    let router = Billed::new(&site.model, Fate::FailsFirst(FAILED));
    let mut started = site.start().await;
    started.deps.meter = Some(router.clone());
    started.deps.routes[0].backend = router.clone();
    let run = tokio::spawn(drive(
        site.config.clone(),
        started.deps,
        started.gate,
        CancellationToken::new(),
    ));
    let mut sent = router.sent.subscribe();
    sent.wait_for(|count| *count == 2).await.unwrap();
    // The process dies.
    run.abort();
    assert!(run.await.unwrap_err().is_cancelled());
    let open = started.stores.control.attempts(started.run).await.unwrap();
    // The tries of the failed turn are forgotten, because its cost is in the log.
    assert!(open.iter().all(|(_, most)| *most == 2 * MOST), "{open:?}");
    assert_eq!(open.len(), 2);
    // The ledger of the router keeps the files of the run open.
    drop((started.stores, router));

    let router = Billed::new(&site.model, Fate::Free);
    let mut started = site.start().await;
    started.deps.meter = Some(router.clone());
    started.deps.routes[0].backend = router.clone();
    let receipt = drive(
        site.config.clone(),
        started.deps,
        started.gate,
        CancellationToken::new(),
    );
    let receipt = receipt.await.unwrap();
    let all = MicroUsd(2 * (FAILED + 2 * MOST));
    assert_eq!(*router.carried.lock().unwrap(), [all]);
    assert_eq!(receipt.spend, all);
    let record = started.stores.runs.run(started.run).await.unwrap();
    assert_eq!(record.spend.settled, all);
    assert_eq!(record.spend.reserved, MicroUsd(0));
    let agents = started.stores.runs.agents(started.run).await.unwrap();
    let gone = |agent: &&AgentSnapshot| agent.phase == AgentPhase::Quarantined;
    assert_eq!(agents.iter().filter(gone).count(), 2);
}

/// Audit H-4: the store records what the meter counted, and a run that is resumed tells the meter
/// of the new process what it has spent, before the first call.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h4_dollars_are_durable_and_go_on_after_a_resume() {
    let mut site = Site::new(24);
    site.config.budget.max_spend = Some(MicroUsd(1_000_000_000));
    let mut priced = descriptor();
    priced.price.completion = MicroUsd(1);
    let mut start = async |stop_at: Option<u32>| {
        site.model = Arc::new(FakeModel::new(priced.clone(), true));
        let meter = Arc::new(FakeMeter {
            model: site.model.clone(),
            carried: Mutex::default(),
        });
        let Started {
            mut deps,
            gate,
            stores,
            run,
            view,
            ..
        } = site.start().await;
        deps.meter = Some(meter.clone());
        let cancel = CancellationToken::new();
        let watcher = {
            let cancel = cancel.clone();
            tokio::spawn(async move {
                while stop_at.is_none_or(|epoch| view.latest().epoch < epoch) {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                cancel.cancel();
            })
        };
        let ended = drive(site.config.clone(), deps, gate, cancel).await;
        watcher.abort();
        let carried = std::mem::take(&mut *meter.carried.lock().unwrap());
        let calls = u64::from(site.model.calls.load(Ordering::Relaxed));
        (ended, carried, calls, stores.runs.run(run).await.unwrap())
    };

    let (stopped, carried, calls, paused) = start(Some(6)).await;
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
    assert_eq!(carried, [], "a new run has spent nothing");
    let spent = paused.spend.settled.0 + paused.spend.reserved.0;
    assert!(calls > 0 && spent > 0, "{calls} calls, {paused:?}");

    let (receipt, carried, calls, record) = start(None).await;
    let receipt = receipt.unwrap();
    let [MicroUsd(carried)] = carried[..] else {
        panic!("the meter was told {carried:?}");
    };
    // More only by the failed tries of steps that were open.
    assert!(
        carried >= spent && (carried - spent) % CALL == 0,
        "{carried} {spent}"
    );
    assert_eq!(record.spend.reserved, MicroUsd(0));
    // Nothing is missing. A step that waited for its next try may have been counted with its
    // reservation and with that try.
    let (counted, settled) = (carried + calls * CALL, record.spend.settled.0);
    assert!(
        settled <= counted && counted <= settled + paused.spend.reserved.0,
        "{settled} {counted} {paused:?}"
    );
    assert_eq!(receipt.spend, record.spend.settled);
}

/// Steering, a drain, a cancelled process and a crash inside the gate, one after the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_survives_a_drain_a_stop_and_a_failing_gate() {
    let site = Site::new(32);

    // 1. The operator boosts an island, then drains.
    let Started {
        deps,
        gate,
        stores,
        run,
        control,
        mut events,
        view,
    } = site.start().await;
    let steering = tokio::spawn(async move {
        while view.latest().epoch < 2 {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        let boost = command(
            1,
            ControlCommand::BoostIsland {
                island: 1,
                factor_milli: 2_000,
                epochs: 4,
            },
        );
        let first = control.submit(boost.clone()).await;
        assert!(matches!(first, CommandAck::Scheduled { .. }), "{first:?}");
        assert_eq!(control.submit(boost).await, first, "CP-161");
        assert!(matches!(
            control
                .submit(command(2, ControlCommand::DumpDiagnostics))
                .await,
            CommandAck::Applied { .. }
        ));
        let drained = control
            .submit(command(3, ControlCommand::DrainGracefully))
            .await;
        assert!(matches!(drained, CommandAck::Applied { .. }), "{drained:?}");
    });
    let stopped = drive(site.config.clone(), deps, gate, CancellationToken::new()).await;
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
    steering.await.unwrap();
    let paused = stores.runs.run(run).await.unwrap();
    assert_eq!(
        (paused.phase, paused.status),
        (RunPhase::Scout, RunStatus::Paused)
    );
    let open = stores
        .runs
        .agents(run)
        .await
        .unwrap()
        .iter()
        .filter(|agent| agent.phase == AgentPhase::AwaitingModel)
        .count();
    assert_eq!(open, 0, "a drain waits for the turns in flight");
    assert!(received(&mut events).iter().any(|event| matches!(
        event.kind,
        SwarmEventKind::OperatorCommand { command_id: 1, .. }
    )));
    let files = std::fs::read_dir(site.dir.join("runs").join(run.to_string())).unwrap();
    assert!(
        files
            .map(|file| file.unwrap().file_name().into_string().unwrap())
            .any(|name| name.starts_with("diagnostics-"))
    );
    drop(stores);

    // 2. The caller cancels in the middle.
    let Started {
        deps,
        gate,
        stores,
        view,
        ..
    } = site.start().await;
    let (cancel, stop) = (CancellationToken::new(), Arc::new(AtomicBool::new(false)));
    let watcher = {
        let (cancel, stop) = (cancel.clone(), stop.clone());
        tokio::spawn(async move {
            while view.latest().epoch < 5 && !stop.load(Ordering::Relaxed) {
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
            cancel.cancel();
        })
    };
    let stopped = drive(site.config.clone(), deps, gate, cancel).await;
    stop.store(true, Ordering::Relaxed);
    watcher.await.unwrap();
    assert!(matches!(stopped, Err(SwarmError::Cancelled)), "{stopped:?}");
    let before = stores.runs.run(run).await.unwrap();
    assert!(before.m_run >= paused.m_run && before.freeze_hash.is_none());
    drop(stores);

    // 3. The gate fails after it has opened the Vault.
    site.verifier.broken.store(1, Ordering::Relaxed);
    let Started {
        deps, gate, stores, ..
    } = site.start().await;
    let failed = drive(site.config.clone(), deps, gate, CancellationToken::new()).await;
    assert!(
        matches!(
            failed,
            Err(SwarmError::Verify(VerifyError::DegenerateVariance))
        ),
        "{failed:?}"
    );
    let frozen = stores.runs.frozen(run).await.unwrap().unwrap();
    assert_eq!(stores.runs.run(run).await.unwrap().phase, RunPhase::Gate);
    let calls = site.model.calls.load(Ordering::Relaxed);
    drop(stores);

    // 4. The rest needs no model. It is the same look with the same finalists.
    let Started {
        deps, gate, stores, ..
    } = site.start().await;
    let receipt = drive(site.config.clone(), deps, gate, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(site.model.calls.load(Ordering::Relaxed), calls);
    assert_eq!(stores.runs.frozen(run).await.unwrap().unwrap(), frozen);
    assert_eq!(receipt.freeze_hash, Some(freeze_hash(&frozen).unwrap()));
    let summary = receipt.certification.as_ref().unwrap();
    assert_eq!(
        (summary.look, summary.m_prior, summary.m_run),
        (1, 0, frozen.m_run)
    );
    assert_eq!(
        stores.control.hypothesis_ids(run).await.unwrap().len() as u64,
        frozen.m_run
    );
    let report = site.file(run, "report.md");
    assert!(
        report.contains("Steered by the operator: yes, 1 accepted commands"),
        "{report}"
    );
    assert!(
        site.file(run, "transcripts.jsonl")
            .contains(r#""record":"command""#)
    );
}

#[tokio::test]
async fn a_bad_configuration_is_refused_before_anything_starts() {
    let site = Site::new(8);
    let priced = {
        let mut descriptor = descriptor();
        descriptor.price.completion = MicroUsd(1);
        Arc::new(FakeModel::new(descriptor, true))
    };
    type Change = fn(&mut SwarmConfig, &mut Vec<Route>);
    let faults: [Change; 5] = [
        |config, _| config.trajectories = 0,
        |config, _| config.max_finalists = 65,
        |config, _| config.skeptics_per_candidate = 0,
        |_, routes| routes[0].falsify = false,
        |_, routes| routes.clear(),
    ];
    for fault in faults {
        let mut start = site.start().await;
        let mut config = site.config.clone();
        fault(&mut config, &mut start.deps.routes);
        drop(start.stores);
        let refused = drive(config, start.deps, start.gate, CancellationToken::new()).await;
        assert!(
            matches!(refused, Err(SwarmError::Config { .. })),
            "{refused:?}"
        );
    }
    // `11`, H-3: a remote model that costs nothing as far as anybody knows.
    let unknown = {
        let mut descriptor = descriptor();
        descriptor.backend = BackendKind::RemoteApi;
        Arc::new(FakeModel::new(descriptor, true))
    };
    let mut start = site.start().await;
    start.deps.routes[0].backend = unknown.clone();
    drop(start.stores);
    let mut capped = site.config.clone();
    capped.budget.max_spend = Some(MicroUsd(1_000_000));
    for config in [&site.config, &capped] {
        let refused = check(config, &start.deps.routes);
        assert!(
            matches!(&refused, Err(SwarmError::Config { reason }) if reason.contains("not known")),
            "{refused:?}"
        );
    }
    start.deps.routes[0].price = Some(TokenPrice::default());
    assert!(check(&site.config, &start.deps.routes).is_ok());
    // Both hold the store, which has one owner at a time.
    drop((start.deps, start.gate));
    // ARC-40.
    let mut start = site.start().await;
    start.deps.routes[0].backend = priced.clone();
    drop(start.stores);
    let refused = drive(
        site.config.clone(),
        start.deps,
        start.gate,
        CancellationToken::new(),
    )
    .await;
    assert!(matches!(refused, Err(SwarmError::Config { reason }) if reason.contains("max_spend")));
    assert_eq!(priced.calls.load(Ordering::Relaxed), 0);
    assert!(site.dir.exists());
}

const VICTIM: &str = "LOCALRSI_TEST_VICTIM";
const VICTIM_AGENTS: u32 = 10;
/// Too short to be hit by chance. Every run dies in each of them once.
const BRIEF: [&str; 4] = ["Challenge", "Freeze", "Gate", "Report"];

/// The process that [`recovery_sigkill`] kills. It tells what it found on the disk, and then each
/// event once it is stored. Alone, it does nothing.
#[test]
fn victim() {
    let Some(dir) = std::env::var_os(VICTIM) else {
        return;
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // A model that fails in every life would only teach the run to wait longer each time.
        let site = Site {
            model: Arc::new(FakeModel::new(descriptor(), false)),
            ..Site::at(PathBuf::from(dir), VICTIM_AGENTS)
        };
        let Started {
            deps,
            gate,
            mut events,
            stores,
            run,
            ..
        } = site.start().await;
        let (record, totals) = (
            stores.runs.run(run).await.unwrap(),
            stores.control.totals(run).await.unwrap(),
        );
        println!(
            "found {:?} {} {} {} {}",
            record.phase, record.last_seq, totals.turns, record.m_run, record.spend.tokens
        );
        tokio::spawn(async move {
            while let Ok(event) = events.recv().await {
                let phase = if let SwarmEventKind::PhaseEntered { phase } = event.kind {
                    format!("{phase:?}")
                } else {
                    String::new()
                };
                println!("event {} {phase}", event.seq);
            }
        });
        drive(site.config.clone(), deps, gate, CancellationToken::new())
            .await
            .unwrap();
    });
}

/// What is known about the run of a victim: last event, turns, M and tokens.
type Known = [u64; 4];

/// One life of the victim. It dies some milliseconds after a drawn number of events, or right after
/// it enters a brief phase that nobody has died in. Returns the phase it died in, or `None` if it
/// was done before.
fn live_once(site: &Site, dice: &mut Dice, known: &mut Known, died: &[String]) -> Option<String> {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "sim::live::victim", "--nocapture"])
        .env(VICTIM, &site.dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut left, mut phase) = (dice.below(40), String::new());
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let mut words = line.split(' ');
        // The test harness prints lines of its own.
        let kind = words.next().unwrap();
        if kind == "found" {
            words.next().unwrap().clone_into(&mut phase);
            let found: Vec<u64> = words.map(|word| word.parse().unwrap()).collect();
            assert!(
                known.iter().zip(&found).all(|(before, now)| before <= now),
                "{known:?} became {found:?}"
            );
            known.copy_from_slice(&found);
            continue;
        }
        if kind != "event" {
            continue;
        }
        // Told, so stored: the next life has to find it.
        known[0] = words.next().unwrap().parse().unwrap();
        let entered = words.next().unwrap();
        if !entered.is_empty() {
            entered.clone_into(&mut phase);
        }
        if left == 0 || BRIEF.contains(&entered) && !died.iter().any(|phase| phase == entered) {
            std::thread::sleep(std::time::Duration::from_micros(u64::from(
                dice.below(15_000),
            )));
            child.kill().unwrap();
            break;
        }
        left -= 1;
    }
    let end = child.wait_with_output().unwrap();
    // Killed or done, and never failed.
    let failed = !end.status.success() && end.status.code().is_some();
    assert!(!failed, "{}", String::from_utf8_lossy(&end.stderr));
    end.status.code().is_none().then_some(phase)
}

/// NFR-025: a real process with real files dies by `SIGKILL` at 200 random moments, in every phase.
/// Whatever it had written, the next process goes on from there, and at the end nothing is lost,
/// counted twice or looked at twice.
#[test]
fn recovery_sigkill() {
    const KILLS: usize = 200;
    const WORKERS: usize = 6;
    let work = |worker: usize| {
        let mut dice = Dice::new(&[worker as u64, 301]);
        let mut phases = Vec::new();
        while phases.len() < KILLS.div_ceil(WORKERS) {
            let site = Site::new(VICTIM_AGENTS);
            let (mut known, mut died) = (Known::default(), Vec::new());
            while let Some(phase) = live_once(&site, &mut dice, &mut known, &died) {
                died.push(phase);
            }
            phases.extend(died);
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(whole(&site, known));
        }
        phases
    };
    let phases: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..WORKERS)
            .map(|worker| scope.spawn(move || work(worker)))
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect()
    });
    let mut dead: std::collections::BTreeMap<&str, u32> = Default::default();
    phases
        .iter()
        .for_each(|phase| *dead.entry(phase).or_default() += 1);
    println!("died in: {dead:?}");
    assert!(phases.len() >= KILLS);
    for phase in BRIEF.into_iter().chain(["Scout"]) {
        assert!(dead.contains_key(phase), "nobody died in {phase}: {dead:?}");
    }
}

/// A second start of a finished run returns its receipt, so the files can be compared with it.
async fn whole(site: &Site, known: Known) {
    let Started {
        deps,
        gate,
        stores,
        run,
        ..
    } = site.start().await;
    let receipt = drive(site.config.clone(), deps, gate, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(site.model.calls.load(Ordering::Relaxed), 0);
    let record = stores.runs.run(run).await.unwrap();
    assert_eq!(
        (record.phase, record.status),
        (RunPhase::Report, RunStatus::Completed)
    );
    assert_eq!(record.spend.reserved, MicroUsd(0));
    let frozen = stores.runs.frozen(run).await.unwrap().unwrap();
    let ids = stores.control.hypothesis_ids(run).await.unwrap().len() as u64;
    assert_eq!((record.m_run, frozen.m_run, receipt.m_run), (ids, ids, ids));
    let charge = stores
        .vault_ledger
        .find(freeze_hash(&frozen).unwrap())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (charge.m_run, charge.m_prior, charge.uses_prior),
        (ids, 0, 0),
        "one look, however often it was tried"
    );
    let certificates = stores.runs.certificates(run).await.unwrap();
    assert_eq!(certificates.len(), frozen.finalists.len());
    assert!(certificates.iter().all(|one| one.look == 1));
    let transcript = site.file(run, "transcripts.jsonl");
    let steps = transcript
        .lines()
        .filter(|line| line.contains(r#""record":"step""#))
        .count() as u64;
    assert_eq!(steps, stores.control.totals(run).await.unwrap().turns);
    let end = [record.last_seq, steps, record.m_run, record.spend.tokens];
    assert!(
        known.iter().zip(&end).all(|(before, now)| before <= now),
        "{known:?} became {end:?}"
    );
}
