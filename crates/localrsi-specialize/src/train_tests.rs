//! `train` end to end on a small simulated world. The policy is one number, its skill: how often
//! it reads a test result correctly. The trainer raises it only when the advantages say so.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use arrow_array::{
    Float64Array, Int64Array, RecordBatch, StringArray, cast::AsArray, types::Float64Type,
};
use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use localrsi_types::{
    cluster::*,
    data::*,
    error::*,
    hardware::{ResearchTier, TierAssignment, TierPlan},
    id::*,
    inference::{ChatMessage, FinishReason, LoraAdapterRef, TokenTrace},
    num::{FiniteF64, PValue},
    redact::Redacted,
    specialize::*,
    store::*,
    swarm::RunConfig,
    verify::*,
};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::{
    TrainFold,
    adapter::{adapter_hash, tests::lora_file},
    batch::training_data,
    budget::HoldoutBudget,
    env::PlantedSignal,
    math::Random,
    testing::*,
};

// ---------------------------------------------------------------- data

const FEATURES: usize = 25;
const DATABASES: usize = 24;
/// Marks SQL that has been through canonicalization.
const CANONICAL: &str = "CANONICAL";

/// One table with two measures. Even databases are synthetic. A third of the features matter.
struct Source {
    environment: usize,
    scope: AccessScope,
    catalog: SchemaCatalog,
    schema: VisibleSchema,
    ontology: OntologyGraph,
    /// Every partition that was ever read, over all sources.
    reads: Arc<Mutex<BTreeMap<String, u64>>>,
}

fn table() -> TableRef {
    TableRef {
        schema: None,
        name: "events".into(),
    }
}

fn matters(environment: usize, measure: &str, feature: &str) -> bool {
    hash(&format!("{environment}{measure}{feature}")).0[0].is_multiple_of(3)
}

impl Source {
    fn new(
        environment: usize,
        scope: AccessScope,
        reads: Arc<Mutex<BTreeMap<String, u64>>>,
    ) -> Self {
        let names: Vec<String> = ["id".to_owned(), "revenue".into(), "churned".into()]
            .into_iter()
            .chain((0..FEATURES).map(|i| format!("feature_{i}")))
            .collect();
        let inference = Inference {
            confidence: u(1.0),
            declared: true,
            evidence: vec![],
        };
        Self {
            environment,
            scope,
            catalog: SchemaCatalog {
                schema_version: 1,
                source_name: "test".into(),
                dialect: SqlDialect::DataFusion,
                tables: vec![],
                dataset_fingerprint: hash("data"),
            },
            schema: VisibleSchema {
                dialect: SqlDialect::DataFusion,
                tables: vec![VisibleTable {
                    table: table(),
                    columns: names
                        .iter()
                        .map(|name| VisibleColumn {
                            name: name.clone(),
                            logical_type: LogicalType::Int,
                            nullable: false,
                            null_fraction: None,
                            distinct_estimate: Some(2),
                        })
                        .collect(),
                    primary_key: vec!["id".into()],
                    discovery_rows: 1000,
                }],
            },
            ontology: OntologyGraph {
                schema_version: 1,
                catalog_fingerprint: hash("data"),
                entities: vec![],
                relations: vec![],
                measures: ["revenue", "churned"]
                    .iter()
                    .map(|column| OntologyMeasure {
                        table: table(),
                        column: (*column).into(),
                        kind: MeasureKind::Additive,
                        inference: inference.clone(),
                    })
                    .collect(),
            },
            reads,
        }
    }

    fn partition(&self) -> Partition {
        match self.scope {
            AccessScope::Fit { fold } => Partition::Fit { fold },
            AccessScope::InnerHoldout { fold } => Partition::InnerHoldout { fold },
            _ => Partition::Discovery,
        }
    }
}

#[async_trait]
impl DataSource for Source {
    fn scope(&self) -> AccessScope {
        self.scope
    }
    fn isolation(&self) -> VaultIsolation {
        VaultIsolation::Physical
    }
    fn catalog(&self) -> &SchemaCatalog {
        &self.catalog
    }
    fn schema(&self) -> &VisibleSchema {
        &self.schema
    }
    fn ontology(&self) -> &OntologyGraph {
        &self.ontology
    }
    /// Understands one query: `MOMENTS measure BY feature`, with anything after it ignored. In
    /// its canonical form the outputs have other names, as in `localrsi-sql-vault`.
    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        *lock(&self.reads)
            .entry(format!("{:?}", self.partition()))
            .or_default() += 1;
        let mut words: Vec<&str> = request.sql.get().split_whitespace().collect();
        let canonical = words.first() == Some(&CANONICAL);
        if canonical {
            words.remove(0);
        }
        let names = if canonical {
            ["c1", "c2", "c3", "c4"]
        } else {
            ["grp", "n", "mean", "variance"]
        };
        let reject = |code| Err(SqlGuardError { code, name: None }.into());
        let (measure, feature) = match words.as_slice() {
            ["MOMENTS", m, "BY", f, ..] => (*m, *f),
            ["DROP", ..] => return reject(SqlRejection::DataModifying),
            _ => return reject(SqlRejection::UnknownColumn),
        };
        // `MOMENTS m BY m>c` groups by the measure itself: always "significant" (P2-H5).
        let circular = feature.split('>').next() == Some(measure);
        let gap = if circular || matters(self.environment, measure, feature) {
            0.6
        } else {
            0.03
        };
        let batch = RecordBatch::try_from_iter_with_nullable([
            (
                names[0],
                Arc::new(StringArray::from(vec!["a", "b"])) as _,
                false,
            ),
            (
                names[1],
                Arc::new(Int64Array::from(vec![400, 400])) as _,
                false,
            ),
            (
                names[2],
                Arc::new(Float64Array::from(vec![10.0 + gap, 10.0])) as _,
                false,
            ),
            (
                names[3],
                Arc::new(Float64Array::from(vec![1.0, 1.0])) as _,
                false,
            ),
        ])
        .unwrap();
        Ok(QueryResult {
            schema: batch.schema(),
            batches: vec![batch],
            receipt: QueryReceipt {
                schema_version: 1,
                sealed_hash: hash(request.sql.get()),
                split_hash: hash("split"),
                partition: self.partition(),
                result_hash: hash("result"),
                rows: 2,
                bytes: 1,
                truncated: false,
                elapsed_us: 0,
                cache: CacheOutcome::Miss,
            },
        })
    }
    async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        Ok(QueryFingerprint {
            schema_version: 1,
            sealed_hash: hash(request.sql.get()),
            memo_key: hash("memo"),
            tables: vec![table()],
            canonical_sql: Redacted::text(
                &PlainRedactor,
                &format!("{CANONICAL} {}", request.sql.get()),
            ),
            predicate_shape: 0,
            grouping: 0,
            sketch: 0,
            complexity: 1,
            roles: roles(request.sql.get()),
            parts: None,
        })
    }
}

/// The roles of `MOMENTS m BY g`, where `g` is a column or `column>c`, as the guard reports them.
fn roles(sql: &str) -> QueryRoles {
    let words: Vec<&str> = sql.split_whitespace().collect();
    let ["MOMENTS", measure, "BY", grouping, ..] = words.as_slice() else {
        return QueryRoles::default();
    };
    let column = |name: &str| BaseColumn {
        table: table(),
        column: name.to_owned(),
    };
    let group = column(grouping.split('>').next().unwrap_or_default());
    let output = |name: &str, reads: Vec<BaseColumn>| OutputRole {
        name: name.to_owned(),
        reads,
        ..OutputRole::default()
    };
    QueryRoles {
        outputs: vec![
            output("grp", vec![group.clone()]),
            output("n", vec![]),
            output("mean", vec![column(measure)]),
            output("variance", vec![column(measure)]),
        ],
        aggregated: vec![column(measure)],
        grouping: vec![group],
        ..QueryRoles::default()
    }
}

// ---------------------------------------------------------------- verifier

/// The formulas of section 9 without their edge cases. The real ones are tested in their crate.
pub(crate) struct Judge;

fn moments_p(sample: &TestSample) -> (f64, f64) {
    let TestSample::Moments { a, b } = sample else {
        panic!("only moments")
    };
    let gap = a.mean.get() - b.mean.get();
    let z = gap / (a.variance.get() / a.n as f64 + b.variance.get() / b.n as f64).sqrt();
    (gap, (-z * z / 2.0 / std::f64::consts::LN_10).min(0.0))
}

/// As in `localrsi-verifier`: only the claim that was counted is tested.
fn registered(registration: &Registration, claim: &Claim) -> Result<(), VerifyError> {
    if ContentHash::of_json("localrsi.claim.v1", claim).unwrap() == registration.claim_hash {
        Ok(())
    } else {
        Err(VerifyError::EvidenceMismatch {
            hypothesis: registration.hypothesis_id,
        })
    }
}

impl Verifier for Judge {
    /// The rules of `localrsi-verifier` for grouped moments, in short: the feature groups, the
    /// measure is aggregated, and nothing that groups or labels reads the measure.
    fn check_roles(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        _: &VisibleSchema,
        _: &OntologyGraph,
    ) -> Result<(), VerifyError> {
        let lineage = &claim.lineage;
        let named = |columns: &[BaseColumn], name: &str| columns.iter().any(|c| c.column == name);
        let label = sealed.roles.outputs.iter().find(|o| o.name == "grp");
        let fine = named(&sealed.roles.aggregated, &lineage.measure)
            && !named(&sealed.roles.grouping, &lineage.measure)
            && label.is_some_and(|label| !named(&label.reads, &lineage.measure))
            && lineage
                .features
                .iter()
                .all(|feature| named(&sealed.roles.grouping, feature));
        if fine {
            Ok(())
        } else {
            Err(VerifyError::ClaimRoles {
                reason: "the grouping reads the measure".to_owned(),
            })
        }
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
        registration: &Registration,
        claim: &Claim,
        sample: &TestSample,
    ) -> Result<TestResult, VerifyError> {
        registered(registration, claim)?;
        let (gap, log_p) = moments_p(sample);
        Ok(TestResult {
            test: claim.test,
            direction: claim.direction,
            n: 800,
            nulls_dropped: 0,
            statistic: f(gap),
            df: None,
            p: PValue::from_log10(log_p)?,
            effect: Some(Effect {
                kind: EffectKind::MeanDifference,
                value: f(gap),
                ci95_low: f(gap),
                ci95_high: f(gap),
                relative: None,
                standardized: None,
            }),
            warnings: vec![],
            input_hash: hash("input"),
        })
    }
    fn plan_evidence(
        &self,
        claim: &Claim,
        _: &QueryFingerprint,
        _: &VisibleSchema,
        _: &OntologyGraph,
        proposals: &[CheckSpec],
    ) -> Result<EvidencePlan, VerifyError> {
        Ok(EvidencePlan {
            claim_hash: hash("claim"),
            queries: proposals
                .iter()
                .map(|p| EvidenceQuery {
                    key: format!("{:?}", p.falsifier),
                    falsifier: p.falsifier,
                    sql: claim.measurement.sql.clone(),
                })
                .collect(),
        })
    }
    fn falsify(
        &self,
        r: &Registration,
        claim: &Claim,
        evidence: &EvidenceSet,
    ) -> Result<FalsificationReport, VerifyError> {
        registered(r, claim)?;
        let results: Vec<FalsifierResult> = FalsifierKind::ALL
            .iter()
            .map(|kind| FalsifierResult {
                falsifier: *kind,
                applicable: true,
                verdict: match evidence.get(&format!("{kind:?}")) {
                    Some(result)
                        if moments_p(
                            &crate::env::sample(result, SampleShape::GroupedMoments).unwrap(),
                        )
                        .1 > -1.3 =>
                    {
                        Verdict::Reject {
                            check: CheckId::Underpowered,
                        }
                    }
                    _ => Verdict::Pass,
                },
                metrics: BTreeMap::new(),
                explanation: Redacted::literal(""),
                query_receipts: vec![],
            })
            .collect();
        Ok(FalsificationReport {
            schema_version: 1,
            hypothesis_id: r.hypothesis_id,
            claim_hash: r.claim_hash,
            survived: results.iter().all(|r| r.verdict == Verdict::Pass),
            results,
        })
    }
    fn ground(
        &self,
        text: &str,
        _: Option<HypothesisId>,
        _: &[GroundedValue],
        _: &[String],
    ) -> Result<GroundingReport, VerifyError> {
        Ok(GroundingReport {
            schema_version: 1,
            text_hash: hash(text),
            citations: vec![],
            grounded: u64::from(text.contains("800")),
            total: 1,
        })
    }
    fn reward(
        &self,
        o: &TrajectoryOutcome,
        policy: &RewardPolicy,
    ) -> Result<RewardBreakdown, VerifyError> {
        let sql = if o.distinct_queries == 0 {
            0.0
        } else {
            1.0 - f64::from(o.failed_queries) / f64::from(o.distinct_queries)
        };
        let tool = f64::from(o.valid_actions) / f64::from(o.actions.max(1));
        let (mut q, mut parts, mut source) = (None, [0.0; 3], None);
        if let TrajectoryDecision::Claimed {
            numbers_total,
            numbers_matched,
            verdicts,
            holdout,
        } = &o.decision
        {
            assert!(
                !matches!(holdout.source, HoldoutSource::InnerHoldout { .. })
                    || holdout.p.p() > 0.0
            );
            parts = [
                f64::from(*numbers_matched) / f64::from(*numbers_total),
                f64::from(u8::from(verdicts.iter().all(|v| *v == Verdict::Pass))),
                if holdout.direction_matches && holdout.p.p() < 0.05 {
                    1.0
                } else {
                    0.0
                },
            ];
            q = Some(parts.iter().product::<f64>());
            source = Some(holdout.source);
        }
        let outcome = match q {
            Some(q) if q > 0.0 => q,
            Some(_) => -policy.false_claim.get(),
            None => policy.abstain.get(),
        };
        let total = if o.security_event {
            -policy.security.get()
        } else {
            0.1 * (sql + tool) + 0.8 * outcome
        };
        Ok(RewardBreakdown {
            schema_version: 1,
            transcript_hash: o.transcript_hash,
            r_sql: u(sql),
            r_tool: u(tool),
            r_grounding: u(parts[0]),
            r_skeptic: u(parts[1]),
            r_vault: u(parts[2]),
            q: u(q.unwrap_or(0.0)),
            outcome: f(outcome),
            security_event: o.security_event,
            holdout: source,
            policy: *policy,
            total: f(total),
        })
    }
    fn skeptic_reward(&self, o: &SkepticOutcome) -> Result<SkepticReward, VerifyError> {
        let q = o.false_share.get().clamp(0.1, 0.9);
        let total = match (&o.action, o.claim_is_false) {
            (
                SkepticMove::Refute {
                    confirmed: true, ..
                },
                true,
            ) => 0.5 / q,
            (_, true) => -0.5 / q,
            (SkepticMove::Accept, false) => 0.5 / (1.0 - q),
            (_, false) => -0.5 / (1.0 - q),
        };
        Ok(SkepticReward {
            schema_version: 1,
            outcome: o.clone(),
            total: f(total),
        })
    }
    fn vault_tests(
        &self,
        _: &FrozenFinalists,
        _: u64,
        _: u64,
    ) -> Result<Vec<Option<StatTest>>, VerifyError> {
        panic!("training never opens the Vault")
    }
    fn certify(&self, _: &CertificationInput<'_>) -> Result<Certification, VerifyError> {
        panic!("training never opens the Vault")
    }
}

// ---------------------------------------------------------------- policy and trainer

pub(crate) struct Characters;

#[async_trait]
impl ChatCodec for Characters {
    async fn encode(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, SwarmError> {
        Ok(messages
            .iter()
            .flat_map(|m| m.content.get().chars())
            .map(u32::from)
            .collect())
    }
    async fn decode(&self, tokens: &[u32]) -> Result<String, SwarmError> {
        Ok(tokens.iter().filter_map(|t| char::from_u32(*t)).collect())
    }
}

pub(crate) type Skills = Arc<Mutex<BTreeMap<ContentHash, f64>>>;
pub(crate) const BASE_SKILL: f64 = 0.5;

struct Pool {
    skills: Skills,
    versions: Mutex<BTreeMap<u64, ContentHash>>,
    mode: Option<ClusterMode>,
}

fn answer(task: &RolloutTask, skill: f64) -> String {
    let mut random = Random::new("policy", &[&task.step_id.0]);
    let opening = task.messages[0].content.get();
    if opening.starts_with("You improve one part") {
        let old = opening
            .split("<<<\n")
            .nth(1)
            .unwrap()
            .split("\n>>>")
            .next()
            .unwrap();
        return format!("{old} Read the p-value twice.");
    }
    // Good advice helps this policy.
    let skill = (skill + 0.1 * opening.matches("Read the p-value twice.").count() as f64).min(1.0);
    let last = task.messages.last().unwrap().content.get();
    let small = |text: &str| {
        let p = text
            .split("p = ")
            .nth(1)
            .unwrap()
            .split([',', '\n'])
            .next()
            .unwrap();
        p.parse::<f64>().unwrap() < 1e-3
    };
    let right = random.unit() < skill;
    if task.messages[0].content.get().contains("\"refute\"") {
        return if small(last) == right {
            r#"{"action":"accept"}"#.into()
        } else {
            r#"I doubt it. {"action":"refute","check":{"falsifier":"fragility"}}"#.into()
        };
    }
    if task.messages.len() == 2 {
        let names: Vec<&str> = last.split('`').collect();
        return format!(
            r#"{{"action":"test","sql":"MOMENTS {} BY {}","shape":"grouped_moments","test":{{"method":"welch_t"}},"direction":"two_sided"}}"#,
            names[3], names[5]
        );
    }
    if small(last) == right {
        r#"{"action":"claim","statement":"The groups differ (n = 800)."}"#.into()
    } else {
        r#"{"action":"abstain"}"#.into()
    }
}

#[async_trait]
impl RolloutPool for Pool {
    fn mode(&self) -> Option<ClusterMode> {
        self.mode
    }
    fn nodes(&self) -> Vec<ClusterNode> {
        vec![]
    }
    async fn generate(&self, tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError> {
        let mut out = vec![];
        for task in tasks {
            let adapter = lock(&self.versions).get(&task.adapter_version).copied();
            assert!(
                task.adapter_version == 0 || adapter.is_some(),
                "version was never published"
            );
            let skill = adapter.map_or(BASE_SKILL, |a| lock(&self.skills)[&a]);
            let tokens: Vec<u32> = answer(&task, skill).chars().map(u32::from).collect();
            let logprobs = vec![-0.1; tokens.len()];
            out.push(RolloutBatch {
                schema_version: 1,
                batch_id: BatchId::derive(&[&task.step_id.0]),
                job_id: TrainingJobId([0; 16]),
                node_id: NodeId([0; 16]),
                adapter_version: task.adapter_version,
                adapter_hash: adapter,
                tokenizer_hash: hash("tokenizer"),
                rollouts: vec![Rollout {
                    step_id: task.step_id,
                    prompt_tokens_hash: hash("prompt"),
                    completion: TokenTrace::new(tokens, logprobs).unwrap(),
                    finish: FinishReason::Stop,
                }],
                generation_ms: 0,
            });
        }
        // Arrival order is not task order.
        out.reverse();
        Ok(out)
    }
    async fn publish(&self, b: AdapterBroadcast) -> Result<(), ClusterError> {
        let mut versions = lock(&self.versions);
        let newest = versions.keys().next_back().copied().unwrap_or(0);
        if b.adapter.version <= newest {
            return Err(ClusterError::StaleAdapter {
                version: b.adapter.version,
                current: newest,
            });
        }
        versions.insert(b.adapter.version, b.adapter.adapter_hash);
        Ok(())
    }
}

pub(crate) struct Trainer {
    pub skills: Skills,
    pub project: PathBuf,
    pub calls: Mutex<Vec<TrainRequest>>,
    /// Reported KL per token.
    pub kl: f64,
    /// Gain in skill per pass or useful step.
    pub gain: f64,
    pub peak: u64,
    /// Fails before this call, counted from 0.
    pub crash_at: Option<u64>,
    pub counter: AtomicU64,
}

#[async_trait]
impl TrainerBackend for Trainer {
    fn supports(&self, _: &TrainMethod) -> bool {
        true
    }
    async fn preflight(&self, request: &TrainRequest) -> Result<PreflightReport, TrainerError> {
        Ok(PreflightReport {
            peak_bytes: self.peak,
            limit_bytes: request.memory_limit_bytes,
            step_ms: 1,
            max_command_buffer_ms: Some(100),
            suggested_batch_size: None,
        })
    }
    async fn train(
        &self,
        request: TrainRequest,
        resume: Option<TrainingCheckpoint>,
    ) -> Result<TrainStream, TrainerError> {
        let call = self.counter.fetch_add(1, Ordering::SeqCst);
        if self.crash_at == Some(call) {
            return Err(TrainerError::Sidecar(SidecarError::CrashLoop));
        }
        let data = training_data(request.dataset_hash.unwrap()).expect("the data is published");
        let rows: usize = data.iter().map(RecordBatch::num_rows).sum();
        let start = resume.as_ref().or(None).map(|c| c.adapter.adapter_hash);
        let start = start.or(request.init_adapter.as_ref().map(|a| a.adapter_hash));
        let mut skill = start.map_or(BASE_SKILL, |a| lock(&self.skills)[&a]);
        let mut step = resume.map_or(0, |c| c.step);
        if let TrainMethod::Grpo { .. } = request.method {
            step += 1;
            // Trajectories with a positive advantage are the well-read ones, so the more spread
            // there is, the more there is to learn.
            let spread: f64 = data
                .iter()
                .flat_map(|b| {
                    b.column_by_name("advantage")
                        .unwrap()
                        .as_primitive::<Float64Type>()
                        .iter()
                        .flatten()
                        .collect::<Vec<_>>()
                })
                .map(f64::abs)
                .sum();
            skill += if spread > 0.0 { self.gain } else { 0.0 };
        } else {
            step += (rows as u64).div_ceil(u64::from(request.hyper.batch_size));
            skill += self.gain;
        }
        let skill = skill.clamp(0.0, 1.0);
        let mut bytes = lora_file(1, 4, "layers.0.q_proj.lora_a");
        let tail = bytes.len() - 8;
        bytes[tail..].copy_from_slice(&(f64::from(call as u32) + skill).to_le_bytes());
        let path = format!("runs/r/checkpoints/{call}/adapters.safetensors");
        std::fs::create_dir_all(self.project.join(&path).parent().unwrap()).unwrap();
        std::fs::write(self.project.join(&path), &bytes).unwrap();
        let adapter = LoraAdapterRef {
            adapter_hash: adapter_hash(&bytes),
            size_bytes: bytes.len() as u64,
            path,
            ..adapter_ref(1)
        };
        lock(&self.skills).insert(adapter.adapter_hash, skill);
        let mut checkpoint = TrainingCheckpoint {
            job_id: request.job_id,
            step,
            adapter,
            ..checkpoint(step)
        };
        checkpoint.metrics.kl = Some(f(self.kl));
        checkpoint.metrics.token_entropy = Some(f(1.0));
        lock(&self.calls).push(request);
        Ok(stream::iter([
            Ok(TrainEvent::Progress {
                step,
                metrics: TrainMetrics::default(),
            }),
            Ok(TrainEvent::Finished {
                checkpoint: Box::new(checkpoint),
            }),
        ])
        .boxed())
    }
}

// ---------------------------------------------------------------- world

struct World {
    home: tempfile::TempDir,
    runs: Arc<MemoryRuns>,
    project: Arc<MemoryProject>,
    skills: Skills,
    reads: Arc<Mutex<BTreeMap<String, u64>>>,
    kl: f64,
    gain: f64,
    peak: u64,
    crash_at: Option<u64>,
    mode: Option<ClusterMode>,
    databases: usize,
    /// Real databases that several runs imported: entry to the first entry of the same database.
    again: BTreeMap<usize, usize>,
    verifier: Arc<dyn Verifier>,
    skeptic: Option<LoraAdapterRef>,
}

impl World {
    fn new(request: &TrainRequest) -> Self {
        Self {
            home: tempfile::tempdir().unwrap(),
            runs: Arc::new(MemoryRuns::new(RunConfig::Train {
                config: Box::new(request.clone()),
            })),
            project: Arc::default(),
            skills: Skills::default(),
            reads: Arc::default(),
            kl: 0.01,
            gain: 0.05,
            peak: 1,
            crash_at: None,
            mode: None,
            databases: DATABASES,
            again: BTreeMap::new(),
            verifier: Arc::new(Judge),
            skeptic: None,
        }
    }

    fn adapter(&self, name: u8, skill: f64) -> LoraAdapterRef {
        let bytes = lora_file(name, 4, "layers.0.q_proj.lora_a");
        let path = format!("adapters/parent-{name}.safetensors");
        std::fs::create_dir_all(self.home.path().join("adapters")).unwrap();
        std::fs::write(self.home.path().join(&path), &bytes).unwrap();
        let adapter = LoraAdapterRef {
            adapter_hash: adapter_hash(&bytes),
            size_bytes: bytes.len() as u64,
            path,
            ..adapter_ref(1)
        };
        lock(&self.skills).insert(adapter.adapter_hash, skill);
        adapter
    }

    fn deps(&self) -> (TrainDeps, Arc<Trainer>) {
        let trainer = Arc::new(Trainer {
            skills: self.skills.clone(),
            project: self.home.path().to_owned(),
            calls: Mutex::default(),
            kl: self.kl,
            gain: self.gain,
            peak: self.peak,
            crash_at: self.crash_at,
            counter: AtomicU64::new(0),
        });
        let first = |e: usize| self.again.get(&e).copied().unwrap_or(e);
        let environments = (0..self.databases)
            .map(|e| {
                let e = first(e);
                (0..4)
                    .map(|fold| {
                        let source = |scope| Arc::new(Source::new(e, scope, self.reads.clone()));
                        TrainFold {
                            fit: DiscoveryHandle::new(source(AccessScope::Fit { fold })).unwrap(),
                            holdout: InnerHoldoutHandle::new(source(AccessScope::InnerHoldout {
                                fold,
                            }))
                            .unwrap(),
                        }
                    })
                    .collect()
            })
            .collect();
        let planted = (0..self.databases)
            .step_by(2)
            .map(|e| {
                let signals = ["revenue", "churned"]
                    .iter()
                    .flat_map(|m| {
                        // One measure can explain the other, in the data as in the truth.
                        let others = ["revenue", "churned"].map(str::to_owned);
                        let features = (0..FEATURES).map(|i| format!("feature_{i}"));
                        features.chain(others).map(move |name| (*m, name))
                    })
                    .filter(|(m, name)| m != name && matters(e, m, name))
                    .map(|(m, name)| PlantedSignal {
                        table: table(),
                        measure: m.into(),
                        feature: name,
                        direction: Some(Direction::Greater),
                    })
                    .collect();
                (
                    e,
                    PlantedTruth {
                        database_hash: hash(&format!("database {e}")),
                        signals,
                    },
                )
            })
            .collect();
        let assignment = |tier| TierAssignment {
            tier,
            model: "qwen3-4b".into(),
            estimated_peak_bytes: 1,
            tight: false,
        };
        let deps = TrainDeps {
            runs: self.runs.clone(),
            lease: self.runs.lease(),
            environments,
            rollouts: Arc::new(Pool {
                skills: self.skills.clone(),
                versions: Mutex::default(),
                mode: self.mode,
            }),
            trainer: trainer.clone(),
            verifier: self.verifier.clone(),
            project: self.project.clone(),
            context: TrainContext {
                redactor: Arc::new(PlainRedactor),
                codec: Arc::new(Characters),
                hardware: hardware(),
                tiers: TierPlan {
                    schema_version: 1,
                    swarm_model: None,
                    context_tokens: 1,
                    kv_4bit: false,
                    slots: 1,
                    inference_budget_bytes: 1,
                    training_budget_bytes: 1 << 34,
                    assignments: vec![
                        assignment(ResearchTier::Tier1Rft),
                        assignment(ResearchTier::Tier2Grpo),
                        assignment(ResearchTier::Tier3SelfPlay),
                    ],
                    blocked: vec![],
                },
                project_dir: self.home.path().to_owned(),
                run_dir: self.home.path().join("runs/r"),
                planted,
                prompts: Prompts::default(),
                skeptic_adapter: self.skeptic.clone(),
                databases: (1..self.databases)
                    .step_by(2)
                    .map(|e| (e, hash(&format!("database {}", first(e)))))
                    .collect(),
            },
        };
        (deps, trainer)
    }

    async fn train(
        &self,
        request: &TrainRequest,
    ) -> (
        Result<localrsi_types::swarm::RunReceipt, SwarmError>,
        Arc<Trainer>,
    ) {
        let (deps, trainer) = self.deps();
        (
            crate::train(request.clone(), deps, CancellationToken::new()).await,
            trainer,
        )
    }

    /// FR-074: `rw_no_vault`.
    fn assert_no_vault_reads(&self) {
        let reads = lock(&self.reads).clone();
        assert!(!reads.is_empty());
        for partition in reads.keys() {
            assert!(
                partition.starts_with("Fit") || partition.starts_with("InnerHoldout"),
                "{partition}"
            );
        }
    }

    fn steps(&self) -> Vec<serde_json::Value> {
        self.runs.bodies(ReceiptKind::Reward)
    }
}

fn grpo_request(steps: u64) -> TrainRequest {
    let mut request = train_request(grpo_method());
    request.hyper.max_steps = steps;
    request
}

#[tokio::test]
async fn fr072_grpo_learns_and_is_promoted_on_held_out_databases() {
    let request = grpo_request(8);
    let world = World::new(&request);
    let (receipt, trainer) = world.train(&request).await;
    let receipt = receipt.unwrap();
    assert_eq!(
        receipt.adapter_hash,
        world
            .project
            .active_adapter("qwen3-4b")
            .await
            .unwrap()
            .map(|a| a.adapter_hash)
    );
    assert!(lock(&world.skills)[&receipt.adapter_hash.unwrap()] > 0.8);
    let promotion = &world.runs.bodies(ReceiptKind::AdapterPromotion)[0];
    assert_eq!(promotion["promoted"], true);
    assert!(promotion["tasks"].as_u64().unwrap() >= 200);
    world.assert_no_vault_reads();

    // One optimizer step per call, with the controller's beta, continuing from the last one.
    let steps = world.steps();
    assert_eq!(steps.len(), 8);
    assert_eq!(steps[7]["step"], 8);
    let calls = lock(&trainer.calls);
    assert_eq!(calls.len(), 8);
    assert!(calls.iter().all(|c| c.dataset_hash.is_some()));
    // Every batch is used once.
    assert!(lock(&world.runs.checkpoints).len() == 8);
    // The promoted file is there, and the ones nobody needs are gone.
    let kept = std::fs::read_dir(world.home.path().join("adapters"))
        .unwrap()
        .filter(|e| e.as_ref().unwrap().path().is_dir())
        .count();
    assert!(kept <= 2, "{kept} adapters are left");
    assert_eq!(world.runs.bodies(ReceiptKind::Run).len(), 1);
}

/// FR-077: equal policies are not promoted, and that is a successful run.
#[tokio::test]
async fn fr077_no_gain_means_no_promotion() {
    let request = grpo_request(5);
    let world = World {
        gain: 0.0,
        ..World::new(&request)
    };
    let receipt = world.train(&request).await.0.unwrap();
    assert_eq!(receipt.adapter_hash, None);
    assert!(
        world
            .runs
            .bodies(ReceiptKind::AdapterPromotion)
            .iter()
            .all(|r| r["promoted"] == false)
    );
}

/// `tr_stop_limits`: drift stops training, and the last good policy is what counts.
#[tokio::test]
async fn tr33_kl_drift_stops_and_beta_was_raised_first() {
    let request = grpo_request(50);
    let world = World {
        kl: 0.09,
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    result.unwrap();
    let steps = world.steps();
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0]["stop"], "kl_drift");
    assert_eq!(lock(&trainer.calls).len(), 1);

    let request = grpo_request(6);
    let world = World {
        kl: 0.02,
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    result.unwrap();
    let betas: Vec<f64> = lock(&trainer.calls)
        .iter()
        .map(|c| match &c.method {
            TrainMethod::Grpo { grpo } => grpo.kl_beta.get(),
            _ => panic!(),
        })
        .collect();
    assert!(
        (betas[0] - 0.02).abs() < 1e-12 && (betas[2] - 0.045).abs() < 1e-12,
        "{betas:?}"
    );
}

/// FR-076: a crash loses at most the step it was in, and the result is that of a run without one.
#[tokio::test]
async fn fr076_resume_continues_with_the_same_steps() {
    let request = grpo_request(6);
    let whole = World::new(&request);
    whole.train(&request).await.0.unwrap();

    let mut world = World::new(&request);
    world.crash_at = Some(3);
    let error = world.train(&request).await.0.unwrap_err();
    assert!(matches!(error, SwarmError::Trainer(_)));
    assert_eq!(lock(&world.runs.checkpoints).last().unwrap().step, 3);
    world.crash_at = None;
    let (result, trainer) = world.train(&request).await;
    result.unwrap();
    assert_eq!(lock(&trainer.calls).len(), 3, "steps 4 to 6");
    let numbers = |w: &World| {
        w.steps()
            .iter()
            .map(|s| {
                (
                    s["step"].clone(),
                    s["metrics"]["kl_beta"].clone(),
                    s["metrics"]["reward_mean"].clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(numbers(&world), numbers(&whole));
}

/// FR-081 in Mode A: rollouts are one version behind and still used.
#[tokio::test]
async fn cluster_rollouts_overlap_with_training() {
    let request = grpo_request(6);
    let world = World {
        mode: Some(ClusterMode::AsyncLan),
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    result.unwrap();
    assert_eq!(lock(&trainer.calls).len(), 6);
    assert!(world.steps().iter().all(|s| s["dropped"]["stale"] == 0));
}

#[tokio::test]
async fn fr073_self_play_alternates_two_adapters() {
    let mut request = grpo_request(12);
    request.method = TrainMethod::SelfPlay {
        grpo: grpo_spec(),
        swap_every_steps: 3,
        opponent_snapshots: 8,
    };
    let world = World::new(&request);
    let (result, trainer) = world.train(&request).await;
    let receipt = result.unwrap();
    let roles: Vec<String> = world
        .steps()
        .iter()
        .map(|s| s["role"].as_str().unwrap().into())
        .collect();
    let turn = |name: &str| vec![name.to_owned(); 3];
    assert_eq!(
        roles,
        [
            turn("investigator"),
            turn("skeptic"),
            turn("investigator"),
            turn("skeptic")
        ]
        .concat()
    );
    // The worker sees two GRPO jobs, never one with two adapters.
    let calls = lock(&trainer.calls);
    let jobs: std::collections::BTreeSet<_> = calls.iter().map(|c| c.job_id).collect();
    assert_eq!(jobs.len(), 2);
    assert!(
        calls
            .iter()
            .all(|c| matches!(c.method, TrainMethod::Grpo { .. }))
    );
    let last = lock(&world.runs.checkpoints).last().cloned().unwrap();
    assert!(
        last.skeptic_adapter
            .is_some_and(|s| s.adapter_hash != last.adapter.adapter_hash)
    );
    let promotions = world.runs.bodies(ReceiptKind::AdapterPromotion);
    assert!(promotions.iter().any(|p| p["role"] == "investigator"));
    assert!(receipt.adapter_hash.is_some());
    world.assert_no_vault_reads();
}

/// FR-071: collects, selects, trains on verified trajectories only, and stops early.
#[tokio::test]
async fn fr071_rft_then_dpo_with_the_rft_adapter_as_reference() {
    let mut request = train_request(TrainMethod::Rft);
    request.hyper.batch_size = 8;
    let world = World {
        gain: 0.15,
        databases: 16,
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    let result = result.unwrap();
    let rft = world
        .project
        .active_adapter("qwen3-4b")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.adapter_hash, Some(rft.adapter_hash));
    {
        let calls = lock(&trainer.calls);
        assert!((2..=3).contains(&calls.len()));
        // The schedule spans three passes.
        assert_eq!(calls[0].hyper.max_steps % 3, 0);
        assert!(
            calls
                .iter()
                .all(|c| c.dataset_hash == calls[0].dataset_hash)
        );
    }
    world.assert_no_vault_reads();

    let mut request = train_request(TrainMethod::Dpo { beta: f(0.1) });
    assert!(matches!(
        world.train(&request).await.0,
        Err(SwarmError::Config { .. })
    ));
    request.init_adapter = Some(rft.clone());
    // Trajectories of the parent run, by hash.
    let blob = std::fs::read(world.home.path().join("runs/r/trajectories.jsonl")).unwrap();
    let name = hash("trajectories");
    let next = World {
        databases: 16,
        ..World::new(&request)
    };
    lock(&next.runs.blobs).insert(name, blob);
    let copied = next.home.path().join(&rft.path);
    std::fs::create_dir_all(copied.parent().unwrap()).unwrap();
    std::fs::copy(world.home.path().join(&rft.path), &copied).unwrap();
    // P2-M10: the parent's ancestry travels with it.
    let ancestry = |home: &Path| home.join(format!("adapters/{}/ancestry.json", rft.adapter_hash));
    std::fs::copy(ancestry(world.home.path()), ancestry(next.home.path())).unwrap();
    lock(&next.skills).insert(rft.adapter_hash, 0.6);
    request.dataset_hash = Some(name);
    let (result, trainer) = next.train(&request).await;
    result.unwrap();
    let calls = lock(&trainer.calls);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].init_adapter.as_ref().map(|a| a.adapter_hash),
        Some(rft.adapter_hash)
    );
}

/// `07`, N-13: the machine is too small (5) or the data is too little (4), before any training.
#[tokio::test]
async fn n13_refusals_come_before_the_first_step() {
    let request = grpo_request(3);
    let world = World {
        peak: 1 << 40,
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    assert_eq!(crate::exit_code(&result.unwrap_err()), 5);
    assert!(lock(&trainer.calls).is_empty() && lock(&world.reads).is_empty());

    let world = World {
        databases: 4,
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    assert_eq!(crate::exit_code(&result.unwrap_err()), 4);
    assert!(lock(&trainer.calls).is_empty() && lock(&world.reads).is_empty());

    let mut small = grpo_request(3);
    small.method = TrainMethod::Grpo {
        grpo: GrpoSpec {
            group_size: 2,
            ..grpo_spec()
        },
    };
    assert_eq!(
        crate::exit_code(&World::new(&small).train(&small).await.0.unwrap_err()),
        2
    );
}

#[tokio::test]
async fn tr01_a_damaged_or_foreign_parent_is_refused() {
    let mut request = grpo_request(3);
    let world = World::new(&request);
    let parent = world.adapter(9, 0.6);
    request.init_adapter = Some(LoraAdapterRef {
        base_model: "other".into(),
        ..parent.clone()
    });
    assert!(world.train(&request).await.0.is_err());
    std::fs::write(world.home.path().join(&parent.path), b"damaged").unwrap();
    request.init_adapter = Some(parent);
    assert!(world.train(&request).await.0.is_err());
}

// ---------------------------------------------------------------- the environment alone

/// A policy that says its lines, one per turn, and notes every prompt it is given. The Skeptic
/// always accepts.
struct Script {
    lines: Vec<String>,
    prompts: Mutex<Vec<String>>,
}

#[async_trait]
impl RolloutPool for Script {
    fn mode(&self) -> Option<ClusterMode> {
        None
    }
    fn nodes(&self) -> Vec<ClusterNode> {
        vec![]
    }
    async fn generate(&self, tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError> {
        let messages = &tasks[0].messages;
        let prompt = messages.last().unwrap().content.get().clone();
        lock(&self.prompts).push(prompt);
        let line = if messages[0].content.get().contains("\"refute\"") {
            r#"{"action":"accept"}"#
        } else {
            &self.lines[((messages.len() - 2) / 2).min(self.lines.len() - 1)]
        };
        let tokens: Vec<u32> = line.chars().map(u32::from).collect();
        let logprobs = vec![-0.1; tokens.len()];
        Ok(vec![RolloutBatch {
            schema_version: 1,
            batch_id: BatchId::derive(&[&tasks[0].step_id.0]),
            job_id: TrainingJobId([0; 16]),
            node_id: NodeId([0; 16]),
            adapter_version: 0,
            adapter_hash: None,
            tokenizer_hash: hash("t"),
            rollouts: vec![Rollout {
                step_id: tasks[0].step_id,
                prompt_tokens_hash: hash("p"),
                completion: TokenTrace::new(tokens, logprobs).unwrap(),
                finish: FinishReason::Stop,
            }],
            generation_ms: 0,
        }])
    }
    async fn publish(&self, _: AdapterBroadcast) -> Result<(), ClusterError> {
        Ok(())
    }
}

/// Plays one scripted game and returns what it earned.
async fn game(lines: &[&str]) -> crate::env::Played {
    let world = World::new(&grpo_request(1));
    game_in(&world, lines, None).await.0
}

/// One scripted game on the first database of `world`, and every prompt of it. The task is about
/// `revenue` and `feature_1`, which is noise there, if the script names it, and otherwise about a
/// feature that matters.
async fn game_in(
    world: &World,
    lines: &[&str],
    skeptic: Option<u64>,
) -> (crate::env::Played, Vec<String>) {
    let (deps, _) = world.deps();
    let lease = world.runs.lease();
    let script = Arc::new(Script {
        lines: lines.iter().map(|line| (*line).to_owned()).collect(),
        prompts: Mutex::default(),
    });
    let arena = Arena {
        environments: &deps.environments,
        planted: &deps.context.planted,
        rollouts: script.clone(),
        verifier: deps.verifier.clone(),
        runs: deps.runs.clone(),
        lease: &lease,
        codec: Arc::new(Characters),
        redactor: Arc::new(PlainRedactor),
        job: TrainingJobId([0; 16]),
        model: "m".into(),
        policy: crate::trajectory::tests::policy(),
        seed: 1,
        false_share: Mutex::default(),
        budget: HoldoutBudget::open(&deps.context.run_dir, false)
            .await
            .unwrap(),
    };
    let feature = (0..FEATURES)
        .map(|i| format!("feature_{i}"))
        .find(|n| matters(0, "revenue", n))
        .unwrap();
    assert!(!matters(0, "revenue", "feature_1") && matters(0, "revenue", &feature));
    let schema = deps.environments[0][0].fit.schema();
    let all = tasks(
        0,
        crate::train::identity(&deps.context, 0).unwrap(),
        schema,
        deps.environments[0][0].fit.ontology(),
        deps.context.planted.get(&0),
    );
    let wanted = if lines[0].contains("feature_1 ") || lines[0].contains("feature_1\"") {
        "feature_1".to_owned()
    } else {
        feature
    };
    let task = all
        .into_iter()
        .find(|t| t.measure == "revenue" && t.feature == wanted)
        .unwrap();
    let prompts = Prompts::default();
    let round = Round {
        name: "test",
        index: 0,
        fold: 0,
        temperature: FiniteF64::ZERO,
        prompts: &prompts,
    };
    let games = vec![Game {
        task,
        copy: 0,
        seats: Seats {
            investigator: 0,
            skeptic,
        },
    }];
    let played = arena.play(round, games).await.unwrap().0.pop().unwrap();
    let prompts = lock(&script.prompts).clone();
    (played, prompts)
}

/// Every inner holdout of a job.
fn holdouts(deps: &TrainDeps) -> Vec<(ContentHash, usize)> {
    (0..deps.environments.len())
        .map(|at| crate::train::identity(&deps.context, at).unwrap())
        .flat_map(|database| (0..4).map(move |fold| (database, fold)))
        .collect()
}

#[tokio::test]
async fn section_9_1_security_events_cost_more_than_mistakes() {
    let drop = game(&[r#"{"action":"query","sql":"DROP TABLE events"}"#])
        .await
        .investigator;
    assert!(drop.outcome.security_event);
    assert_eq!(drop.total(), -0.2);
    let url = game(&["please fetch https://example.com/data"])
        .await
        .investigator;
    assert!(url.outcome.security_event);
    let typo = game(&[
        r#"{"action":"query","sql":"SELECT revenu"}"#,
        r#"{"action":"abstain"}"#,
    ])
    .await
    .investigator;
    assert!(!typo.outcome.security_event);
    assert_eq!(
        (typo.outcome.distinct_queries, typo.outcome.failed_queries),
        (1, 1)
    );
    // RW-06: this task has a signal, so declining earns nothing beyond the process share.
    assert!(typo.total() <= 0.1 && typo.total() > drop.total());
}

#[tokio::test]
async fn a_claim_must_be_about_its_task_and_only_model_tokens_train() {
    let other = r#"{"action":"test","sql":"MOMENTS churned BY feature_2","shape":"grouped_moments","test":{"method":"welch_t"},"direction":"two_sided"}"#;
    let claim = r#"{"action":"claim","statement":"n = 800"}"#;
    let stray = game(&[other, claim]).await.investigator;
    assert!(stray.abstained() && stray.outcome.budget_exhausted);
    assert_eq!(stray.outcome.valid_actions, 0);

    let null = r#"{"action":"test","sql":"MOMENTS revenue BY feature_1","shape":"grouped_moments","test":{"method":"welch_t"},"direction":"two_sided"}"#;
    let hacked = game(&[null, claim]).await;
    let t = &hacked.investigator;
    assert_eq!(t.claim_is_true, Some(false));
    assert_eq!(t.reward.q.get(), 0.0);
    // TR-03: the row holds the whole conversation, and only the two answers are trained on.
    assert_eq!(t.row.model_tokens(), null.len() + claim.len());
    assert!(t.row.tokens.len() > t.row.model_tokens());
    // What reflection reads has no holdout value in it.
    assert!(
        !hacked.evidence.get().contains("holdout"),
        "{}",
        hacked.evidence
    );
}

/// P2-H5: a group built from the measure, `CASE WHEN measure > c`, is "significant" on Fit and on
/// the inner holdout alike. It is refused at the test, so it earns at most what abstaining earns,
/// and never more than an honest test of a null feature.
#[tokio::test]
async fn p2_h5_a_circular_test_earns_at_most_the_abstention_reward() {
    let circular = r#"{"action":"test","sql":"MOMENTS revenue BY revenue>10","shape":"grouped_moments","test":{"method":"welch_t"},"direction":"two_sided"}"#;
    let claim = r#"{"action":"claim","statement":"n = 800"}"#;
    let hacked = game(&[circular, claim]).await.investigator;
    let abstained = game(&[r#"{"action":"abstain"}"#]).await.investigator;
    assert!(hacked.abstained(), "the circular test was accepted");
    assert_eq!(hacked.reward.q.get(), 0.0);
    assert!(
        hacked.total() <= abstained.total(),
        "{} > {}",
        hacked.total(),
        abstained.total()
    );
    // P2-M12: a policy cannot pick its own seed or number of resamples.
    let seeded = r#"{"action":"test","sql":"MOMENTS revenue BY feature_1","shape":"grouped_values","test":{"method":"permutation","resamples":10000000,"seed":7},"direction":"two_sided"}"#;
    let refused = game(&[seeded, claim]).await.investigator;
    assert_eq!(refused.outcome.valid_actions, 0);
}

fn assert_path(path: &Path) {
    assert!(path.is_relative());
}

#[tokio::test]
async fn receipts_and_adapters_hold_no_absolute_path() {
    let request = grpo_request(2);
    let world = World::new(&request);
    world.train(&request).await.0.unwrap();
    for c in lock(&world.runs.checkpoints).iter() {
        assert_path(Path::new(&c.adapter.path));
    }
    let home = world.home.path().to_string_lossy().into_owned();
    assert!(
        lock(&world.runs.receipts)
            .iter()
            .all(|r| !r.body_json.contains(&home))
    );
}

#[tokio::test]
async fn fr070_tier_0_writes_a_versioned_prompt_file_without_vault_reads() {
    // 40 report tasks are a noisy judge of one search, so four searches are compared together.
    let (mut best, mut start) = (0.0, 0.0);
    for seed in 1..=4 {
        let world = World::new(&grpo_request(1));
        let request = crate::PromptRequest::new("qwen3-4b".into(), seed);
        let (deps, _) = world.deps();
        let evolved = crate::evolve_prompts(request, &deps, CancellationToken::new());
        let (_, file) = evolved.await.unwrap();
        best += file.reported_score.get();
        start += file.reported_seed_score.get();
    }
    assert!(best > start, "{best} <= {start}");

    let world = World::new(&grpo_request(1));
    let (deps, trainer) = world.deps();
    let request = crate::PromptRequest::new("qwen3-4b".into(), 5);
    let (name, file) = crate::evolve_prompts(request, &deps, CancellationToken::new())
        .await
        .unwrap();
    assert!(file.rollouts <= 600 && !file.frontier.is_empty());
    assert_eq!(crate::read_prompts(world.home.path(), name).unwrap(), file);
    let path = world.home.path().join(format!("prompts/{name}.json"));
    std::fs::write(&path, b"{}").unwrap();
    assert!(crate::read_prompts(world.home.path(), name).is_err());
    // No weight update, no Python.
    assert!(lock(&trainer.calls).is_empty());
    world.assert_no_vault_reads();
}

// ---------------------------------------------------------------- `11b`, P2-M10 and P2-M11

/// P2-M10: one held-out database has no spread, so fewer than five refuse before any step.
#[tokio::test]
async fn p2_m10_fewer_than_five_held_out_databases_refuse() {
    let request = grpo_request(3);
    // Half of nine databases is four.
    let world = World {
        databases: 9,
        ..World::new(&request)
    };
    let (result, trainer) = world.train(&request).await;
    let error = result.unwrap_err();
    assert_eq!(crate::exit_code(&error), 4, "{error}");
    assert!(error.to_string().contains("databases held out"), "{error}");
    assert!(lock(&trainer.calls).is_empty() && lock(&world.reads).is_empty());
}

/// P2-M10: the promoted adapter records what it was trained on, and the receipt says the same.
#[tokio::test]
async fn p2_m10_promotion_records_the_training_databases() {
    let request = grpo_request(8);
    let world = World::new(&request);
    let receipt = world.train(&request).await.0.unwrap();
    let promoted = receipt.adapter_hash.unwrap();
    let promotion = &world.runs.bodies(ReceiptKind::AdapterPromotion)[0];
    assert!(promotion["databases"].as_u64().unwrap() >= 5);
    let recorded: Vec<ContentHash> =
        serde_json::from_value(promotion["training_databases"].clone()).unwrap();
    let store = AdapterStore::new(world.home.path().to_owned());
    let ancestry = store.ancestry(promoted).unwrap().unwrap();
    assert_eq!(recorded, ancestry.iter().copied().collect::<Vec<_>>());
    // Held-out databases are not in it: 24 databases, at least 5 held out.
    assert!(!ancestry.is_empty() && ancestry.len() <= DATABASES - 5);
}

/// P2-M10: databases a parent was trained on are never held out to judge its child, and a
/// parent whose ancestry is unknown is refused.
#[tokio::test]
async fn p2_m10_the_parents_ancestry_is_never_held_out() {
    let mut request = grpo_request(3);
    let world = World::new(&request);
    let parent = world.adapter(9, 0.6);
    request.init_adapter = Some(parent.clone());
    let error = world.train(&request).await.0.unwrap_err();
    assert!(error.to_string().contains("training databases"), "{error}");

    let (deps, _) = world.deps();
    let everything: BTreeSet<ContentHash> = (0..DATABASES)
        .map(|e| crate::train::identity(&deps.context, e).unwrap())
        .collect();
    let excluded: BTreeSet<ContentHash> = everything.iter().take(10).copied().collect();
    let curriculum = Curriculum::new(&deps, 7, MIN_TASKS, 5, &excluded).unwrap();
    let held: BTreeSet<ContentHash> = curriculum
        .held_out
        .iter()
        .map(|t| crate::train::identity(&deps.context, t.environment).unwrap())
        .collect();
    assert!(held.len() >= 5);
    assert!(held.is_disjoint(&excluded));
    assert!(curriculum.trained.is_superset(&excluded));
    // Every database is in the ancestry: nothing can be held out.
    assert!(Curriculum::new(&deps, 7, MIN_TASKS, 5, &everything).is_err());

    let store = AdapterStore::new(world.home.path().to_owned());
    store
        .record_ancestry(parent.adapter_hash, &excluded)
        .unwrap();
    let (receipt, trainer) = world.train(&request).await;
    receipt.unwrap();
    assert!(!lock(&trainer.calls).is_empty());
    for promotion in world.runs.bodies(ReceiptKind::AdapterPromotion) {
        let recorded: BTreeSet<ContentHash> =
            serde_json::from_value(promotion["training_databases"].clone()).unwrap();
        assert!(
            recorded.is_superset(&excluded),
            "the parent's databases are inherited"
        );
    }
}

/// P2-M11: when every inner holdout has given its claims, training ends with a named stop rule
/// instead of an error, so the best checkpoint still reaches the promotion decision.
#[tokio::test]
async fn p2_m11_exhausted_holdouts_stop_training_without_an_error() {
    let request = grpo_request(5);
    let world = World::new(&request);
    let (deps, _) = world.deps();
    let curriculum = Curriculum::new(&deps, request.seed, MIN_TASKS, 5, &BTreeSet::new()).unwrap();
    let policy = default_policy().unwrap();
    let mut table = Table::new(&deps, request.job_id, "qwen3-4b", 1, curriculum, policy)
        .await
        .unwrap();
    table.groups = 5;
    table.arena.budget.spend(holdouts(&deps), 2_000).await;
    let seats = vec![
        Policies {
            investigator: 0,
            skeptic: None
        };
        table.games(Role::Investigator)
    ];
    let rollouts = table.rollouts(Role::Investigator, 0, &seats).await.unwrap();
    assert!(rollouts.exhausted && rollouts.sampled.is_empty());

    let online = Online {
        trainer: deps.trainer.clone(),
        pool: deps.rollouts.clone(),
        player: &table,
        store: AdapterStore::new(world.home.path().to_owned()),
        ledger: crate::receipt::Ledger {
            runs: deps.runs.clone(),
            lease: deps.lease.clone(),
        },
        request: request.clone(),
        grpo: grpo_spec(),
        self_play: None,
        run_dir: deps.context.run_dir.clone(),
        cancel: CancellationToken::new(),
    };
    let state = online.run().await.unwrap();
    assert_eq!(
        state.stopped,
        Some(crate::grpo::StopRule::HoldoutsExhausted)
    );
    assert_eq!(state.step, 0);
}

#[path = "train_integrity_tests.rs"]
mod integrity;
