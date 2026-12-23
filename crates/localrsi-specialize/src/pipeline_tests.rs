//! `specialize` end to end. The gate of these tests holds the Vault rows and the labels; the
//! pipeline gets the Discovery rows and nothing else.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Mutex, atomic::AtomicU64},
};

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use localrsi_types::{
    data::*,
    error::ErrorReport,
    hardware::{ResearchTier, TierAssignment, TierPlan},
    sidecar::*,
    store::StoredReceipt,
    swarm::{RunConfig, RunStatus},
    verify::*,
};

use super::*;
use crate::{
    audit::tests::settings,
    predict::to_batch,
    preflight::exit_code,
    testing::*,
    train::tests::{BASE_SKILL, Characters, Judge, Skills, Trainer},
};

// ---------------------------------------------------------------- data

/// Columns by name, and which of them is the label.
struct Data {
    columns: Vec<(&'static str, ArrayRef)>,
    target: &'static str,
}

impl Data {
    fn batch(&self) -> RecordBatch {
        RecordBatch::try_from_iter(self.columns.iter().map(|(n, c)| (*n, c.clone()))).unwrap()
    }
}

/// `y` depends on `x` in a way that one split cannot catch, unless `noise`.
fn table(rows: usize, noise: bool) -> Data {
    let mut random = Random::new("test.pipeline", &[]);
    let x: Vec<f64> = (0..rows).map(|_| random.unit() * 4.0).collect();
    let z: Vec<f64> = (0..rows).map(|_| random.normal()).collect();
    let site: Vec<&str> = (0..rows)
        .map(|_| ["north", "south"][random.below(2)])
        .collect();
    let y: Vec<&str> = x
        .iter()
        .map(|x| {
            let p = if noise { 0.4 } else { truth_of(*x) };
            if random.unit() < p { "yes" } else { "no" }
        })
        .collect();
    Data {
        columns: vec![
            ("x", Arc::new(Float64Array::from(x))),
            ("z", Arc::new(Float64Array::from(z))),
            ("site", Arc::new(StringArray::from(site))),
            ("churned", Arc::new(StringArray::from(y))),
        ],
        target: "churned",
    }
}

fn truth_of(x: f64) -> f64 {
    if (x as u64).is_multiple_of(2) {
        0.1
    } else {
        0.8
    }
}

const TOPICS: [&str; 4] = ["billing", "delivery", "account", "returns"];
/// What a ticket of each topic mentions. The label itself in the text would be a leak.
const CUES: [&str; 4] = ["invoice", "parcel", "password-reset", "refund-slip"];

fn tickets(rows: usize) -> Data {
    let mut random = Random::new("test.tickets", &[]);
    let topic: Vec<usize> = (0..rows).map(|_| random.below(4)).collect();
    let body: Vec<String> = topic
        .iter()
        .map(|t| {
            let mut words: Vec<String> = (0..20)
                .map(|_| format!("word{}", random.below(5_000)))
                .collect();
            words.insert(random.below(20), CUES[*t].to_owned());
            words.join(" ")
        })
        .collect();
    Data {
        columns: vec![
            ("body", Arc::new(StringArray::from(body))),
            (
                "topic",
                Arc::new(StringArray::from_iter_values(
                    topic.iter().map(|t| TOPICS[*t]),
                )),
            ),
        ],
        target: "topic",
    }
}

struct Source {
    schema: VisibleSchema,
    ontology: OntologyGraph,
    catalog: SchemaCatalog,
    rows: RecordBatch,
}

#[async_trait]
impl DataSource for Source {
    fn scope(&self) -> AccessScope {
        AccessScope::Discovery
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
    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        let names: Vec<String> = self
            .rows
            .schema()
            .fields()
            .iter()
            .map(|f| format!("\"{}\"", f.name()))
            .collect();
        let names = names.join(", ");
        assert_eq!(
            *request.sql.get(),
            format!("SELECT {names} FROM \"data\" ORDER BY {names}")
        );
        assert!(u64::from(request.limits.max_rows) > self.rows.num_rows() as u64);
        Ok(QueryResult {
            schema: self.rows.schema(),
            batches: vec![self.rows.clone()],
            receipt: QueryReceipt {
                schema_version: 1,
                sealed_hash: hash("sealed"),
                split_hash: hash("split"),
                partition: Partition::Discovery,
                result_hash: hash("result"),
                rows: self.rows.num_rows() as u64,
                bytes: 1,
                truncated: false,
                elapsed_us: 0,
                cache: CacheOutcome::Miss,
            },
        })
    }
    async fn fingerprint(&self, _: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        panic!("specialize has no use for fingerprints")
    }
}

// ---------------------------------------------------------------- gate

struct Gate {
    vault: Frame,
    truth: Vec<Truth>,
    calls: AtomicU64,
    frozen: Mutex<Option<FrozenComparison>>,
}

#[async_trait]
impl VaultGate for Gate {
    async fn certify(&self, _: &FrozenFinalists) -> Result<Certification, SwarmError> {
        panic!("specialize only compares")
    }
    async fn compare(
        &self,
        frozen: &FrozenComparison,
        candidate: &dyn Predictor,
        baseline: &dyn Predictor,
    ) -> Result<PairedComparison, SwarmError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(
            (candidate.artifact(), baseline.artifact()),
            (frozen.candidate, frozen.baseline)
        );
        assert!(!frozen.feature_columns.contains(&frozen.label_column));
        let all: Vec<usize> = (0..self.vault.rows).collect();
        let features = select(&self.vault, &frozen.feature_columns, &all)?.to_batch()?;
        let answers = |batch: RecordBatch| crate::predict::from_batches(&[batch], self.vault.rows);
        let out = candidate.predict(features.clone()).await?;
        let bounds = Frame::read(std::slice::from_ref(&out))?;
        let (ours, theirs) = (answers(out)?, answers(baseline.predict(features).await?)?);
        let sign = if higher_is_better(frozen.metric) {
            1.0
        } else {
            -1.0
        };
        let positive = frozen.metric == MetricKind::RocAuc || frozen.metric == MetricKind::PrAuc;
        let positive = positive.then_some("yes");
        let score = |rows: &[usize], p: &[Prediction]| {
            let truth: Vec<Truth> = rows.iter().map(|r| self.truth[*r].clone()).collect();
            let p: Vec<Prediction> = rows.iter().map(|r| p[*r].clone()).collect();
            evaluate(frozen.metric, &truth, &p, positive, Some(1.0)).unwrap()
        };
        let mut random = Random::new("test.gate", &[&frozen.seed.to_le_bytes()]);
        let mut gains: Vec<f64> = (0..200)
            .map(|_| {
                let rows: Vec<usize> = all.iter().map(|_| random.below(all.len())).collect();
                sign * (score(&rows, &ours) - score(&rows, &theirs))
            })
            .collect();
        gains.sort_by(f64::total_cmp);
        let inside = all.iter().filter_map(|r| match self.truth[*r] {
            Truth::Number(y) => {
                Some(bounds.columns[1].number(*r)? <= y && y <= bounds.columns[2].number(*r)?)
            }
            Truth::Label(_) => None,
        });
        let inside: Vec<bool> = inside.collect();
        let covered = inside.iter().filter(|b| **b).count() as f64 / inside.len().max(1) as f64;
        *lock(&self.frozen) = Some(frozen.clone());
        Ok(PairedComparison {
            schema_version: 1,
            freeze_hash: ContentHash::of_json("localrsi.comparison.v1", frozen).unwrap(),
            isolation: VaultIsolation::Physical,
            metric: frozen.metric,
            candidate_score: f(score(&all, &ours)),
            baseline_score: f(score(&all, &theirs)),
            improvement: PairedEffect {
                value: f(gains[100]),
                ci_low: f(gains[5]),
                ci_high: f(gains[194]),
                level: u(0.95),
            },
            rows: all.len() as u64,
            coverage_80: (!inside.is_empty()).then(|| u(covered)),
            subgroups: vec![],
            accept_candidate: gains[5] > 0.0,
        })
    }
}

// ---------------------------------------------------------------- tabular worker

/// Knows the true rule. LightGBM applies it with some noise and TabPFN exactly.
struct Zoo {
    run: PathBuf,
    calls: Arc<Mutex<Vec<String>>>,
    without_tabpfn: bool,
    wrong_hash: bool,
}

struct ZooSession {
    zoo: Arc<Zoo>,
    hello: SidecarHello,
    models: BTreeMap<ContentHash, (TabularModel, TaskKind)>,
}

#[async_trait]
impl SidecarHost for Zoo {
    async fn open(&self, spec: SidecarSpec) -> Result<Box<dyn SidecarSession>, SidecarError> {
        assert_eq!(spec.kind, SidecarKind::MlZoo);
        Ok(Box::new(ZooSession {
            zoo: Arc::new(Self {
                run: self.run.clone(),
                calls: self.calls.clone(),
                without_tabpfn: self.without_tabpfn,
                wrong_hash: self.wrong_hash,
            }),
            hello: SidecarHello {
                kind: spec.kind,
                worker_version: "0".into(),
                token: String::new(),
                pid: 1,
                libraries: vec![],
            },
            models: BTreeMap::new(),
        }))
    }
}

#[async_trait]
impl SidecarSession for ZooSession {
    fn hello(&self) -> &SidecarHello {
        &self.hello
    }

    async fn call(
        &mut self,
        request: SidecarRequest,
        input: Vec<RecordBatch>,
        _: u64,
    ) -> Result<SidecarStream, SidecarError> {
        let frame = Frame::read(&input).unwrap();
        let mut items: VecDeque<SidecarItem> = VecDeque::new();
        match request {
            SidecarRequest::FitTabular { model, task, .. } => {
                lock(&self.zoo.calls).push(format!("fit {model:?} {}", frame.rows));
                assert!(frame.column("label").is_ok());
                let schema = input[0].schema();
                let about = |key: &str| schema.metadata().get(key).map(String::as_str);
                let positive = (task == TaskKind::Binary).then_some("yes");
                assert_eq!(about("localrsi.positive_class"), positive);
                let time = (task == TaskKind::Forecasting).then_some("day");
                assert_eq!(about("localrsi.time"), time);
                assert_eq!(about("localrsi.groups").is_some(), time.is_some());
                if self.zoo.without_tabpfn && model == TabularModel::TabPfnV2 {
                    let error = ErrorReport {
                        schema_version: 1,
                        class: localrsi_types::error::ErrorClass::Permanent,
                        code: "zoo.missing_library".into(),
                        message: Redacted::literal("tabpfn is not installed"),
                    };
                    let reply = SidecarItem::Reply(SidecarReply::Failed { error });
                    return Ok(stream::iter([Ok(reply)]).boxed());
                }
                let bytes = format!("{model:?}").into_bytes();
                let artifact = ContentHash::of_parts("localrsi.tabular_artifact.v1", &[&bytes]);
                let path = format!("tabular/{model:?}.bin");
                std::fs::create_dir_all(self.zoo.run.join("tabular")).unwrap();
                std::fs::write(self.zoo.run.join(&path), &bytes).unwrap();
                self.models.insert(artifact, (model, task));
                let artifact = if self.zoo.wrong_hash {
                    hash("other")
                } else {
                    artifact
                };
                items.push_back(SidecarItem::Reply(SidecarReply::Fitted { artifact, path }));
            }
            SidecarRequest::PredictTabular { artifact } => {
                assert!(frame.column("label").is_err() && frame.column("churned").is_err());
                let (x, z) = (frame.column("x").unwrap(), frame.column("z").unwrap());
                let (model, task) = self.models[&artifact];
                let noise = if model == TabularModel::LightGbm {
                    0.3
                } else {
                    0.0
                };
                let answers: Vec<Prediction> = (0..frame.rows)
                    .map(|r| {
                        let p = truth_of(x.number(r).unwrap());
                        let p = (p + noise * z.number(r).unwrap()).clamp(0.0, 1.0);
                        if task == TaskKind::Forecasting {
                            return Prediction {
                                point: Some(75.0 + p),
                                ..Prediction::default()
                            };
                        }
                        let label = Some(if p > 0.5 { "yes" } else { "no" }.to_owned());
                        Prediction {
                            label,
                            score: Some(p),
                            point: None,
                        }
                    })
                    .collect();
                items.push_back(SidecarItem::Batch(to_batch(&answers, None).unwrap()));
            }
            other => panic!("not a tabular request: {other:?}"),
        }
        items.push_back(SidecarItem::Reply(SidecarReply::Done));
        Ok(stream::iter(items.into_iter().map(Ok)).boxed())
    }

    async fn shutdown(self: Box<Self>) -> Result<(), SidecarError> {
        Ok(())
    }
}

// ---------------------------------------------------------------- world

struct World {
    home: tempfile::TempDir,
    settings: SpecializeConfig,
    runs: Arc<MemoryRuns>,
    gate: Arc<Gate>,
    source: Arc<Source>,
    zoo: Arc<Zoo>,
    zoo_calls: Arc<Mutex<Vec<String>>>,
    skills: Skills,
    trainer: Arc<Trainer>,
    backend: Arc<EchoBackend>,
    tiers: Vec<ResearchTier>,
    codec: bool,
    /// The weights that the command hashed on this machine.
    base: Option<ContentHash>,
    overlap: Vec<VaultOverlap>,
}

/// A policy with a skill: it reads that share of the tickets correctly. Good advice helps.
fn label_ticket(request: &localrsi_types::inference::CompletionRequest, skills: &Skills) -> String {
    let opening = request.messages[0].content.get();
    if opening.starts_with("You improve one part") {
        let old = opening
            .split("<<<\n")
            .nth(1)
            .unwrap()
            .split("\n>>>")
            .next()
            .unwrap();
        return format!("{old} Look for the cue.");
    }
    let skill = request
        .adapter
        .as_ref()
        .map_or(BASE_SKILL, |a| lock(skills)[&a.adapter_hash]);
    let advice = opening.matches("Look for the cue.").count() as f64;
    let body = request.messages[1].content.get();
    // The seed of a sample is its step; a greedy answer depends on the record alone.
    let luck = if request.sampling.temperature.get() > 0.0 {
        Random::new("sample", &[&request.step_id.0]).unit()
    } else {
        Random::new("greedy", &[body.as_bytes()]).unit()
    };
    let topic = TOPICS[CUES.iter().position(|cue| body.contains(cue)).unwrap()];
    let said = if luck < skill + 0.1 * advice {
        topic
    } else {
        "nonsense"
    };
    format!("{{\"answer\": \"{said}\"}}")
}

impl World {
    fn new(data: &Data) -> Self {
        let mut settings = settings(data.target);
        settings.audit_only = false;
        let batch = data.batch();
        // 40% go to the Vault: the latest rows of a series, otherwise two of every five.
        let (n, series) = (batch.num_rows(), batch.column_by_name("day").is_some());
        let (vault, open): (Vec<usize>, Vec<usize>) =
            (0..n).partition(|r| if series { r * 5 >= n * 3 } else { r % 5 >= 3 });
        let all = Frame::read(std::slice::from_ref(&batch)).unwrap();
        let sealed = all.take(&vault);
        let label = sealed.column(data.target).unwrap();
        let truth = (0..sealed.rows)
            .map(|r| match label.number(r) {
                Some(v) => Truth::Number(v),
                None => Truth::Label(label.text(r).unwrap().to_owned()),
            })
            .collect();
        let take = |rows: &[usize]| {
            let start: Vec<RecordBatch> = rows.iter().map(|r| batch.slice(*r, 1)).collect();
            RecordBatch::try_new(
                batch.schema(),
                (0..batch.num_columns())
                    .map(|c| {
                        let kind = Frame::read(&start).unwrap().columns.swap_remove(c);
                        match kind.cells {
                            crate::frame::Cells::Numbers(v)
                                if kind.kind == crate::frame::Kind::Time =>
                            {
                                Arc::new(arrow_array::TimestampMillisecondArray::from(
                                    v.into_iter()
                                        .map(|t| t.map(|t| t as i64))
                                        .collect::<Vec<_>>(),
                                )) as ArrayRef
                            }
                            crate::frame::Cells::Numbers(v) => Arc::new(Float64Array::from(v)),
                            crate::frame::Cells::Texts(v) => Arc::new(StringArray::from(v)),
                        }
                    })
                    .collect(),
            )
            .unwrap()
        };
        let rows = take(&open);
        let home = tempfile::tempdir().unwrap();
        let run_dir = home.path().join("runs/r");
        std::fs::create_dir_all(&run_dir).unwrap();
        let zoo_calls = Arc::<Mutex<Vec<String>>>::default();
        let skills = Skills::default();
        let known = skills.clone();
        Self {
            runs: Arc::new(MemoryRuns::new(RunConfig::Specialize {
                config: Box::new(settings.clone()),
            })),
            settings,
            gate: Arc::new(Gate {
                vault: sealed,
                truth,
                calls: AtomicU64::new(0),
                frozen: Mutex::default(),
            }),
            source: Arc::new(Source {
                schema: VisibleSchema {
                    dialect: SqlDialect::DataFusion,
                    tables: vec![VisibleTable {
                        table: TableRef {
                            schema: None,
                            name: "data".into(),
                        },
                        columns: rows
                            .schema()
                            .fields()
                            .iter()
                            .map(|field| VisibleColumn {
                                name: field.name().clone(),
                                logical_type: LogicalType::Text,
                                nullable: true,
                                null_fraction: None,
                                distinct_estimate: None,
                            })
                            .collect(),
                        primary_key: vec![],
                        discovery_rows: rows.num_rows() as u64,
                    }],
                },
                ontology: OntologyGraph {
                    schema_version: 1,
                    catalog_fingerprint: hash("data"),
                    entities: vec![],
                    relations: vec![],
                    measures: vec![],
                },
                catalog: SchemaCatalog {
                    schema_version: 1,
                    source_name: "test".into(),
                    dialect: SqlDialect::DataFusion,
                    tables: vec![],
                    dataset_fingerprint: hash("data"),
                },
                rows,
            }),
            zoo: Arc::new(Zoo {
                run: run_dir,
                calls: zoo_calls.clone(),
                without_tabpfn: false,
                wrong_hash: false,
            }),
            zoo_calls,
            trainer: Arc::new(Trainer {
                skills: skills.clone(),
                project: home.path().to_owned(),
                calls: Mutex::default(),
                kl: 0.01,
                gain: 0.2,
                peak: 1,
                crash_at: None,
                counter: AtomicU64::new(0),
            }),
            backend: Arc::new(EchoBackend::answering(move |r| label_ticket(r, &known))),
            skills,
            tiers: vec![],
            codec: true,
            base: Some(ContentHash::of_parts("test", &[])),
            overlap: vec![],
            home,
        }
    }

    fn deps(&self) -> SpecializeDeps {
        SpecializeDeps {
            runs: self.runs.clone(),
            lease: self.runs.lease(),
            discovery: DiscoveryHandle::new(self.source.clone()).unwrap(),
            backend: Some(self.backend.clone()),
            sidecars: self.zoo.clone(),
            trainer: self.trainer.clone(),
            verifier: Arc::new(Judge),
            tiers: TierPlan {
                schema_version: 1,
                swarm_model: None,
                context_tokens: 8_192,
                kv_4bit: false,
                slots: 1,
                inference_budget_bytes: 1 << 34,
                training_budget_bytes: 1 << 34,
                assignments: self
                    .tiers
                    .iter()
                    .map(|tier| TierAssignment {
                        tier: *tier,
                        model: "qwen3-4b".into(),
                        estimated_peak_bytes: 1,
                        tight: false,
                    })
                    .collect(),
                blocked: vec![],
            },
            context: SpecializeContext {
                redactor: Arc::new(PlainRedactor),
                codec: self
                    .codec
                    .then(|| Arc::new(Characters) as Arc<dyn ChatCodec>),
                base_weights: self.base,
                hardware: hardware(),
                split: VaultSplitReport {
                    split_hash: hash("split"),
                    vault_fingerprint: hash("vault"),
                    lineage: hash("lineage"),
                    isolation: VaultIsolation::Physical,
                    discovery_rows: self.source.rows.num_rows() as u64,
                    vault_rows: self.gate.vault.rows as u64,
                    quarantined_rows: 0,
                },
                dataset_fingerprint: hash("the whole source"),
                vault_overlap: self.overlap.clone(),
                project_dir: self.home.path().to_owned(),
                run_dir: self.home.path().join("runs/r"),
            },
        }
    }

    async fn run(&self) -> Result<RunReceipt, SwarmError> {
        let gate = self.gate.clone();
        crate::specialize(
            self.settings.clone(),
            self.deps(),
            gate,
            CancellationToken::new(),
        )
        .await
    }

    fn looks(&self) -> u64 {
        self.gate.calls.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Manifest and card of the only artifact.
    fn artifact(&self) -> (serde_json::Value, String) {
        let folder = std::fs::read_dir(self.home.path().join("artifacts"))
            .unwrap()
            .next()
            .unwrap();
        let folder = folder.unwrap().path();
        let manifest = std::fs::read(folder.join("manifest.json")).unwrap();
        let manifest = serde_json::from_slice(&manifest).unwrap();
        (
            manifest,
            std::fs::read_to_string(folder.join("model_card.md")).unwrap(),
        )
    }
}

fn has(receipts: &[StoredReceipt], kind: ReceiptKind) -> usize {
    receipts.iter().filter(|r| r.kind == kind).count()
}

// ---------------------------------------------------------------- tests

#[tokio::test]
async fn fr066_fr067_a_better_tabular_model_ships_after_one_look() {
    let world = World::new(&table(2_500, false));
    let receipt = world.run().await.unwrap();
    assert_eq!(world.looks(), 1);
    assert_eq!(
        *lock(&world.zoo_calls),
        ["fit LightGbm 900", "fit TabPfnV2 900"]
    );
    let (manifest, card) = world.artifact();
    assert_eq!(manifest["model"]["kind"], "tabular");
    assert_eq!(manifest["model"]["model"], "tab_pfn_v2");
    assert_eq!(manifest["comparison"]["accept_candidate"], true);
    for part in [
        "Built with TabPFN",
        "RocAuc",
        "interval",
        "Route: tabular",
        "one-split tree",
        "Physical",
        "## Limitations",
        "between development and Vault: no guarantee without --group",
    ] {
        assert!(card.contains(part), "{part} is missing:\n{card}");
    }
    assert_eq!(receipt.certified.len(), 1);
    assert!(receipt.freeze_hash.is_some());
    let frozen = lock(&world.gate.frozen).clone().unwrap();
    assert_eq!(
        (frozen.bootstrap_resamples, frozen.subgroup_columns),
        (10_000, vec!["site".to_owned()])
    );
    let receipts = lock(&world.runs.receipts);
    assert_eq!(has(&receipts, ReceiptKind::DatasetAudit), 1);
    assert_eq!(has(&receipts, ReceiptKind::Comparison), 1);
}

#[tokio::test]
async fn fr066_noise_ships_the_baseline_and_says_so() {
    let world = World::new(&table(2_500, true));
    let receipt = world.run().await.unwrap();
    assert!(receipt.certified.is_empty());
    assert!(world.looks() <= 1);
    let (manifest, card) = world.artifact();
    assert_ne!(manifest["model"]["kind"], "tabular");
    assert!(card.contains("baseline") && card.contains("No third-party weights"));
    assert_eq!(lock(&world.runs.record).status, RunStatus::Completed);
}

#[tokio::test]
async fn fr067_without_tabpfn_lightgbm_still_runs() {
    let mut world = World::new(&table(2_500, false));
    Arc::get_mut(&mut world.zoo).unwrap().without_tabpfn = true;
    world.run().await.unwrap();
    let (manifest, card) = world.artifact();
    assert_eq!(manifest["model"]["model"], "light_gbm");
    assert!(card.contains("zoo.missing_library") && !card.contains("Built with"));
}

#[tokio::test]
async fn a_model_file_that_does_not_match_its_hash_is_refused() {
    let mut world = World::new(&table(600, false));
    Arc::get_mut(&mut world.zoo).unwrap().wrong_hash = true;
    assert!(matches!(
        world.run().await,
        Err(SwarmError::Trainer(TrainerError::Checkpoint { .. }))
    ));
    assert_eq!(
        (world.looks(), lock(&world.runs.record).status),
        (0, RunStatus::Failed)
    );
}

#[tokio::test]
async fn fr062_a_leak_blocks_with_exit_4_before_any_model() {
    let mut data = table(1_000, false);
    let label = data.columns[3].1.clone();
    data.columns.insert(0, ("cancelled_flag", label));
    let world = World::new(&data);
    let error = world.run().await.unwrap_err();
    assert_eq!(exit_code(&error), 4);
    assert!(error.to_string().contains("cancelled_flag"));
    assert_eq!((world.looks(), lock(&world.zoo_calls).len()), (0, 0));
    assert_eq!(world.runs.bodies(ReceiptKind::DatasetAudit).len(), 1);
}

#[tokio::test]
async fn fr062_audit_only_ends_after_the_audit() {
    let mut world = World::new(&table(1_000, false));
    world.settings.audit_only = true;
    let receipt = world.run().await.unwrap();
    // `11`, H-1: the receipt names the source, not the development rows of it.
    assert_eq!(receipt.dataset_fingerprint, hash("the whole source"));
    assert_eq!((world.looks(), lock(&world.zoo_calls).len()), (0, 0));
    assert!(!world.home.path().join("artifacts").exists());
}

#[tokio::test]
async fn sp06_a_seasonal_series_keeps_the_seasonal_baseline() {
    let rows = 1_200;
    let day = |i: usize| 1_700_000_000_000 + i as i64 * 86_400_000;
    let mut random = Random::new("test.series", &[]);
    let y: Vec<f64> = (0..rows)
        .map(|i| 50.0 + (i % 7) as f64 * 10.0 + random.normal())
        .collect();
    let x: Vec<f64> = (0..rows).map(|_| random.unit() * 4.0).collect();
    let z: Vec<f64> = (0..rows).map(|_| random.normal()).collect();
    let mut world = World::new(&Data {
        columns: vec![
            (
                "day",
                Arc::new(arrow_array::TimestampMillisecondArray::from_iter_values(
                    (0..rows).map(day),
                )),
            ),
            ("x", Arc::new(Float64Array::from(x))),
            ("z", Arc::new(Float64Array::from(z))),
            ("sales", Arc::new(Float64Array::from(y))),
        ],
        target: "sales",
    });
    world.settings.time = Some("day".into());
    world.settings.task = Some(TaskKind::Forecasting);
    world.run().await.unwrap();
    // The worker's models know nothing of the week, so nothing is worth a look at the Vault.
    let (manifest, card) = world.artifact();
    assert_eq!(
        (world.looks(), &manifest["model"]["kind"]),
        (0, &"seasonal".into())
    );
    assert_eq!(manifest["model"]["model"]["season"], 7);
    assert!(
        card.contains("Mase") && card.contains("approximate"),
        "{card}"
    );
}

/// Ten weekly shops, each from day `start(shop)` to day 120, in time order: the test world seals
/// the latest 40% of rows.
fn shops(start: impl Fn(usize) -> usize) -> Data {
    let day = |i: usize| 1_700_000_000_000 + i as i64 * 86_400_000;
    let mut random = Random::new("test.shops", &[]);
    let (mut days, mut names, mut x, mut z, mut y) = (vec![], vec![], vec![], vec![], vec![]);
    for d in 0..120 {
        for shop in (0..10).filter(|shop| d >= start(*shop)) {
            days.push(day(d));
            names.push(format!("shop{shop}"));
            x.push(random.unit() * 4.0);
            z.push(random.normal());
            y.push(50.0 + shop as f64 + (d % 7) as f64 * 10.0 + random.normal());
        }
    }
    Data {
        columns: vec![
            (
                "day",
                Arc::new(arrow_array::TimestampMillisecondArray::from_iter_values(
                    days,
                )),
            ),
            ("shop", Arc::new(arrow_array::StringArray::from(names))),
            ("x", Arc::new(Float64Array::from(x))),
            ("z", Arc::new(Float64Array::from(z))),
            ("sales", Arc::new(Float64Array::from(y))),
        ],
        target: "sales",
    }
}

fn counted(column: &str, rows: u64, distinct: u64, shared: u64) -> VaultOverlap {
    VaultOverlap {
        column: column.to_owned(),
        rows,
        distinct,
        shared,
    }
}

/// `11e`, P2-H1: patients on both sides of a cutoff in time block the run before any model, even
/// when each has a single development row, where the rows alone show nothing.
#[tokio::test]
async fn p2_h1_an_entity_on_both_sides_of_the_vault_blocks_without_a_group() {
    let mut data = table(1_000, false);
    let clinics = StringArray::from_iter_values((0..1_000).map(|r| format!("c{}", r % 40)));
    data.columns.push(("clinic", Arc::new(clinics)));
    let mut world = World::new(&data);
    world.overlap = vec![
        counted("patient_id", 1_000, 800, 200),
        // A type code repeats on both sides and is no entity.
        counted("admission_type_id", 1_000, 3, 3),
        counted("age", 1_000, 60, 60),
    ];
    let error = world.run().await.unwrap_err();
    assert_eq!(exit_code(&error), 4);
    let text = error.to_string();
    assert!(text.contains("patient_id"), "{text}");
    assert!(
        !text.contains("admission_type_id") && !text.contains("(age)"),
        "{text}"
    );
    assert_eq!(world.looks(), 0);
    assert!(lock(&world.zoo_calls).is_empty());

    // The same count beside a declared group is a warning, and the card repeats it.
    world.settings.group = vec!["clinic".to_owned()];
    world.overlap.push(counted("clinic", 1_000, 40, 0));
    world.run().await.unwrap();
    let (_, card) = world.artifact();
    assert!(
        card.contains(
            "Vault: 0 of 40 `clinic` values, counted on both sides; 200 of 800 `patient_id`"
        ),
        "{card}"
    );
}

/// `11e`, P2-H1: "zero shared" is printed only for a declared key that names entities, with a
/// measured count.
#[test]
fn p2_h1_no_zero_overlap_guarantee_without_a_verified_entity_key() {
    let group = ["visit_id".to_owned()];
    let zero = |rows, distinct| [counted("visit_id", rows, distinct, 0)];
    let line = describe_vault_overlap(&group, &zero(900, 300));
    assert_eq!(line, "0 of 300 `visit_id` values, counted on both sides");
    for (group, overlap) in [
        (&[][..], &zero(900, 300)[..]),
        (&group[..], &[][..]),
        (&group[..], &zero(900, 900)[..]),
    ] {
        let line = describe_vault_overlap(group, overlap);
        assert!(line.starts_with("no guarantee"), "{line}");
    }
}

/// P2-M7: with `--group`, every series keeps its own history before Validation, so the seasonal
/// baseline forecasts each shop's week instead of a constant, and the card reports its fallback.
#[tokio::test]
async fn p2_m7_grouped_forecasts_compare_against_each_series_history() {
    let mut world = World::new(&shops(|_| 0));
    world.settings.time = Some("day".into());
    world.settings.group = vec!["shop".into()];
    world.settings.task = Some(TaskKind::Forecasting);
    world.run().await.unwrap();
    let (manifest, card) = world.artifact();
    assert_eq!(manifest["model"]["kind"], "seasonal");
    assert_eq!(manifest["model"]["model"]["season"], 7);
    assert!(
        card.contains("used its fallback, the median of Fit, on 0 of"),
        "{card}"
    );
}

/// P2-M7: when more than a fifth of Validation has no series history, the comparison is refused.
#[tokio::test]
async fn p2_m7_a_baseline_that_is_mostly_a_constant_is_refused() {
    // Half of the shops open after the Fit period, so a third of Validation has no history.
    let mut world = World::new(&shops(|shop| if shop < 5 { 0 } else { 70 }));
    world.settings.time = Some("day".into());
    world.settings.group = vec!["shop".into()];
    world.settings.task = Some(TaskKind::Forecasting);
    let error = world.run().await.unwrap_err();
    assert!(error.to_string().contains("refused above 20%"), "{error}");
}

#[tokio::test]
async fn fr070_few_labels_evolve_the_prompt() {
    let world = World::new(&tickets(500));
    let receipt = world.run().await.unwrap();
    let (manifest, card) = world.artifact();
    assert_eq!(manifest["plan"]["route"], "gepa");
    assert_eq!(manifest["model"]["kind"], "text");
    let system = manifest["model"]["prompts"].to_string();
    assert!(system.contains("Look for the cue."), "{system}");
    assert!(card.contains("Apache-2.0"));
    assert!(receipt.usage_total_tokens > 0);
    assert_eq!((world.looks(), receipt.certified.len()), (1, 1));
    assert!(lock(&world.trainer.calls).is_empty());
}

#[tokio::test]
async fn fr071_fr072_rft_then_grpo_when_it_plateaus() {
    let mut world = World::new(&tickets(1_500));
    world.tiers = vec![ResearchTier::Tier1Rft, ResearchTier::Tier2Grpo];
    let trainer = Arc::get_mut(&mut world.trainer).unwrap();
    // Skill 0.8, then 1.0, then no further gain: a plateau.
    trainer.gain = 0.3;
    let receipt = world.run().await.unwrap();
    let methods: Vec<TrainMethod> = lock(&world.trainer.calls)
        .iter()
        .map(|r| r.method.clone())
        .collect();
    assert_eq!(
        methods[..3],
        [TrainMethod::Rft, TrainMethod::Rft, TrainMethod::Rft]
    );
    let grpo = &lock(&world.trainer.calls)[3];
    assert!(matches!(grpo.method, TrainMethod::Grpo { .. }));
    assert!(
        grpo.init_adapter.is_some(),
        "GRPO starts from the RFT adapter"
    );
    let (manifest, _) = world.artifact();
    assert_eq!(manifest["plan"]["route"], "grpo");
    let adapter = &manifest["model"]["adapter"];
    let path = adapter["path"].as_str().unwrap();
    assert!(world.home.path().join(path).is_file());
    assert_eq!(
        receipt.adapter_hash.unwrap().to_string(),
        adapter["adapter_hash"].as_str().unwrap()
    );
    assert!(lock(&world.skills)[&receipt.adapter_hash.unwrap()] > 0.95);
    assert_eq!(world.looks(), 1);
    // Rejected adapters do not pile up in the server.
    assert!(world.backend.loaded() <= 7, "{}", world.backend.loaded());
}

#[tokio::test]
async fn fr069_a_model_that_does_not_fit_is_exit_5_before_training() {
    let mut world = World::new(&tickets(1_500));
    world.tiers = vec![ResearchTier::Tier1Rft];
    Arc::get_mut(&mut world.trainer).unwrap().peak = u64::MAX;
    let error = world.run().await.unwrap_err();
    assert_eq!(exit_code(&error), 5);
    assert!(lock(&world.trainer.calls).is_empty());
    world.codec = false;
    assert_eq!(exit_code(&world.run().await.unwrap_err()), 5);
}

/// P5-C2a-fix3 #9: the base of an adapter was whatever the model server's descriptor said. It is
/// the hash of the files on this machine, and the server must be bound to it.
#[tokio::test]
async fn fix3_9_training_needs_the_weights_on_this_machine_and_a_server_bound_to_them() {
    let mut world = World::new(&tickets(1_500));
    world.tiers = vec![ResearchTier::Tier1Rft];
    let verified = ContentHash::of_parts("test", &[]);
    for (base, refusal) in [
        (None, "whose weights are not on this machine"),
        (
            Some(ContentHash::of_parts("other", &[])),
            "not bound to the weights on this machine",
        ),
    ] {
        world.base = base;
        let error = world.run().await.unwrap_err();
        assert_eq!(exit_code(&error), 5, "{error}");
        assert!(error.to_string().contains(refusal), "{error}");
        assert!(lock(&world.trainer.calls).is_empty());
    }
    world.base = Some(verified);
    world.run().await.unwrap();
    let calls = lock(&world.trainer.calls);
    assert!(!calls.is_empty());
    assert!(calls.iter().all(|r| r.base_weights_hash == verified));
}

#[tokio::test]
async fn budgets_and_cancellation_stop_the_run() {
    let mut world = World::new(&tickets(500));
    world.settings.budget.max_tokens = Some(100);
    let error = world.run().await.unwrap_err();
    assert!(matches!(
        error,
        SwarmError::Store(StoreError::BudgetExhausted {
            resource: BudgetResource::Tokens
        })
    ));
    let world = World::new(&table(600, false));
    let cancel = CancellationToken::new();
    cancel.cancel();
    let result = crate::specialize(
        world.settings.clone(),
        world.deps(),
        world.gate.clone(),
        cancel,
    )
    .await;
    assert!(matches!(result, Err(SwarmError::Cancelled)));
    assert_eq!(
        (world.looks(), lock(&world.runs.record).status),
        (0, RunStatus::Paused)
    );
}

/// The same input gives the same artifact, bit for bit.
#[tokio::test]
async fn nfr_the_run_is_deterministic() {
    let mut names = vec![];
    for _ in 0..2 {
        let world = World::new(&table(1_000, false));
        let receipt = world.run().await.unwrap();
        names.push((receipt.certified, receipt.split_hash));
    }
    assert_eq!(names[0], names[1]);
}

#[test]
fn a_binary_score_is_about_the_positive_class() {
    let p = |label: &str, score| Prediction {
        label: Some(label.into()),
        score,
        point: None,
    };
    assert!((probability(&p("no", Some(0.2)), "no", Some("yes")) - 0.8).abs() < 1e-12);
    assert!((probability(&p("no", Some(0.2)), "yes", Some("yes")) - 0.2).abs() < 1e-12);
    assert!((probability(&p("a", Some(0.7)), "a", None) - 0.7).abs() < 1e-12);
    assert_eq!(probability(&p("a", Some(0.7)), "b", None), 0.0);
    assert_eq!(probability(&p("a", None), "a", None), 1.0);
}
