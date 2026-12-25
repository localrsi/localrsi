//! `localrsi specialize`, stages S0 to S8 (`05` section 11).
//!
//! Fit rows train, Validation rows choose, Calibration rows set the interval, and the Vault is
//! asked once, through [`VaultGate`], whether the choice beats the baseline.

use std::{
    collections::{BTreeMap, HashMap},
    fmt::Write as _,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use localrsi_types::{
    columns::prediction_schema,
    data::{QueryLimits, SqlRequest, TableRef, VaultSplitReport},
    error::{BudgetResource, DataError, SidecarError, StoreError, SwarmError, TrainerError},
    hardware::HardwareProfile,
    id::{ContentHash, TrainingJobId},
    inference::{InferenceBackend, LoraAdapterRef},
    redact::{Redacted, Redactor},
    schema,
    sidecar::{SidecarKind, SidecarReply, SidecarRequest, SidecarSpec, TabularModel},
    specialize::{
        AuditSeverity, GrpoSpec, LoraSpec, SpecializeConfig, SpecializePlan, SpecializeRoute,
        TaskKind, TrainHyper, TrainMethod, TrainRequest,
    },
    store::ReceiptKind,
    swarm::{RunPhase, RunReceipt},
    verify::{FrozenComparison, PairedComparison, VaultGate},
};
use serde::Serialize;
use tokio_util::sync::CancellationToken;

use crate::{
    SpecializeDeps,
    adapter::{AdapterStore, blocking, is_plain, write_atomic},
    audit::{Audited, VaultOverlap, add_vault_overlap, describe_vault_overlap, run as audit},
    conformal::{Calibration, Scored, calibrate},
    env::{ChatCodec, default_policy},
    frame::Frame,
    gepa::{DEFAULT_ROLLOUTS, PromptModule, Search, evolve},
    math::{Random, config, finite, insufficient, mean, unit},
    metric::{Prediction, Truth, evaluate, higher_is_better, mase_scale},
    online::Online,
    predict::{Constant, Model, Seasonal, Served, Stump, Tabular, Worker, select},
    preflight::check_measured,
    promote::{Pairing, interval},
    receipt::{Closing, Ledger, corrupt},
    route::{self, RftEvidence, TABPFN_FEATURES, TABPFN_ROWS, escalate},
    split::{CalibrationRows, Scope},
    text::{
        Examples, LabelExam, LabelJudge, LabelPlayer, Labels, Meter, TextModel, text_prompts,
        training_rows,
    },
    tier1::Passes,
};

const RESAMPLES: u32 = 10_000;
const RFT_EPOCHS: u64 = 3;
const GRPO_STEPS: u64 = 200;
/// Validation rows that also pick a prompt or an adapter while training. The final choice uses all.
const EXAM_ROWS: usize = 200;
const READ_BYTES: u64 = 4 << 30;
const READ_MS: u64 = 600_000;

/// Parts of a run that the frozen contracts do not carry (see [`SpecializeDeps::context`]).
pub struct SpecializeContext {
    pub redactor: Arc<dyn Redactor>,
    /// The tokenizer of the model server. Needed for training only, which refuses without it.
    pub codec: Option<Arc<dyn ChatCodec>>,
    /// The hash of the base weights on this machine, from their files, the one that the trainer
    /// names (`11e`, M-4). Needed for training only. No server or catalog can supply it, and the
    /// backend must be bound to it (P5-C2a-fix3 #9).
    pub base_weights: Option<ContentHash>,
    pub hardware: HardwareProfile,
    /// The whole source as it was opened, the Vault included. The run and its receipt name it
    /// (`11`, H-1); the audit sees and hashes only development rows.
    pub dataset_fingerprint: ContentHash,
    /// How the data plane sealed the Vault.
    pub split: VaultSplitReport,
    /// Values of each column that could name an entity with rows in development and in the
    /// Vault, counted by the data plane where both sides are visible (`11b` and `11e`, P2-H1).
    /// It refuses any for `--group`; the audit judges the other columns.
    pub vault_overlap: Vec<VaultOverlap>,
    pub project_dir: PathBuf,
    /// The run's directory inside the project, where workers write.
    pub run_dir: PathBuf,
}

/// The stored form of a model: enough to load it again.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Artifact {
    Constant {
        model: Constant,
    },
    Stump {
        model: Stump,
    },
    Seasonal {
        model: Seasonal,
    },
    Tabular {
        model: TabularModel,
        artifact: ContentHash,
        file: String,
    },
    Text {
        base_model: String,
        prompts: crate::env::Prompts,
        labels: Labels,
        adapter: Option<LoraAdapterRef>,
    },
}

/// A model with its Validation score, oriented so that higher is better.
#[derive(Clone)]
struct Contender {
    name: String,
    model: Arc<dyn Model>,
    artifact: Artifact,
    score: f64,
}

struct Pipeline<'a> {
    settings: &'a SpecializeConfig,
    deps: &'a SpecializeDeps,
    ledger: &'a Ledger,
    cancel: &'a CancellationToken,
    meter: Arc<Meter>,
    data: Audited,
    table: TableRef,
    /// Columns that any model may read: features, then group and time.
    inputs: Vec<String>,
    scale: Option<f64>,
    store: AdapterStore,
    /// What a reader of the card should know, in order.
    notes: Vec<String>,
    /// Every configuration that was scored on Validation (SP-09).
    tried: Vec<(String, f64)>,
}

pub(crate) async fn run(
    settings: SpecializeConfig,
    deps: SpecializeDeps,
    gate: Arc<dyn VaultGate>,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    let ledger = Ledger {
        runs: deps.runs.clone(),
        lease: deps.lease.clone(),
    };
    let work = stages(&settings, &deps, &ledger, &*gate, &cancel);
    let result = match settings.budget.max_wall_ms {
        Some(limit) => tokio::time::timeout(Duration::from_millis(limit), work)
            .await
            .unwrap_or_else(|_| {
                Err(StoreError::BudgetExhausted {
                    resource: BudgetResource::WallClock,
                }
                .into())
            }),
        None => work.await,
    };
    if let Err(error) = &result {
        ledger.abandon(error).await;
    }
    result
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// S0. The one visible table, in an order that depends on its content only.
async fn read(
    settings: &SpecializeConfig,
    deps: &SpecializeDeps,
) -> Result<(TableRef, Frame), SwarmError> {
    let [table] = deps.discovery.schema().tables.as_slice() else {
        return Err(config("specialize reads one table; name a single file"));
    };
    if !table.columns.iter().any(|c| c.name == settings.target) {
        return Err(config(format!(
            "the data has no column `{}`",
            settings.target
        )));
    }
    let columns: Vec<String> = table.columns.iter().map(|c| quoted(&c.name)).collect();
    let columns = columns.join(", ");
    let name = match &table.table.schema {
        Some(schema) => format!("{}.{}", quoted(schema), quoted(&table.table.name)),
        None => quoted(&table.table.name),
    };
    let sql = format!("SELECT {columns} FROM {name} ORDER BY {columns}");
    let request = SqlRequest {
        sql: Redacted::text(&*deps.context.redactor, &sql),
        limits: QueryLimits {
            max_rows: u32::try_from(table.discovery_rows.saturating_add(1)).unwrap_or(u32::MAX),
            max_result_bytes: READ_BYTES,
            timeout_ms: READ_MS,
        },
    };
    let result = deps.discovery.query(&request).await?;
    if result.receipt.truncated {
        return Err(DataError::ResultTooLarge {
            limit_bytes: READ_BYTES,
        }
        .into());
    }
    let frame = blocking(move || Frame::read(&result.batches)).await?;
    Ok((table.table.clone(), frame))
}

async fn stages(
    settings: &SpecializeConfig,
    deps: &SpecializeDeps,
    ledger: &Ledger,
    gate: &dyn VaultGate,
    cancel: &CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    let (table, frame) = read(settings, deps).await?;
    let (copy, vault_rows) = (settings.clone(), deps.context.split.vault_rows);
    let mut data = blocking(move || audit(frame, &copy, Scope::Development { vault_rows })).await?;
    add_vault_overlap(
        &mut data.report,
        &settings.group,
        &deps.context.vault_overlap,
    );
    let split = ContentHash::of_parts(
        "localrsi.specialize_split.v1",
        &[&deps.context.split.split_hash.0, &data.split.hash.0],
    );
    ledger.seal(deps.context.dataset_fingerprint, split).await?;
    ledger.enter(RunPhase::Profile).await?;
    ledger
        .put(
            ReceiptKind::DatasetAudit,
            schema::DATASET_AUDIT,
            &data.report,
        )
        .await?;
    if data.report.is_blocked() {
        let columns: Vec<String> = data
            .report
            .issues
            .iter()
            .filter(|i| i.severity == AuditSeverity::Blocker)
            .map(|i| format!("{:?} ({})", i.kind, i.columns.join(", ")))
            .collect();
        let reason = format!("the audit found blockers: {}", columns.join("; "));
        return Err(DataError::Split { reason }.into());
    }
    let closing = Closing::default();
    if settings.audit_only {
        return ledger.close(closing, deps.context.hardware.clone()).await;
    }

    let mut inputs = data.features.clone();
    inputs.extend(settings.group.iter().chain(&settings.time).cloned());
    let mut pipeline = Pipeline {
        settings,
        deps,
        ledger,
        cancel,
        meter: Arc::new(Meter::new(&settings.budget)),
        table,
        inputs,
        scale: None,
        store: AdapterStore::new(deps.context.project_dir.clone()),
        notes: vec![],
        tried: vec![],
        data,
    };
    let split = &pipeline.data.split;
    if split.straddling + split.purged > 0 {
        pipeline.notes.push(format!(
            "The development split in time left out {} rows whose copies lie on both sides of a \
             boundary and {} rows that end within one step of the next block.",
            split.straddling, split.purged
        ));
    }
    pipeline.scale = pipeline.mase()?;
    pipeline.finish(gate).await
}

impl Pipeline<'_> {
    fn task(&self) -> TaskKind {
        self.data.report.task
    }

    /// The mean step of the Fit series, for MASE.
    fn mase(&self) -> Result<Option<f64>, SwarmError> {
        let Some(times) = self
            .data
            .times
            .as_ref()
            .filter(|_| self.task() == TaskKind::Forecasting)
        else {
            return Ok(None);
        };
        let mut series: BTreeMap<Option<u32>, Vec<(f64, f64)>> = BTreeMap::new();
        for row in self.data.split.fit().rows() {
            if let (Some(at), Some(Truth::Number(y))) = (times[*row], &self.data.truth[*row]) {
                let group = self.data.groups.as_ref().and_then(|g| g[*row]);
                series.entry(group).or_default().push((at, *y));
            }
        }
        let scales: Vec<f64> = series
            .into_values()
            .filter_map(|mut s| {
                s.sort_by(|a, b| a.0.total_cmp(&b.0));
                mase_scale(&s.into_iter().map(|p| p.1).collect::<Vec<_>>(), 1)
            })
            .collect();
        // A series that never moves has no scale. Any constant keeps the order of the models.
        Ok(Some(mean(&scales).unwrap_or(1.0)))
    }

    fn examples(&self, rows: &[usize]) -> Examples {
        Examples {
            frame: self.data.frame.take(rows),
            truth: rows
                .iter()
                .filter_map(|r| self.data.truth[*r].clone())
                .collect(),
        }
    }

    fn measure(&self, truth: &[Truth], answers: &[Prediction]) -> Result<f64, SwarmError> {
        let metric = self.data.report.primary_metric;
        let score = evaluate(metric, truth, answers, self.data.positive(), self.scale)?;
        Ok(if higher_is_better(metric) {
            score
        } else {
            -score
        })
    }

    async fn contend(
        &mut self,
        name: impl Into<String>,
        model: Arc<dyn Model>,
        artifact: Artifact,
    ) -> Result<Contender, SwarmError> {
        let exam = self.examples(self.data.split.validation().rows());
        let score = self.measure(&exam.truth, &model.answer(&exam.frame).await?)?;
        let name = name.into();
        tracing::info!(model = name, score, "validation");
        self.tried.push((name.clone(), score));
        Ok(Contender {
            name,
            model,
            artifact,
            score,
        })
    }

    // -------------------------------------------------------------- S3

    /// The rules that a model has to beat (SP-06), best first.
    async fn rules(&mut self) -> Result<Contender, SwarmError> {
        let fit = self.examples(self.data.split.fit().rows());
        let constant = Constant::fit(&fit.truth, self.data.positive())?;
        let mut best = self
            .contend(
                "constant",
                Arc::new(constant.clone()),
                Artifact::Constant { model: constant },
            )
            .await?;
        if let (TaskKind::Forecasting, Some(time)) = (self.task(), &self.settings.time) {
            let values: Vec<f64> = fit
                .truth
                .iter()
                .filter_map(|t| {
                    if let Truth::Number(v) = t {
                        Some(*v)
                    } else {
                        None
                    }
                })
                .collect();
            let rows = self.data.split.fit();
            let model = Seasonal::fit(
                &self.data.frame,
                time,
                &self.settings.group,
                rows.rows(),
                &values,
            )?;
            // A series without history gets the median: above a fifth of Validation, the
            // comparison would be against a constant, and it is refused (`11b`, P2-M7).
            let exam = self.examples(self.data.split.validation().rows());
            let fell = model.fallback_rows(&exam.frame)?;
            let total = exam.frame.rows.max(1);
            if fell * 5 > total {
                return Err(SwarmError::Config {
                    reason: format!(
                        "the seasonal baseline has no history for {fell} of {total} Validation \
                         rows and would answer them with a constant; the comparison is refused \
                         above 20%. Give every series rows before the Validation period"
                    ),
                });
            }
            self.notes.push(format!(
                "The seasonal baseline used its fallback, the median of Fit, on {fell} of {total} \
                 Validation rows ({:.1}%; refused above 20%).",
                100.0 * fell as f64 / total as f64
            ));
            let next = self
                .contend(
                    "seasonal naive",
                    Arc::new(model.clone()),
                    Artifact::Seasonal { model },
                )
                .await?;
            best = better(best, next);
        }
        if !matches!(self.task(), TaskKind::Extraction | TaskKind::Generation) {
            let features = select(
                &fit.frame,
                &self.data.features,
                &(0..fit.len()).collect::<Vec<_>>(),
            )?;
            let (truth, positive) = (fit.truth, self.data.positive().map(str::to_owned));
            let stump =
                blocking(move || Stump::fit(&features, &truth, positive.as_deref())).await?;
            if let Some(model) = stump {
                let next = self
                    .contend(
                        "one-split tree",
                        Arc::new(model.clone()),
                        Artifact::Stump { model },
                    )
                    .await?;
                best = better(best, next);
            }
        }
        Ok(best)
    }

    fn labels(&self) -> Labels {
        Labels {
            task: self.task(),
            classes: self.data.classes.clone(),
            positive: self.data.positive().map(str::to_owned),
        }
    }

    fn text_model(&self, backend: &Arc<dyn InferenceBackend>) -> TextModel {
        TextModel {
            backend: backend.clone(),
            redactor: self.deps.context.redactor.clone(),
            meter: self.meter.clone(),
            columns: self.data.features.clone(),
            labels: self.labels(),
            prompts: text_prompts(),
            adapter: None,
        }
    }

    async fn contend_text(
        &mut self,
        name: &str,
        model: &TextModel,
    ) -> Result<Contender, SwarmError> {
        let artifact = Artifact::Text {
            base_model: model.backend.descriptor().id.clone(),
            prompts: model.prompts.clone(),
            labels: model.labels.clone(),
            adapter: model.adapter.clone(),
        };
        self.contend(name, Arc::new(model.clone()), artifact).await
    }

    // -------------------------------------------------------------- S5, tabular

    async fn tabular(&mut self) -> Result<Vec<Contender>, SwarmError> {
        let mut features = self.data.features.clone();
        if self.task() == TaskKind::Forecasting {
            // The worker turns the time into calendar features and lags.
            features = self.inputs.clone();
        }
        if features
            .iter()
            .any(|f| f == "label" && *f != self.settings.target)
        {
            return Err(config(
                "a feature is called `label`, which the tabular worker reserves; rename it",
            ));
        }
        let fit = self.data.split.fit();
        let mut frame = select(&self.data.frame, &features, fit.rows())?;
        let mut target = self.data.frame.column(&self.settings.target)?.clone();
        target.name = "label".to_owned();
        let mut target = Frame {
            rows: self.data.frame.rows,
            columns: vec![target],
        }
        .take(fit.rows());
        if !self.data.classes.is_empty() {
            // Class names as the audit reads them, so that answers compare equal.
            let names = fit.rows().iter().map(|r| match &self.data.truth[*r] {
                Some(Truth::Label(name)) => Some(name.clone()),
                _ => None,
            });
            for column in &mut target.columns {
                column.cells = crate::frame::Cells::Texts(names.clone().collect());
                column.kind = crate::frame::Kind::Text;
            }
        }
        frame.columns.append(&mut target.columns);
        // `FitTabular` has no field for these, so they travel in the Arrow schema.
        let mut about = HashMap::new();
        if let Some(positive) = self.data.positive() {
            about.insert("localrsi.positive_class".to_owned(), positive.to_owned());
        }
        if let (TaskKind::Forecasting, Some(time)) = (self.task(), &self.settings.time) {
            about.insert("localrsi.time".to_owned(), time.clone());
            let groups = serde_json::to_string(&self.settings.group)
                .map_err(|e| config(format!("group columns: {e}")))?;
            about.insert("localrsi.groups".to_owned(), groups);
        }
        let batches = (0..frame.rows)
            .collect::<Vec<_>>()
            .chunks(10_000)
            .map(|rows| {
                frame
                    .take(rows)
                    .to_batch()
                    .and_then(|b| annotate(b, &about))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let worker = Arc::new(Worker::new(
            self.deps.sidecars.clone(),
            SidecarSpec {
                kind: SidecarKind::MlZoo,
                memory_limit_bytes: self.deps.tiers.training_budget_bytes,
                startup_timeout_ms: 60_000,
                shutdown_grace_ms: 5_000,
                seed: self.settings.seed,
            },
        ));
        let mut models = vec![("LightGBM", TabularModel::LightGbm)];
        let small = fit.rows().len() <= TABPFN_ROWS && features.len() <= TABPFN_FEATURES;
        if small && self.data.classes.len() <= 10 {
            models.push(("TabPFN v2", TabularModel::TabPfnV2));
        }
        let mut out = vec![];
        for (name, model) in models {
            let request = SidecarRequest::FitTabular {
                task: self.task(),
                metric: self.data.report.primary_metric,
                model,
                seed: self.settings.seed,
            };
            let replies = match worker.call(request, batches.clone()).await {
                Ok((replies, _)) => replies,
                // TabPFN is optional: its package or weights may be missing.
                Err(SidecarError::Remote(report)) if model == TabularModel::TabPfnV2 => {
                    tracing::warn!(code = report.code, "TabPFN v2 was not fitted");
                    self.notes
                        .push(format!("TabPFN v2 was not fitted ({}).", report.code));
                    continue;
                }
                Err(error) => return Err(SwarmError::Trainer(error.into())),
            };
            let Some((artifact, path)) = replies.into_iter().find_map(|r| match r {
                SidecarReply::Fitted { artifact, path } => Some((artifact, path)),
                _ => None,
            }) else {
                let reason = "the worker fitted a model and did not name it".to_owned();
                return Err(SwarmError::Trainer(
                    SidecarError::Protocol { reason }.into(),
                ));
            };
            let source = self.deps.context.run_dir.clone();
            let file = path.clone();
            blocking(move || tabular_file(&source, &file, artifact).map(|_| ())).await?;
            let served = Tabular {
                features: features.clone(),
                artifact,
                worker: worker.clone(),
            };
            let artifact = Artifact::Tabular {
                model,
                artifact,
                file: path,
            };
            out.push(self.contend(name, Arc::new(served), artifact).await?);
        }
        Ok(out)
    }

    // -------------------------------------------------------------- S5, text

    /// Prompt search. Both halves of its tasks come from Fit, so Validation stays unseen.
    async fn gepa(&mut self, model: &TextModel) -> Result<TextModel, SwarmError> {
        let mut rows = self.data.split.fit().rows().to_vec();
        Random::new(
            "localrsi.gepa_rows.v1",
            &[&self.settings.seed.to_le_bytes()],
        )
        .shuffle(&mut rows);
        rows.truncate(300);
        let examples = self.examples(&rows);
        let selection = (examples.len() / 2).clamp(1, 60);
        let (pareto, feedback): (Vec<usize>, Vec<usize>) = (
            (0..selection).collect(),
            (selection..examples.len()).collect(),
        );
        let judge = LabelJudge {
            model,
            examples: &examples,
        };
        let search = Search {
            seed_prompts: model.prompts.clone(),
            modules: &[PromptModule::System, PromptModule::ClaimFormat],
            feedback: &feedback,
            pareto: &pareto,
            max_rollouts: DEFAULT_ROLLOUTS.max(selection as u32 * 10),
            seed: self.settings.seed,
        };
        let mut evolved = evolve(&judge, &search, self.cancel).await?;
        let best = evolved.candidates.swap_remove(evolved.best);
        Ok(TextModel {
            prompts: best.prompts,
            ..model.clone()
        })
    }

    fn request(
        &self,
        backend: &dyn InferenceBackend,
        method: TrainMethod,
        parent: Option<LoraAdapterRef>,
    ) -> Result<TrainRequest, SwarmError> {
        let descriptor = backend.descriptor();
        // P5-C2a-fix3 #9: the base is what the files on this machine hash to, never what a model
        // server says, and the server is bound to it, so that its adapters are judged on it.
        let unsupported = |capability: &str| TrainerError::Unsupported {
            capability: capability.to_owned(),
        };
        let base_weights_hash =
            self.deps.context.base_weights.ok_or_else(|| {
                unsupported("training a model whose weights are not on this machine")
            })?;
        if descriptor.weights_hash != Some(base_weights_hash) {
            return Err(unsupported(
                "training through a model server that is not bound to the weights on this machine",
            )
            .into());
        }
        let online = matches!(method, TrainMethod::Grpo { .. });
        Ok(TrainRequest {
            schema_version: schema::TRAIN_REQUEST,
            job_id: TrainingJobId::derive(&[
                &self.ledger.lease.run_id.0,
                if online { b"grpo" } else { b"rft" },
            ]),
            method,
            base_model: descriptor.id.clone(),
            base_weights_hash,
            init_adapter: parent,
            lora: LoraSpec {
                rank: 16,
                alpha: finite(16.0)?,
                target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
                    .map(str::to_owned)
                    .to_vec(),
            },
            hyper: TrainHyper {
                learning_rate: finite(if online { 5e-6 } else { 1e-4 })?,
                batch_size: 4,
                gradient_accumulation: if online { 8 } else { 2 },
                max_sequence_tokens: descriptor.context_tokens.min(4_096),
                max_steps: if online { GRPO_STEPS } else { 0 },
                checkpoint_every_ms: 600_000,
            },
            dataset_hash: None,
            seed: self.settings.seed,
            memory_limit_bytes: self.deps.tiers.training_budget_bytes,
            max_spend: None,
        })
    }

    /// FR-069: the measured step decides, before the first real one.
    async fn preflight(&self, request: &TrainRequest) -> Result<(), SwarmError> {
        if !self.deps.trainer.supports(&request.method) {
            let capability = format!("{:?}", crate::tier_of(&request.method));
            return Err(TrainerError::Unsupported { capability }.into());
        }
        let measured = self.deps.trainer.preflight(request).await?;
        Ok(check_measured(request, &measured)?)
    }

    fn exam_rows(&self) -> Examples {
        let mut rows = self.data.split.validation().rows().to_vec();
        Random::new(
            "localrsi.exam_rows.v1",
            &[&self.settings.seed.to_le_bytes()],
        )
        .shuffle(&mut rows);
        rows.truncate(EXAM_ROWS);
        rows.sort_unstable();
        self.examples(&rows)
    }

    /// Fine-tuning on the labels, one pass after another while Validation improves.
    async fn rft(
        &mut self,
        model: &TextModel,
        codec: &dyn ChatCodec,
    ) -> Result<Option<(TextModel, bool)>, SwarmError> {
        let mut request = self.request(&*model.backend, TrainMethod::Rft, None)?;
        let examples = self.examples(self.data.split.fit().rows());
        let limit = request.hyper.max_sequence_tokens as usize;
        let rows = training_rows(model, codec, &examples, limit).await?;
        if rows.len() < examples.len() {
            let skipped = examples.len() - rows.len();
            self.notes.push(format!(
                "{skipped} training examples were longer than {limit} tokens and were left out."
            ));
        }
        if rows.len() < 8 {
            return Err(insufficient(
                "fine-tuning: examples that fit the context",
                8,
                rows.len() as u64,
            ));
        }
        // The preflight needs a schedule. The real one follows from the rows.
        request.hyper.max_steps = 1;
        self.preflight(&request).await?;
        let validation = self.exam_rows();
        let exam = LabelExam {
            model,
            parent: None,
            validation: &validation,
            metric: self.data.report.primary_metric,
        };
        let passes = Passes {
            trainer: &*self.deps.trainer,
            ledger: self.ledger,
            store: &self.store,
            request,
            passes: RFT_EPOCHS,
        };
        let trained = passes.run(&rows, &exam, self.cancel).await?;
        Ok(trained.best.map(|adapter| {
            (
                TextModel {
                    adapter: Some(adapter),
                    ..model.clone()
                },
                trained.plateaued,
            )
        }))
    }

    /// GRPO from an RFT adapter, rewarded by the labels of Fit rows.
    async fn grpo(
        &mut self,
        model: &TextModel,
        codec: &dyn ChatCodec,
    ) -> Result<Option<TextModel>, SwarmError> {
        let grpo = GrpoSpec {
            group_size: 8,
            clip_ratio: finite(0.2)?,
            kl_target: finite(0.01)?,
            kl_beta: finite(0.02)?,
            token_budget: 1_024,
            temperature: finite(0.9)?,
            // All labels are known truth.
            synthetic_share: unit(1.0)?,
            reward: default_policy()?,
        };
        let request = self.request(
            &*model.backend,
            TrainMethod::Grpo { grpo },
            model.adapter.clone(),
        )?;
        self.preflight(&request).await?;
        let (fit, validation) = (
            self.examples(self.data.split.fit().rows()),
            self.exam_rows(),
        );
        let pool = crate::local_rollouts(model.backend.clone());
        let player = LabelPlayer {
            model,
            codec,
            pool: pool.clone(),
            fit: &fit,
            validation: &validation,
            job: request.job_id,
            groups: 4,
            group_size: grpo.group_size as usize,
            temperature: grpo.temperature,
        };
        let online = Online {
            trainer: self.deps.trainer.clone(),
            pool,
            player: &player,
            store: self.store.clone(),
            ledger: self.ledger.clone(),
            request,
            grpo,
            self_play: None,
            run_dir: self.deps.context.run_dir.clone(),
            cancel: self.cancel.clone(),
        };
        let state = online.run().await?;
        let best = state
            .learners
            .into_values()
            .next()
            .and_then(|l| l.best?.adapter);
        Ok(best.map(|adapter| TextModel {
            adapter: Some(adapter),
            ..model.clone()
        }))
    }

    /// Row 5 of the routing table: did RFT beat its base on Validation beyond doubt?
    async fn certified(&self, base: &Contender, tuned: &Contender) -> Result<bool, SwarmError> {
        let rows = self.data.split.validation();
        let exam = self.examples(rows.rows());
        let (ours, theirs) = (
            tuned.model.answer(&exam.frame).await?,
            base.model.answer(&exam.frame).await?,
        );
        let labels = self.labels();
        let pairs: Vec<Pairing> = rows
            .rows()
            .iter()
            .zip(&exam.truth)
            .zip(ours.iter().zip(&theirs))
            .map(|((row, truth), (a, b))| {
                // Entities are the units of the bootstrap.
                let unit = self
                    .data
                    .groups
                    .as_ref()
                    .and_then(|g| g[*row])
                    .map_or(*row as u64, u64::from);
                Pairing {
                    database: ContentHash::of_parts("localrsi.unit.v1", &[&unit.to_le_bytes()]),
                    candidate: labels.credit(truth, a),
                    active: labels.credit(truth, b),
                }
            })
            .collect();
        let seed = self.settings.seed;
        blocking(move || Ok(interval(&pairs, seed, 2_000).is_some_and(|i| i.1 > 0.0))).await
    }

    async fn text(
        &mut self,
        plan: &mut SpecializePlan,
        backend: &Arc<dyn InferenceBackend>,
        untuned: &Contender,
    ) -> Result<Vec<Contender>, SwarmError> {
        let base = self.text_model(backend);
        if plan.route == SpecializeRoute::Gepa {
            let model = self.gepa(&base).await?;
            return Ok(vec![self.contend_text("evolved prompt", &model).await?]);
        }
        let codec = self
            .deps
            .context
            .codec
            .clone()
            .ok_or_else(|| TrainerError::Unsupported {
                capability: "training without the tokenizer of the base model".to_owned(),
            })?;
        let forced = plan.route == SpecializeRoute::Grpo;
        let Some((model, plateaued)) = self.rft(&base, &*codec).await? else {
            self.notes
                .push("Fine-tuning brought no gain on Validation.".to_owned());
            return Ok(vec![]);
        };
        let tuned = self.contend_text("RFT adapter", &model).await?;
        let evidence = RftEvidence {
            certified: self.certified(untuned, &tuned).await?,
            plateaued,
        };
        let next = escalate(plan, self.task(), evidence, &self.deps.tiers);
        let mut out = vec![tuned];
        if forced || next.is_some() {
            if let Some(next) = next {
                *plan = next;
            }
            if let Some(model) = self.grpo(&model, &*codec).await? {
                out.push(self.contend_text("GRPO adapter", &model).await?);
            }
        }
        Ok(out)
    }

    // -------------------------------------------------------------- S6

    /// Conformal scores of a finished model on Calibration rows. No other rows get in.
    async fn calibration(&mut self, chosen: &Contender) -> Result<Option<Calibration>, SwarmError> {
        let rows: CalibrationRows = self.data.split.calibration();
        if matches!(self.task(), TaskKind::Extraction | TaskKind::Generation) {
            return Ok(None);
        }
        let exam = self.examples(rows.rows());
        let answers = chosen.model.answer(&exam.frame).await?;
        let scores: Vec<f64> = exam
            .truth
            .iter()
            .zip(&answers)
            .map(|(truth, p)| match truth {
                Truth::Number(y) => p.point.map_or(f64::MAX, |f| (y - f).abs()),
                Truth::Label(y) => 1.0 - probability(p, y, self.data.positive()),
            })
            .collect();
        let scored = Scored {
            rows: &rows,
            scores: &scores,
        };
        let series = self.task() == TaskKind::Forecasting;
        // Entities of a series are not a sample: the block is one stretch of time (CP-07).
        let entities = self.data.groups.as_deref().filter(|_| !series);
        match calibrate(&scored, entities, None, series, self.settings.seed) {
            Ok(calibration) => Ok(Some(calibration)),
            Err(SwarmError::Verify(error)) => {
                self.notes.push(format!("No interval is given: {error}."));
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    // -------------------------------------------------------------- S3 to S8

    async fn finish(mut self, gate: &dyn VaultGate) -> Result<RunReceipt, SwarmError> {
        let mut plan = route::choose(&self.data.report, self.settings, &self.deps.tiers)?;
        tracing::info!(route = ?plan.route, reason = plan.route_reason, "route");
        let mut baseline = self.rules().await?;
        let mut candidates = vec![];
        self.ledger.enter(RunPhase::Scout).await?;
        let mut served = None;
        if plan.route == SpecializeRoute::Tabular {
            candidates = self.tabular().await?;
        } else {
            let backend = self.deps.backend.clone().ok_or_else(|| {
                config("this route needs a language model; pass --model or start a local server")
            })?;
            let model = self.text_model(&backend);
            let untuned = self.contend_text("untuned model", &model).await?;
            baseline = better(baseline, untuned.clone());
            if plan.route != SpecializeRoute::Gepa {
                plan.training = Some(self.request(&*backend, TrainMethod::Rft, None)?);
            }
            candidates.extend(self.text(&mut plan, &backend, &untuned).await?);
            served = Some(backend.descriptor().clone());
        }
        if self.cancel.is_cancelled() {
            return Err(SwarmError::Cancelled);
        }

        self.ledger.enter(RunPhase::Challenge).await?;
        let best = candidates.into_iter().reduce(better);
        let candidate = match best {
            Some(candidate) if candidate.score > baseline.score => Some(candidate),
            Some(candidate) => {
                self.notes.push(format!(
                    "`{}` did not beat the baseline `{}` on Validation, so the Vault was not opened.",
                    candidate.name, baseline.name
                ));
                None
            }
            None => None,
        };
        // SP-11: whatever ships carries its own calibration.
        let baseline_calibration = self.calibration(&baseline).await?;
        let (mut comparison, mut freeze_hash) = (None, None);
        let mut shipped = (baseline.clone(), baseline_calibration.clone());
        if let Some(candidate) = candidate {
            let calibration = self.calibration(&candidate).await?;
            let ours = Served {
                model: candidate.model.clone(),
                calibration: calibration.clone(),
            };
            let theirs = Served {
                model: baseline.model.clone(),
                calibration: baseline_calibration,
            };
            let frozen = self.freeze(&ours, &theirs)?;
            let hash = ContentHash::of_json("localrsi.comparison.v1", &frozen).map_err(corrupt)?;
            self.ledger.enter(RunPhase::Gate).await?;
            // The only use of the Vault. Its answer changes nothing but what ships.
            let result = gate.compare(&frozen, &ours, &theirs).await?;
            if result.freeze_hash != hash
                || result.accept_candidate != (result.improvement.ci_low.get() > 0.0)
            {
                return Err(config(
                    "the Vault Gate answered another question than the one that was frozen",
                ));
            }
            self.ledger
                .put(ReceiptKind::Comparison, schema::PAIRED_COMPARISON, &result)
                .await?;
            if result.accept_candidate {
                shipped = (candidate, calibration);
            } else {
                self.notes.push(format!(
                    "`{}` was not certainly better than `{}` on the Vault. The baseline ships.",
                    candidate.name, shipped.0.name
                ));
            }
            freeze_hash = Some(hash);
            comparison = Some(result);
        }
        self.ship(&plan, shipped, comparison, freeze_hash, served)
            .await
    }

    fn freeze(
        &self,
        candidate: &Served,
        baseline: &Served,
    ) -> Result<FrozenComparison, SwarmError> {
        use localrsi_types::verify::Predictor as _;
        let subgroup_columns = self
            .data
            .features
            .iter()
            .filter(|name| {
                self.data.frame.column(name).is_ok_and(|c| {
                    let levels = c.codes().1;
                    c.is_text()
                        && !self.data.text_columns.contains(name)
                        && (2..=50).contains(&levels)
                })
            })
            .cloned()
            .collect();
        Ok(FrozenComparison {
            run_id: self.ledger.lease.run_id,
            split_hash: self.deps.context.split.split_hash,
            vault_fingerprint: self.deps.context.split.vault_fingerprint,
            candidate: candidate.artifact(),
            baseline: baseline.artifact(),
            table: self.table.clone(),
            feature_columns: self.inputs.clone(),
            label_column: self.settings.target.clone(),
            group_columns: self.settings.group.clone(),
            subgroup_columns,
            metric: self.data.report.primary_metric,
            bootstrap_resamples: RESAMPLES,
            seed: self.settings.seed,
        })
    }

    async fn ship(
        &self,
        plan: &SpecializePlan,
        (shipped, calibration): (Contender, Option<Calibration>),
        comparison: Option<PairedComparison>,
        freeze_hash: Option<ContentHash>,
        served: Option<localrsi_types::inference::ModelDescriptor>,
    ) -> Result<RunReceipt, SwarmError> {
        self.ledger.enter(RunPhase::Report).await?;
        let adapter = match &shipped.artifact {
            Artifact::Text { adapter, .. } => adapter.clone(),
            _ => None,
        };
        #[derive(Serialize)]
        struct Manifest<'a> {
            schema_version: u32,
            run_id: localrsi_types::id::RunId,
            dataset_hash: ContentHash,
            input_columns: &'a [String],
            target: &'a str,
            output_schema: Vec<String>,
            plan: &'a SpecializePlan,
            model: &'a Artifact,
            calibration: &'a Option<Calibration>,
            comparison: &'a Option<PairedComparison>,
        }
        let manifest = Manifest {
            schema_version: 1,
            run_id: self.ledger.lease.run_id,
            dataset_hash: self.data.report.dataset_hash,
            input_columns: &self.inputs,
            target: &self.settings.target,
            output_schema: prediction_schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect(),
            plan,
            model: &shipped.artifact,
            calibration: &calibration,
            comparison: &comparison,
        };
        let manifest = serde_json::to_vec_pretty(&manifest).map_err(corrupt)?;
        let card = self.card(plan, &shipped, &calibration, &comparison, served.as_ref());
        let hash = ContentHash::of_parts("localrsi.artifact.v1", &[&manifest]);
        let folder = self
            .deps
            .context
            .project_dir
            .join("artifacts")
            .join(hash.to_string());
        let file = match &shipped.artifact {
            Artifact::Tabular { artifact, file, .. } => {
                Some((self.deps.context.run_dir.clone(), file.clone(), *artifact))
            }
            _ => None,
        };
        blocking(move || {
            if let Some((run, file, artifact)) = file {
                let bytes = tabular_file(&run, &file, artifact)?;
                write_atomic(&folder.join("model.bin"), &bytes)?;
            }
            write_atomic(&folder.join("model_card.md"), card.as_bytes())?;
            // Last: a directory with a manifest is complete.
            write_atomic(&folder.join("manifest.json"), &manifest)
        })
        .await?;
        let closing = Closing {
            freeze_hash,
            model: served,
            adapter_hash: adapter.map(|a| a.adapter_hash),
            tokens: self.meter.tokens(),
            spend: self.meter.spend(),
            certified: comparison
                .iter()
                .filter(|c| c.accept_candidate)
                .map(|_| hash)
                .collect(),
            ..Closing::default()
        };
        self.ledger
            .close(closing, self.deps.context.hardware.clone())
            .await
    }

    /// FR-068 and SP-13.
    fn card(
        &self,
        plan: &SpecializePlan,
        shipped: &Contender,
        calibration: &Option<Calibration>,
        comparison: &Option<PairedComparison>,
        served: Option<&localrsi_types::inference::ModelDescriptor>,
    ) -> String {
        let report = &self.data.report;
        let (size, sign) = (
            report.split,
            if higher_is_better(report.primary_metric) {
                1.0
            } else {
                -1.0
            },
        );
        let mut out = format!(
            "# Model card: `{}`\n\n\
             - Ships: **{}**\n- Task: {:?}, metric {:?} (fixed before training)\n\
             - Route: {}\n- Data: `{}`, {} development rows\n\
             - Split: Fit {}, Calibration {}, Validation {}, Vault {}; `{}`\n\
             - Groups shared within development: {}; between development and Vault: {}\n\
             - Vault isolation: {:?}; quarantined rows: {}\n- Seed: {}\n",
            self.settings.target,
            shipped.name,
            report.task,
            report.primary_metric,
            plan.route_reason,
            report.dataset_hash,
            report.rows,
            size.fit_rows,
            size.calibration_rows,
            size.validation_rows,
            size.vault_rows,
            report.split_hash,
            size.groups_shared,
            describe_vault_overlap(&self.settings.group, &self.deps.context.vault_overlap),
            self.deps.context.split.isolation,
            self.deps.context.split.quarantined_rows,
            self.settings.seed,
        );
        // Writing to a string cannot fail.
        let _ = write!(out, "\n## Result\n\n");
        match comparison {
            Some(c) => {
                let _ = writeln!(
                    out,
                    "Candidate {:.4}, baseline {:.4} on {} Vault rows. Improvement {:.4}, {:.1}% interval {:.4} to {:.4}. {}",
                    c.candidate_score.get(),
                    c.baseline_score.get(),
                    c.rows,
                    c.improvement.value.get(),
                    c.improvement.level.get() * 100.0,
                    c.improvement.ci_low.get(),
                    c.improvement.ci_high.get(),
                    if c.accept_candidate {
                        "The candidate ships."
                    } else {
                        "The interval includes zero, so the baseline ships."
                    }
                );
                if let Some(coverage) = c.coverage_80 {
                    let _ = writeln!(
                        out,
                        "\nCoverage of the 80% interval on the Vault: {:.1}%.",
                        coverage.get() * 100.0
                    );
                }
                if !c.subgroups.is_empty() {
                    let _ = write!(
                        out,
                        "\nSubgroups (descriptive only):\n\n| Column | Value | Rows | Candidate | Baseline |\n|---|---|---|---|---|\n"
                    );
                    for s in &c.subgroups {
                        let _ = writeln!(
                            out,
                            "| {} | {} | {} | {:.4} | {:.4} |",
                            s.column,
                            s.value,
                            s.rows,
                            s.candidate_score.get(),
                            s.baseline_score.get()
                        );
                    }
                }
            }
            None => out.push_str("The Vault was not opened. There is no confirmed improvement.\n"),
        }
        let _ = write!(
            out,
            "\n## Tried on Validation ({} configurations)\n\n",
            self.tried.len()
        );
        for (name, score) in &self.tried {
            let _ = writeln!(out, "- {name}: {:.4}", score * sign);
        }
        let _ = write!(out, "\n## Uncertainty\n\n");
        match calibration {
            Some(c) => {
                let _ = writeln!(
                    out,
                    "80% split conformal, q = {:.6}, from {} calibration rows that nothing else used.{}",
                    c.q_hat.get(),
                    c.points,
                    if c.approximate {
                        " The rows are a time series, so the guarantee is long-run and approximate."
                    } else {
                        ""
                    }
                );
            }
            None => out.push_str("No interval.\n"),
        }
        let _ = write!(out, "\n## Audit\n\n");
        if report.issues.is_empty() {
            out.push_str("No finding.\n");
        }
        for i in &report.issues {
            let _ = writeln!(
                out,
                "- {:?} {:?} [{}], {} rows. {}.",
                i.severity,
                i.kind,
                i.columns.join(", "),
                i.rows_affected,
                i.remedy
            );
        }
        let _ = write!(
            out,
            "\n## Limitations\n\n- Valid for data like the development rows. Changes in the population are not detected.\n"
        );
        for note in &self.notes {
            let _ = writeln!(out, "- {note}");
        }
        let _ = write!(out, "\n## Licenses\n\n");
        match &shipped.artifact {
            Artifact::Tabular { model: TabularModel::TabPfnV2, .. } => out.push_str(
                "Built with TabPFN. Weights: TabPFN v2, Prior Labs License (Apache-2.0 with an attribution clause).\n",
            ),
            Artifact::Tabular { model: TabularModel::LightGbm, .. } => out.push_str("LightGBM: MIT.\n"),
            Artifact::Text { base_model, .. } => {
                let license = served.map_or("unknown", |d| d.license.as_str());
                let _ = writeln!(out, "Base model `{base_model}`: {license}.");
            }
            _ => out.push_str("No third-party weights.\n"),
        }
        out
    }
}

/// The first wins ties, so it should be the simpler one.
fn better(a: Contender, b: Contender) -> Contender {
    if b.score > a.score { b } else { a }
}

/// Probability that a prediction gives to `label`. A label without a stated probability counts
/// as certain, and all others share what is left.
fn probability(p: &Prediction, label: &str, positive: Option<&str>) -> f64 {
    let said = p.label.as_deref() == Some(label);
    match (positive, p.score) {
        // Binary: the score is about the positive class.
        (Some(positive), Some(score)) => {
            if positive == label {
                score
            } else {
                1.0 - score
            }
        }
        // Multiclass: the score is about the predicted class. The rest is unknown, so it gets
        // nothing, which can only widen the set.
        (_, Some(score)) if said => score,
        (_, None) if said => 1.0,
        _ => 0.0,
    }
}

/// The same batch with `about` in its schema.
fn annotate(
    batch: RecordBatch,
    about: &HashMap<String, String>,
) -> Result<RecordBatch, SwarmError> {
    let schema = Schema::new_with_metadata(batch.schema().fields().clone(), about.clone());
    batch
        .with_schema(Arc::new(schema))
        .map_err(|e| DataError::Arrow(e).into())
}

/// Reads a file that the tabular worker wrote, and checks it against its hash.
fn tabular_file(
    run: &std::path::Path,
    file: &str,
    artifact: ContentHash,
) -> Result<Vec<u8>, SwarmError> {
    let bad = |reason: &str| {
        SwarmError::from(TrainerError::Checkpoint {
            reason: reason.to_owned(),
        })
    };
    if !is_plain(file) {
        return Err(bad("the model path must be relative, without `.` or `..`"));
    }
    let bytes = std::fs::read(run.join(file))
        .map_err(|e| bad(&format!("read the fitted model: {}", e.kind())))?;
    if ContentHash::of_parts("localrsi.tabular_artifact.v1", &[&bytes]) != artifact {
        return Err(bad("the fitted model does not match its hash"));
    }
    Ok(bytes)
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
