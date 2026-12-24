//! A language model as a predictor of a labelled column: prompts, answers, and the training rows
//! of the RFT and GRPO routes of `specialize`.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use futures_util::{StreamExt, TryStreamExt, stream};
use localrsi_types::{
    cluster::{RolloutPool, RolloutTask},
    error::{BudgetResource, InferenceError, StoreError, SwarmError},
    id::{ContentHash, StepId, TrainingJobId},
    inference::{
        ChatMessage, ChatRole, CompletionChunk, CompletionRequest, InferenceBackend,
        LoraAdapterRef, SamplingParams,
    },
    num::{FiniteF64, MicroUsd},
    redact::{Redacted, Redactor},
    schema,
    specialize::TaskKind,
    swarm::BudgetSpec,
    verify::MetricKind,
};
use serde::{Deserialize, Serialize};

use crate::{
    batch::Row,
    env::{ChatCodec, Prompts, json_object},
    frame::Frame,
    gepa::{Evaluate, Trial},
    math::{config, finite},
    metric::{Prediction, Truth, canonical_json, fields_matched},
    online::{Player, Policies, Rollouts, Sampled, rate},
    predict::{Model, select},
    selfplay::Role,
    tier1::Validate,
    trajectory::TokenRow,
};

const ANSWER_TOKENS: u32 = 512;
const DEADLINE_MS: u64 = 300_000;
/// A single cell longer than this is cut. The audit has seen the whole text.
const CELL_CHARS: usize = 8_000;

pub(crate) fn text_prompts() -> Prompts {
    Prompts {
        system: "You label records. Read the record and give the one answer that fits best."
            .to_owned(),
        claim_format: "Decide from the content of the record, not from its length or style."
            .to_owned(),
        sql_guidance: String::new(),
        skeptic: String::new(),
    }
}

/// What the answer must look like.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Labels {
    pub task: TaskKind,
    /// Most frequent first. Empty for extraction, generation and numbers.
    pub classes: Vec<String>,
    /// The class that `score` is about, for binary tasks.
    pub positive: Option<String>,
}

impl Labels {
    fn instruction(&self) -> String {
        match self.task {
            TaskKind::Extraction => {
                "Answer with one JSON object that holds the extracted fields and nothing else."
                    .into()
            }
            TaskKind::Generation => "Answer with the text only.".into(),
            TaskKind::Regression | TaskKind::Forecasting => {
                "Answer with {\"answer\": <number>} and nothing else.".into()
            }
            TaskKind::Binary | TaskKind::Multiclass => {
                let names = serde_json::to_string(&self.classes).unwrap_or_default();
                format!("Answer with {{\"answer\": \"<label>\"}} and nothing else. Labels: {names}")
            }
        }
    }

    /// The answer that a perfect model would give.
    fn ideal(&self, truth: &Truth) -> String {
        match (truth, self.task) {
            (Truth::Label(text), TaskKind::Extraction | TaskKind::Generation) => text.clone(),
            (Truth::Label(text), _) => serde_json::json!({ "answer": text }).to_string(),
            (Truth::Number(value), _) => serde_json::json!({ "answer": value }).to_string(),
        }
    }

    /// Reads an answer. `probability` is that of the sampled text. An answer that is not one of
    /// the classes stays without a label and counts as wrong.
    fn read(&self, text: &str, probability: Option<f64>) -> Prediction {
        let answer = json_object(text)
            .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
            .and_then(|value| value.get("answer").cloned());
        match self.task {
            TaskKind::Extraction => Prediction {
                label: Some(canonical_json(json_object(text).unwrap_or(text))),
                ..Prediction::default()
            },
            TaskKind::Generation => Prediction {
                label: Some(text.trim().to_owned()),
                ..Prediction::default()
            },
            TaskKind::Regression | TaskKind::Forecasting => Prediction {
                point: answer.and_then(|a| a.as_f64()).filter(|v| v.is_finite()),
                ..Prediction::default()
            },
            TaskKind::Binary | TaskKind::Multiclass => {
                let said = match answer {
                    Some(serde_json::Value::String(text)) => text,
                    Some(other) => other.to_string(),
                    None => text.trim().to_owned(),
                };
                let label = self
                    .classes
                    .iter()
                    .find(|c| c.eq_ignore_ascii_case(said.trim()))
                    .cloned();
                let score = match (&self.positive, &label) {
                    (Some(positive), Some(label)) => {
                        let p = probability.unwrap_or(1.0);
                        Some(if label == positive { p } else { 1.0 - p })
                    }
                    // Nothing was said about either class.
                    (Some(_), None) => Some(0.5),
                    (None, Some(_)) => probability,
                    (None, None) => None,
                };
                Prediction {
                    label,
                    score,
                    point: None,
                }
            }
        }
    }

    /// Reward of one answer in `[0, 1]`, by the deterministic check of the task.
    pub fn credit(&self, truth: &Truth, prediction: &Prediction) -> f64 {
        match truth {
            Truth::Label(text) => prediction.label.as_deref().map_or(0.0, |p| {
                if matches!(self.task, TaskKind::Extraction | TaskKind::Generation) {
                    fields_matched(text, p)
                } else {
                    f64::from(u8::from(text == p))
                }
            }),
            Truth::Number(value) => prediction.point.map_or(0.0, |p| {
                1.0 / (1.0 + (p - value).abs() / value.abs().max(1.0))
            }),
        }
    }
}

/// Tokens and money, shared by every call of a run.
#[derive(Default)]
pub(crate) struct Meter {
    tokens: AtomicU64,
    spend: AtomicU64,
    pub max_tokens: Option<u64>,
    pub max_spend: Option<MicroUsd>,
}

impl Meter {
    pub fn new(budget: &BudgetSpec) -> Self {
        Self {
            max_tokens: budget.max_tokens,
            max_spend: budget.max_spend,
            ..Self::default()
        }
    }

    fn add(&self, tokens: u64) {
        self.tokens.fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn tokens(&self) -> u64 {
        self.tokens.load(Ordering::Relaxed)
    }

    pub fn spend(&self) -> MicroUsd {
        MicroUsd(self.spend.load(Ordering::Relaxed))
    }

    fn check(&self) -> Result<(), SwarmError> {
        let over = |used: u64, limit: Option<u64>| limit.is_some_and(|limit| used >= limit);
        let resource = if over(self.tokens(), self.max_tokens) {
            BudgetResource::Tokens
        } else if over(self.spend().0, self.max_spend.map(|m| m.0)) {
            BudgetResource::Spend
        } else {
            return Ok(());
        };
        Err(StoreError::BudgetExhausted { resource }.into())
    }
}

/// The served model with one set of prompts and at most one adapter.
#[derive(Clone)]
pub(crate) struct TextModel {
    pub backend: Arc<dyn InferenceBackend>,
    pub redactor: Arc<dyn Redactor>,
    pub meter: Arc<Meter>,
    pub columns: Vec<String>,
    pub labels: Labels,
    pub prompts: Prompts,
    pub adapter: Option<LoraAdapterRef>,
}

impl TextModel {
    fn messages(&self, prompts: &Prompts, frame: &Frame, row: usize) -> Vec<ChatMessage> {
        let system = format!(
            "{}\n\n{}\n\n{}",
            prompts.system,
            prompts.claim_format,
            self.labels.instruction()
        );
        let record: Vec<String> = frame
            .columns
            .iter()
            .filter_map(|c| {
                let text = c.render(row)?;
                Some(format!(
                    "{}: {}",
                    c.name,
                    text.chars().take(CELL_CHARS).collect::<String>()
                ))
            })
            .collect();
        [
            (ChatRole::System, system),
            (ChatRole::User, record.join("\n")),
        ]
        .into_iter()
        .map(|(role, text)| ChatMessage {
            role,
            content: Redacted::text(&*self.redactor, &text),
            tool_call_id: None,
        })
        .collect()
    }

    async fn ask(
        &self,
        messages: Vec<ChatMessage>,
        temperature: FiniteF64,
        max_tokens: u32,
        name: &str,
    ) -> Result<(String, Option<f64>, u32), SwarmError> {
        self.meter.check()?;
        let descriptor = self.backend.descriptor();
        let adapter = self.adapter.as_ref().map_or([0; 32], |a| a.adapter_hash.0);
        let mut parts: Vec<&[u8]> = vec![name.as_bytes(), &adapter];
        parts.extend(messages.iter().map(|m| m.content.get().as_bytes()));
        let mut stream = self
            .backend
            .complete(CompletionRequest {
                schema_version: schema::COMPLETION_REQUEST,
                step_id: StepId::derive(&parts),
                model: descriptor.id.clone(),
                messages,
                sampling: SamplingParams {
                    temperature,
                    top_p: finite(1.0)?,
                    max_tokens,
                    stop: vec![],
                    seed: None,
                },
                json_schema: None,
                token_logprobs: descriptor.capabilities.token_logprobs,
                adapter: self.adapter.clone(),
                deadline_ms: DEADLINE_MS,
                hint: None,
                guard: Default::default(),
            })
            .await?;
        let (mut text, mut logprob, mut used, mut finished) = (String::new(), None, 0, false);
        while let Some(chunk) = stream.next().await {
            match chunk? {
                CompletionChunk::Text { delta } => text.push_str(delta.get()),
                CompletionChunk::Tokens { trace } => {
                    let more: f64 = trace.logprobs().iter().map(|p| f64::from(*p)).sum();
                    logprob = Some(logprob.unwrap_or(0.0) + more);
                }
                CompletionChunk::Finished { usage, .. } => {
                    finished = true;
                    used = usage.prompt_tokens + usage.completion_tokens;
                    let price = descriptor.price;
                    let cost = u64::from(usage.prompt_tokens) * price.prompt.0
                        + u64::from(usage.completion_tokens) * price.completion.0;
                    self.meter.add(u64::from(used));
                    self.meter
                        .spend
                        .fetch_add(cost.div_ceil(1_000_000), Ordering::Relaxed);
                }
                CompletionChunk::ToolCall { .. } => {}
            }
        }
        if !finished {
            let reason = "the stream ended without `Finished`".to_owned();
            return Err(InferenceError::Protocol { reason }.into());
        }
        Ok((text, logprob.map(f64::exp), used))
    }

    /// Greedy answers with their token counts, in the order of the rows.
    async fn label(
        &self,
        prompts: &Prompts,
        frame: &Frame,
    ) -> Result<Vec<(Prediction, u32)>, SwarmError> {
        stream::iter(0..frame.rows)
            .map(|row| {
                let messages = self.messages(prompts, frame, row);
                async move {
                    let (text, p, used) = self
                        .ask(messages, FiniteF64::ZERO, ANSWER_TOKENS, "label")
                        .await?;
                    Ok::<_, SwarmError>((self.labels.read(&text, p), used))
                }
            })
            .buffered(self.backend.slots().max(1) as usize)
            .try_collect()
            .await
    }

    async fn load(&self) -> Result<(), SwarmError> {
        match &self.adapter {
            Some(adapter) => Ok(self.backend.load_adapter(adapter).await?),
            None => Ok(()),
        }
    }
}

#[async_trait]
impl Model for TextModel {
    fn hash(&self) -> ContentHash {
        let descriptor = self.backend.descriptor();
        let base = descriptor.weights_hash.map_or([0; 32], |h| h.0);
        let adapter = self.adapter.as_ref().map_or([0; 32], |a| a.adapter_hash.0);
        let text = serde_json::to_string(&(&self.prompts, &self.labels, &self.columns))
            .unwrap_or_default();
        ContentHash::of_parts(
            "localrsi.text_model.v1",
            &[descriptor.id.as_bytes(), &base, &adapter, text.as_bytes()],
        )
    }

    async fn answer(&self, frame: &Frame) -> Result<Vec<Prediction>, SwarmError> {
        // Every time: a rollout pool on the same server may have unloaded it.
        self.load().await?;
        let rows: Vec<usize> = (0..frame.rows).collect();
        let frame = select(frame, &self.columns, &rows)?;
        let numeric = matches!(
            self.labels.task,
            TaskKind::Regression | TaskKind::Forecasting
        );
        Ok(self
            .label(&self.prompts, &frame)
            .await?
            .into_iter()
            .map(|(mut p, _)| {
                // Every row needs an answer. One that cannot be read is a wrong one, not a gap.
                if numeric {
                    p.point = p.point.or(Some(0.0));
                } else {
                    p.label = p.label.or_else(|| Some(String::new()));
                }
                p
            })
            .collect())
    }
}

/// Rows that may be used, with their labels.
pub(crate) struct Examples {
    pub frame: Frame,
    pub truth: Vec<Truth>,
}

impl Examples {
    pub fn len(&self) -> usize {
        self.truth.len()
    }
}

/// Prompt search on labelled rows.
pub(crate) struct LabelJudge<'a> {
    pub model: &'a TextModel,
    pub examples: &'a Examples,
}

#[async_trait]
impl Evaluate for LabelJudge<'_> {
    async fn trials(
        &self,
        prompts: &Prompts,
        tasks: &[usize],
        _: &str,
    ) -> Result<Vec<Trial>, SwarmError> {
        let frame = self.examples.frame.take(tasks);
        let answers = self.model.label(prompts, &frame).await?;
        Ok(answers
            .into_iter()
            .zip(tasks)
            .enumerate()
            .map(|(row, ((prediction, tokens), task))| {
                let truth = &self.examples.truth[*task];
                let record: String = frame
                    .columns
                    .iter()
                    .filter_map(|c| c.render(row))
                    .collect::<Vec<_>>()
                    .join(" | ")
                    .chars()
                    .take(600)
                    .collect();
                let said = prediction
                    .label
                    .clone()
                    .unwrap_or_else(|| "no valid answer".to_owned());
                let evidence = format!(
                    "record: {record}; expected {}; got {said}",
                    self.model.labels.ideal(truth)
                );
                Trial {
                    score: self.model.labels.credit(truth, &prediction),
                    tokens,
                    survived: prediction.label.is_some() || prediction.point.is_some(),
                    evidence: Redacted::text(&*self.model.redactor, &evidence),
                }
            })
            .collect())
    }

    async fn write(&self, request: &str, name: &str) -> Result<String, SwarmError> {
        let messages = vec![ChatMessage {
            role: ChatRole::User,
            content: Redacted::text(&*self.model.redactor, request),
            tool_call_id: None,
        }];
        Ok(self.model.ask(messages, finite(0.7)?, 2_048, name).await?.0)
    }
}

/// Labelled rows as SFT rows: only the answer is trained on (TR-03).
pub(crate) async fn training_rows(
    model: &TextModel,
    codec: &dyn ChatCodec,
    examples: &Examples,
    max_tokens: usize,
) -> Result<Vec<Row>, SwarmError> {
    let mut out = vec![];
    for (i, truth) in examples.truth.iter().enumerate() {
        let mut messages = model.messages(&model.prompts, &examples.frame, i);
        let prompt = codec.encode(&messages).await?;
        messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: Redacted::text(&*model.redactor, &model.labels.ideal(truth)),
            tool_call_id: None,
        });
        let tokens = codec.encode(&messages).await?;
        if !tokens.starts_with(&prompt) || tokens.len() == prompt.len() {
            return Err(config("the chat template does not extend its own prompt"));
        }
        if tokens.len() > max_tokens {
            // Cutting would remove the answer, which is all there is to learn.
            continue;
        }
        let hash = ContentHash::of_parts("localrsi.example.v1", &[&(i as u64).to_le_bytes()]);
        let mut id = [0; 16];
        id.copy_from_slice(&hash.0[..16]);
        out.push(Row {
            id,
            group: i as u64,
            tokens: TokenRow {
                mask: (0..tokens.len()).map(|t| t >= prompt.len()).collect(),
                logprobs: vec![0.0; tokens.len()],
                tokens,
            },
            adapter_version: 0,
            chosen: None,
            scored: None,
        });
    }
    Ok(out)
}

/// The metric of the run on Validation rows, for each adapter.
pub(crate) struct LabelExam<'a> {
    pub model: &'a TextModel,
    /// The adapter that `None` stands for.
    pub parent: Option<LoraAdapterRef>,
    pub validation: &'a Examples,
    pub metric: MetricKind,
}

#[async_trait]
impl Validate for LabelExam<'_> {
    async fn score(&self, adapter: Option<&LoraAdapterRef>) -> Result<f64, SwarmError> {
        let model = TextModel {
            adapter: adapter.or(self.parent.as_ref()).cloned(),
            ..self.model.clone()
        };
        let answers = model.answer(&self.validation.frame).await?;
        if let Some(adapter) = model
            .adapter
            .as_ref()
            .filter(|a| Some(*a) != self.parent.as_ref())
        {
            // Loaded again if it is chosen. Rejected adapters must not pile up in the server.
            model.backend.unload_adapter(adapter.adapter_hash).await?;
        }
        let positive = model.labels.positive.as_deref();
        let score = crate::metric::evaluate(
            self.metric,
            &self.validation.truth,
            &answers,
            positive,
            Some(1.0),
        )?;
        Ok(if crate::metric::higher_is_better(self.metric) {
            score
        } else {
            -score
        })
    }
}

/// GRPO on labelled rows: `G` sampled answers per row, rewarded by the label itself.
pub(crate) struct LabelPlayer<'a> {
    pub model: &'a TextModel,
    pub codec: &'a dyn ChatCodec,
    pub pool: Arc<dyn RolloutPool>,
    pub fit: &'a Examples,
    pub validation: &'a Examples,
    pub job: TrainingJobId,
    pub groups: usize,
    pub group_size: usize,
    pub temperature: FiniteF64,
}

impl LabelPlayer<'_> {
    async fn sample(
        &self,
        examples: &Examples,
        rows: &[(usize, u64)],
        copies: usize,
        temperature: FiniteF64,
        name: &str,
    ) -> Result<Vec<Sampled>, SwarmError> {
        self.model.meter.check()?;
        let mut tasks = vec![];
        // The prompt is needed again to build the training row.
        let mut of = BTreeMap::new();
        for (row, version) in rows {
            let messages = self
                .model
                .messages(&self.model.prompts, &examples.frame, *row);
            let prompt = self.codec.encode(&messages).await?;
            for copy in 0..copies {
                let step_id = StepId::derive(&[
                    &self.job.0,
                    name.as_bytes(),
                    &(*row as u64).to_le_bytes(),
                    &(copy as u64).to_le_bytes(),
                ]);
                of.insert(step_id, (*row, *version, prompt.clone()));
                tasks.push(RolloutTask {
                    step_id,
                    model: self.model.backend.descriptor().id.clone(),
                    adapter_version: *version,
                    messages: messages.clone(),
                    sampling: SamplingParams {
                        temperature,
                        top_p: finite(1.0)?,
                        max_tokens: ANSWER_TOKENS,
                        stop: vec![],
                        seed: None,
                    },
                });
            }
        }
        let mut out = BTreeMap::new();
        for batch in self.pool.generate(tasks).await? {
            for rollout in batch.rollouts {
                let Some((row, version, prompt)) = of.remove(&rollout.step_id) else {
                    continue;
                };
                let trace = &rollout.completion;
                self.model
                    .meter
                    .add((prompt.len() + trace.tokens().len()) as u64);
                let answer = self.codec.decode(trace.tokens()).await?;
                let prediction = self.model.labels.read(&answer, None);
                let turn = (prompt, trace.tokens().to_vec(), trace.logprobs().to_vec());
                let sampled = Sampled {
                    reward: self.model.labels.credit(&examples.truth[row], &prediction),
                    claim: None,
                    row: Row {
                        id: rollout.step_id.0,
                        group: row as u64,
                        tokens: crate::trajectory::join_turns(&[turn]),
                        adapter_version: version,
                        chosen: None,
                        scored: None,
                    },
                };
                out.insert(rollout.step_id, sampled);
            }
        }
        if !of.is_empty() {
            return Err(config("the rollout pool left tasks unanswered"));
        }
        // The batches were not stored, so there is none to mark as used.
        Ok(out.into_values().collect())
    }
}

#[async_trait]
impl Player for LabelPlayer<'_> {
    fn games(&self, _: Role) -> usize {
        self.groups * self.group_size
    }

    async fn rollouts(
        &self,
        _: Role,
        step: u64,
        policies: &[Policies],
    ) -> Result<Rollouts, SwarmError> {
        let version = policies.first().map_or(0, |p| p.investigator);
        let mut random = crate::math::Random::new(
            "localrsi.label_step.v1",
            &[&self.job.0, &step.to_le_bytes()],
        );
        let mut rows: Vec<usize> = (0..self.fit.len()).collect();
        random.shuffle(&mut rows);
        rows.truncate(self.groups);
        let rows: Vec<(usize, u64)> = rows.into_iter().map(|r| (r, version)).collect();
        let name = format!("train {step}");
        let sampled = self
            .sample(self.fit, &rows, self.group_size, self.temperature, &name)
            .await?;
        let invalid = sampled
            .iter()
            .filter(|s| s.row.tokens.model_tokens() == 0)
            .count();
        Ok(Rollouts {
            invalid_action_rate: rate(invalid, sampled.len()),
            sampled,
            ..Rollouts::default()
        })
    }

    async fn validate(&self, _: Role, policies: Policies) -> Result<Vec<f64>, SwarmError> {
        let rows: Vec<(usize, u64)> = (0..self.validation.len().min(200))
            .map(|r| (r, policies.investigator))
            .collect();
        let name = format!("validation {}", policies.investigator);
        let sampled = self
            .sample(self.validation, &rows, 1, FiniteF64::ZERO, &name)
            .await?;
        Ok(sampled.into_iter().map(|s| s.reward).collect())
    }

    async fn skeptic_accuracy(&self, _: Policies) -> Result<Option<f64>, SwarmError> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(task: TaskKind) -> Labels {
        Labels {
            task,
            classes: vec!["billing".into(), "fraud".into()],
            positive: (task == TaskKind::Binary).then(|| "fraud".into()),
        }
    }

    #[test]
    fn answers_are_read_strictly() {
        let l = labels(TaskKind::Binary);
        let yes = l.read("Sure! {\"answer\": \"Fraud\"}", Some(0.8));
        assert_eq!(
            (yes.label.as_deref(), yes.score),
            (Some("fraud"), Some(0.8))
        );
        let no = l.read("{\"answer\": \"billing\"}", Some(0.75));
        assert_eq!(no.score, Some(0.25));
        let odd = l.read("{\"answer\": \"other\"}", Some(0.9));
        assert_eq!((odd.label, odd.score), (None, Some(0.5)));
        assert_eq!(l.credit(&Truth::Label("fraud".into()), &yes), 1.0);

        let e = labels(TaskKind::Extraction);
        let got = e.read("{\"b\": 1, \"a\": 2}", None);
        assert_eq!(got.label.as_deref(), Some("{\"a\":2,\"b\":1}"));
        assert_eq!(
            e.credit(&Truth::Label("{\"a\": 2, \"b\": 3}".into()), &got),
            0.5
        );
        assert_eq!(
            labels(TaskKind::Regression)
                .read("{\"answer\": 3.5}", None)
                .point,
            Some(3.5)
        );
    }
}
