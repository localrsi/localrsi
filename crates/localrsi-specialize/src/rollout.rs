//! Single-machine [`RolloutPool`] over one inference backend.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use async_trait::async_trait;
use futures_util::{StreamExt, TryStreamExt, stream};
use localrsi_types::{
    cluster::{
        AdapterBroadcast, ClusterMode, ClusterNode, Rollout, RolloutBatch, RolloutPool, RolloutTask,
    },
    error::{ClusterError, InferenceError},
    id::{BatchId, ContentHash, NodeId, TrainingJobId},
    inference::{
        CompletionChunk, CompletionRequest, FinishReason, InferenceBackend, LoraAdapterRef,
        TokenTrace,
    },
    schema,
};

const DEADLINE_MS: u64 = 300_000;
/// Servers hold at most 8 adapters.
const LOADED_MAX: usize = 6;

#[derive(Default)]
struct Adapters {
    /// Every version published in this job. Version 0 is the base model.
    known: BTreeMap<u64, LoraAdapterRef>,
    job: Option<TrainingJobId>,
    /// Loaded versions, least recently used first.
    loaded: Vec<u64>,
}

pub(crate) struct LocalRollouts {
    backend: Arc<dyn InferenceBackend>,
    adapters: Mutex<Adapters>,
    /// Loading and unloading must not overlap.
    loading: tokio::sync::Mutex<()>,
}

/// A local pool has no paired nodes, so there is no tokenizer of another machine to compare.
#[must_use]
pub(crate) fn unchecked_prompt() -> ContentHash {
    ContentHash::of_parts("localrsi.prompt_tokens.v1", &[])
}

fn transport(error: InferenceError) -> ClusterError {
    ClusterError::Transport(Box::new(error))
}

impl LocalRollouts {
    pub fn new(backend: Arc<dyn InferenceBackend>) -> Self {
        Self {
            backend,
            adapters: Mutex::default(),
            loading: tokio::sync::Mutex::default(),
        }
    }

    fn with<T>(&self, f: impl FnOnce(&mut Adapters) -> T) -> T {
        f(&mut self.adapters.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Loads the exact version a task names (ARC-61).
    async fn adapter(&self, version: u64) -> Result<Option<LoraAdapterRef>, ClusterError> {
        if version == 0 {
            return Ok(None);
        }
        let _one_at_a_time = self.loading.lock().await;
        let (adapter, is_loaded, evict) = self.with(|a| {
            let adapter = a.known.get(&version).cloned();
            let is_loaded = a.loaded.contains(&version);
            let evict = (!is_loaded && a.loaded.len() >= LOADED_MAX)
                .then(|| a.known.get(a.loaded.first()?).cloned())
                .flatten();
            (adapter, is_loaded, evict)
        });
        let adapter = adapter.ok_or_else(|| ClusterError::StaleAdapter {
            version,
            current: self.with(|a| a.known.keys().next_back().copied().unwrap_or(0)),
        })?;
        if !is_loaded {
            if let Some(old) = evict {
                self.backend
                    .unload_adapter(old.adapter_hash)
                    .await
                    .map_err(transport)?;
                self.with(|a| a.loaded.retain(|v| *v != old.version));
            }
            self.backend
                .load_adapter(&adapter)
                .await
                .map_err(transport)?;
        }
        self.with(|a| {
            a.loaded.retain(|v| *v != version);
            a.loaded.push(version);
        });
        Ok(Some(adapter))
    }

    async fn one(
        &self,
        task: RolloutTask,
        adapter: Option<LoraAdapterRef>,
    ) -> Result<(Rollout, u64), InferenceError> {
        let version = task.adapter_version;
        let mut chunks = self
            .backend
            .complete(CompletionRequest {
                schema_version: schema::COMPLETION_REQUEST,
                step_id: task.step_id,
                model: task.model,
                messages: task.messages,
                sampling: task.sampling,
                json_schema: None,
                token_logprobs: true,
                adapter,
                deadline_ms: DEADLINE_MS,
                hint: None,
                guard: Default::default(),
            })
            .await?;
        let (mut tokens, mut logprobs, mut finish) = (vec![], vec![], None);
        while let Some(chunk) = chunks.next().await {
            match chunk? {
                CompletionChunk::Tokens { trace } => {
                    tokens.extend_from_slice(trace.tokens());
                    logprobs.extend_from_slice(trace.logprobs());
                }
                CompletionChunk::Finished { reason, .. } => finish = Some(reason),
                CompletionChunk::Text { .. } | CompletionChunk::ToolCall { .. } => {}
            }
        }
        let finish: FinishReason = finish.ok_or_else(|| InferenceError::Protocol {
            reason: "the stream ended without `Finished`".to_owned(),
        })?;
        if tokens.is_empty() {
            // Without log-probabilities under the sampling policy there is nothing to train on.
            return Err(InferenceError::Unsupported {
                capability: "token log-probabilities".to_owned(),
            });
        }
        Ok((
            Rollout {
                step_id: task.step_id,
                prompt_tokens_hash: unchecked_prompt(),
                completion: TokenTrace::new(tokens, logprobs)?,
                finish,
            },
            version,
        ))
    }
}

#[async_trait]
impl RolloutPool for LocalRollouts {
    fn mode(&self) -> Option<ClusterMode> {
        None
    }

    fn nodes(&self) -> Vec<ClusterNode> {
        vec![]
    }

    async fn generate(&self, tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError> {
        let order: Vec<_> = tasks.iter().map(|t| t.step_id).collect();
        let mut by_version: BTreeMap<u64, Vec<RolloutTask>> = BTreeMap::new();
        for task in tasks {
            by_version
                .entry(task.adapter_version)
                .or_default()
                .push(task);
        }
        let lanes = self.backend.slots().max(1) as usize;
        let mut out = vec![];
        for (version, tasks) in by_version {
            let adapter = self.adapter(version).await?;
            let mut rollouts: Vec<Rollout> = stream::iter(tasks)
                .map(|task| self.one(task, adapter.clone()))
                .buffer_unordered(lanes)
                .map_ok(|(rollout, _)| rollout)
                .try_collect()
                .await
                .map_err(transport)?;
            // Arrival order depends on timing; the order of the tasks does not.
            rollouts.sort_by_key(|r| order.iter().position(|id| *id == r.step_id));
            let ids: Vec<&[u8]> = rollouts.iter().map(|r| r.step_id.0.as_slice()).collect();
            let descriptor = self.backend.descriptor();
            out.push(RolloutBatch {
                schema_version: schema::ROLLOUT_BATCH,
                batch_id: BatchId::derive(&ids),
                job_id: self.with(|a| a.job).unwrap_or(TrainingJobId([0; 16])),
                node_id: NodeId::derive(&[b"local"]),
                adapter_version: version,
                adapter_hash: adapter.map(|a| a.adapter_hash),
                tokenizer_hash: ContentHash::of_parts(
                    "localrsi.tokenizer.v1",
                    &[descriptor.backend_model.as_bytes()],
                ),
                rollouts,
                // Never measured here: a clock value would change the hash of equal batches.
                generation_ms: 0,
            });
        }
        Ok(out)
    }

    async fn publish(&self, broadcast: AdapterBroadcast) -> Result<(), ClusterError> {
        let version = broadcast.adapter.version;
        self.with(|a| {
            if a.job != Some(broadcast.job_id) {
                a.known.clear();
                a.job = Some(broadcast.job_id);
            }
            match a.known.keys().next_back() {
                Some(newest) if *newest >= version => Err(ClusterError::StaleAdapter {
                    version,
                    current: *newest,
                }),
                _ => {
                    a.known.insert(version, broadcast.adapter);
                    Ok(())
                }
            }
        })?;
        self.adapter(version).await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::{id::StepId, inference::SamplingParams, num::FiniteF64};

    use super::*;
    use crate::testing::{EchoBackend, adapter_ref};

    fn task(id: u8, version: u64) -> RolloutTask {
        RolloutTask {
            step_id: StepId::derive(&[&[id]]),
            model: "m".into(),
            adapter_version: version,
            messages: vec![],
            sampling: SamplingParams {
                temperature: FiniteF64::ZERO,
                top_p: FiniteF64::ZERO,
                max_tokens: 8,
                stop: vec![],
                seed: None,
            },
        }
    }

    fn broadcast(version: u64) -> AdapterBroadcast {
        AdapterBroadcast {
            schema_version: 1,
            job_id: TrainingJobId([1; 16]),
            adapter: adapter_ref(version),
            chunk_bytes: 1,
            chunks: 1,
            oldest_accepted: 0,
        }
    }

    #[tokio::test]
    async fn keeps_task_order_and_groups_by_version() {
        let backend = Arc::new(EchoBackend::default());
        let pool = LocalRollouts::new(backend.clone());
        pool.publish(broadcast(1)).await.unwrap();
        let tasks: Vec<RolloutTask> = (0..20).map(|i| task(i, u64::from(i % 2))).collect();
        let batches = pool.generate(tasks.clone()).await.unwrap();
        assert_eq!(
            batches
                .iter()
                .map(|b| b.adapter_version)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        let ids: Vec<StepId> = batches[0].rollouts.iter().map(|r| r.step_id).collect();
        assert_eq!(
            ids,
            tasks
                .iter()
                .step_by(2)
                .map(|t| t.step_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(pool.generate(tasks).await.unwrap(), batches);
        assert!(matches!(
            pool.generate(vec![task(0, 5)]).await,
            Err(ClusterError::StaleAdapter {
                version: 5,
                current: 1
            })
        ));
    }

    #[tokio::test]
    async fn versions_grow_and_old_adapters_are_unloaded() {
        let backend = Arc::new(EchoBackend::default());
        let pool = LocalRollouts::new(backend.clone());
        for version in 1..=10 {
            pool.publish(broadcast(version)).await.unwrap();
        }
        assert_eq!(backend.loaded(), LOADED_MAX);
        assert!(pool.publish(broadcast(10)).await.is_err());
        // An old opponent is loaded again on demand.
        assert!(pool.generate(vec![task(0, 1)]).await.is_ok());
        assert_eq!(backend.loaded(), LOADED_MAX);
    }
}
