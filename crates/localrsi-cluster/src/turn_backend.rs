//! All ready workers as one `InferenceBackend`, over turn leases (spec `08`, section 9.1).

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use futures_util::{StreamExt as _, stream};
use localrsi_types::{
    cluster::{NodeState, RolloutTask},
    error::{ClusterError, ErrorClass, ErrorReport, InferenceError},
    id::ContentHash,
    inference::*,
    redact::Redacted,
};
use proto::submit_turn_result_request::Result as Outcome;
use tokio::{
    sync::mpsc::UnboundedReceiver,
    time::{Instant, timeout_at},
};

use crate::{
    adapters::broadcast_of,
    hub::{Hub, OpenError},
    lease::{Settled, Turn, TurnEvent, TurnFailure},
    proto, wire,
};

/// Longest deadline that is honored, so that adding it to a clock cannot overflow.
const DEADLINE_MAX_MS: u64 = 24 * 60 * 60 * 1_000;

pub(crate) struct TurnBackend {
    hub: Arc<Hub>,
    model: ModelDescriptor,
    /// First half of every lease token. Rises with each start of the run (CP-145).
    run_epoch: u64,
}

impl TurnBackend {
    pub(crate) fn new(hub: Arc<Hub>, model: ModelDescriptor, run_epoch: u64) -> Self {
        // A conflict shows in `health` and `complete`. This constructor cannot fail.
        if let Err(error) = hub.expect_base(wire::base_hash(&model)) {
            tracing::error!(model = %model.id, %error, "the cluster cannot serve this model");
        }
        Self {
            hub,
            model,
            run_epoch,
        }
    }

    fn check_model(&self) -> Result<(), InferenceError> {
        self.hub
            .expect_base(wire::base_hash(&self.model))
            .map_err(|_| InferenceError::Unsupported {
                capability: "a second base model in one cluster".to_owned(),
            })
    }

    /// Version of the adapter in a request, if the cluster distributed exactly this file.
    fn version(&self, adapter: Option<&LoraAdapterRef>) -> Result<u64, InferenceError> {
        let Some(adapter) = adapter.filter(|adapter| adapter.version > 0) else {
            return Ok(0);
        };
        let core = self.hub.core();
        if core.hashes.get(&adapter.version) == Some(&adapter.adapter_hash) {
            Ok(adapter.version)
        } else {
            Err(InferenceError::Adapter {
                adapter: adapter.adapter_hash,
                reason: "it was not published to the cluster".to_owned(),
            })
        }
    }
}

fn unavailable(reason: String) -> InferenceError {
    InferenceError::Connect(reason.into())
}

fn failure(failure: &TurnFailure) -> InferenceError {
    match failure {
        TurnFailure::Exhausted => unavailable("every worker that took this turn was lost".into()),
        TurnFailure::StaleAdapter { version, current } => InferenceError::Unsupported {
            capability: format!("adapter version {version}: the cluster is at {current}"),
        },
    }
}

/// The worker's error with the retry class it had there.
fn remote_error(json: &str) -> InferenceError {
    let Ok(report) = serde_json::from_str::<ErrorReport>(json) else {
        return InferenceError::Protocol {
            reason: "malformed error report".to_owned(),
        };
    };
    let status = match report.class {
        ErrorClass::Cancelled => return InferenceError::Deadline,
        ErrorClass::Transient => 502,
        ErrorClass::Security => 403,
        ErrorClass::Permanent | ErrorClass::Budget => 422,
    };
    InferenceError::Http {
        status,
        message: report.message,
    }
}

/// The last event of a turn.
pub(crate) async fn outcome(
    events: &mut UnboundedReceiver<TurnEvent>,
) -> Result<Settled, TurnFailure> {
    loop {
        match events.recv().await {
            Some(TurnEvent::Granted) => {}
            Some(TurnEvent::Settled(settled)) => return Ok(settled),
            Some(TurnEvent::Failed(failure)) => return Err(failure),
            // The table is gone, and the coordinator with it.
            None => return Err(TurnFailure::Exhausted),
        }
    }
}

/// A complete turn as a stream. Workers send whole turns, so there is one text chunk.
fn chunks(hub: &Hub, settled: Settled) -> Result<Vec<CompletionChunk>, InferenceError> {
    let output = match settled.result {
        Outcome::Output(output) => output,
        Outcome::ErrorJson(json) => return Err(remote_error(&json)),
    };
    let malformed = |_| InferenceError::Protocol {
        reason: "malformed turn result".to_owned(),
    };
    let redactor = hub.redactor.get();
    // The worker redacted this text. A worker is only semi-trusted, so it is done again here.
    let clean = |text: &str| match redactor {
        Some(redactor) => Ok(Redacted::text(redactor.as_ref(), text)),
        None => wire::received(text.to_owned()).map_err(malformed),
    };
    let reason = wire::finish_from_wire(output.finish).map_err(malformed)?;
    let mut chunks = vec![];
    if let Some(trace) = output.trace {
        let trace = wire::rollout_from_wire(trace)
            .map_err(malformed)?
            .completion;
        chunks.push(CompletionChunk::Tokens { trace });
    }
    let (text, calls) = match reason {
        FinishReason::ToolCall => wire::split_tool_calls(&output.text),
        _ => (output.text.as_str(), vec![]),
    };
    if !text.is_empty() {
        chunks.push(CompletionChunk::Text {
            delta: clean(text)?,
        });
    }
    for call in calls {
        let arguments_json = redactor
            .and_then(|redactor| Redacted::json(redactor.as_ref(), &call.arguments).ok())
            .map_or_else(|| clean(&call.arguments), Ok)?;
        chunks.push(CompletionChunk::ToolCall {
            id: call.id,
            name: call.name,
            arguments_json,
        });
    }
    chunks.push(CompletionChunk::Finished {
        reason,
        usage: TokenUsage {
            prompt_tokens: output.prompt_tokens,
            cached_prompt_tokens: output.cached_prompt_tokens,
            completion_tokens: output.completion_tokens,
        },
    });
    Ok(chunks)
}

#[async_trait]
impl InferenceBackend for TurnBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.model
    }

    /// Lanes of all ready workers. Falls when one is lost.
    fn slots(&self) -> u32 {
        let views = self.hub.core().views();
        views
            .iter()
            .filter(|node| node.state == NodeState::Ready)
            .map(|node| node.slots)
            .sum()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        self.check_model()?;
        if self.hub.core().ready() > 0 {
            Ok(())
        } else {
            Err(unavailable("no rollout worker is ready".into()))
        }
    }

    /// Waits until a worker takes the turn. Dropping the future or the stream cancels it.
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        self.check_model()?;
        let adapter_version = self.version(request.adapter.as_ref())?;
        let deadline_ms = request.deadline_ms.min(DEADLINE_MAX_MS);
        let deadline = Instant::now() + Duration::from_millis(deadline_ms);
        let turn = Turn {
            task: RolloutTask {
                step_id: request.step_id,
                model: request.model,
                adapter_version,
                messages: request.messages,
                sampling: request.sampling,
            },
            run_epoch: self.run_epoch,
            json_schema: request.json_schema,
            token_logprobs: request.token_logprobs,
            hint: request.hint,
            deadline: Some(
                self.hub
                    .now()
                    .saturating_add(i64::try_from(deadline_ms).unwrap_or(i64::MAX)),
            ),
        };
        let (mut events, guard) = self.hub.open(turn).map_err(|error| match error {
            OpenError::AlreadyOpen => InferenceError::Unsupported {
                capability: "two requests for one step at the same time".to_owned(),
            },
            OpenError::Version { version, current } => {
                failure(&TurnFailure::StaleAdapter { version, current })
            }
        })?;
        let first = timeout_at(deadline, events.recv())
            .await
            .map_err(|_| InferenceError::Deadline)?;
        let early = match first {
            Some(TurnEvent::Granted) => None,
            Some(TurnEvent::Settled(settled)) => Some(settled),
            Some(TurnEvent::Failed(error)) => return Err(failure(&error)),
            None => return Err(failure(&TurnFailure::Exhausted)),
        };
        let hub = Arc::clone(&self.hub);
        let answer = stream::once(async move {
            // Lives as long as the stream.
            let _guard = guard;
            let settled = match early {
                Some(settled) => settled,
                None => timeout_at(deadline, outcome(&mut events))
                    .await
                    .map_err(|_| InferenceError::Deadline)?
                    .map_err(|error| failure(&error))?,
            };
            chunks(&hub, settled)
        });
        let flat = answer.flat_map(|result| {
            let items: Vec<Result<CompletionChunk, InferenceError>> = match result {
                Ok(chunks) => chunks.into_iter().map(Ok).collect(),
                Err(error) => vec![Err(error)],
            };
            stream::iter(items)
        });
        Ok(Box::pin(flat))
    }

    /// Publishes the adapter to all workers, unless they already have it.
    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        if self.version(Some(adapter)).is_ok() {
            return Ok(());
        }
        let broadcast = broadcast_of(self.hub.job_id, adapter.clone(), self.hub.max_lag);
        self.hub
            .publish(broadcast)
            .await
            .map_err(|error| match error {
                ClusterError::Transport(cause) => InferenceError::Connect(cause),
                error => InferenceError::Adapter {
                    adapter: adapter.adapter_hash,
                    reason: error.to_string(),
                },
            })
    }

    /// Workers keep the two newest versions and unload older ones themselves, after the last
    /// turn that uses them. So there is nothing to do here.
    async fn unload_adapter(&self, _: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::error::Classify as _;

    use super::*;

    #[test]
    fn a_remote_error_keeps_its_retry_class() {
        for (error, class) in [
            (InferenceError::Deadline, ErrorClass::Cancelled),
            (
                InferenceError::Saturated { retry_after_ms: 1 },
                ErrorClass::Transient,
            ),
            (
                InferenceError::ContextOverflow {
                    needed: 2,
                    available: 1,
                },
                ErrorClass::Permanent,
            ),
        ] {
            let json = serde_json::to_string(&wire::report(&error)).unwrap();
            assert_eq!(remote_error(&json).class(), class, "{error}");
        }
        assert_eq!(remote_error("{").class(), ErrorClass::Transient);
    }
}
