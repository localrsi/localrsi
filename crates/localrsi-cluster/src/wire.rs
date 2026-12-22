//! `cluster.proto` to typed values and back. Everything from the network is checked here:
//! wrong lengths, unknown enum values and non-finite numbers give `INVALID_ARGUMENT`.

use localrsi_types::{
    cluster::{Rollout, RolloutBatch, RolloutTask},
    error::{Classify, ErrorReport, InferenceError},
    id::{ContentHash, NodeId},
    inference::{ChatMessage, ChatRole, FinishReason, ModelDescriptor, SamplingParams, TokenTrace},
    num::FiniteF64,
    redact::Redacted,
    schema,
};
use serde::{Deserialize, Serialize};
use tonic::Status;

use crate::{lease::LeaseToken, proto};

/// Rollouts in one message. A batch of 50 KB has far fewer.
const ROLLOUTS_MAX: usize = 1_024;

pub(crate) fn invalid(what: &str) -> Status {
    Status::invalid_argument(format!("invalid {what}"))
}

pub(crate) fn id16(bytes: &[u8], what: &str) -> Result<[u8; 16], Status> {
    bytes.try_into().map_err(|_| invalid(what))
}

pub(crate) fn hash32(bytes: &[u8], what: &str) -> Result<ContentHash, Status> {
    bytes.try_into().map(ContentHash).map_err(|_| invalid(what))
}

/// For text that the other side redacted before it was serialized. `Redacted` can be
/// deserialized for this case.
pub(crate) fn received(text: String) -> Result<Redacted<String>, Status> {
    serde_json::from_value(serde_json::Value::String(text)).map_err(|_| invalid("text"))
}

impl From<LeaseToken> for proto::LeaseToken {
    fn from(token: LeaseToken) -> Self {
        Self {
            run_epoch: token.run_epoch,
            lease_epoch: token.lease_epoch,
        }
    }
}

pub(crate) fn token(token: Option<proto::LeaseToken>) -> Result<LeaseToken, Status> {
    let token = token.ok_or_else(|| invalid("token"))?;
    Ok(LeaseToken {
        run_epoch: token.run_epoch,
        lease_epoch: token.lease_epoch,
    })
}

/// `of_parts("localrsi.blob.v1", [text])`.
pub(crate) fn blob_hash(text: &str) -> ContentHash {
    ContentHash::of_parts("localrsi.blob.v1", &[text.as_bytes()])
}

const ROLES: [(ChatRole, &str); 4] = [
    (ChatRole::System, "system"),
    (ChatRole::User, "user"),
    (ChatRole::Assistant, "assistant"),
    (ChatRole::Tool, "tool"),
];

fn role_name(role: ChatRole) -> &'static str {
    ROLES
        .iter()
        .find(|(known, _)| *known == role)
        .map_or("user", |(_, name)| name)
}

pub(crate) fn finish_to_wire(finish: FinishReason) -> proto::FinishReason {
    match finish {
        FinishReason::Stop => proto::FinishReason::Stop,
        FinishReason::Length => proto::FinishReason::Length,
        FinishReason::ToolCall => proto::FinishReason::ToolCall,
    }
}

pub(crate) fn finish_from_wire(value: i32) -> Result<FinishReason, Status> {
    match proto::FinishReason::try_from(value) {
        Ok(proto::FinishReason::Stop) => Ok(FinishReason::Stop),
        Ok(proto::FinishReason::Length) => Ok(FinishReason::Length),
        Ok(proto::FinishReason::ToolCall) => Ok(FinishReason::ToolCall),
        Ok(proto::FinishReason::Unspecified) | Err(_) => Err(invalid("finish reason")),
    }
}

pub(crate) fn task_to_wire(task: &RolloutTask, lease_ms: u32) -> proto::RolloutTask {
    let sampling = &task.sampling;
    proto::RolloutTask {
        step_id: task.step_id.0.to_vec(),
        model: task.model.clone(),
        adapter_version: task.adapter_version,
        messages: task
            .messages
            .iter()
            .map(|message| proto::Message {
                role: role_name(message.role).to_owned(),
                content: message.content.get().clone(),
                tool_call_id: message.tool_call_id.clone(),
            })
            .collect(),
        sampling: Some(proto::Sampling {
            temperature: sampling.temperature.get(),
            top_p: sampling.top_p.get(),
            max_tokens: sampling.max_tokens,
            stop: sampling.stop.clone(),
            seed: sampling.seed,
        }),
        lease_ms,
    }
}

pub(crate) fn task_from_wire(task: proto::RolloutTask) -> Result<RolloutTask, Status> {
    let sampling = task.sampling.ok_or_else(|| invalid("sampling"))?;
    let finite = |value| FiniteF64::new(value).map_err(|_| invalid("sampling"));
    Ok(RolloutTask {
        step_id: localrsi_types::id::StepId(id16(&task.step_id, "step ID")?),
        model: task.model,
        adapter_version: task.adapter_version,
        messages: task
            .messages
            .into_iter()
            .map(|message| {
                let role = ROLES
                    .iter()
                    .find(|(_, name)| *name == message.role)
                    .ok_or_else(|| invalid("role"))?
                    .0;
                Ok(ChatMessage {
                    role,
                    content: received(message.content)?,
                    tool_call_id: message.tool_call_id,
                })
            })
            .collect::<Result<_, Status>>()?,
        sampling: SamplingParams {
            temperature: finite(sampling.temperature)?,
            top_p: finite(sampling.top_p)?,
            max_tokens: sampling.max_tokens,
            stop: sampling.stop,
            seed: sampling.seed,
        },
    })
}

/// Stands in for `Rollout::prompt_tokens_hash`: `InferenceBackend` does not report the rendered
/// prompt token IDs, so this hashes the messages that were rendered. Both sides compute it, which
/// catches a prompt that was changed or mixed up on the way. A different tokenizer is caught by
/// the check in `WorkerHello`.
pub(crate) fn prompt_hash(messages: &[ChatMessage]) -> ContentHash {
    let mut parts: Vec<&[u8]> = Vec::with_capacity(messages.len() * 3);
    for message in messages {
        parts.push(role_name(message.role).as_bytes());
        parts.push(message.content.get().as_bytes());
        parts.push(message.tool_call_id.as_deref().unwrap_or("").as_bytes());
    }
    ContentHash::of_parts("localrsi.prompt_messages.v1", &parts)
}

pub(crate) fn rollout_to_wire(rollout: &Rollout) -> proto::Rollout {
    proto::Rollout {
        step_id: rollout.step_id.0.to_vec(),
        prompt_tokens_hash: rollout.prompt_tokens_hash.0.to_vec(),
        tokens: rollout.completion.tokens().to_vec(),
        logprobs: rollout.completion.logprobs().to_vec(),
        finish: finish_to_wire(rollout.finish).into(),
    }
}

pub(crate) fn rollout_from_wire(rollout: proto::Rollout) -> Result<Rollout, Status> {
    Ok(Rollout {
        step_id: localrsi_types::id::StepId(id16(&rollout.step_id, "step ID")?),
        prompt_tokens_hash: hash32(&rollout.prompt_tokens_hash, "prompt hash")?,
        // Equal lengths, finite, at most zero.
        completion: TokenTrace::new(rollout.tokens, rollout.logprobs)
            .map_err(|_| invalid("token trace"))?,
        finish: finish_from_wire(rollout.finish)?,
    })
}

pub(crate) fn batch_to_wire(batch: &RolloutBatch) -> proto::RolloutBatch {
    proto::RolloutBatch {
        schema_version: batch.schema_version,
        batch_id: batch.batch_id.0.to_vec(),
        job_id: batch.job_id.0.to_vec(),
        adapter_version: batch.adapter_version,
        adapter_hash: batch.adapter_hash.map(|hash| hash.0.to_vec()),
        tokenizer_hash: batch.tokenizer_hash.0.to_vec(),
        rollouts: batch.rollouts.iter().map(rollout_to_wire).collect(),
        generation_ms: batch.generation_ms,
    }
}

/// `node` comes from the client certificate.
pub(crate) fn batch_from_wire(
    batch: proto::RolloutBatch,
    node: NodeId,
) -> Result<RolloutBatch, Status> {
    schema::check("rollout batch", batch.schema_version, schema::ROLLOUT_BATCH)
        .map_err(|_| invalid("schema version"))?;
    if batch.rollouts.is_empty() || batch.rollouts.len() > ROLLOUTS_MAX {
        return Err(invalid("number of rollouts"));
    }
    Ok(RolloutBatch {
        schema_version: batch.schema_version,
        batch_id: localrsi_types::id::BatchId(id16(&batch.batch_id, "batch ID")?),
        job_id: localrsi_types::id::TrainingJobId(id16(&batch.job_id, "job ID")?),
        node_id: node,
        adapter_version: batch.adapter_version,
        adapter_hash: batch
            .adapter_hash
            .map(|hash| hash32(&hash, "adapter hash"))
            .transpose()?,
        tokenizer_hash: hash32(&batch.tokenizer_hash, "tokenizer hash")?,
        rollouts: batch
            .rollouts
            .into_iter()
            .map(rollout_from_wire)
            .collect::<Result<_, _>>()?,
        generation_ms: batch.generation_ms,
    })
}

/// Identity of a base model. Without the hash of its weight files only the catalog name can be
/// compared, under another domain, so it never equals a real weights hash. Such a node serves the
/// base model but no adapter, because nobody can tell which weights the adapter would meet.
pub(crate) fn base_hash(model: &ModelDescriptor) -> ContentHash {
    model.weights_hash.unwrap_or_else(|| {
        ContentHash::of_parts("localrsi.unverified_base.v1", &[model.id.as_bytes()])
    })
}

/// `ModelDescriptor` has no tokenizer hash. A tokenizer ships with its base model, so this
/// default is derived from the base. `WorkerOptions::tokenizer_hash` replaces it.
pub(crate) fn tokenizer_hash(base: ContentHash) -> ContentHash {
    ContentHash::of_parts("localrsi.tokenizer_of_base.v1", &[&base.0])
}

/// One structured tool call inside `TurnOutput::text`, which is the only text field of a result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WireToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

const CALL_OPEN: &str = "\n<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";

pub(crate) fn push_tool_call(text: &mut String, call: &WireToolCall) -> Result<(), Status> {
    let json = serde_json::to_string(call).map_err(|_| invalid("tool call"))?;
    text.push_str(CALL_OPEN);
    text.push_str(&json);
    text.push_str(CALL_CLOSE);
    Ok(())
}

/// Takes the calls off the end of `text`. Text that only looks like a call stays text.
pub(crate) fn split_tool_calls(text: &str) -> (&str, Vec<WireToolCall>) {
    let (mut rest, mut calls) = (text, vec![]);
    while let Some(body) = rest.strip_suffix(CALL_CLOSE)
        && let Some(start) = body.rfind(CALL_OPEN)
        && let Ok(call) = serde_json::from_str(&body[start + CALL_OPEN.len()..])
    {
        calls.push(call);
        rest = &rest[..start];
    }
    calls.reverse();
    (rest, calls)
}

pub(crate) fn report(error: &InferenceError) -> ErrorReport {
    let code = match error {
        InferenceError::NotImplemented(_) => "not_implemented",
        InferenceError::Connect(_) => "connect",
        InferenceError::Http { .. } => "http",
        InferenceError::EgressDenied { .. } => "egress_denied",
        InferenceError::Saturated { .. } => "saturated",
        InferenceError::ContextOverflow { .. } => "context_overflow",
        InferenceError::Unsupported { .. } => "unsupported",
        InferenceError::Protocol { .. } => "protocol",
        InferenceError::Adapter { .. } => "adapter",
        InferenceError::Deadline => "deadline",
    };
    let message = match error {
        // Already redacted.
        InferenceError::Http { message, .. } => message.clone(),
        // The text of other errors can hold a URL or a path of the worker. The code says enough.
        _ => Redacted::literal("the worker's backend failed"),
    };
    ErrorReport {
        schema_version: schema::ERROR_REPORT,
        class: error.class(),
        code: format!("inference.{code}"),
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rollout(tokens: Vec<u32>, logprobs: Vec<f32>) -> proto::Rollout {
        proto::Rollout {
            step_id: vec![1; 16],
            prompt_tokens_hash: vec![2; 32],
            tokens,
            logprobs,
            finish: proto::FinishReason::Stop.into(),
        }
    }

    fn batch() -> proto::RolloutBatch {
        proto::RolloutBatch {
            schema_version: 1,
            batch_id: vec![3; 16],
            job_id: vec![4; 16],
            adapter_version: 9,
            adapter_hash: Some(vec![5; 32]),
            tokenizer_hash: vec![6; 32],
            rollouts: vec![rollout(vec![1, 2], vec![-0.5, 0.0])],
            generation_ms: 60,
        }
    }

    #[test]
    fn a_batch_round_trips_and_its_node_comes_from_the_caller() {
        let node = NodeId([9; 16]);
        let typed = batch_from_wire(batch(), node).unwrap();
        assert_eq!(typed.node_id, node);
        assert_eq!(batch_to_wire(&typed), batch());
    }

    #[test]
    fn bad_batches_are_invalid_arguments() {
        let check = |change: &dyn Fn(&mut proto::RolloutBatch)| {
            let mut bad = batch();
            change(&mut bad);
            let error = batch_from_wire(bad, NodeId([0; 16])).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
        };
        check(&|batch| batch.schema_version = 2);
        check(&|batch| batch.schema_version = 0);
        check(&|batch| batch.batch_id = vec![1; 15]);
        check(&|batch| batch.job_id = vec![]);
        check(&|batch| batch.adapter_hash = Some(vec![]));
        check(&|batch| batch.tokenizer_hash = vec![1; 33]);
        check(&|batch| batch.rollouts.clear());
        check(&|batch| batch.rollouts[0].finish = 0);
        check(&|batch| batch.rollouts[0].finish = 77);
        for logprobs in [
            vec![-0.5],
            vec![-0.5, f32::NAN],
            vec![-0.5, f32::NEG_INFINITY],
            vec![-0.5, 0.1],
        ] {
            check(&|batch| batch.rollouts[0].logprobs.clone_from(&logprobs));
        }
    }

    #[test]
    fn a_task_round_trips_with_tool_messages() {
        let task = RolloutTask {
            step_id: localrsi_types::id::StepId([1; 16]),
            model: "m".to_owned(),
            adapter_version: 3,
            messages: vec![
                ChatMessage {
                    role: ChatRole::System,
                    content: Redacted::literal("be exact"),
                    tool_call_id: None,
                },
                ChatMessage {
                    role: ChatRole::Tool,
                    content: Redacted::literal("42"),
                    tool_call_id: Some("c1".to_owned()),
                },
            ],
            sampling: SamplingParams {
                temperature: FiniteF64::new(0.7).unwrap(),
                top_p: FiniteF64::new(0.9).unwrap(),
                max_tokens: 5,
                stop: vec!["x".to_owned()],
                seed: Some(4),
            },
        };
        let wire = task_to_wire(&task, 6_000);
        assert_eq!(task_from_wire(wire.clone()).unwrap(), task);
        let mut bad = wire.clone();
        bad.messages[0].role = "root".to_owned();
        assert!(task_from_wire(bad).is_err());
        let mut bad = wire;
        bad.sampling.as_mut().unwrap().top_p = f64::NAN;
        assert!(task_from_wire(bad).is_err());

        let mut other = task.messages.clone();
        other[1].content = Redacted::literal("43");
        assert_ne!(prompt_hash(&task.messages), prompt_hash(&other));
    }

    #[test]
    fn tool_calls_survive_the_text_field() {
        let call = |id: &str| WireToolCall {
            id: id.to_owned(),
            name: "run_sql".to_owned(),
            arguments: r#"{"sql":"SELECT '</tool_call>'"}"#.to_owned(),
        };
        let mut text = "thinking".to_owned();
        push_tool_call(&mut text, &call("a")).unwrap();
        push_tool_call(&mut text, &call("b")).unwrap();
        assert_eq!(
            split_tool_calls(&text),
            ("thinking", vec![call("a"), call("b")])
        );
        for plain in ["", "no call", "\n<tool_call>not json</tool_call>"] {
            assert_eq!(split_tool_calls(plain), (plain, vec![]));
        }
    }

    #[test]
    fn an_error_report_holds_no_text_of_the_worker() {
        let error = InferenceError::Connect("http://10.0.0.9:1 refused".into());
        let report = report(&error);
        assert_eq!(report.code, "inference.connect");
        assert!(!report.message.get().contains("10.0.0.9"));
    }
}
