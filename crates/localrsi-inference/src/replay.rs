//! Serves a recorded `transcripts.jsonl` (FR-096; format in `08`, section 2.6).

use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
use futures_util::stream;
use localrsi_types::{
    error::InferenceError,
    id::{ContentHash, StepId},
    inference::{
        BackendCapabilities, BackendKind, CompletionChunk, CompletionRequest, CompletionStream,
        FinishReason, InferenceBackend, LoraAdapterRef, ModelDescriptor, SeedSupport, TokenUsage,
    },
    redact::Redacted,
};
use serde::Deserialize;

use crate::fake::descriptor;

const SCHEMA_VERSION: u32 = 1;
/// One step with its output.
const LINE_MAX: u64 = 16 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum Record {
    Header {
        schema_version: u32,
    },
    Step {
        step_id: StepId,
        /// Redacted when it was recorded.
        output: Redacted<String>,
        usage: TokenUsage,
    },
    /// `stop`, `epoch` and `command` are for the scheduler.
    #[serde(other)]
    Other,
}

/// Keeps positions, not texts: a long run has hundreds of megabytes of output.
pub(crate) struct ReplayBackend {
    descriptor: ModelDescriptor,
    path: PathBuf,
    steps: HashMap<StepId, (u64, u64)>,
}

fn broken(line: usize, reason: &str) -> InferenceError {
    InferenceError::Protocol {
        reason: format!("transcript line {line}: {reason}"),
    }
}

/// Neither the path nor the message of the system, which contains it.
fn unreadable(error: &std::io::Error) -> InferenceError {
    InferenceError::Connect(format!("the transcript cannot be read: {}", error.kind()).into())
}

impl ReplayBackend {
    /// Reads the whole file once and checks every line.
    pub fn open(path: &Path) -> Result<Self, InferenceError> {
        let mut reader = BufReader::new(File::open(path).map_err(|error| unreadable(&error))?);
        let mut steps = HashMap::new();
        let (mut line, mut offset) = (Vec::new(), 0u64);
        for number in 1.. {
            line.clear();
            let mut limited = reader.by_ref().take(LINE_MAX);
            let read = limited
                .read_until(b'\n', &mut line)
                .map_err(|error| unreadable(&error))?;
            if read == 0 {
                break;
            }
            if read as u64 == LINE_MAX && line.last() != Some(&b'\n') {
                return Err(broken(number, "too long"));
            }
            let at = (offset, read as u64);
            offset += read as u64;
            if line.trim_ascii().is_empty() {
                continue;
            }
            // `serde_json` repeats values in its messages, so they are left out.
            let record =
                serde_json::from_slice(&line).map_err(|_| broken(number, "not a valid record"))?;
            match record {
                Record::Header { schema_version } if schema_version != SCHEMA_VERSION => {
                    return Err(broken(number, "unknown schema version"));
                }
                Record::Step { step_id, .. } => {
                    if steps.insert(step_id, at).is_some() {
                        return Err(broken(number, "a step appears twice"));
                    }
                }
                Record::Header { .. } | Record::Other => {}
            }
        }
        let mut descriptor = descriptor("replay", BackendKind::Replay);
        descriptor.capabilities = BackendCapabilities {
            batching: true,
            kv_4bit: false,
            prefix_cache: false,
            lora_hot_swap: true,
            token_logprobs: false,
            constrained_json: false,
            seed: SeedSupport::Supported,
        };
        Ok(Self {
            descriptor,
            path: path.to_owned(),
            steps,
        })
    }
}

fn read_step(
    path: &Path,
    (offset, length): (u64, u64),
    expected: StepId,
) -> Result<(Redacted<String>, TokenUsage), InferenceError> {
    let mut line = Vec::new();
    File::open(path)
        .and_then(|mut file| {
            file.seek(SeekFrom::Start(offset))?;
            file.take(length).read_to_end(&mut line)
        })
        .map_err(|error| unreadable(&error))?;
    match serde_json::from_slice(&line) {
        Ok(Record::Step {
            step_id,
            output,
            usage,
        }) if step_id == expected => Ok((output, usage)),
        _ => Err(InferenceError::Protocol {
            reason: "the transcript changed during the replay".to_owned(),
        }),
    }
}

#[async_trait]
impl InferenceBackend for ReplayBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        128
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    /// A step that was not recorded is a mismatch (ARC-45). The error is permanent and names it.
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let step = request.step_id;
        let unsupported = |capability: String| InferenceError::Unsupported { capability };
        if request.token_logprobs {
            return Err(unsupported("token_logprobs".to_owned()));
        }
        let at = *self
            .steps
            .get(&step)
            .ok_or_else(|| unsupported(format!("step {step}: it is not in the transcript")))?;
        let path = self.path.clone();
        let (output, usage) = tokio::task::spawn_blocking(move || read_step(&path, at, step))
            .await
            .map_err(|_| InferenceError::Protocol {
                reason: "reading the transcript was aborted".to_owned(),
            })??;
        let text = (!output.get().is_empty()).then_some(CompletionChunk::Text { delta: output });
        let end = CompletionChunk::Finished {
            reason: FinishReason::Stop,
            usage,
        };
        Ok(Box::pin(stream::iter(
            text.into_iter().chain([end]).map(Ok),
        )))
    }

    /// The recorded text already comes from the right adapter.
    async fn load_adapter(&self, _adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn unload_adapter(&self, _adapter: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

pub(crate) fn open(path: &Path) -> Result<Arc<dyn InferenceBackend>, InferenceError> {
    Ok(Arc::new(ReplayBackend::open(path)?))
}
