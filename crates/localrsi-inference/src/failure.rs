//! What went wrong, before it becomes an [`InferenceError`].

use std::time::Duration;

use localrsi_types::{error::InferenceError, redact::Redacted};
use serde_json::Value;

use crate::{breaker::Verdict, scrub::Scrubber, transport::HttpError};

/// Raw text only in variants that [`Failure::into_error`] scrubs.
#[derive(Debug)]
pub(crate) enum Failure {
    Connect(String),
    /// The connection broke before or inside the response.
    Reset(String),
    Stalled {
        waiting_for: &'static str,
        limit: Duration,
    },
    OutOfMemory {
        status: u16,
        message: Redacted<String>,
    },
    Status {
        status: u16,
        message: Redacted<String>,
        retry_after: Option<Duration>,
    },
    Context {
        needed: u32,
        available: u32,
    },
    Protocol(String),
    Deadline,
    /// The router is shutting down.
    Shutdown,
    CircuitOpen(CircuitOpen),
    /// Refused by this crate before anything was sent.
    Refused(InferenceError),
}

/// Cause of [`InferenceError::Connect`] while the breaker of an endpoint is open. No request was
/// sent, so a scheduler must not count it as a try (`08`, section 8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CircuitOpen {
    pub retry_after_ms: u64,
}

impl std::fmt::Display for CircuitOpen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "circuit breaker is open for {} ms", self.retry_after_ms)
    }
}

impl std::error::Error for CircuitOpen {}

pub(crate) fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

impl From<HttpError> for Failure {
    fn from(error: HttpError) -> Self {
        match error {
            HttpError::Connect(text) => Self::Connect(text),
            HttpError::Reset(text) => Self::Reset(text),
            HttpError::Malformed(text) => Self::Protocol(text.to_owned()),
        }
    }
}

impl Failure {
    pub fn into_error(self, scrubber: &Scrubber) -> InferenceError {
        match self {
            Self::Connect(text) => InferenceError::Connect(scrubber.cause(&text)),
            Self::Reset(text) => {
                InferenceError::Connect(scrubber.cause(&format!("connection lost: {text}")))
            }
            Self::Stalled { waiting_for, limit } => InferenceError::Connect(scrubber.cause(
                &format!("stalled: no {waiting_for} within {} ms", millis(limit)),
            )),
            Self::OutOfMemory { status, message } => InferenceError::Http { status, message },
            Self::Status {
                status: 429,
                retry_after,
                ..
            } => InferenceError::Saturated {
                retry_after_ms: millis(retry_after.unwrap_or(Duration::from_secs(1))),
            },
            Self::Status {
                status: 503 | 529,
                retry_after: Some(wait),
                ..
            } => InferenceError::Saturated {
                retry_after_ms: millis(wait),
            },
            Self::Status {
                status, message, ..
            } => InferenceError::Http { status, message },
            Self::Context { needed, available } => {
                InferenceError::ContextOverflow { needed, available }
            }
            Self::Protocol(text) => InferenceError::Protocol {
                reason: scrubber.text(&text).into_inner(),
            },
            Self::Deadline | Self::Shutdown => InferenceError::Deadline,
            Self::CircuitOpen(open) => InferenceError::Connect(Box::new(open)),
            Self::Refused(error) => error,
        }
    }

    /// `08`, section 8.3. Running out of memory is answered by fewer slots, and 4xx shows that
    /// the server is alive.
    pub fn verdict(&self) -> Verdict {
        match self {
            Self::Connect(_)
            | Self::Reset(_)
            | Self::Stalled { .. }
            | Self::Protocol(_)
            | Self::Deadline => Verdict::Failure,
            Self::Status { status, .. } if *status >= 500 => Verdict::Failure,
            Self::Status { .. }
            | Self::OutOfMemory { .. }
            | Self::Context { .. }
            | Self::Shutdown
            | Self::CircuitOpen(_)
            | Self::Refused(_) => Verdict::Neutral,
        }
    }

    /// Worth another try from here. A stall is not: it has cost the first-token limit already.
    pub fn retryable(&self) -> bool {
        match self {
            Self::Connect(_) | Self::Reset(_) | Self::OutOfMemory { .. } => true,
            Self::Status { status, .. } => matches!(status, 429 | 502 | 503 | 504 | 529),
            _ => false,
        }
    }

    /// Whether the provider may charge for a request that ended like this before any output. An
    /// error status is an answer: nothing was generated.
    pub fn may_be_billed(&self) -> bool {
        matches!(
            self,
            Self::Reset(_)
                | Self::Stalled { .. }
                | Self::Protocol(_)
                | Self::Deadline
                | Self::Shutdown
        )
    }

    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Status { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

/// Reads an error body, or the `error` value of a stream event.
pub(crate) fn from_response(
    status: u16,
    body: &str,
    retry_after: Option<Duration>,
    context_tokens: u32,
    scrubber: &Scrubber,
) -> Failure {
    let json: Value = serde_json::from_str(body).unwrap_or_default();
    // OpenAI and `llama.cpp` nest an object, `mlx-lm` sends a string, vLLM once had a flat one.
    let error = json.get("error").unwrap_or(&json);
    let raw = error
        .as_str()
        .or_else(|| error.get("message")?.as_str())
        .unwrap_or(body);
    let kind = error
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let lower = raw.to_ascii_lowercase();
    let says = |parts: &[&str]| parts.iter().any(|part| lower.contains(part));

    if kind == "exceed_context_size_error"
        || (matches!(status, 400 | 413 | 422)
            && says(&["context length", "context size", "context window"]))
    {
        let number = |key: &str| error.get(key)?.as_u64().map(saturate);
        let available = number("n_ctx").unwrap_or(context_tokens);
        let needed = number("n_prompt_tokens")
            .or_else(|| numbers(raw).filter(|n| *n > available).max())
            .unwrap_or(available.saturating_add(1));
        return Failure::Context { needed, available };
    }
    let message = scrubber.text(raw);
    // Not for 401 and 403, whose texts come from gateways. `mlx-lm` answers 404 when generation
    // fails, so other 4xx codes count.
    if !matches!(status, 401 | 403 | 429)
        && says(&[
            "out of memory",
            "outofmemory",
            "insufficient memory",
            "failed to allocate",
            "free space in the kv cache",
        ])
    {
        return Failure::OutOfMemory { status, message };
    }
    Failure::Status {
        status,
        message,
        retry_after,
    }
}

pub(crate) fn saturate(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn numbers(text: &str) -> impl Iterator<Item = u32> {
    text.split(|c: char| !c.is_ascii_digit())
        .filter_map(|digits| digits.parse().ok())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use localrsi_redact::ByteRedactor;
    use localrsi_types::error::{Classify, ErrorClass};

    use super::*;

    fn read(status: u16, body: &str) -> Failure {
        let scrubber = Scrubber {
            redactor: Arc::new(ByteRedactor),
            key: None,
        };
        from_response(status, body, None, 4096, &scrubber)
    }

    #[test]
    fn error_bodies_of_the_known_servers() {
        for (status, body, needed) in [
            (
                400,
                r#"{"error":{"code":400,"type":"exceed_context_size_error","message":"too long","n_prompt_tokens":9000,"n_ctx":4096}}"#,
                9000,
            ),
            (
                400,
                r#"{"object":"error","message":"This model's maximum context length is 4096 tokens. However, you requested 5120 tokens","code":400}"#,
                5120,
            ),
            (
                400,
                r#"{"error":"prompt exceeds the context window"}"#,
                4097,
            ),
        ] {
            assert!(
                matches!(read(status, body), Failure::Context { needed: n, available: 4096 } if n == needed),
                "{body}"
            );
        }
        for (status, body) in [
            (
                500,
                r#"{"error":{"message":"CUDA out of memory. Tried to allocate 2 GiB"}}"#,
            ),
            (
                404,
                r#"{"error":"[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)"}"#,
            ),
            (500, "failed to find free space in the KV cache"),
        ] {
            assert!(
                matches!(read(status, body), Failure::OutOfMemory { .. }),
                "{body}"
            );
        }
        assert!(matches!(
            read(401, r#"{"error":{"message":"Invalid API Key"}}"#),
            Failure::Status { status: 401, .. }
        ));
        assert!(matches!(
            read(502, "<html>"),
            Failure::Status { status: 502, .. }
        ));
    }

    #[test]
    fn classes_match_what_the_scheduler_should_do() {
        let scrubber = Scrubber {
            redactor: Arc::new(ByteRedactor),
            key: None,
        };
        let class = |failure: Failure| failure.into_error(&scrubber).class();
        assert_eq!(class(read(429, "")), ErrorClass::Transient);
        assert_eq!(class(read(500, "")), ErrorClass::Transient);
        assert_eq!(class(read(401, "")), ErrorClass::Permanent);
        assert_eq!(class(Failure::Reset(String::new())), ErrorClass::Transient);
        assert_eq!(class(Failure::Shutdown), ErrorClass::Cancelled);
        assert_eq!(read(429, "").verdict(), Verdict::Neutral);
        assert_eq!(read(503, "").verdict(), Verdict::Failure);
        assert_eq!(Failure::Deadline.verdict(), Verdict::Failure);
    }
}
