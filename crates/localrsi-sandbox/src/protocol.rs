//! Messages between the parent and a worker: a `u32` length, little endian, then JSON.

use localrsi_types::{
    error::{SandboxError, SandboxLimitKind},
    sandbox::SandboxLimits,
};
use serde_json::{Value, json};

/// Above any scaffold message. The output limit of a transform is enforced separately.
pub(crate) const MAX_MESSAGE: u32 = 17 << 20;

/// Exit code of the allocator when the hard memory limit is reached (`monty-alloc`).
pub(crate) const OOM_EXIT_CODE: i32 = monty_types::OOM_EXIT_CODE;

pub(crate) struct Job(pub(crate) Vec<u8>);

impl Job {
    pub(crate) fn evaluate(source: &str, limits: &SandboxLimits) -> Result<Self, SandboxError> {
        // SBX-07: refused before a worker sees it.
        if source.len() > 64 * 1024 {
            return Err(SandboxError::Limit {
                limit: SandboxLimitKind::Source,
            });
        }
        Ok(Self(
            json!({ "source": source, "limits": limits })
                .to_string()
                .into_bytes(),
        ))
    }

    pub(crate) fn abort() -> Self {
        Self(json!({ "abort": true }).to_string().into_bytes())
    }
}

/// What a worker answers. Exception text stays in the worker, because it is not redacted.
pub(crate) enum Reply {
    Value(String),
    Limit(SandboxLimitKind),
    Syntax,
    Raised(String),
}

impl Reply {
    pub(crate) fn encode(&self) -> Vec<u8> {
        match self {
            Self::Value(text) => json!({ "value": text }),
            Self::Limit(limit) => json!({ "limit": limit }),
            Self::Syntax => json!({ "syntax": true }),
            Self::Raised(exception) => json!({ "raised": exception }),
        }
        .to_string()
        .into_bytes()
    }

    /// `None` for anything a worker would not send.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let message: Value = serde_json::from_slice(bytes).ok()?;
        if let Some(text) = message.get("value").and_then(Value::as_str) {
            return Some(Self::Value(text.to_owned()));
        }
        if let Some(limit) = message.get("limit") {
            return serde_json::from_value(limit.clone()).ok().map(Self::Limit);
        }
        if message.get("syntax").is_some() {
            return Some(Self::Syntax);
        }
        let exception = message.get("raised").and_then(Value::as_str)?;
        Some(Self::Raised(exception.to_owned()))
    }
}
