//! Linear-time secret and PII redaction, and the type that proves it happened.

use std::{borrow::Cow, fmt};

use serde::{Deserialize, Serialize};

use crate::error::RedactError;

/// Classes in the `[REDACTED:<class>]` marker (spec `04` RED-05).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretClass {
    Pem,
    Auth,
    Cookie,
    Kv,
    Url,
    Jwt,
    Vendor,
    /// Undecided at the hold limit, so redacted.
    Overflow,
}

/// Counts only. Offsets and matched text are never reported.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RedactionReport {
    pub schema_version: u32,
    pub bytes_scanned: u64,
    /// Sorted by class; classes with zero hits are omitted.
    pub hits: Vec<RedactionHit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionHit {
    pub class: SecretClass,
    pub count: u64,
}

impl RedactionReport {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.hits.is_empty()
    }
}

/// Text that has been through a [`Redactor`] (FR-030).
///
/// Every sink (model requests, transcripts, receipts, events, logs, HTTP bodies) takes this
/// type, so passing a raw `String` does not compile. The constructors below are the only way
/// in. `Deserialize` is implemented because every serialized value was already redacted.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Redacted<T>(T);

impl<T> Redacted<T> {
    pub const fn get(&self) -> &T {
        &self.0
    }

    pub fn into_inner(self) -> T {
        self.0
    }
}

impl Redacted<String> {
    #[must_use]
    pub fn text(redactor: &dyn Redactor, raw: &str) -> Self {
        Self(redactor.redact_str(raw).0.into_owned())
    }

    /// Redacts keys' values and strings of a JSON document. The result is valid JSON text.
    pub fn json(redactor: &dyn Redactor, raw: &str) -> Result<Self, RedactError> {
        Ok(Self(redactor.redact_json(raw)?.0))
    }

    /// For compiled-in text such as prompt templates and fixed error messages.
    #[must_use]
    pub fn literal(text: &'static str) -> Self {
        Self(text.to_owned())
    }
}

impl<T: fmt::Display> fmt::Display for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<T: fmt::Debug> fmt::Debug for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Worst case `O(n)` in input length for every method.
pub trait Redactor: Send + Sync {
    /// Borrows when nothing matched, so clean text costs no allocation.
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport);

    /// Token-level rewrite with an explicit stack; 100,000 nesting levels succeed. It never
    /// builds a `serde_json::Value` (RED-41).
    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError>;

    /// Starts a scan over a byte stream whose secrets may straddle chunk boundaries.
    fn stream(&self) -> Box<dyn RedactionStream>;
}

/// Output is independent of chunk boundaries. Holds at most 64 KiB of undecided input
/// (RED-03), allocated only while a match is undecided.
pub trait RedactionStream: Send {
    fn push(&mut self, chunk: &[u8], out: &mut Vec<u8>) -> Result<(), RedactError>;
    fn finish(self: Box<Self>, out: &mut Vec<u8>) -> RedactionReport;
}
