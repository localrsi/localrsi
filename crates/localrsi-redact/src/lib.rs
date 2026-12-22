//! Streaming secret and PII scanner, plus address classification.
//!
//! Scaffold: the scanner fails closed. Until it is written, any non-empty input is withheld as a
//! whole, so no caller can mistake unscanned text for clean text.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{borrow::Cow, net::IpAddr};

use localrsi_types::{error::RedactError, redact::*, schema};

const WITHHELD: &str = "[REDACTED:overflow]";

/// Stateless; one instance is shared by the whole process. Implements [`Redactor`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteRedactor;

fn report(bytes_scanned: usize) -> RedactionReport {
    let hits = if bytes_scanned == 0 {
        vec![]
    } else {
        vec![RedactionHit {
            class: SecretClass::Overflow,
            count: 1,
        }]
    };
    RedactionReport {
        schema_version: schema::REDACTION_REPORT,
        bytes_scanned: bytes_scanned as u64,
        hits,
    }
}

impl Redactor for ByteRedactor {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        let text = if input.is_empty() { input } else { WITHHELD };
        (Cow::Borrowed(text), report(input.len()))
    }

    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError> {
        Ok((format!("\"{WITHHELD}\""), report(raw.len())))
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        Box::new(WithheldStream { bytes: 0 })
    }
}

struct WithheldStream {
    bytes: usize,
}

impl RedactionStream for WithheldStream {
    fn push(&mut self, chunk: &[u8], _: &mut Vec<u8>) -> Result<(), RedactError> {
        self.bytes = self.bytes.saturating_add(chunk.len());
        Ok(())
    }

    fn finish(self: Box<Self>, out: &mut Vec<u8>) -> RedactionReport {
        if self.bytes > 0 {
            out.extend_from_slice(WITHHELD.as_bytes());
        }
        report(self.bytes)
    }
}

/// Spec `04` §8 address rules. Pure classification: this module never resolves or connects.
pub mod net {
    use super::IpAddr;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum AddressClass {
        Public,
        Loopback,
        Private,
        /// Link-local or cloud metadata. Always refused.
        LinkLocal,
        /// Unspecified, multicast, broadcast or reserved. Always refused.
        Reserved,
    }

    /// Unwraps IPv4 embedded in IPv6 before classifying (NET-05).
    ///
    /// Scaffold: fails closed. Every address is `Reserved`, which is always refused.
    #[must_use]
    pub fn classify(_address: IpAddr) -> AddressClass {
        AddressClass::Reserved
    }

    /// The address to pin, or `None` if **any** candidate is refused (NET-04).
    #[must_use]
    pub fn select(candidates: &[IpAddr]) -> Option<IpAddr> {
        let refused = |address: &IpAddr| {
            matches!(
                classify(*address),
                AddressClass::LinkLocal | AddressClass::Reserved
            )
        };
        if candidates.iter().any(refused) {
            return None;
        }
        candidates.first().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unscanned_text_never_passes_through() {
        let secret = "password=hunter2";
        let (text, found) = ByteRedactor.redact_str(secret);
        assert!(!text.contains("hunter2") && !found.is_clean());
        assert!(
            !ByteRedactor
                .redact_json(secret)
                .unwrap()
                .0
                .contains("hunter2")
        );
        let mut stream = ByteRedactor.stream();
        let mut out = Vec::new();
        stream.push(b"password=hun", &mut out).unwrap();
        stream.push(b"ter2", &mut out).unwrap();
        assert!(!stream.finish(&mut out).is_clean());
        assert_eq!(out, WITHHELD.as_bytes());
    }

    #[test]
    fn no_address_is_accepted_yet() {
        assert_eq!(net::select(&["8.8.8.8".parse().unwrap()]), None);
        assert_eq!(net::select(&[]), None);
    }
}
