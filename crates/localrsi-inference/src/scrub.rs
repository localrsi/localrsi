//! Text from a server or a library, made safe to show (FR-030).

use std::{borrow::Cow, fmt, sync::Arc};

use localrsi_types::{
    error::Cause,
    redact::{Redacted, RedactionReport, RedactionStream, Redactor},
};

use crate::ApiKey;

const MARKER: &str = "[REDACTED:auth]";
/// Longest message in an error.
const MESSAGE_MAX: usize = 1024;
/// A provider may echo part of a rejected key, so a match on its start is enough.
const KEY_PREFIX: usize = 8;

pub(crate) struct Scrubber {
    pub redactor: Arc<dyn Redactor>,
    pub key: Option<ApiKey>,
}

impl Scrubber {
    /// Removes our own key by value and every other secret by pattern, then shortens.
    pub fn text(&self, raw: &str) -> Redacted<String> {
        let clean = self.without_key(raw);
        let clean = self.redactor.redact_str(&clean).0;
        // Cut after redaction: half a secret is not recognized.
        let end = clean.floor_char_boundary(MESSAGE_MAX);
        Redacted::text(self.redactor.as_ref(), &clean[..end])
    }

    pub fn cause(&self, raw: &str) -> Cause {
        Box::new(Detail(self.text(raw)))
    }

    fn without_key<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        let Some(key) = self.key.as_ref().map(ApiKey::expose) else {
            return Cow::Borrowed(raw);
        };
        let mut text = Cow::Borrowed(raw);
        if text.contains(key) {
            text = Cow::Owned(text.replace(key, MARKER));
        }
        match key.get(..KEY_PREFIX) {
            Some(prefix) if text.contains(prefix) => Cow::Owned(cut_words(&text, prefix)),
            _ => text,
        }
    }
}

/// Replaces every word that contains `prefix`, from there to its end.
fn cut_words(text: &str, prefix: &str) -> String {
    let ends =
        |c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ',' | ';' | '\\');
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(prefix) {
        out.push_str(&rest[..start]);
        out.push_str(MARKER);
        let tail = &rest[start + prefix.len()..];
        rest = tail.find(ends).map_or("", |end| &tail[end..]);
    }
    out.push_str(rest);
    out
}

/// The only cause this crate puts into an [`InferenceError`](localrsi_types::error::InferenceError),
/// besides [`CircuitOpen`](crate::CircuitOpen). Library errors are never wrapped: they can hold
/// URLs and headers.
#[derive(Debug)]
struct Detail(Redacted<String>);

impl fmt::Display for Detail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Detail {}

/// Redacts generated text while it streams.
pub(crate) struct TextOut {
    stream: Option<Box<dyn RedactionStream>>,
    /// Redacted bytes that end inside a character.
    ready: Vec<u8>,
}

impl TextOut {
    pub fn new(redactor: &dyn Redactor) -> Self {
        Self {
            stream: Some(redactor.stream()),
            ready: Vec::new(),
        }
    }

    /// Text that is decided by now. May lag the input by an undecided secret.
    pub fn push(&mut self, text: &str) -> Result<Option<Redacted<String>>, String> {
        if let Some(stream) = &mut self.stream {
            stream
                .push(text.as_bytes(), &mut self.ready)
                .map_err(|error| error.to_string())?;
        }
        Ok(self.take(false))
    }

    pub fn finish(&mut self) -> Option<Redacted<String>> {
        if let Some(stream) = self.stream.take() {
            stream.finish(&mut self.ready);
        }
        self.take(true)
    }

    fn take(&mut self, at_end: bool) -> Option<Redacted<String>> {
        let end = match std::str::from_utf8(&self.ready) {
            Err(error) if !at_end && error.error_len().is_none() => error.valid_up_to(),
            _ => self.ready.len(),
        };
        if end == 0 {
            return None;
        }
        let rest = self.ready.split_off(end);
        let bytes = std::mem::replace(&mut self.ready, rest);
        Some(Redacted::text(
            &AlreadyRedacted,
            &String::from_utf8_lossy(&bytes),
        ))
    }
}

/// Wraps the output of a [`RedactionStream`]. A second scan would start in the middle of a word
/// and could redact `token=1` out of `mytoken=1`, so the result would depend on chunk borders
/// (FR-028). Private to this module: nothing but [`TextOut`] may use it.
struct AlreadyRedacted;

impl Redactor for AlreadyRedacted {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        (Cow::Borrowed(input), RedactionReport::default())
    }

    fn redact_json(
        &self,
        raw: &str,
    ) -> Result<(String, RedactionReport), localrsi_types::error::RedactError> {
        localrsi_redact::ByteRedactor.redact_json(raw)
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        localrsi_redact::ByteRedactor.stream()
    }
}

#[cfg(test)]
mod tests {
    use localrsi_redact::ByteRedactor;

    use super::*;

    fn scrubber(key: &str) -> Scrubber {
        Scrubber {
            redactor: Arc::new(ByteRedactor),
            key: Some(ApiKey::new(key.to_owned())),
        }
    }

    #[test]
    fn fr_030_our_own_key_is_removed_by_value() {
        // No pattern matches this key, so only the comparison by value can catch it.
        let scrubber = scrubber("zq81-plain-looking-key");
        for raw in [
            "bad key zq81-plain-looking-key",
            r#"{"message":"key 'zq81-plain-looking-key' is wrong"}"#,
            "bad key: zq81-plain-look**** (masked)",
            "zq81-plain-looking-keyzq81-plain-looking-key",
        ] {
            let clean = scrubber.text(raw).into_inner();
            assert!(!clean.contains("zq81"), "{clean}");
            assert!(clean.contains(MARKER), "{clean}");
        }
        assert_eq!(scrubber.text("all fine").get(), "all fine");
    }

    #[test]
    fn a_long_message_is_cut_after_redaction() {
        let scrubber = scrubber("zq81-plain-looking-key");
        let raw = format!("{}é zq81-plain-looking-key", "a".repeat(MESSAGE_MAX - 1));
        let clean = scrubber.text(&raw).into_inner();
        assert!(clean.len() <= MESSAGE_MAX && !clean.contains("zq81"));
    }

    #[test]
    fn fr_028_streamed_text_does_not_depend_on_the_chunks() {
        let text =
            "naïve 日本語 mytoken=12 password=hunter2hunter2 token: abcdef0123456789 — done 🎉";
        let whole = {
            let mut out = TextOut::new(&ByteRedactor);
            let mut all = String::new();
            for piece in [out.push(text).unwrap(), out.finish()]
                .into_iter()
                .flatten()
            {
                all.push_str(piece.get());
            }
            all
        };
        assert!(!whole.contains("hunter2") && whole.contains("日本語") && whole.contains("🎉"));
        for size in 1..12 {
            let mut out = TextOut::new(&ByteRedactor);
            let mut all = String::new();
            let chars: Vec<char> = text.chars().collect();
            for chunk in chars.chunks(size) {
                let chunk: String = chunk.iter().collect();
                if let Some(piece) = out.push(&chunk).unwrap() {
                    all.push_str(piece.get());
                }
            }
            if let Some(piece) = out.finish() {
                all.push_str(piece.get());
            }
            assert_eq!(all, whole, "{size}");
        }
    }
}
