//! Helpers of the unit tests.

use std::borrow::Cow;

use localrsi_types::{
    error::RedactError,
    redact::{RedactionReport, RedactionStream, Redactor},
};

/// Leaves text as it is.
pub(crate) struct Plain;

impl Redactor for Plain {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        (Cow::Borrowed(input), RedactionReport::default())
    }

    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError> {
        Ok((raw.to_owned(), RedactionReport::default()))
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        panic!("no test streams")
    }
}
