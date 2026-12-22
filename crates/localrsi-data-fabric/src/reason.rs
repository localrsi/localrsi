//! Error constructors. Every text goes through the redactor before it enters an error.

use std::{io, path::Path};

use localrsi_redact::ByteRedactor;
use localrsi_types::{
    error::{DataError, QueryFailure},
    redact::Redacted,
};

pub(crate) fn redacted(text: &str) -> Redacted<String> {
    Redacted::text(&ByteRedactor, text)
}

pub(crate) fn connect(text: impl AsRef<str>) -> DataError {
    DataError::Connect {
        reason: redacted(text.as_ref()),
    }
}

pub(crate) fn split(text: impl AsRef<str>) -> DataError {
    DataError::Split {
        reason: redacted(text.as_ref()).into_inner(),
    }
}

pub(crate) const fn execute(kind: QueryFailure) -> DataError {
    DataError::Execute { kind }
}

/// Names the file, never its directory: a path can hold a user name.
pub(crate) fn file(action: &str, path: &Path, error: &io::Error) -> DataError {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    connect(format!("cannot {action} `{name}`: {}", error.kind()))
}

/// For a blocking task that panicked or was cancelled at shutdown.
pub(crate) fn lost_task(_: tokio::task::JoinError) -> DataError {
    execute(QueryFailure::SourceUnavailable)
}
