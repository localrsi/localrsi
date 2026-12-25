//! A real `localrsi` binary as the worker, and small programs for it.

#![allow(dead_code, reason = "each test binary uses a part")]

use std::{
    num::NonZeroUsize,
    path::PathBuf,
    process::{Command, Stdio},
    sync::OnceLock,
};

use arrow_array::{ArrayRef, RecordBatch};
use localrsi_sandbox::{WorkerSandbox, code_hash, engine};
use localrsi_types::{
    data::LogicalType,
    error::{RedactError, SandboxError, SandboxLimitKind},
    redact::{Redacted, RedactionReport, RedactionStream, Redactor},
    sandbox::*,
    schema,
};

/// The worker is the program itself, with its allocator, so a test needs that binary. With
/// `LOCALRSI_BIN` it is the given one. Otherwise cargo builds it where it built this test.
pub fn binary() -> PathBuf {
    static BINARY: OnceLock<PathBuf> = OnceLock::new();
    let ready = || {
        let binary = build();
        // macOS scans a new binary at its first start, which takes seconds for a debug build.
        // No test should measure that.
        let mut worker = Command::new(&binary);
        worker.arg("__sandbox-worker").stdin(Stdio::null());
        assert!(worker.output().unwrap().status.success());
        binary
    };
    BINARY.get_or_init(ready).clone()
}

fn build() -> PathBuf {
    if let Some(binary) = std::env::var_os("LOCALRSI_BIN") {
        return binary.into();
    }
    // `<target>/<profile>/deps/<test>`
    let test = std::env::current_exe().unwrap();
    let profile = test.ancestors().nth(2).unwrap();
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut build = Command::new(cargo);
    build
        .args([
            "build",
            "--locked",
            "-p",
            "localrsi-cli",
            "--bin",
            "localrsi",
        ])
        .arg("--target-dir")
        .arg(profile.parent().unwrap())
        .current_dir(env!("CARGO_MANIFEST_DIR"));
    // Cargo describes this package to its tests. Build scripts that track these variables would
    // run again, and everything after them would be compiled again.
    for (name, _) in std::env::vars_os() {
        let text = name.to_string_lossy();
        if text.starts_with("CARGO_PKG_") || text.starts_with("CARGO_MANIFEST_") {
            build.env_remove(&name);
        }
    }
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    if std::env::var_os("CARGO_NET_OFFLINE").is_some() {
        build.arg("--offline");
    }
    let built = build.output().unwrap();
    let errors = String::from_utf8_lossy(&built.stderr);
    assert!(built.status.success(), "{errors}");
    profile.join("localrsi")
}

pub fn sandbox(workers: usize) -> WorkerSandbox {
    WorkerSandbox::new(binary(), NonZeroUsize::new(workers).unwrap())
}

pub fn column(name: &str, logical_type: LogicalType) -> TransformColumn {
    TransformColumn {
        name: name.to_owned(),
        logical_type,
        nullable: true,
    }
}

/// A transform from the integer column `x` to the integer column `y`.
pub fn spec(source: &str) -> TransformSpec {
    let int = |name| vec![column(name, LogicalType::Int)];
    typed(source, int("x"), int("y"))
}

pub fn typed(
    source: &str,
    inputs: Vec<TransformColumn>,
    outputs: Vec<TransformColumn>,
) -> TransformSpec {
    TransformSpec {
        schema_version: schema::TRANSFORM_SPEC,
        source: Redacted::text(&Plain(""), source),
        code_hash: code_hash(source),
        engine: engine(),
        inputs,
        outputs,
    }
}

/// `body` is the body of `transform(columns)`, one statement in each line.
pub fn body(body: &str) -> TransformSpec {
    let lines: Vec<String> = body.lines().map(|line| format!("    {line}\n")).collect();
    spec(&format!("def transform(columns):\n{}", lines.concat()))
}

pub fn table(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    RecordBatch::try_from_iter_with_nullable(
        columns.into_iter().map(|(name, array)| (name, array, true)),
    )
    .unwrap()
}

pub fn ints(values: impl IntoIterator<Item = i64>) -> RecordBatch {
    let array = arrow_array::Int64Array::from_iter_values(values);
    table(vec![("x", std::sync::Arc::new(array))])
}

pub fn limit(result: &Result<TransformResult, SandboxError>) -> Option<SandboxLimitKind> {
    match result {
        Err(SandboxError::Limit { limit }) => Some(*limit),
        _ => None,
    }
}

/// Leaves text as it is, except for one secret.
pub struct Plain(pub &'static str);

impl Redactor for Plain {
    fn redact_str<'a>(&self, input: &'a str) -> (std::borrow::Cow<'a, str>, RedactionReport) {
        let text = if self.0.is_empty() {
            input.to_owned()
        } else {
            input.replace(self.0, "[REDACTED]")
        };
        (text.into(), RedactionReport::default())
    }

    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError> {
        Ok((raw.to_owned(), RedactionReport::default()))
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        panic!("no test streams")
    }
}
