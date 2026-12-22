//! The child process. It reads jobs from stdin until stdin closes.

use std::{
    io::{self, Read, Write},
    process::ExitCode,
    time::Duration,
};

use localrsi_types::{error::SandboxLimitKind, sandbox::SandboxLimits};
use monty::MontyRun;
use monty_types::{
    CompileOptions, ExcType, ExecutionClock, MontyException, PrintWriter, ResourceLimits,
    ResourceTracker,
};
use serde_json::Value;

use crate::protocol::{MAX_MESSAGE, Reply};

pub(crate) fn main() -> ExitCode {
    if limit_process().is_err() {
        return ExitCode::FAILURE;
    }
    let (mut input, mut output) = (io::stdin().lock(), io::stdout().lock());
    loop {
        match serve_one(&mut input, &mut output) {
            Ok(true) => {}
            Ok(false) => return ExitCode::SUCCESS,
            Err(_) => return ExitCode::FAILURE,
        }
    }
}

/// SBX-12: no core dump, no file output, and a CPU bound that holds even if `monty` hangs.
#[cfg(unix)]
fn limit_process() -> io::Result<()> {
    use rustix::process::{Resource, Rlimit, setrlimit};
    for (resource, value) in [
        (Resource::Core, 0),
        (Resource::Fsize, 0),
        (Resource::Cpu, 5),
    ] {
        let limit = Rlimit {
            current: Some(value),
            maximum: Some(value),
        };
        setrlimit(resource, limit)?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn limit_process() -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// `Ok(false)` when the parent closed the pipe between two jobs.
fn serve_one(input: &mut impl Read, output: &mut impl Write) -> io::Result<bool> {
    let mut length = [0; 4];
    match input.read_exact(&mut length) {
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
        other => other?,
    }
    let length = u32::from_le_bytes(length);
    if length > MAX_MESSAGE {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut body = vec![0; length as usize];
    input.read_exact(&mut body)?;
    let job: Value = serde_json::from_slice(&body)?;
    if job.get("abort").is_some() {
        std::process::abort();
    }
    let source = job.get("source").and_then(Value::as_str);
    let limits = job.get("limits").cloned().unwrap_or_default();
    let limits: SandboxLimits = serde_json::from_value(limits)?;
    let reply = evaluate(source.unwrap_or_default(), &limits).encode();
    let length = u32::try_from(reply.len()).map_err(|_| io::ErrorKind::InvalidData)?;
    output.write_all(&length.to_le_bytes())?;
    output.write_all(&reply)?;
    output.flush()?;
    Ok(true)
}

fn evaluate(source: &str, limits: &SandboxLimits) -> Reply {
    let options = CompileOptions::default();
    let Ok(mut program) = MontyRun::new(source.to_owned(), "transform.py", vec![], options) else {
        return Reply::Syntax;
    };
    let resources = ResourceLimits {
        max_feed_duration: Some(Duration::from_millis(limits.cpu_ms)),
        max_memory: usize::try_from(limits.memory_bytes).ok(),
        max_recursion_depth: limits.recursion_depth as usize,
        // SBX-06: a transform has no host function to wait for.
        max_suspensions: 0,
        ..ResourceLimits::default()
    };
    // The CPU clock exists on Linux only. Elsewhere this is elapsed time, which is stricter.
    let clock = if ExecutionClock::Cpu.is_available() {
        ExecutionClock::Cpu
    } else {
        ExecutionClock::Wall
    };
    let tracker = ResourceTracker::new(resources).with_execution_clock(clock);
    match program.run(vec![], tracker, PrintWriter::Disabled) {
        Ok(value) => Reply::Value(value.to_string()),
        Err(raised) => classify(&raised),
    }
}

fn classify(raised: &MontyException) -> Reply {
    match raised.exc_type() {
        ExcType::MemoryError => Reply::Limit(SandboxLimitKind::Memory),
        ExcType::TimeoutError => Reply::Limit(SandboxLimitKind::Cpu),
        ExcType::RecursionError => Reply::Limit(SandboxLimitKind::Recursion),
        other => Reply::Raised(other.to_string()),
    }
}
