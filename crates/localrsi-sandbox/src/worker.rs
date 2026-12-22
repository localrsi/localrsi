//! The child process. It reads jobs from stdin until stdin closes.

use std::{
    borrow::Cow,
    io::{self, Read, Write},
    process::ExitCode,
    sync::atomic::Ordering,
    thread,
    time::Duration,
};

use arrow_ipc::{reader::StreamReader, writer::StreamWriter};
use localrsi_types::{
    error::SandboxLimitKind,
    sandbox::{SandboxLimits, TransformColumn},
};
use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, DateTimeSource, ExcType, ExecutionClock, LIVE_MEMORY, MontyException,
    MontyObject, NameLookupResult, OsFunctionCall, OsPolicy, PrintWriter, PrintWriterCallback,
    ProcessTime, RandomSeed, RandomStart, ResourceLimits, ResourceTracker, SandboxTimeZone,
    SleepMode,
};

use crate::{
    columns::{self, Lists, Mismatch},
    protocol::{Job, MAX_HEADER, MAX_MESSAGE, Reply, Surroundings, Task, cut},
};

/// SBX-05. The interpreter's recursion limit is meant for a stack of this size.
const STACK: usize = 8 << 20;
/// SBX-09.
const MAX_PRINTED: usize = 64 * 1024;
/// The name under which the program's last line finds the input.
const INPUT: &str = "__columns__";

pub(crate) fn main() -> ExitCode {
    if limit_process().is_err() {
        return ExitCode::FAILURE;
    }
    let worker = thread::Builder::new().stack_size(STACK).spawn(serve);
    match worker.map(thread::JoinHandle::join) {
        Ok(Ok(Ok(()))) => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    }
}

/// SBX-12: no core dump, no file output, no new privileges, and a CPU bound that holds even if
/// `monty` hangs. The soft limit ends the process with `SIGXCPU`, which the parent can tell from
/// a crash.
#[cfg(unix)]
fn limit_process() -> io::Result<()> {
    use rustix::process::{Resource, Rlimit, setrlimit};
    for (resource, current, maximum) in [
        (Resource::Core, 0, 0),
        (Resource::Fsize, 0, 0),
        (Resource::Cpu, 5, 6),
    ] {
        let limit = Rlimit {
            current: Some(current),
            maximum: Some(maximum),
        };
        setrlimit(resource, limit)?;
    }
    #[cfg(target_os = "linux")]
    rustix::thread::set_no_new_privs(true)?;
    Ok(())
}

#[cfg(not(unix))]
fn limit_process() -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

fn serve() -> io::Result<()> {
    let (mut input, mut output) = (io::stdin().lock(), io::stdout().lock());
    if !memory_is_limited() {
        return send(&mut output, &Reply::Unlimited);
    }
    send(&mut output, &Reply::Ready)?;
    // Until the parent closes the pipe between two jobs.
    while let Some((job, payload)) = receive(&mut input)? {
        let mut payload = input.by_ref().take(payload);
        let reply = run(job, &mut payload);
        // A job that ended early leaves the rest of its input in the pipe.
        io::copy(&mut payload, &mut io::sink())?;
        send(&mut output, &reply)?;
    }
    Ok(())
}

fn receive(input: &mut impl Read) -> io::Result<Option<(Job, u64)>> {
    let mut length = [0; 4];
    match input.read_exact(&mut length) {
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        other => other?,
    }
    let length = u32::from_le_bytes(length);
    if length > MAX_HEADER {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut header = vec![0; length as usize];
    input.read_exact(&mut header)?;
    let job = Job::decode(&header).ok_or(io::ErrorKind::InvalidData)?;
    Ok(Some(job))
}

fn send(output: &mut impl Write, reply: &Reply) -> io::Result<()> {
    let mut header = reply.header();
    if header.len() > MAX_HEADER as usize {
        header = Reply::Limit(SandboxLimitKind::Output).header();
    }
    let length = u32::try_from(header.len()).map_err(|_| io::ErrorKind::InvalidData)?;
    output.write_all(&length.to_le_bytes())?;
    output.write_all(&header)?;
    if let Reply::Table(bytes) = reply {
        output.write_all(bytes)?;
    }
    output.flush()
}

/// SBX-03: without `monty-alloc` as the global allocator, `max_memory` is ignored and nothing
/// says so. This program holds 4 MB in small pieces, which only the allocator can count.
fn memory_is_limited() -> bool {
    let program = "x = []\nfor i in range(4000):\n    x.append('a' * 1000 + str(i))\nlen(x)";
    let limits = SandboxLimits {
        memory_bytes: 1 << 20,
        ..SandboxLimits::default()
    };
    LIVE_MEMORY.load(Ordering::Relaxed) > 0
        && matches!(
            start(program.to_owned(), vec![], &limits, None),
            Err(Reply::Limit(SandboxLimitKind::Memory))
        )
}

fn run(job: Job, payload: &mut impl Read) -> Reply {
    let reply = match job.task {
        Task::Abort => std::process::abort(),
        Task::Check => compile(call(&job.source), vec![INPUT.to_owned()]).map(|_| Reply::Done),
        Task::Evaluate => start(job.source, vec![], &job.limits, None)
            .map(|value| Reply::Value(value.to_string())),
        Task::Transform {
            inputs,
            outputs,
            rows,
            surroundings,
            quiet,
        } => {
            let result = read(payload, &inputs, rows)
                .map_err(Reply::Input)
                .and_then(|columns| {
                    start(
                        call(&job.source),
                        vec![(INPUT.to_owned(), columns)],
                        &job.limits,
                        Some(surroundings),
                    )
                })
                .and_then(|value| table(&value, &outputs, rows, job.limits.output_bytes));
            if quiet {
                result.map_err(silent)
            } else {
                result
            }
        }
    };
    reply.unwrap_or_else(|reply| reply)
}

/// SBX-13: no text that Vault rows could have shaped leaves the worker.
fn silent(reply: Reply) -> Reply {
    match reply {
        Reply::Raised { .. } => Reply::Raised {
            exception: "Exception".to_owned(),
            message: String::new(),
        },
        Reply::Syntax(_) => Reply::Syntax(String::new()),
        Reply::HostCall(_) => Reply::HostCall("a host function".to_owned()),
        Reply::Input(_) => Reply::Input(String::new()),
        Reply::Output(_) => Reply::Output("the output does not fit its declaration".to_owned()),
        other => other,
    }
}

fn call(source: &str) -> String {
    format!("{source}\n\ntransform({INPUT})\n")
}

fn read(
    payload: &mut impl Read,
    inputs: &[TransformColumn],
    rows: usize,
) -> Result<MontyObject, String> {
    let broken = |_| "the input is not an Arrow stream".to_owned();
    let mut lists = Lists::new(inputs.len(), rows);
    // One batch at a time, so that the columns are never in memory twice.
    for batch in StreamReader::try_new(payload, None).map_err(broken)? {
        lists.push(&batch.map_err(broken)?, inputs)?;
    }
    lists.finish(inputs)
}

fn table(
    value: &MontyObject,
    outputs: &[TransformColumn],
    rows: usize,
    max_bytes: u64,
) -> Result<Reply, Reply> {
    let too_large = || Reply::Limit(SandboxLimitKind::Output);
    let schema = columns::output_schema(outputs).map_err(Reply::Output)?;
    let batch = columns::output(value.as_ref(), outputs, schema, rows, max_bytes);
    let batch = batch.map_err(|mismatch| match mismatch {
        Mismatch::TooLarge => too_large(),
        Mismatch::Reason(reason) => Reply::Output(reason),
    })?;
    let bytes = encode(std::iter::once(&batch), &batch.schema())
        .map_err(|_| Reply::Output("it does not form a table".to_owned()))?;
    if bytes.len() as u64 > max_bytes {
        return Err(too_large());
    }
    Ok(Reply::Table(bytes.into()))
}

/// An Arrow IPC stream. The same batches always give the same bytes.
pub(crate) fn encode<'a>(
    batches: impl Iterator<Item = &'a arrow_array::RecordBatch>,
    schema: &arrow_schema::Schema,
) -> Result<Vec<u8>, arrow_schema::ArrowError> {
    let mut writer = StreamWriter::try_new(Vec::new(), schema)?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.into_inner()
}

// ---------------------------------------------------------------- interpreter

fn compile(source: String, names: Vec<String>) -> Result<MontyRun, Reply> {
    let options = CompileOptions {
        // Every source is scanned before the parser, whose stack the allocator does not see.
        source_scan_threshold: 0,
        ..CompileOptions::default()
    };
    MontyRun::new(source, "transform.py", names, options)
        .map_err(|error| Reply::Syntax(message(&error)))
}

/// Runs a program to its end. A program without `surroundings` gets the same ones every time.
fn start(
    source: String,
    inputs: Vec<(String, MontyObject)>,
    limits: &SandboxLimits,
    surroundings: Option<Surroundings>,
) -> Result<MontyObject, Reply> {
    let (names, values): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let program = compile(source, names)?.with_os_policy(policy(surroundings));
    let mut printed = Printed::default();
    let result = suspend(program, values, tracker(limits), &mut printed);
    if printed.full {
        // Also if the program caught the exception.
        return Err(Reply::Limit(SandboxLimitKind::Output));
    }
    result
}

fn suspend(
    program: MontyRun,
    values: Vec<MontyObject>,
    tracker: ResourceTracker,
    printed: &mut Printed,
) -> Result<MontyObject, Reply> {
    let raised = |error: MontyException| classify(&error);
    let print = PrintWriter::Callback(&mut *printed);
    let mut progress = program.start(values, tracker, print).map_err(raised)?;
    // SBX-06: the interpreter only stores `max_suspensions`, so the limit of none is kept here.
    // Unknown names and modules also suspend, but no host has them: they are a `NameError` and a
    // `ModuleNotFoundError` (SBX-10).
    loop {
        let name = match progress {
            RunProgress::Complete(value) => return Ok(value),
            RunProgress::NameLookup(lookup) => {
                let print = PrintWriter::Callback(&mut *printed);
                progress = lookup
                    .resume(NameLookupResult::Undefined, print)
                    .map_err(raised)?;
                continue;
            }
            RunProgress::FunctionCall(call) => call.function_name,
            RunProgress::OsCall(call) => {
                if matches!(call.function_call, OsFunctionCall::Import(_)) {
                    let answer = call.function_call.no_handler_result();
                    let print = PrintWriter::Callback(&mut *printed);
                    progress = call.resume(answer, print).map_err(raised)?;
                    continue;
                }
                call.function_call.name().to_owned()
            }
            RunProgress::ResolveFutures(_) => "await".to_owned(),
        };
        // A method can be looked up by a computed name, so a name can carry data.
        let is_name = name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'));
        let name = if is_name {
            name
        } else {
            "a host function".to_owned()
        };
        return Err(Reply::HostCall(name));
    }
}

/// SBX-11: nothing differs between two runs of a program on the same input.
fn policy(surroundings: Option<Surroundings>) -> OsPolicy {
    let (now, seed) = surroundings.map_or((0, [0; 32]), |s| (s.now.0, s.seed));
    OsPolicy {
        datetime: DateTimeSource::Fixed {
            unix_seconds: now.div_euclid(1000),
            microsecond: u32::try_from(now.rem_euclid(1000) * 1000).unwrap_or(0),
        },
        timezone: SandboxTimeZone::utc(),
        sleep: SleepMode::Zero,
        process_time: ProcessTime::Zero,
        random_start: RandomStart::Seed(RandomSeed::Bytes(seed.to_vec())),
    }
}

fn tracker(limits: &SandboxLimits) -> ResourceTracker {
    // The CPU clock exists on Linux only. Elsewhere the parent watches the CPU time, because
    // elapsed time would punish a program for a busy machine.
    let clock = ExecutionClock::Cpu;
    let cpu = clock
        .is_available()
        .then(|| Duration::from_millis(limits.cpu_ms));
    let resources = ResourceLimits {
        max_feed_duration: cpu,
        max_memory: usize::try_from(limits.memory_bytes).ok(),
        max_recursion_depth: limits.recursion_depth as usize,
        max_suspensions: 0,
        ..ResourceLimits::default()
    };
    let tracker = ResourceTracker::new(resources);
    if cpu.is_some() {
        tracker.with_execution_clock(clock)
    } else {
        tracker
    }
}

/// SBX-09. Printed text has no reader: it is counted and dropped.
#[derive(Default)]
struct Printed {
    bytes: usize,
    full: bool,
}

impl Printed {
    fn add(&mut self, bytes: usize) -> Result<(), MontyException> {
        self.bytes = self.bytes.saturating_add(bytes);
        self.full = self.bytes > MAX_PRINTED;
        if self.full {
            Err(MontyException::new(ExcType::MemoryError, None))
        } else {
            Ok(())
        }
    }
}

impl PrintWriterCallback for Printed {
    fn stdout_write(&mut self, output: Cow<'_, str>) -> Result<(), MontyException> {
        self.add(output.len())
    }

    fn stdout_push(&mut self, end: char) -> Result<(), MontyException> {
        self.add(end.len_utf8())
    }
}

fn classify(raised: &MontyException) -> Reply {
    match raised.exc_type() {
        ExcType::MemoryError => Reply::Limit(SandboxLimitKind::Memory),
        ExcType::TimeoutError => Reply::Limit(SandboxLimitKind::Cpu),
        ExcType::RecursionError => Reply::Limit(SandboxLimitKind::Recursion),
        other => Reply::Raised {
            exception: other.to_string(),
            message: message(raised),
        },
    }
}

/// The text of an exception with the line that raised it.
fn message(raised: &MontyException) -> String {
    let text = raised.message().unwrap_or_default();
    let text = match raised.traceback().last() {
        Some(frame) => format!("line {}: {text}", frame.start.line),
        None => text.to_owned(),
    };
    cut(text, MAX_MESSAGE)
}
