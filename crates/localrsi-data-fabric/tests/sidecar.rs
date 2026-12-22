//! The sidecar host against real processes: this test binary, started again as a worker.

use std::{
    io::{BufRead, Read, Write},
    os::unix::net::UnixStream,
    path::Path,
    process::{Command, exit},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use arrow_array::{types::Int32Type, *};
use arrow_ipc::{
    reader::{FileReader, StreamReader},
    writer::{FileWriter, StreamWriter},
};
use futures_util::StreamExt;
use localrsi_data_fabric::ProcessSidecarHost;
use localrsi_redact::ByteRedactor;
use localrsi_types::{error::*, id::ContentHash, sidecar::*};

const SECRET: &str = "password=hunter2hunter2";

/// What the worker does with a request, sent as the adapter version of `ScoreTokens`.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    Echo,
    EchoFile,
    Crash,
    Stall,
    LoseHeartbeat,
    Fail,
    Garbage,
    ForeignFile,
    FalseHash,
    Grow,
    Environment,
    LeaveChild,
    UntilCancelled,
}

const ACTS: [Act; 13] = [
    Act::Echo,
    Act::EchoFile,
    Act::Crash,
    Act::Stall,
    Act::LoseHeartbeat,
    Act::Fail,
    Act::Garbage,
    Act::ForeignFile,
    Act::FalseHash,
    Act::Grow,
    Act::Environment,
    Act::LeaveChild,
    Act::UntilCancelled,
];

mod worker {
    use super::*;

    #[derive(Clone)]
    struct Output(Arc<Mutex<(UnixStream, u64)>>);

    impl Output {
        fn send(&self, kind: FrameKind, request_id: u32, payload: &[u8]) {
            let mut guard = self.0.lock().unwrap();
            let (stream, sequence) = &mut *guard;
            let payload_len = payload.len() as u64;
            let header = FrameHeader {
                kind,
                request_id,
                sequence: *sequence,
                payload_len,
            };
            *sequence += 1;
            let sent = stream
                .write_all(&header.encode())
                .and_then(|()| stream.write_all(payload));
            if sent.is_err() {
                exit(9); // the core has gone
            }
        }

        fn reply(&self, id: u32, reply: &SidecarReply) {
            self.send(FrameKind::Reply, id, &serde_json::to_vec(reply).unwrap());
        }

        fn batches(&self, id: u32, batches: &[RecordBatch]) {
            let Some(first) = batches.first() else { return };
            let mut writer = StreamWriter::try_new(Vec::new(), &first.schema()).unwrap();
            for batch in batches {
                writer.write(batch).unwrap();
                self.send(FrameKind::Data, id, &std::mem::take(writer.get_mut()));
            }
            writer.finish().unwrap();
            self.send(FrameKind::Data, id, writer.get_ref());
            self.send(FrameKind::EndOfData, id, &[]);
        }

        fn file(&self, id: u32, path: &Path, hash: Option<ContentHash>) {
            let content = std::fs::read(path).unwrap();
            let handoff = FileHandoff {
                path: path.to_str().unwrap().to_owned(),
                bytes: content.len() as u64,
                hash: hash.unwrap_or(ContentHash(*blake3::hash(&content).as_bytes())),
            };
            self.send(FrameKind::File, id, &serde_json::to_vec(&handoff).unwrap());
        }
    }

    fn read(stream: &mut UnixStream) -> (FrameHeader, Vec<u8>) {
        let mut raw = [0; FRAME_HEADER_BYTES];
        if stream.read_exact(&mut raw).is_err() {
            exit(9);
        }
        let header = FrameHeader::decode(&raw).unwrap();
        let mut payload = vec![0; header.payload_len as usize];
        stream.read_exact(&mut payload).unwrap();
        (header, payload)
    }

    fn write_file(path: &Path, batches: &[RecordBatch]) {
        let file = std::fs::File::create(path).unwrap();
        let mut writer = FileWriter::try_new(file, &batches[0].schema()).unwrap();
        batches
            .iter()
            .for_each(|batch| writer.write(batch).unwrap());
        writer.finish().unwrap();
    }

    fn texts(values: impl IntoIterator<Item = String>) -> RecordBatch {
        let values: ArrayRef = Arc::new(StringArray::from_iter_values(values));
        RecordBatch::try_from_iter([("value", values)]).unwrap()
    }

    pub fn run(mode: &str, socket: &Path) -> ! {
        let mut token = String::new();
        std::io::stdin().lock().read_line(&mut token).unwrap();
        match mode {
            "never-connects" => std::thread::sleep(Duration::from_secs(600)),
            "ends-at-once" => {
                eprintln!("cannot load the model, {SECRET}");
                exit(2);
            }
            "wrong-token" => token = "0".repeat(64),
            _ => {}
        }
        let mut input = UnixStream::connect(socket).unwrap();
        let output = Output(Arc::new(Mutex::new((input.try_clone().unwrap(), 0))));
        let hello = SidecarHello {
            kind: SidecarKind::MlZoo,
            worker_version: "test".to_owned(),
            token: token.trim().to_owned(),
            pid: std::process::id(),
            libraries: Vec::new(),
        };
        output.send(FrameKind::Hello, 0, &serde_json::to_vec(&hello).unwrap());
        let (header, welcome) = read(&mut input);
        assert_eq!(header.kind, FrameKind::Welcome);
        let welcome = serde_json::from_slice::<SidecarWelcome>(&welcome).unwrap();
        assert_eq!(welcome.seed, 7);

        let beats = Arc::new(AtomicBool::new(true));
        let (beating, heart) = (beats.clone(), output.clone());
        std::thread::spawn(move || {
            let beat = SidecarHeartbeat {
                resident_bytes: 1,
                accelerator_bytes: 0,
                busy: false,
            };
            let beat = serde_json::to_vec(&beat).unwrap();
            loop {
                if beating.load(Ordering::Relaxed) {
                    heart.send(FrameKind::Heartbeat, 0, &beat);
                }
                std::thread::sleep(Duration::from_millis(welcome.heartbeat_ms));
            }
        });
        let mut act = Act::Echo;
        let (mut stream, mut batches) = (Vec::new(), Vec::new());
        loop {
            let (header, payload) = read(&mut input);
            let id = header.request_id;
            match header.kind {
                FrameKind::Shutdown if mode == "ignores-shutdown" => {}
                FrameKind::Shutdown => exit(0),
                FrameKind::Request => {
                    let request = serde_json::from_slice::<SidecarRequest>(&payload).unwrap();
                    let SidecarRequest::ScoreTokens { adapter_version } = request else {
                        panic!("another request was expected");
                    };
                    act = ACTS[adapter_version as usize];
                }
                FrameKind::Data => stream.extend(payload),
                FrameKind::File => {
                    let handoff = serde_json::from_slice::<FileHandoff>(&payload).unwrap();
                    let content = std::fs::read(&handoff.path).unwrap();
                    assert_eq!(*blake3::hash(&content).as_bytes(), handoff.hash.0);
                    let reader = FileReader::try_new(std::io::Cursor::new(content), None);
                    batches.extend(reader.unwrap().map(Result::unwrap));
                }
                FrameKind::EndOfData => {
                    let stream = std::mem::take(&mut stream);
                    if !stream.is_empty() {
                        let reader = StreamReader::try_new(stream.as_slice(), None).unwrap();
                        batches.extend(reader.map(Result::unwrap));
                    }
                    respond(
                        act,
                        id,
                        &std::mem::take(&mut batches),
                        socket,
                        &beats,
                        &output,
                    );
                }
                FrameKind::Cancel => output.reply(id, &SidecarReply::Done),
                kind => panic!("unexpected {kind:?}"),
            }
        }
    }

    fn respond(
        act: Act,
        id: u32,
        batches: &[RecordBatch],
        socket: &Path,
        beats: &AtomicBool,
        output: &Output,
    ) {
        let own = socket.with_file_name("out.arrow");
        match act {
            Act::Echo => output.batches(id, batches),
            Act::EchoFile => {
                write_file(&own, batches);
                output.file(id, &own, None);
            }
            Act::Crash => {
                output.batches(id, batches);
                std::process::abort();
            }
            Act::Stall | Act::UntilCancelled => return,
            Act::LoseHeartbeat => return beats.store(false, Ordering::Relaxed),
            Act::Fail => {
                // As Python would write it, without any redaction.
                let report = serde_json::json!({
                    "type": "failed",
                    "error": {
                        "schema_version": 1,
                        "class": "permanent",
                        "code": "test.failed",
                        "message": format!("training failed with {SECRET}"),
                    },
                });
                return output.send(FrameKind::Reply, id, report.to_string().as_bytes());
            }
            Act::Garbage => return output.send(FrameKind::Data, id, &[7; 100]),
            Act::ForeignFile => {
                let foreign = std::env::temp_dir().join(format!("foreign-{}", std::process::id()));
                write_file(&foreign, &[texts(["x".to_owned()])]);
                output.file(id, &foreign, None);
                std::fs::remove_file(foreign).unwrap();
            }
            Act::FalseHash => {
                write_file(&own, &[texts(["x".to_owned()])]);
                output.file(id, &own, Some(ContentHash([1; 32])));
            }
            Act::Grow => {
                let memory = vec![1u8; 900 << 20];
                std::thread::sleep(Duration::from_secs(60));
                drop(std::hint::black_box(memory));
            }
            Act::Environment => {
                let names = std::env::vars().map(|(name, _)| name);
                let cwd = std::env::current_dir()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                output.batches(id, &[texts(names), texts([cwd])]);
            }
            Act::LeaveChild => {
                let child = Command::new("/bin/sleep").arg("600").spawn().unwrap();
                output.batches(id, &[texts([child.id().to_string()])]);
                std::thread::sleep(Duration::from_millis(100));
                exit(3);
            }
        }
        output.reply(id, &SidecarReply::Done);
    }
}

/// Not a test of its own: the entry point of the workers that the other tests start.
#[test]
fn worker_process() {
    let arguments = std::env::args().collect::<Vec<_>>();
    let mode = arguments
        .iter()
        .find_map(|argument| argument.strip_prefix("mode="));
    if let (Some(mode), Some(socket)) = (mode, arguments.last()) {
        worker::run(mode, Path::new(socket));
    }
}

fn host(mode: &str) -> ProcessSidecarHost {
    let arguments = [
        "worker_process",
        "--exact",
        "--nocapture",
        &format!("mode={mode}"),
    ];
    let workers = std::env::temp_dir().join("no-workers-here");
    ProcessSidecarHost::new(workers, Arc::new(ByteRedactor)).with_command(
        SidecarKind::MlZoo,
        std::env::current_exe().unwrap(),
        arguments.map(Into::into).to_vec(),
    )
}

const SPEC: SidecarSpec = SidecarSpec {
    kind: SidecarKind::MlZoo,
    memory_limit_bytes: 4 << 30,
    startup_timeout_ms: 30_000,
    shutdown_grace_ms: 5_000,
    seed: 7,
};

type Session = Box<dyn SidecarSession>;

async fn session() -> Session {
    host("serves").open(SPEC).await.unwrap()
}

async fn start(
    session: &mut Session,
    act: Act,
    input: Vec<RecordBatch>,
    deadline_ms: u64,
) -> Result<SidecarStream, SidecarError> {
    let request = SidecarRequest::ScoreTokens {
        adapter_version: act as u64,
    };
    session.call(request, input, deadline_ms).await
}

/// All batches of an answer, and how it ended.
async fn ask(
    session: &mut Session,
    act: Act,
    input: Vec<RecordBatch>,
    deadline_ms: u64,
) -> (Vec<RecordBatch>, Result<(), SidecarError>) {
    let mut stream = match start(session, act, input, deadline_ms).await {
        Ok(stream) => stream,
        Err(error) => return (Vec::new(), Err(error)),
    };
    let mut batches = Vec::new();
    loop {
        match stream.next().await {
            Some(Ok(SidecarItem::Batch(batch))) => batches.push(batch),
            Some(Ok(SidecarItem::Reply(SidecarReply::Done))) => {
                assert!(stream.next().await.is_none(), "nothing follows the end");
                return (batches, Ok(()));
            }
            Some(Ok(SidecarItem::Reply(reply))) => panic!("unexpected {reply:?}"),
            Some(Err(error)) => {
                assert!(stream.next().await.is_none(), "nothing follows an error");
                return (batches, Err(error));
            }
            None => panic!("the stream ended without a verdict"),
        }
    }
}

/// `ps` also lists zombies, so this proves that the process was reaped.
fn exists(pid: &str) -> bool {
    let ps = Command::new("/bin/ps")
        .args(["-o", "pid=", "-p", pid])
        .output()
        .unwrap();
    !ps.stdout.trim_ascii().is_empty()
}

async fn gone(pid: &str) {
    let started = Instant::now();
    while exists(pid) {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "process {pid} is still there"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn mixed() -> RecordBatch {
    let mut lists = builder::ListBuilder::new(builder::Int32Builder::new());
    lists.append_value([Some(1), None, Some(3)]);
    lists.append_null();
    lists.append_value([]);
    let times = TimestampMicrosecondArray::from(vec![Some(0), None, Some(1 << 50)]);
    let decimals = Decimal128Array::from(vec![Some(-1), Some(i128::from(i64::MAX)), None]);
    let columns: [(&str, ArrayRef); 9] = [
        (
            "int",
            Arc::new(Int64Array::from(vec![Some(i64::MIN), None, Some(i64::MAX)])),
        ),
        (
            "float",
            Arc::new(Float64Array::from(vec![Some(3.75e-7), Some(-0.0), None])),
        ),
        (
            "bool",
            Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
        ),
        (
            "text",
            Arc::new(StringArray::from(vec![Some(""), Some("žluť 🦀"), None])),
        ),
        (
            "bytes",
            Arc::new(BinaryArray::from(vec![
                Some(&[0u8, 255][..]),
                None,
                Some(&[]),
            ])),
        ),
        ("time", Arc::new(times.with_timezone("UTC"))),
        (
            "decimal",
            Arc::new(decimals.with_precision_and_scale(20, 2).unwrap()),
        ),
        ("list", Arc::new(lists.finish())),
        (
            "category",
            Arc::new(
                [Some("a"), None, Some("a")]
                    .into_iter()
                    .collect::<DictionaryArray<Int32Type>>(),
            ),
        ),
    ];
    RecordBatch::try_from_iter_with_nullable(columns.map(|(name, column)| (name, column, true)))
        .unwrap()
}

/// `megabytes` of numbers in one batch.
fn large(megabytes: usize) -> RecordBatch {
    let rows = (megabytes << 20) / 8;
    let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(0..rows as i64));
    RecordBatch::try_from_iter([("n", numbers)]).unwrap()
}

fn numbers(batches: &[RecordBatch]) -> Vec<i64> {
    let columns = batches
        .iter()
        .map(|batch| batch.column(0).as_any().downcast_ref::<Int64Array>());
    columns
        .flat_map(|column| column.unwrap().values().to_vec())
        .collect()
}

fn texts(batch: &RecordBatch) -> Vec<String> {
    let column = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    column
        .iter()
        .map(|value| value.unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn batches_of_every_type_make_the_round_trip() {
    let mut session = session().await;
    assert!(session.hello().token.is_empty(), "the token is not kept");
    let pid = session.hello().pid.to_string();
    let input = vec![mixed(), mixed().slice(1, 2), mixed().slice(0, 0)];
    for act in [Act::Echo, Act::EchoFile] {
        let (output, end) = ask(&mut session, act, input.clone(), 20_000).await;
        end.unwrap();
        assert_eq!(output, input, "{act:?}");
    }
    let (output, end) = ask(&mut session, Act::Echo, Vec::new(), 20_000).await;
    end.unwrap();
    assert!(output.is_empty());
    assert_eq!(
        session.hello().pid.to_string(),
        pid,
        "one worker served all requests"
    );
    session.shutdown().await.unwrap();
    gone(&pid).await;
}

#[tokio::test]
async fn large_inputs_are_cut_into_frames_or_sent_as_a_file() {
    let mut session = session().await;
    // Above 8 MiB several frames are needed, above 64 MiB a file.
    for megabytes in [20, 70] {
        let input = large(megabytes);
        let (output, end) = ask(&mut session, Act::EchoFile, vec![input.clone()], 60_000).await;
        end.unwrap();
        assert_eq!(numbers(&output), numbers(&[input]));
        assert_eq!(output.len() == 1, megabytes == 70);
    }
    session.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_worker_that_does_not_start_properly_is_removed() {
    let short = SidecarSpec {
        startup_timeout_ms: 500,
        ..SPEC
    };
    let error =
        |mode: &'static str, spec| async move { host(mode).open(spec).await.err().unwrap() };
    let (silent, forged, dead) = tokio::join!(
        error("never-connects", short),
        error("wrong-token", SPEC),
        error("ends-at-once", SPEC),
    );
    assert!(matches!(&silent, SidecarError::Spawn { reason } if reason.contains("in time")));
    assert!(matches!(&forged, SidecarError::Handshake { reason } if reason.contains("token")));
    let SidecarError::Spawn { reason } = dead else {
        panic!("{dead}");
    };
    assert!(
        reason.contains("cannot load the model") && !reason.contains("hunter2"),
        "{reason}"
    );

    let missing =
        ProcessSidecarHost::new(std::env::temp_dir().join("none"), Arc::new(ByteRedactor));
    for kind in [SidecarKind::RlvrMlx, SidecarKind::Sandbox] {
        let error = missing
            .open(SidecarSpec { kind, ..SPEC })
            .await
            .err()
            .unwrap();
        assert!(matches!(error, SidecarError::Spawn { .. }), "{error}");
        assert!(
            !error
                .to_string()
                .contains(std::env::temp_dir().to_str().unwrap())
        );
    }
}

#[tokio::test]
async fn a_crash_is_reported_and_the_next_request_gets_a_new_worker() {
    let mut session = session().await;
    let first = session.hello().pid.to_string();
    let (output, end) = ask(&mut session, Act::Crash, vec![mixed()], 20_000).await;
    assert_eq!(output, [mixed()], "what arrived before the crash is kept");
    assert!(
        matches!(end, Err(SidecarError::Exited { status: None })),
        "{end:?}"
    );
    gone(&first).await;
    let (output, end) = ask(&mut session, Act::Echo, vec![mixed()], 20_000).await;
    end.unwrap();
    assert_eq!(output, [mixed()]);
    assert_ne!(session.hello().pid.to_string(), first);

    // The answered request has reset the count. Three restarts are allowed after a crash.
    for _ in 0..4 {
        let (_, end) = ask(&mut session, Act::Crash, Vec::new(), 20_000).await;
        assert!(matches!(end, Err(SidecarError::Exited { .. })), "{end:?}");
    }
    let (_, end) = ask(&mut session, Act::Echo, Vec::new(), 20_000).await;
    assert!(matches!(end, Err(SidecarError::CrashLoop)), "{end:?}");
    session.shutdown().await.unwrap();
}

#[tokio::test]
async fn silence_ends_a_request_and_its_worker() {
    let stalled = async {
        let mut session = session().await;
        let pid = session.hello().pid.to_string();
        let started = Instant::now();
        let (_, end) = ask(&mut session, Act::Stall, Vec::new(), 300).await;
        assert!(matches!(end, Err(SidecarError::Deadline)), "{end:?}");
        assert!(started.elapsed() < Duration::from_secs(5));
        gone(&pid).await;
        ask(&mut session, Act::Echo, Vec::new(), 20_000)
            .await
            .1
            .unwrap();
    };
    let heartless = async {
        let mut session = session().await;
        let pid = session.hello().pid.to_string();
        let (_, end) = ask(&mut session, Act::LoseHeartbeat, Vec::new(), 60_000).await;
        assert!(matches!(end, Err(SidecarError::HeartbeatLost)), "{end:?}");
        gone(&pid).await;
    };
    tokio::join!(stalled, heartless);
}

#[tokio::test]
async fn a_worker_above_its_memory_limit_is_killed() {
    let spec = SidecarSpec {
        memory_limit_bytes: 300 << 20,
        ..SPEC
    };
    let mut session = host("serves").open(spec).await.unwrap();
    let pid = session.hello().pid.to_string();
    let (_, end) = ask(&mut session, Act::Grow, Vec::new(), 60_000).await;
    let expected = 300 << 20;
    assert!(
        matches!(end, Err(SidecarError::MemoryCeiling { limit_bytes }) if limit_bytes == expected),
        "{end:?}"
    );
    gone(&pid).await;
}

#[tokio::test]
async fn failures_are_redacted_and_broken_messages_are_refused() {
    let mut session = session().await;
    let pid = session.hello().pid;
    let (_, end) = ask(&mut session, Act::Fail, vec![mixed()], 20_000).await;
    let Err(SidecarError::Remote(report)) = end else {
        panic!("{end:?}");
    };
    let message = report.message.get();
    assert!(
        message.starts_with("training failed") && !message.contains("hunter2"),
        "{message}"
    );
    ask(&mut session, Act::Echo, Vec::new(), 20_000)
        .await
        .1
        .unwrap();
    assert_eq!(
        session.hello().pid,
        pid,
        "a reported failure keeps the worker"
    );

    for act in [Act::Garbage, Act::ForeignFile, Act::FalseHash] {
        let (output, end) = ask(&mut session, act, Vec::new(), 20_000).await;
        assert!(output.is_empty());
        assert!(
            matches!(end, Err(SidecarError::Protocol { .. })),
            "{act:?}: {end:?}"
        );
    }
    let schemas = vec![mixed(), large(1)];
    let (_, end) = ask(&mut session, Act::Echo, schemas, 20_000).await;
    assert!(end.is_err());
}

#[tokio::test]
async fn a_worker_sees_little_and_leaves_nothing_behind() {
    let mut session = session().await;
    let (output, end) = ask(&mut session, Act::Environment, Vec::new(), 20_000).await;
    end.unwrap();
    // The last three are set by the shell and by macOS.
    let allowed =
        "PATH HOME TMPDIR LANG HF_HOME HF_HUB_CACHE PWD SHLVL _ OLDPWD __CF_USER_TEXT_ENCODING";
    for name in texts(&output[0]) {
        assert!(
            allowed.split(' ').any(|allowed| allowed == name),
            "{name} was passed on"
        );
    }
    let directory = texts(&output[1]).remove(0);
    assert!(
        Path::new(&directory)
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("lrsi-")
    );

    let (output, end) = ask(&mut session, Act::LeaveChild, Vec::new(), 20_000).await;
    assert!(
        matches!(end, Err(SidecarError::Exited { status: Some(3) })),
        "{end:?}"
    );
    gone(&texts(&output[0])[0]).await;
    let started = Instant::now();
    while Path::new(&directory).exists() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{directory} was not deleted"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Dropped without a shutdown, also in the middle of a request.
    ask(&mut session, Act::Echo, Vec::new(), 20_000)
        .await
        .1
        .unwrap();
    let pid = session.hello().pid.to_string();
    let stream = start(&mut session, Act::Stall, Vec::new(), 60_000)
        .await
        .unwrap();
    assert!(exists(&pid));
    drop(session);
    gone(&pid).await;
    drop(stream);
}

#[tokio::test]
async fn an_abandoned_request_is_cancelled() {
    let mut session = session().await;
    let pid = session.hello().pid;
    drop(
        start(&mut session, Act::UntilCancelled, Vec::new(), 60_000)
            .await
            .unwrap(),
    );
    let (output, end) = ask(&mut session, Act::Echo, vec![mixed()], 20_000).await;
    end.unwrap();
    assert_eq!(output, [mixed()]);
    assert_eq!(session.hello().pid, pid);
}

#[tokio::test]
async fn a_worker_that_ignores_the_shutdown_is_terminated() {
    let spec = SidecarSpec {
        shutdown_grace_ms: 300,
        ..SPEC
    };
    let session = host("ignores-shutdown").open(spec).await.unwrap();
    let pid = session.hello().pid.to_string();
    let error = session.shutdown().await.unwrap_err();
    assert!(
        matches!(error, SidecarError::Exited { status: None }),
        "{error}"
    );
    gone(&pid).await;
}
