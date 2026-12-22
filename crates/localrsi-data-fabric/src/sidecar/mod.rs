//! Python workers: started on first use, one request at a time, never left behind (FR-016,
//! spec `02` section 7).
//!
//! Core and worker exchange frames over a Unix socket in a private directory. A worker that
//! breaks a rule, misses a deadline or dies is killed, and the next request starts a new one.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::{self, File},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::Duration,
};

use arrow_array::RecordBatch;
use arrow_ipc::{
    reader::{FileReader, StreamDecoder},
    writer::FileWriter,
};
use async_trait::async_trait;
use localrsi_types::{
    error::SidecarError,
    redact::{Redacted, Redactor},
    sidecar::{
        FILE_HANDOFF_BYTES, FileHandoff, FrameKind, SidecarHello, SidecarHost, SidecarItem,
        SidecarKind, SidecarReply, SidecarRequest, SidecarSession, SidecarSpec, SidecarStream,
        SidecarWelcome,
    },
};
use serde::{Serialize, de::DeserializeOwned};
use sysinfo::System;
use tokio::{
    io::AsyncWriteExt,
    net::{
        UnixListener,
        unix::{OwnedReadHalf, OwnedWriteHalf},
    },
    sync::{mpsc, watch},
};

use crate::{
    engine::row_bytes,
    files::hash_file,
    private::{PrivateDir, clear_dir, create_file},
};

mod frames;
mod process;

use frames::{Chunks, FrameReader, FrameWriter, protocol};
use process::{Launch, Process};

/// The worker sends a heartbeat every second, also while it computes.
const HEARTBEAT_MS: u64 = 1_000;
/// ARC-53.
const HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(5);
const MEMORY_POLL: Duration = Duration::from_secs(1);
/// From `Cancel` to the kill, for a worker above its memory limit.
const MEMORY_GRACE: Duration = Duration::from_secs(10);
/// From `Cancel` to the kill, for a request whose reader has left.
const CANCEL_GRACE: Duration = Duration::from_secs(10);
const RESTARTS: u32 = 3;
/// The limit of macOS.
const MAX_SOCKET_PATH: usize = 104;
/// Replies that wait for their reader.
const QUEUE: usize = 4;

/// Implements [`SidecarHost`].
pub struct ProcessSidecarHost {
    workers_dir: PathBuf,
    redactor: Arc<dyn Redactor>,
    launches: BTreeMap<&'static str, Launch>,
}

const fn project(kind: SidecarKind) -> Option<&'static str> {
    match kind {
        SidecarKind::RlvrMlx => Some("rlvr-mlx"),
        SidecarKind::RlvrCuda => Some("rlvr-cuda"),
        SidecarKind::MlZoo => Some("ml-zoo"),
        // `localrsi-sandbox` runs it, over stdin and stdout.
        SidecarKind::Sandbox => None,
    }
}

impl ProcessSidecarHost {
    /// `workers_dir` holds the three `uv` projects. Nothing starts until `open`.
    ///
    /// Each project has a command of its own name, which gets the socket path as its only
    /// argument and the one-time token as the first line of its standard input.
    #[must_use]
    pub fn new(workers_dir: PathBuf, redactor: Arc<dyn Redactor>) -> Self {
        Self {
            workers_dir,
            redactor,
            launches: BTreeMap::new(),
        }
    }

    /// Runs another program for `kind`. The socket path is appended to `arguments`.
    #[must_use]
    pub fn with_command(
        mut self,
        kind: SidecarKind,
        program: PathBuf,
        arguments: Vec<OsString>,
    ) -> Self {
        if let Some(name) = project(kind) {
            self.launches.insert(name, Launch { program, arguments });
        }
        self
    }

    fn launch(&self, kind: SidecarKind) -> Result<Launch, SidecarError> {
        let spawn = |reason: String| SidecarError::Spawn { reason };
        let name =
            project(kind).ok_or_else(|| spawn("the sandbox worker has its own host".to_owned()))?;
        if let Some(launch) = self.launches.get(name) {
            return Ok(launch.clone());
        }
        let directory = std::path::absolute(self.workers_dir.join(name))
            .map_err(|error| spawn(format!("cannot find worker `{name}`: {}", error.kind())))?;
        if !directory.is_dir() {
            return Err(spawn(format!("worker `{name}` is not installed")));
        }
        Ok(Launch {
            program: PathBuf::from("uv"),
            arguments: vec![
                "run".into(),
                "--project".into(),
                directory.into(),
                "--frozen".into(),
                name.into(),
            ],
        })
    }
}

#[async_trait]
impl SidecarHost for ProcessSidecarHost {
    async fn open(&self, spec: SidecarSpec) -> Result<Box<dyn SidecarSession>, SidecarError> {
        let launch = self.launch(spec.kind)?;
        let crashes = Arc::default();
        let worker = Worker::start(&launch, &spec, Arc::clone(&crashes)).await?;
        Ok(Box::new(Session {
            hello: worker.hello.clone(),
            worker: Some(worker),
            launch,
            spec,
            redactor: Arc::clone(&self.redactor),
            crashes,
            next_request: 1,
        }))
    }
}

/// Why a connection ended. The first reason stands.
#[derive(Default)]
struct Verdict(Mutex<Option<Ending>>);

#[derive(Clone, Copy)]
enum Ending {
    Heartbeat,
    Memory(u64),
    Deadline,
}

impl Verdict {
    fn set(&self, ending: Ending) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        slot.get_or_insert(ending);
    }

    fn get(&self) -> Option<Ending> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Ending {
    const fn error(self) -> SidecarError {
        match self {
            Self::Heartbeat => SidecarError::HeartbeatLost,
            Self::Memory(limit_bytes) => SidecarError::MemoryCeiling { limit_bytes },
            Self::Deadline => SidecarError::Deadline,
        }
    }
}

type Items = mpsc::Sender<Result<SidecarItem, SidecarError>>;

/// The request that the worker is busy with.
struct Active {
    id: u32,
    items: Items,
    /// Input file, deleted when the request ends.
    input: Option<PathBuf>,
}

/// Shared by the session, its tasks and the current stream.
struct Link {
    process: Process,
    writer: tokio::sync::Mutex<FrameWriter<OwnedWriteHalf>>,
    verdict: Verdict,
    active: Mutex<Option<Active>>,
    /// `true` while a request runs.
    busy: watch::Sender<bool>,
    alive: AtomicBool,
    /// Of the session: failures in a row. A finished request resets it.
    crashes: Arc<AtomicU32>,
    directory: PrivateDir,
}

impl Link {
    fn active(&self) -> std::sync::MutexGuard<'_, Option<Active>> {
        self.active.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn end(&self, ending: Ending) {
        self.verdict.set(ending);
        self.alive.store(false, Ordering::Relaxed);
        self.process.kill();
    }

    /// Takes the current request off the worker's hands.
    fn settle(&self) -> Option<Items> {
        let active = self.active().take()?;
        if let Some(input) = &active.input {
            // The directory is deleted with the worker in any case.
            let _ = fs::remove_file(input);
        }
        self.busy.send_replace(false);
        Some(active.items)
    }
}

struct Worker {
    hello: SidecarHello,
    link: Arc<Link>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Tasks and streams hold the link too, so its own drop could be late.
        self.link.process.kill();
    }
}

fn json<T: DeserializeOwned>(payload: &[u8]) -> Result<T, SidecarError> {
    serde_json::from_slice(payload).map_err(|_| protocol("a message of the worker is not valid"))
}

fn encode<T: Serialize>(message: &T) -> Result<Vec<u8>, SidecarError> {
    serde_json::to_vec(message).map_err(|_| protocol("a message to the worker cannot be encoded"))
}

fn random<const N: usize>() -> Result<[u8; N], SidecarError> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|_| SidecarError::Spawn {
        reason: "the system has no random numbers".to_owned(),
    })?;
    Ok(bytes)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Takes the same time for every wrong token.
fn equal(left: &str, right: &str) -> bool {
    let pairs = left.bytes().zip(right.bytes());
    left.len() == right.len() && pairs.fold(0, |sum, (a, b)| sum | (a ^ b)) == 0
}

/// `$TMPDIR/lrsi-<8 hex>`, or below `/tmp` if that is too long for a socket (ARC-52).
fn private_directory() -> Result<PrivateDir, SidecarError> {
    let name = format!("lrsi-{}", hex(&random::<4>()?));
    let mut path = std::env::temp_dir().join(&name);
    if path.as_os_str().len() + "/s".len() >= MAX_SOCKET_PATH {
        path = Path::new("/tmp").join(&name);
    }
    PrivateDir::create(path).map_err(|error| SidecarError::Spawn {
        reason: format!("cannot create a private directory: {}", error.kind()),
    })
}

impl Worker {
    /// Binds, spawns, sends the token, accepts, and checks the first frame (ARC-50, ARC-51).
    async fn start(
        launch: &Launch,
        spec: &SidecarSpec,
        crashes: Arc<AtomicU32>,
    ) -> Result<Self, SidecarError> {
        let blocked = |error: std::io::Error| SidecarError::Spawn {
            reason: format!("cannot open the worker's socket: {}", error.kind()),
        };
        let directory = private_directory()?;
        let socket = directory.path().join("s");
        let listener = UnixListener::bind(&socket).map_err(blocked)?;
        let owner = fs::metadata(directory.path()).map_err(blocked)?.uid();
        let token = hex(&random::<32>()?);
        let (process, mut stdin) = Process::start(launch, &socket, directory.path())?;
        let handshake = async {
            // A worker that died has closed the pipe. Its exit is reported below.
            let _ = stdin.write_all(format!("{token}\n").as_bytes()).await;
            drop(stdin);
            let (stream, _) = listener.accept().await.map_err(blocked)?;
            let refuse = |reason: &str| SidecarError::Handshake {
                reason: reason.to_owned(),
            };
            let peer = stream.peer_cred().map_err(blocked)?;
            if peer.uid() != owner {
                return Err(refuse("another user connected"));
            }
            let (reader, writer) = stream.into_split();
            let (mut reader, mut writer) = (FrameReader::new(reader), FrameWriter::new(writer));
            let first = reader.receive().await?;
            let Some((header, payload)) = first else {
                return Err(refuse("the worker closed the connection"));
            };
            if header.kind != FrameKind::Hello || header.request_id != 0 {
                return Err(refuse("the first frame is not a greeting"));
            }
            let hello = json::<SidecarHello>(&payload)?;
            if !equal(&hello.token, &token) {
                return Err(refuse("the token is wrong"));
            }
            if hello.kind != spec.kind {
                return Err(refuse("another kind of worker answered"));
            }
            let welcome = SidecarWelcome {
                memory_limit_bytes: spec.memory_limit_bytes,
                heartbeat_ms: HEARTBEAT_MS,
                seed: spec.seed,
            };
            writer
                .send(FrameKind::Welcome, 0, &encode(&welcome)?)
                .await?;
            Ok((hello, reader, writer))
        };
        let limit = Duration::from_millis(spec.startup_timeout_ms);
        let outcome = tokio::select! {
            outcome = tokio::time::timeout(limit, handshake) => outcome,
            _ = process.exited() => {
                // Its last words arrive through a pipe that closes with it.
                tokio::time::sleep(Duration::from_millis(50)).await;
                return Err(SidecarError::Spawn {
                    reason: format!("the worker ended at once: {}", process.last_words()),
                });
            }
        };
        let (mut hello, reader, writer) = match outcome {
            Ok(Ok(connected)) => connected,
            Ok(Err(error)) => {
                process.kill();
                process.exited().await;
                return Err(error);
            }
            Err(_) => {
                process.kill();
                process.exited().await;
                return Err(SidecarError::Spawn {
                    reason: format!(
                        "the worker did not connect in time: {}",
                        process.last_words()
                    ),
                });
            }
        };
        // The connection stays, its name goes.
        let _ = fs::remove_file(&socket);
        hello.token.clear();
        let link = Arc::new(Link {
            process,
            writer: tokio::sync::Mutex::new(writer),
            verdict: Verdict::default(),
            active: Mutex::new(None),
            busy: watch::Sender::new(false),
            alive: AtomicBool::new(true),
            crashes,
            directory,
        });
        tokio::spawn(receive(Arc::clone(&link), reader));
        tokio::spawn(watch_memory(Arc::clone(&link), spec.memory_limit_bytes));
        Ok(Self { hello, link })
    }
}

/// Reads frames until the connection ends. Always reads, also between requests, because a
/// heartbeat that nobody reads would look like a worker that hangs.
async fn receive(link: Arc<Link>, mut reader: FrameReader<OwnedReadHalf>) {
    let error = match pump(&link, &mut reader).await {
        Err(error) => error,
        Ok(()) => {
            let status = link.process.exited();
            let status = tokio::time::timeout(Duration::from_secs(2), status).await;
            let status = status.ok().flatten().and_then(|status| status.code());
            SidecarError::Exited { status }
        }
    };
    link.alive.store(false, Ordering::Relaxed);
    link.process.kill();
    let error = link.verdict.get().map_or(error, Ending::error);
    if let Some(items) = link.settle() {
        link.crashes.fetch_add(1, Ordering::Relaxed);
        let _ = items.send(Err(error)).await;
    }
    // Now, because the session keeps the link until its next request.
    link.process.exited().await;
    let cleared = tokio::task::spawn_blocking(move || clear_dir(link.directory.path()));
    if !matches!(cleared.await, Ok(Ok(()))) {
        tracing::warn!("the directory of a worker was not deleted");
    }
}

async fn pump(link: &Link, reader: &mut FrameReader<OwnedReadHalf>) -> Result<(), SidecarError> {
    let mut decoder = StreamDecoder::new();
    let mut current = 0;
    loop {
        let frame = tokio::time::timeout(HEARTBEAT_TIMEOUT, reader.receive()).await;
        let Ok(frame) = frame else {
            link.end(Ending::Heartbeat);
            return Err(SidecarError::HeartbeatLost);
        };
        let Some((header, payload)) = frame? else {
            return Ok(());
        };
        if header.kind == FrameKind::Heartbeat {
            continue;
        }
        let items = {
            let active = link.active();
            let active = active
                .as_ref()
                .filter(|active| active.id == header.request_id);
            active.map(|active| active.items.clone())
        };
        let items = items.ok_or_else(|| protocol("an answer to no request"))?;
        if current != header.request_id {
            current = header.request_id;
            decoder = StreamDecoder::new();
        }
        // An error of `send` means that the reader has left. The worker was told to stop, and
        // what it still sends is dropped here.
        match header.kind {
            FrameKind::Data => {
                let mut buffer = payload.into();
                loop {
                    let batch = decoder.decode(&mut buffer);
                    let batch = batch.map_err(|_| protocol("a data frame is not Arrow IPC"))?;
                    let Some(batch) = batch else { break };
                    let _ = items.send(Ok(SidecarItem::Batch(batch))).await;
                }
                // A frame holds whole messages. Otherwise a wrong length would make us wait.
                let whole = decoder.finish();
                whole.map_err(|_| protocol("a data frame ends inside a message"))?;
            }
            FrameKind::File => {
                let handoff = json::<FileHandoff>(&payload)?;
                let directory = link.directory.path().to_owned();
                let out = items.clone();
                let read = tokio::task::spawn_blocking(move || {
                    read_file(&directory, &handoff, |batch| {
                        out.blocking_send(Ok(SidecarItem::Batch(batch))).is_ok()
                    })
                });
                read.await
                    .map_err(|_| protocol("a file could not be read"))??;
            }
            FrameKind::EndOfData => decoder = StreamDecoder::new(),
            FrameKind::Reply => {
                let reply = json::<SidecarReply>(&payload)?;
                let item = match reply {
                    SidecarReply::Done | SidecarReply::Failed { .. } => {
                        link.crashes.store(0, Ordering::Relaxed);
                        link.settle();
                        match reply {
                            SidecarReply::Failed { error } => Err(SidecarError::Remote(error)),
                            done => Ok(SidecarItem::Reply(done)),
                        }
                    }
                    reply => Ok(SidecarItem::Reply(reply)),
                };
                let _ = items.send(item).await;
            }
            FrameKind::Hello
            | FrameKind::Welcome
            | FrameKind::Request
            | FrameKind::Heartbeat
            | FrameKind::Cancel
            | FrameKind::Shutdown => return Err(protocol("a frame that workers do not send")),
        }
    }
}

/// Verifies a file of the worker and reads it. Only a plain file directly in the private
/// directory is accepted.
fn read_file(
    directory: &Path,
    handoff: &FileHandoff,
    mut sink: impl FnMut(RecordBatch) -> bool,
) -> Result<(), SidecarError> {
    let path = Path::new(&handoff.path);
    let plain = fs::symlink_metadata(path)
        .is_ok_and(|file| file.file_type().is_file() && file.len() == handoff.bytes);
    let inside = path.parent().and_then(|parent| parent.canonicalize().ok());
    if !plain || inside.is_none() || inside != directory.canonicalize().ok() {
        return Err(protocol("a file is not where the worker says"));
    }
    if hash_file(path).ok() != Some(handoff.hash) {
        return Err(protocol("a file does not match its hash"));
    }
    let unreadable = |_| protocol("a file is not Arrow IPC");
    let file = File::open(path).map_err(|_| protocol("a file cannot be opened"))?;
    for batch in FileReader::try_new(file, None).map_err(unreadable)? {
        if !sink(batch.map_err(unreadable)?) {
            break;
        }
    }
    Ok(())
}

fn write_file(
    directory: &Path,
    id: u32,
    input: &[RecordBatch],
) -> Result<FileHandoff, SidecarError> {
    let path = directory.join(format!("in-{id}.arrow"));
    let failed = || protocol("the input file cannot be written; is the disk full?");
    let Some(first) = input.first() else {
        return Err(failed());
    };
    let file = create_file(&path).map_err(|_| failed())?;
    let writer = FileWriter::try_new_buffered(file, &first.schema());
    let mut writer = writer.map_err(|_| failed())?;
    for batch in input {
        writer
            .write(batch)
            .map_err(|_| protocol("the input cannot be encoded"))?;
    }
    writer.finish().map_err(|_| failed())?;
    drop(writer);
    let bytes = fs::metadata(&path).map_err(|_| failed())?.len();
    Ok(FileHandoff {
        bytes,
        hash: hash_file(&path).map_err(|_| failed())?,
        path: path.to_str().ok_or_else(failed)?.to_owned(),
    })
}

/// Spec `02`, section 7.4: above the limit the worker is told to stop, then killed.
async fn watch_memory(link: Arc<Link>, limit: u64) {
    let Ok(mut system) = System::new() else {
        tracing::warn!("the memory of the worker cannot be watched");
        return;
    };
    let mut above_since = None;
    while link.alive.load(Ordering::Relaxed) {
        tokio::select! {
            _ = link.process.exited() => return,
            () = tokio::time::sleep(MEMORY_POLL) => {}
        }
        let watched = Arc::clone(&link);
        let measured = tokio::task::spawn_blocking(move || {
            let bytes = watched.process.resident_bytes(&mut system);
            (system, bytes)
        });
        let Ok((returned, bytes)) = measured.await else {
            return;
        };
        system = returned;
        if bytes <= limit {
            above_since = None;
            continue;
        }
        let since = *above_since.get_or_insert_with(|| {
            tracing::warn!(bytes, limit, "a worker is above its memory limit");
            tokio::time::Instant::now()
        });
        let request = link.active().as_ref().map(|active| active.id);
        // Without a request there is nothing to cancel. Far above the limit, ten seconds could
        // be enough to make the whole machine swap.
        if request.is_none() || bytes > limit.saturating_mul(2) || since.elapsed() > MEMORY_GRACE {
            link.end(Ending::Memory(limit));
            return;
        }
        if let Some(request) = request {
            cancel(&link, request).await;
        }
    }
}

/// Best effort: a worker that does not read is killed by a timer.
async fn cancel(link: &Link, request: u32) {
    let send = async {
        link.writer
            .lock()
            .await
            .send(FrameKind::Cancel, request, &[])
            .await
    };
    let _ = tokio::time::timeout(Duration::from_secs(1), send).await;
}

struct Session {
    hello: SidecarHello,
    worker: Option<Worker>,
    launch: Launch,
    spec: SidecarSpec,
    redactor: Arc<dyn Redactor>,
    /// Requests that ended with the worker's death, in a row.
    crashes: Arc<AtomicU32>,
    next_request: u32,
}

impl Session {
    /// The running worker, or a new one after a crash.
    async fn worker(&mut self) -> Result<Arc<Link>, SidecarError> {
        if let Some(worker) = &self.worker {
            let link = Arc::clone(&worker.link);
            if link.alive.load(Ordering::Relaxed) && idle(&link).await {
                return Ok(link);
            }
            link.process.kill();
            link.process.exited().await;
            self.worker = None;
        }
        if self.crashes.load(Ordering::Relaxed) > RESTARTS {
            return Err(SidecarError::CrashLoop);
        }
        let worker = Worker::start(&self.launch, &self.spec, Arc::clone(&self.crashes)).await;
        let worker = worker.inspect_err(|_| {
            self.crashes.fetch_add(1, Ordering::Relaxed);
        })?;
        let link = Arc::clone(&worker.link);
        self.hello = worker.hello.clone();
        self.worker = Some(worker);
        Ok(link)
    }
}

/// Whether the worker is free. If the reader of the last request left early, the worker gets
/// time to stop.
async fn idle(link: &Link) -> bool {
    let request = link.active().as_ref().map(|active| active.id);
    let Some(request) = request else {
        return true;
    };
    cancel(link, request).await;
    let mut busy = link.busy.subscribe();
    let settled = busy.wait_for(|busy| !*busy);
    let settled = tokio::time::timeout(CANCEL_GRACE, settled).await;
    settled.is_ok() && link.alive.load(Ordering::Relaxed)
}

#[async_trait]
impl SidecarSession for Session {
    fn hello(&self) -> &SidecarHello {
        &self.hello
    }

    async fn call(
        &mut self,
        request: SidecarRequest,
        input: Vec<RecordBatch>,
        deadline_ms: u64,
    ) -> Result<SidecarStream, SidecarError> {
        let request = encode(&request)?;
        if request.len() as u64 > FrameKind::Request.max_payload() {
            return Err(protocol("the request is too large"));
        }
        let link = self.worker().await?;
        let id = self.next_request;
        self.next_request = self.next_request.checked_add(1).unwrap_or(1);

        let bytes = input.iter().map(row_bytes).fold(0, u64::saturating_add);
        let handoff = if bytes > FILE_HANDOFF_BYTES {
            let writing = Arc::clone(&link);
            let batches = input.clone();
            let write = tokio::task::spawn_blocking(move || {
                write_file(writing.directory.path(), id, &batches)
            });
            Some(
                write
                    .await
                    .map_err(|_| protocol("the input cannot be written"))??,
            )
        } else {
            None
        };
        let chunks = if handoff.is_some() {
            None
        } else {
            Chunks::new(input)?
        };
        let (items, received) = mpsc::channel(QUEUE);
        *link.active() = Some(Active {
            id,
            items: items.clone(),
            input: handoff.as_ref().map(|file| PathBuf::from(&file.path)),
        });
        link.busy.send_replace(true);
        // If the reader task ended before it could see this request, nobody would answer it.
        if !link.alive.load(Ordering::Relaxed) && link.settle().is_some() {
            self.crashes.fetch_add(1, Ordering::Relaxed);
            let exited = SidecarError::Exited { status: None };
            return Err(link.verdict.get().map_or(exited, Ending::error));
        }
        // Not awaited: the worker may answer before it has read all input.
        let sending = Arc::clone(&link);
        tokio::spawn(async move {
            if let Err(error) = send_request(&sending, id, &request, handoff, chunks).await {
                // The reader reports a closed connection. Anything else is reported here.
                let still_ours = sending
                    .active()
                    .as_ref()
                    .is_some_and(|active| active.id == id);
                if still_ours && sending.alive.load(Ordering::Relaxed) {
                    let _ = items.send(Err(error)).await;
                    sending.process.kill();
                }
            }
        });
        Ok(replies(
            link,
            received,
            deadline_ms,
            Arc::clone(&self.redactor),
        ))
    }

    async fn shutdown(mut self: Box<Self>) -> Result<(), SidecarError> {
        let Some(worker) = self.worker.take() else {
            return Ok(());
        };
        let link = &worker.link;
        let grace = Duration::from_millis(self.spec.shutdown_grace_ms);
        let ask = async {
            link.writer
                .lock()
                .await
                .send(FrameKind::Shutdown, 0, &[])
                .await
        };
        // The writer can be held by input that the worker does not read.
        let _ = tokio::time::timeout(grace, ask).await;
        let status = link.process.finish(grace).await;
        match status.and_then(|status| status.code()) {
            Some(0) => Ok(()),
            status => Err(SidecarError::Exited { status }),
        }
    }
}

async fn send_request(
    link: &Link,
    id: u32,
    request: &[u8],
    handoff: Option<FileHandoff>,
    mut chunks: Option<Chunks>,
) -> Result<(), SidecarError> {
    // Taken per frame, so that a `Cancel` can go between two of them.
    let send = async |kind, payload: &[u8]| link.writer.lock().await.send(kind, id, payload).await;
    send(FrameKind::Request, request).await?;
    if let Some(handoff) = handoff {
        send(FrameKind::File, &encode(&handoff)?).await?;
    }
    while let Some(mut encoder) = chunks.take() {
        let encoded =
            tokio::task::spawn_blocking(move || encoder.next().map(|next| (encoder, next)));
        let (encoder, payload) = encoded
            .await
            .map_err(|_| protocol("the input cannot be encoded"))??;
        if let Some(payload) = payload {
            send(FrameKind::Data, &payload).await?;
            chunks = Some(encoder);
        }
    }
    send(FrameKind::EndOfData, &[]).await
}

/// The stream that the caller reads. It ends after `Done` or after the first error.
fn replies(
    link: Arc<Link>,
    received: mpsc::Receiver<Result<SidecarItem, SidecarError>>,
    deadline_ms: u64,
    redactor: Arc<dyn Redactor>,
) -> SidecarStream {
    let deadline = Duration::from_millis(deadline_ms);
    let state = Some((link, received, redactor));
    Box::pin(futures_util::stream::unfold(
        state,
        move |state| async move {
            let (link, mut received, redactor) = state?;
            let item = match tokio::time::timeout(deadline, received.recv()).await {
                Ok(Some(item)) => item,
                Ok(None) => Err(SidecarError::Exited { status: None }),
                Err(_) => {
                    link.end(Ending::Deadline);
                    if link.settle().is_some() {
                        link.crashes.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(SidecarError::Deadline)
                }
            };
            let item = item.map_err(|error| match error {
                // Written by the worker, so it was not redacted.
                SidecarError::Remote(mut report) => {
                    report.message = Redacted::text(&*redactor, report.message.get());
                    SidecarError::Remote(report)
                }
                error => error,
            });
            let last = matches!(item, Err(_) | Ok(SidecarItem::Reply(SidecarReply::Done)));
            Some((item, (!last).then_some((link, received, redactor))))
        },
    ))
}
