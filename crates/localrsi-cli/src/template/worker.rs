//! The supervised `pretrain-runner` process (`02` section 7, `11c` section 2, `11` M-5).
//!
//! - The worker sees an explicit allowlist of variables and nothing else, so provider keys,
//!   DSNs and serve tokens never reach a process that receives Vault documents.
//! - It runs in isolated mode (`-I`: no `PYTHON*` variables, no user site, no working directory
//!   on the path), from its private socket directory, in a process group of its own. The group
//!   is killed when the [`Worker`] is dropped, so an overdue or failed worker leaves nothing.
//! - The socket directory is created `0700` in one step and the socket is `0600`. The peer's
//!   uid must be ours, and the Hello must carry the token and the pid of the child.
//! - Every request has an absolute deadline, which the worker also receives (`deadline_ms`) and
//!   enforces on its own clock. Each frame has ONE absolute end, fixed before its first byte, that
//!   covers header and payload. A heartbeat renews only the silence window, never the deadline.
//! - Memory is watched twice: a heartbeat that reports more than the Welcome limit ends the
//!   worker, and so does the resident set of its process group as the operating system reports it
//!   (`localrsi_probe::process_tree_rss_bytes`), which the worker cannot understate (`11e`).
//! - The interpreter is pinned ([`python`]): an absolute path that only root or we can change,
//!   never a `python3` that the ambient `PATH` happens to name first.

use std::{
    fs::{self, DirBuilder, Permissions},
    os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Stdio,
    sync::OnceLock,
    time::Duration,
};

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream},
    process::{Child, Command},
    sync::watch,
    task::JoinHandle,
    time::{Instant, timeout, timeout_at},
};

use super::corpus::Doc;
use crate::{
    app::{hex, workers_dir},
    cli::Exit,
    exit::refuse,
};

const HELLO: u8 = 1;
const WELCOME: u8 = 2;
const REQUEST: u8 = 3;
const DATA: u8 = 4;
const END_OF_DATA: u8 = 6;
const REPLY: u8 = 7;
const HEARTBEAT: u8 = 8;
const CANCEL: u8 = 9;
const SHUTDOWN: u8 = 10;

/// Partition tags of `raw_bytes_v2` records.
pub(super) const TAG_FIT: u8 = 1;
pub(super) const TAG_INNER: u8 = 2;
pub(super) const TAG_SEALED: u8 = 3;

pub(super) const MAX_DATA_BYTES: usize = 8 << 20;
const MAX_CONTROL_BYTES: usize = 1 << 20;
/// Longest silence between two frames; the worker sends a heartbeat every second.
const SILENCE: Duration = Duration::from_secs(30);
/// A whole frame, header to last byte, must arrive or leave within this.
const FRAME: Duration = Duration::from_secs(60);
const CONNECT: Duration = Duration::from_secs(60);
const LEAVE: Duration = Duration::from_secs(10);
/// How often the supervisor reads the worker's resident set itself.
const RSS_PERIOD: Duration = Duration::from_millis(250);
/// The worker's own deadline ends this much before ours (at most a tenth of the budget), so its
/// `deadline_exceeded` reply arrives while we still listen.
const WORKER_MARGIN: Duration = Duration::from_secs(2);

/// What a Python child may see of our environment (`02` section 7.4). Everything else, such as
/// `OPENROUTER_API_KEY`, `SARVAM_API_KEY`, `LOCALRSI_DSN` or `LOCALRSI_SERVE_TOKEN`, is removed.
pub(super) const ENVIRONMENT: [&str; 5] = ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"];

/// Runs the package from an explicit path under `-I`, which ignores `PYTHONPATH`.
const BOOT: &str = "import runpy, sys\nsys.path.insert(0, sys.argv.pop(1))\nrunpy.run_module('localrsi_pretrain_runner', run_name='__main__', alter_sys=True)\n";

fn untrusted_python() -> anyhow::Error {
    refuse(
        Exit::Preflight,
        "no trusted python3: set LOCALRSI_PYTHON to the absolute path of an interpreter that only \
         root or you can change",
    )
}

/// Our user ID, read from a directory we create: `std` has no `getuid` and this crate no `libc`.
fn own_uid() -> anyhow::Result<u32> {
    static UID: OnceLock<u32> = OnceLock::new();
    if let Some(uid) = UID.get() {
        return Ok(*uid);
    }
    let dir = SocketDir::create()?;
    let uid = fs::metadata(dir.path())?.uid();
    Ok(*UID.get_or_init(|| uid))
}

/// Groups whose members can become root anyway, so their write bit gives nobody new power:
/// `wheel` (0) and, on macOS, `admin` (80), which owns Homebrew's group-writable `Cellar`.
fn privileged_group(gid: u32) -> bool {
    gid == 0 || (cfg!(target_os = "macos") && gid == 80)
}

/// Root or we own `meta`, and nobody else may write it: no other write bit and no group write bit
/// of an unprivileged group, except on a directory that root owns with the sticky bit (`/tmp`),
/// where others cannot rename our entries.
fn owned_safely(meta: &fs::Metadata, uid: u32) -> bool {
    let mode = meta.permissions().mode();
    let owner = meta.uid() == 0 || meta.uid() == uid;
    let sticky_root = meta.is_dir() && mode & 0o1000 != 0 && meta.uid() == 0;
    let others = mode & 0o002 != 0;
    let group = mode & 0o020 != 0 && !privileged_group(meta.gid());
    owner && (sticky_root || !(others || group))
}

/// `path` (already free of links) is a regular executable that only root or `uid` can change,
/// and so is every directory above it, so nobody else can swap it between this check and the run.
fn trusted_interpreter(path: &Path, uid: u32) -> bool {
    let file = match fs::metadata(path) {
        Ok(meta) => meta,
        Err(_) => return false,
    };
    let executable = file.permissions().mode() & 0o111 != 0;
    if !file.is_file() || !executable || !owned_safely(&file, uid) || file.is_dir() {
        return false;
    }
    path.ancestors()
        .skip(1)
        .all(|dir| fs::metadata(dir).is_ok_and(|meta| owned_safely(&meta, uid)))
}

/// The interpreter of every Python child (`11d`, High: `python3` came from the ambient `PATH`, so
/// a writable directory early on it, or `.`, chose the code that receives Vault documents).
///
/// `LOCALRSI_PYTHON` must be an absolute path and pass [`trusted_interpreter`]. Without it, each
/// `python3` in an absolute `PATH` directory is resolved in order and the first that passes
/// [`trusted_interpreter`] is chosen; relative entries and untrusted directories are skipped. That
/// resolved path runs, not the name.
pub(super) fn python() -> anyhow::Result<PathBuf> {
    let uid = own_uid()?;
    if let Some(path) = std::env::var_os("LOCALRSI_PYTHON") {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(untrusted_python());
        }
        let resolved = fs::canonicalize(&path).map_err(|_| untrusted_python())?;
        return if trusted_interpreter(&resolved, uid) {
            Ok(resolved)
        } else {
            Err(untrusted_python())
        };
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths).filter(|dir| dir.is_absolute()) {
            let candidate = dir.join("python3");
            if !candidate.is_file() {
                continue;
            }
            if let Ok(resolved) = fs::canonicalize(&candidate)
                && trusted_interpreter(&resolved, uid)
            {
                return Ok(resolved);
            }
        }
    }
    Err(untrusted_python())
}

/// A Python command with a scrubbed environment, isolated mode and no bytecode files, run by the
/// pinned interpreter.
pub(super) fn isolated_python(directory: &Path) -> anyhow::Result<Command> {
    let mut command = Command::new(python()?);
    command
        .args(["-I", "-B"])
        .current_dir(directory)
        .env_clear()
        .envs(
            ENVIRONMENT
                .iter()
                .filter_map(|name| Some((name, std::env::var_os(name)?))),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    Ok(command)
}

/// The absolute directory of `workers/pretrain-runner`: the child runs elsewhere.
pub(super) fn package() -> anyhow::Result<PathBuf> {
    let package = workers_dir().join("pretrain-runner");
    match fs::canonicalize(&package) {
        Ok(path) if path.join("localrsi_pretrain_runner").is_dir() => Ok(path),
        _ => Err(refuse(
            Exit::Preflight,
            format!(
                "workers/pretrain-runner is not installed at {}",
                package.display()
            ),
        )),
    }
}

/// `runner.code_hash()`: SHA-256 over the name and digest of every `*.py` of the package, sorted
/// by name. Every receipt must carry this value, so a receipt from other code is refused.
pub(super) fn code_hash(package: &Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    let dir = package.join("localrsi_pretrain_runner");
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.ends_with(".py") && fs::symlink_metadata(entry.path())?.is_file() {
            names.push(name);
        }
    }
    names.sort();
    let mut digests = Vec::with_capacity(names.len());
    for name in &names {
        let digest: [u8; 32] = Sha256::digest(fs::read(dir.join(name))?).into();
        digests.push(digest);
    }
    let mut parts: Vec<&[u8]> = Vec::with_capacity(2 * names.len());
    for (name, digest) in names.iter().zip(&digests) {
        parts.extend([name.as_bytes(), digest.as_slice()]);
    }
    Ok(hex(&super::corpus::hash_parts(
        "localrsi.pretrain.code.v1",
        &parts,
    )))
}

/// Kills every process of the group. `/bin/kill` takes a negative ID for a group, which keeps
/// this free of `unsafe` and of a new dependency.
fn kill_group(pgid: u32) {
    let _ = std::process::Command::new("/bin/kill")
        .args(["-s", "KILL", "--", &format!("-{pgid}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// `0700`, created in one step: it fails if anything is already there, so a planted link or
/// directory is never used. Deleted on drop.
pub(super) struct SocketDir(PathBuf);

impl SocketDir {
    pub(super) fn create() -> anyhow::Result<Self> {
        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce)?;
        // Short: a Unix socket path has at most 104 bytes on macOS.
        let path = std::env::temp_dir().join(format!("lrsi-{}", hex(&nonce)));
        DirBuilder::new().mode(0o700).create(&path)?;
        let dir = Self(path);
        fs::set_permissions(&dir.0, Permissions::from_mode(0o700))?;
        let meta = fs::symlink_metadata(&dir.0)?;
        if !meta.is_dir() || meta.permissions().mode() & 0o777 != 0o700 {
            return Err(refuse(
                Exit::Policy,
                "the worker's directory is not private",
            ));
        }
        Ok(dir)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for SocketDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Binds the socket and makes it `0600` before any process can connect.
pub(super) fn bind_private(dir: &SocketDir) -> anyhow::Result<(UnixListener, PathBuf)> {
    let socket = dir.path().join("w.sock");
    let listener = UnixListener::bind(&socket)?;
    fs::set_permissions(&socket, Permissions::from_mode(0o600))?;
    if fs::symlink_metadata(&socket)?.permissions().mode() & 0o777 != 0o600 {
        return Err(refuse(Exit::Policy, "the worker's socket is not private"));
    }
    Ok((listener, socket))
}

fn header(kind: u8, id: u32, seq: u64, len: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[..4].copy_from_slice(b"LRSI");
    out[4..6].copy_from_slice(&1u16.to_le_bytes());
    out[6] = kind;
    out[8..12].copy_from_slice(&id.to_le_bytes());
    out[16..24].copy_from_slice(&seq.to_le_bytes());
    out[24..32].copy_from_slice(&(len as u64).to_le_bytes());
    out
}

/// One `raw_bytes_v2` record (`frames.encode_record`): tag, `u32` ID length, ID, `u16` domain
/// length, domain, `u16` group length, group (empty for none), `u64` length, bytes. The bounds are
/// the worker's, so a record it would refuse is refused here first.
fn record(tag: u8, doc: &Doc, out: &mut Vec<u8>) -> anyhow::Result<()> {
    use super::corpus::{MAX_DOMAIN_BYTES, MAX_GROUP_BYTES, MAX_ID_BYTES};
    let group = doc.group.as_deref().unwrap_or("");
    let fits = (1..=MAX_ID_BYTES).contains(&doc.id.len())
        && doc.domain.len() <= MAX_DOMAIN_BYTES
        && group.len() <= MAX_GROUP_BYTES
        && (doc.group.is_none() || !group.is_empty());
    if !fits {
        return Err(refuse(
            Exit::Usage,
            format!(
                "document {} has an ID, domain or source group the wire does not allow",
                doc.id
            ),
        ));
    }
    out.push(tag);
    out.extend_from_slice(&(doc.id.len() as u32).to_le_bytes());
    out.extend_from_slice(doc.id.as_bytes());
    out.extend_from_slice(&(doc.domain.len() as u16).to_le_bytes());
    out.extend_from_slice(doc.domain.as_bytes());
    out.extend_from_slice(&(group.len() as u16).to_le_bytes());
    out.extend_from_slice(group.as_bytes());
    out.extend_from_slice(&(doc.data.len() as u64).to_le_bytes());
    out.extend_from_slice(&doc.data);
    Ok(())
}

fn over_memory() -> anyhow::Error {
    refuse(
        Exit::Preflight,
        "the pretrain runner exceeded its memory limit",
    )
}

/// Reads the resident set of the worker's process group every [`RSS_PERIOD`] and, above `limit`,
/// kills the group and raises the alarm. The worker's own heartbeat is not trusted for this.
fn watch_memory(pgid: u32, limit: u64) -> (JoinHandle<()>, watch::Receiver<bool>) {
    let (alarm, heard) = watch::channel(false);
    let task = tokio::spawn(async move {
        if limit == 0 {
            return;
        }
        loop {
            let resident =
                tokio::task::spawn_blocking(move || localrsi_probe::process_tree_rss_bytes(pgid))
                    .await;
            match resident {
                Ok(Some(bytes)) if bytes > limit => {
                    let _ = alarm.send(true);
                    let _ = tokio::task::spawn_blocking(move || kill_group(pgid)).await;
                    return;
                }
                // The worker is gone; the stream reports that.
                Ok(None) | Err(_) => return,
                Ok(Some(_)) => {}
            }
            tokio::time::sleep(RSS_PERIOD).await;
        }
    });
    (task, heard)
}

fn protocol() -> anyhow::Error {
    refuse(
        Exit::Failure,
        "the pretrain runner broke the frame protocol",
    )
}

#[derive(Deserialize)]
struct Hello {
    kind: String,
    worker_version: String,
    token: String,
    pid: u32,
}

#[derive(Deserialize)]
struct Heartbeat {
    resident_bytes: u64,
    #[serde(default)]
    request_id: u32,
}

#[derive(Deserialize)]
struct WorkerError {
    #[serde(default)]
    class: String,
    #[serde(default)]
    code: String,
}

pub(super) struct Worker {
    stream: UnixStream,
    child: Child,
    pgid: u32,
    send_seq: u64,
    recv_seq: u64,
    next_id: u32,
    memory_limit: u64,
    /// [`SILENCE`] and [`FRAME`]; fields so that a test can shorten them.
    silence: Duration,
    frame: Duration,
    /// After a deadline or a protocol error the worker's state is unknown: it takes no request.
    broken: bool,
    pub(super) version: String,
    /// The supervisor's own memory watch ([`watch_memory`]) and its alarm.
    watchdog: JoinHandle<()>,
    memory_alarm: watch::Receiver<bool>,
    _dir: SocketDir,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.watchdog.abort();
        kill_group(self.pgid);
    }
}

impl Worker {
    pub(super) async fn start(seed: u64, memory_limit: u64) -> anyhow::Result<Self> {
        let package = package()?;
        let dir = SocketDir::create()?;
        let (listener, socket) = bind_private(&dir)?;
        let owner = fs::metadata(dir.path())?.uid();
        let mut command = isolated_python(dir.path())?;
        command
            .arg("-c")
            .arg(BOOT)
            .arg(&package)
            .arg("serve")
            .arg(&socket)
            .stdin(Stdio::piped())
            .process_group(0);
        let mut child = command
            .spawn()
            .map_err(|_| refuse(Exit::Preflight, "python3 cannot start the pretrain runner"))?;
        let pgid = child
            .id()
            .ok_or_else(|| refuse(Exit::Preflight, "the pretrain runner exited at once"))?;
        let mut token = [0u8; 32];
        getrandom::fill(&mut token)?;
        let token = hex(&token);
        if let Some(mut stdin) = child.stdin.take() {
            // A worker that died has closed the pipe; that shows up as no connection below.
            let _ = stdin.write_all(format!("{token}\n").as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let accepted = timeout(CONNECT, listener.accept()).await;
        drop(listener);
        let _ = fs::remove_file(&socket);
        let stream = match accepted {
            Ok(Ok((stream, _))) => stream,
            _ => {
                kill_group(pgid);
                return Err(refuse(
                    Exit::Preflight,
                    "the pretrain runner did not connect",
                ));
            }
        };
        let (watchdog, memory_alarm) = watch_memory(pgid, memory_limit);
        let mut worker = Self {
            stream,
            child,
            pgid,
            send_seq: 0,
            recv_seq: 0,
            next_id: 1,
            memory_limit,
            silence: SILENCE,
            frame: FRAME,
            broken: false,
            version: String::new(),
            watchdog,
            memory_alarm,
            _dir: dir,
        };
        if worker.stream.peer_cred()?.uid() != owner {
            return Err(refuse(
                Exit::Policy,
                "another user connected to the worker's socket",
            ));
        }
        let deadline = Instant::now() + CONNECT;
        let (kind, id, payload) = worker.recv(deadline).await?;
        let hello: Hello = serde_json::from_slice(&payload).map_err(|_| protocol())?;
        let token_ok = blake3::hash(hello.token.as_bytes()) == blake3::hash(token.as_bytes());
        if kind != HELLO
            || id != 0
            || hello.kind != "pretrain_runner"
            || !token_ok
            || hello.pid != worker.pgid
        {
            return Err(refuse(
                Exit::Policy,
                "the pretrain runner did not identify itself",
            ));
        }
        worker.version = hello.worker_version;
        let welcome = json!({
            "memory_limit_bytes": memory_limit,
            "heartbeat_ms": 1000,
            "seed": seed,
        });
        worker
            .send(WELCOME, 0, &serde_json::to_vec(&welcome)?, deadline)
            .await?;
        Ok(worker)
    }

    async fn send(
        &mut self,
        kind: u8,
        id: u32,
        payload: &[u8],
        deadline: Instant,
    ) -> anyhow::Result<()> {
        let head = header(kind, id, self.send_seq, payload.len());
        let stream = &mut self.stream;
        let written = timeout_at(deadline.min(Instant::now() + self.frame), async {
            stream.write_all(&head).await?;
            stream.write_all(payload).await
        })
        .await;
        match written {
            Ok(Ok(())) => {
                self.send_seq += 1;
                Ok(())
            }
            Ok(Err(error)) => {
                self.broken = true;
                Err(error.into())
            }
            Err(_) => {
                self.broken = true;
                Err(overdue(deadline))
            }
        }
    }

    /// The next frame. ONE absolute end is fixed before its first byte: the frame limit, capped
    /// by the deadline. The header must also arrive within the silence window, and the payload
    /// shares the same end, so a slow header cannot buy the payload a new frame limit (`11e`).
    async fn recv(&mut self, deadline: Instant) -> anyhow::Result<(u8, u32, Vec<u8>)> {
        let begun = Instant::now();
        let frame_end = deadline.min(begun + self.frame);
        let mut head = [0u8; 32];
        let header_by = frame_end.min(begun + self.silence);
        match timeout_at(header_by, self.stream.read_exact(&mut head)).await {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => {
                self.broken = true;
                return Err(error.into());
            }
            Err(_) => {
                self.broken = true;
                return Err(overdue(deadline));
            }
        }
        let word = |range: std::ops::Range<usize>| {
            let mut bytes = [0u8; 8];
            bytes[..range.len()].copy_from_slice(&head[range]);
            u64::from_le_bytes(bytes)
        };
        let (kind, id, seq, len) = (head[6], word(8..12) as u32, word(16..24), word(24..32));
        let limit = match kind {
            HELLO | REPLY | HEARTBEAT => MAX_CONTROL_BYTES as u64,
            // The worker never sends Data, Cancel or anything else.
            _ => 0,
        };
        let bad = &head[..4] != b"LRSI"
            || word(4..6) != 1
            || head[7] != 0
            || word(12..16) != 0
            || seq != self.recv_seq
            || limit == 0
            || len > limit;
        if bad {
            self.broken = true;
            return Err(protocol());
        }
        self.recv_seq += 1;
        let mut payload = vec![0u8; usize::try_from(len)?];
        match timeout_at(frame_end, self.stream.read_exact(&mut payload)).await {
            Ok(Ok(_)) => Ok((kind, id, payload)),
            Ok(Err(error)) => {
                self.broken = true;
                Err(error.into())
            }
            Err(_) => {
                self.broken = true;
                Err(overdue(deadline))
            }
        }
    }

    /// One operation, which must finish by `deadline`: its receipt, or the worker's error code.
    pub(super) async fn call(
        &mut self,
        request: &Value,
        docs: &[(u8, &[Doc])],
        deadline: Instant,
    ) -> anyhow::Result<Value> {
        if self.broken {
            return Err(refuse(
                Exit::Failure,
                "the pretrain runner is no longer usable",
            ));
        }
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or_else(protocol)?;
        // The worker enforces the same deadline on its own clock, a little earlier than ours.
        let mut request = request.clone();
        let left = deadline.saturating_duration_since(Instant::now());
        let worker_left = left.saturating_sub(WORKER_MARGIN.min(left / 10));
        let deadline_ms = u64::try_from(worker_left.as_millis()).unwrap_or(u64::MAX);
        match request.as_object_mut() {
            Some(fields) => {
                fields.insert("deadline_ms".to_owned(), json!(deadline_ms.max(1)));
            }
            None => return Err(protocol()),
        }
        let mut alarm = self.memory_alarm.clone();
        let result = tokio::select! {
            result = self.exchange(id, &request, docs, deadline) => result,
            _ = alarm.wait_for(|over| *over) => Err(over_memory()),
        };
        let result = if *self.memory_alarm.borrow() {
            self.broken = true;
            Err(over_memory())
        } else {
            result
        };
        if result.is_err() && Instant::now() >= deadline {
            // Best effort: the caller drops the worker, which kills its process group.
            self.broken = true;
            let _ = timeout(
                Duration::from_secs(1),
                self.stream.write_all(&header(CANCEL, id, self.send_seq, 0)),
            )
            .await;
        }
        result
    }

    async fn exchange(
        &mut self,
        id: u32,
        request: &Value,
        docs: &[(u8, &[Doc])],
        deadline: Instant,
    ) -> anyhow::Result<Value> {
        self.send(REQUEST, id, &serde_json::to_vec(request)?, deadline)
            .await?;
        let mut buffer = Vec::new();
        for (tag, part) in docs {
            for doc in *part {
                let mut one = Vec::new();
                record(*tag, doc, &mut one)?;
                if one.len() > MAX_DATA_BYTES {
                    return Err(refuse(
                        Exit::Usage,
                        format!("document {} is larger than one Data frame", doc.id),
                    ));
                }
                if buffer.len() + one.len() > MAX_DATA_BYTES {
                    let full = std::mem::take(&mut buffer);
                    self.send(DATA, id, &full, deadline).await?;
                }
                buffer.extend_from_slice(&one);
            }
        }
        if !buffer.is_empty() {
            self.send(DATA, id, &buffer, deadline).await?;
        }
        self.send(END_OF_DATA, id, &[], deadline).await?;
        let mut receipt = None;
        loop {
            let (kind, reply_id, payload) = self.recv(deadline).await?;
            if kind == HEARTBEAT {
                let beat: Heartbeat = serde_json::from_slice(&payload).map_err(|_| protocol())?;
                // A beat sent just before the previous request was cleared names that request;
                // one naming a request that was never sent is a protocol error.
                if beat.request_id > id {
                    self.broken = true;
                    return Err(protocol());
                }
                if self.memory_limit > 0 && beat.resident_bytes > self.memory_limit {
                    self.broken = true;
                    return Err(over_memory());
                }
                continue;
            }
            if kind != REPLY || reply_id != id {
                self.broken = true;
                return Err(refuse(
                    Exit::Failure,
                    "the pretrain runner sent an unexpected frame",
                ));
            }
            let reply: Value = serde_json::from_slice(&payload).map_err(|_| protocol())?;
            match reply.get("type").and_then(Value::as_str) {
                Some("pretrain") if receipt.is_none() => receipt = reply.get("receipt").cloned(),
                Some("done") => {
                    return receipt.ok_or_else(|| {
                        refuse(
                            Exit::Failure,
                            "the pretrain runner finished without a receipt",
                        )
                    });
                }
                Some("failed") => {
                    let error = reply
                        .get("error")
                        .cloned()
                        .and_then(|error| serde_json::from_value::<WorkerError>(error).ok());
                    let (class, code) = error.map_or_else(
                        || (String::new(), "unknown".to_owned()),
                        |error| (error.class, error.code),
                    );
                    let exit = match class.as_str() {
                        "security" => Exit::Policy,
                        "budget" => Exit::Preflight,
                        _ => Exit::Failure,
                    };
                    // A code is a fixed identifier; the worker's message is not shown.
                    let code: String = code
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_'))
                        .take(64)
                        .collect();
                    return Err(refuse(exit, format!("pretrain runner refused: {code}")));
                }
                _ => {
                    self.broken = true;
                    return Err(refuse(
                        Exit::Failure,
                        "the pretrain runner sent an unknown reply",
                    ));
                }
            }
        }
    }

    pub(super) async fn shutdown(mut self) {
        if !self.broken {
            let _ = self
                .send(SHUTDOWN, 0, &[], Instant::now() + Duration::from_secs(5))
                .await;
            let _ = timeout(LEAVE, self.child.wait()).await;
        }
        // Drop kills what is left of the group and deletes the socket directory.
    }
}

fn overdue(deadline: Instant) -> anyhow::Error {
    if Instant::now() >= deadline {
        refuse(
            Exit::Failure,
            "the pretrain runner did not finish within its budget",
        )
    } else {
        refuse(Exit::Failure, "the pretrain runner stopped answering")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_header_layout() {
        let head = header(REQUEST, 9, 3, 17);
        assert_eq!(&head[..4], b"LRSI");
        assert_eq!(head[6], REQUEST);
        assert_eq!(u32::from_le_bytes(head[8..12].try_into().unwrap()), 9);
        assert_eq!(u64::from_le_bytes(head[16..24].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(head[24..32].try_into().unwrap()), 17);
    }

    /// The hash the worker puts in every receipt, computed by the worker itself.
    #[tokio::test]
    async fn the_code_hash_matches_the_worker() {
        let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers/pretrain-runner");
        let package = fs::canonicalize(package).unwrap();
        let output = isolated_python(&package)
            .unwrap()
            .args([
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); \
                 from localrsi_pretrain_runner import runner; print(runner.code_hash())",
            ])
            .arg(&package)
            .stdout(Stdio::piped())
            .output()
            .await
            .unwrap();
        assert!(output.status.success());
        let theirs = String::from_utf8(output.stdout).unwrap();
        assert_eq!(code_hash(&package).unwrap(), theirs.trim());
    }

    /// `11c`, section 2: `0700` directory, `0600` socket, both checked.
    #[tokio::test]
    async fn the_socket_is_private_inside_a_private_directory() {
        let dir = SocketDir::create().unwrap();
        let (_listener, socket) = bind_private(&dir).unwrap();
        let mode = |path: &Path| fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(dir.path()), 0o700);
        assert_eq!(mode(&socket), 0o600);
        let path = dir.path().to_owned();
        drop(dir);
        assert!(!path.exists());
    }

    /// `11` M-5: the test process has many `CARGO_*` variables; none may reach the child.
    #[tokio::test]
    async fn the_child_environment_is_an_allowlist() {
        assert!(std::env::vars_os().any(|(name, _)| name.to_string_lossy().starts_with("CARGO")));
        let dir = tempfile::tempdir().unwrap();
        let output = isolated_python(dir.path())
            .unwrap()
            .args([
                "-c",
                "import os, json; print(json.dumps(sorted(os.environ)))",
            ])
            .stdout(Stdio::piped())
            .output()
            .await
            .unwrap();
        assert!(output.status.success());
        let names: Vec<String> = serde_json::from_slice(&output.stdout).unwrap();
        for name in &names {
            // Python and macOS add these two themselves.
            let added = name == "LC_CTYPE" || name.starts_with("__CF");
            assert!(
                ENVIRONMENT.contains(&name.as_str()) || added,
                "{name} leaked"
            );
        }
    }

    /// A worker around a stand-in process of its own group; the test holds the other end.
    fn fake(stream: UnixStream, memory_limit: u64) -> Worker {
        let child = Command::new("/bin/sleep")
            .arg("30")
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id().unwrap();
        let (watchdog, memory_alarm) = watch_memory(pgid, memory_limit);
        Worker {
            stream,
            child,
            pgid,
            send_seq: 0,
            recv_seq: 0,
            next_id: 1,
            memory_limit,
            silence: SILENCE,
            frame: FRAME,
            broken: false,
            version: String::new(),
            watchdog,
            memory_alarm,
            _dir: SocketDir::create().unwrap(),
        }
    }

    async fn read_frame(theirs: &mut UnixStream) -> (u8, Vec<u8>) {
        let mut head = [0u8; 32];
        theirs.read_exact(&mut head).await.unwrap();
        let len = u64::from_le_bytes(head[24..32].try_into().unwrap());
        let mut payload = vec![0u8; usize::try_from(len).unwrap()];
        theirs.read_exact(&mut payload).await.unwrap();
        (head[6], payload)
    }

    /// A worker that answers nothing is cut off at the deadline, not at its silence window.
    #[tokio::test]
    async fn a_deadline_bounds_the_whole_request() {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let mut worker = fake(ours, 1 << 40);
        let started = Instant::now();
        let deadline = started + Duration::from_millis(300);
        let error = worker
            .call(&json!({"op": "fingerprint"}), &[], deadline)
            .await
            .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(error.to_string().contains("budget"), "{error}");
        assert!(worker.call(&json!({}), &[], deadline).await.is_err());
        drop(theirs);
    }

    /// `11e`: the header had its own silence window and the payload then a fresh frame limit, so
    /// one frame could take both. Now a frame has one end: a header sent late in the silence
    /// window leaves the payload only what is left of the frame limit.
    #[tokio::test]
    async fn one_absolute_end_covers_header_and_payload() {
        let (ours, mut theirs) = UnixStream::pair().unwrap();
        let mut worker = fake(ours, 1 << 40);
        worker.silence = Duration::from_millis(400);
        worker.frame = Duration::from_millis(600);
        let started = Instant::now();
        let peer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(350)).await;
            // A header announcing 10 bytes, then nothing.
            theirs
                .write_all(&header(HEARTBEAT, 0, 0, 10))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_secs(3)).await;
            drop(theirs);
        });
        let error = worker
            .recv(started + Duration::from_secs(30))
            .await
            .unwrap_err();
        let waited = started.elapsed();
        // Old behaviour: 350 ms + a fresh 600 ms. Now the frame ends 600 ms after it began.
        assert!(waited < Duration::from_millis(900), "{waited:?}");
        assert!(waited >= Duration::from_millis(550), "{waited:?}");
        assert!(error.to_string().contains("stopped answering"), "{error}");
        peer.abort();
    }

    /// The worker learns the deadline (`deadline_ms`) and cancels the job itself, a little before
    /// the core gives up, so its own refusal can still arrive.
    #[tokio::test]
    async fn every_request_carries_the_deadline_to_the_worker() {
        let (ours, mut theirs) = UnixStream::pair().unwrap();
        let mut worker = fake(ours, 1 << 40);
        let deadline = Instant::now() + Duration::from_secs(20);
        let peer = tokio::spawn(async move {
            let (kind, payload) = read_frame(&mut theirs).await;
            (
                kind,
                serde_json::from_slice::<Value>(&payload).unwrap(),
                theirs,
            )
        });
        let request = json!({"op": "fingerprint"});
        let call = worker.call(&request, &[], deadline);
        let (kind, request, theirs) = tokio::select! {
            sent = peer => sent.unwrap(),
            _ = call => panic!("the call ended before the request was read"),
        };
        assert_eq!(kind, REQUEST);
        let ms = request["deadline_ms"].as_u64().unwrap();
        assert!((15_000..20_000).contains(&ms), "{ms}");
        assert_eq!(request["op"], "fingerprint");
        drop(theirs);
    }

    /// `11e`, supervisor: memory was only what the worker reported. A worker whose process group
    /// holds more than the limit is killed by the supervisor's own reading, though it never sends a
    /// heartbeat and its stream stays open.
    #[tokio::test]
    async fn the_supervisor_measures_the_workers_memory_itself() {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let mut worker = fake(ours, 1000);
        let started = Instant::now();
        let error = worker
            .call(
                &json!({"op": "fingerprint"}),
                &[],
                started + Duration::from_secs(20),
            )
            .await
            .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(crate::exit::exit_of(&error), Exit::Preflight, "{error}");
        assert!(error.to_string().contains("memory"), "{error}");
        // The supervisor killed the group: the stand-in ends by a signal, long before its 30 s.
        let status = timeout(Duration::from_secs(5), worker.child.wait()).await;
        assert!(
            matches!(status, Ok(Ok(status)) if !status.success()),
            "{status:?}"
        );
        drop(theirs);
    }

    /// A heartbeat above the Welcome limit ends the request with a resource refusal.
    #[tokio::test]
    async fn a_heartbeat_over_the_memory_limit_ends_the_worker() {
        let (ours, mut theirs) = UnixStream::pair().unwrap();
        let mut worker = fake(ours, 1 << 40);
        worker.memory_limit = 1000;
        let beat = serde_json::to_vec(&json!({"resident_bytes": 5000, "request_id": 1})).unwrap();
        let mut frame = header(HEARTBEAT, 0, 0, beat.len()).to_vec();
        frame.extend_from_slice(&beat);
        theirs.write_all(&frame).await.unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let error = worker
            .call(&json!({"op": "fingerprint"}), &[], deadline)
            .await
            .unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Preflight, "{error}");
    }

    /// `11d`, High: the wire dropped source groups. A `raw_bytes_v2` record from here decodes in
    /// the worker with its group, and no group decodes as none.
    #[tokio::test]
    async fn records_carry_the_source_group_to_the_worker() {
        let doc = |id: &str, group: Option<&str>| Doc {
            id: id.to_owned(),
            domain: "prose".to_owned(),
            group: group.map(str::to_owned),
            data: b"some bytes".to_vec(),
        };
        let mut payload = Vec::new();
        record(TAG_SEALED, &doc("a", Some("source-7")), &mut payload).unwrap();
        record(TAG_FIT, &doc("b", None), &mut payload).unwrap();
        let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers/pretrain-runner");
        let package = fs::canonicalize(package).unwrap();
        let output = isolated_python(&package)
            .unwrap()
            .args([
                "-c",
                "import sys, json; sys.path.insert(0, sys.argv[1]); \
                 from localrsi_pretrain_runner import frames; \
                 rows = [(p, d.doc_id, d.domain, d.group, d.data.decode()) \
                         for p, d in frames.unpack_documents(bytes.fromhex(sys.argv[2]))]; \
                 print(json.dumps(rows))",
            ])
            .arg(&package)
            .arg(hex(&payload))
            .stdout(Stdio::piped())
            .output()
            .await
            .unwrap();
        assert!(output.status.success());
        let rows: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            rows,
            json!([
                ["sealed_vault", "a", "prose", "source-7", "some bytes"],
                ["fit", "b", "prose", null, "some bytes"]
            ])
        );
        // An empty group would be a second spelling of "none": refused before it is sent.
        assert!(record(TAG_FIT, &doc("c", Some("")), &mut Vec::new()).is_err());
        let long = "g".repeat(257);
        assert!(record(TAG_FIT, &doc("c", Some(&long)), &mut Vec::new()).is_err());
    }

    /// `11d`, High: the interpreter came from the ambient `PATH`. A candidate that someone else
    /// could change, or that sits in such a directory, is refused; the one found here is absolute.
    #[test]
    fn only_an_interpreter_that_nobody_else_can_change_is_trusted() {
        let uid = own_uid().unwrap();
        // Use `/tmp` (root-owned sticky dir) when available so a host or CI `$TMPDIR` with
        // group-writable ancestors does not mask the permissions this test sets on `bin`/`python3`.
        let dir = if Path::new("/tmp").is_dir() {
            tempfile::tempdir_in("/tmp").unwrap()
        } else {
            tempfile::tempdir().unwrap()
        };
        let root = fs::canonicalize(dir.path()).unwrap();
        fs::set_permissions(&root, Permissions::from_mode(0o755)).unwrap();
        let bin = root.join("bin");
        fs::create_dir(&bin).unwrap();
        let python = bin.join("python3");
        fs::write(&python, b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&python, Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&bin, Permissions::from_mode(0o755)).unwrap();
        assert!(trusted_interpreter(&python, uid));
        fs::set_permissions(&python, Permissions::from_mode(0o775)).unwrap();
        let gid = fs::metadata(&python).unwrap().gid();
        assert_eq!(trusted_interpreter(&python, uid), privileged_group(gid));
        fs::set_permissions(&python, Permissions::from_mode(0o757)).unwrap();
        assert!(!trusted_interpreter(&python, uid));
        fs::set_permissions(&python, Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&bin, Permissions::from_mode(0o757)).unwrap();
        assert!(!trusted_interpreter(&python, uid));
        // A sticky directory that root does not own protects nothing.
        fs::set_permissions(&bin, Permissions::from_mode(0o1757)).unwrap();
        assert!(!trusted_interpreter(&python, uid) || uid == 0);
        fs::set_permissions(&bin, Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&python, Permissions::from_mode(0o644)).unwrap();
        assert!(!trusted_interpreter(&python, uid));
        // Another owner than root or us.
        assert!(!trusted_interpreter(&python, uid.wrapping_add(1)) || uid == 0);
        let found = python_or_skip();
        assert!(found.is_absolute() && found == fs::canonicalize(&found).unwrap());
    }

    fn python_or_skip() -> PathBuf {
        python().expect("a trusted python3 on this host")
    }
}
