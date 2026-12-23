//! The supervised `pretrain-runner` process (`02` section 7, `11c` section 2, `11` M-5).
//!
//! - The worker sees an explicit allowlist of variables and nothing else, so provider keys,
//!   DSNs and serve tokens never reach a process that receives Vault documents.
//! - It runs in isolated mode (`-I`: no `PYTHON*` variables, no user site, no working directory
//!   on the path), from its private socket directory, in a process group of its own. The group
//!   is killed when the [`Worker`] is dropped, so an overdue or failed worker leaves nothing.
//! - The socket directory is created `0700` in one step and the socket is `0600`. The peer's
//!   uid must be ours, and the Hello must carry the token and the pid of the child.
//! - Every request has an absolute deadline. Each frame must arrive in full within the frame
//!   limit and the deadline. A heartbeat renews only the silence window, never the deadline, and
//!   one that reports more memory than the Welcome limit ends the worker.

use std::{
    ffi::OsString,
    fs::{self, DirBuilder, Permissions},
    os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream},
    process::{Child, Command},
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

/// Partition tags of `raw_bytes_v1` records.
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

/// What a Python child may see of our environment (`02` section 7.4). Everything else, such as
/// `OPENROUTER_API_KEY`, `SARVAM_API_KEY`, `LOCALRSI_DSN` or `LOCALRSI_SERVE_TOKEN`, is removed.
pub(super) const ENVIRONMENT: [&str; 5] = ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"];

/// Runs the package from an explicit path under `-I`, which ignores `PYTHONPATH`.
const BOOT: &str = "import runpy, sys\nsys.path.insert(0, sys.argv.pop(1))\nrunpy.run_module('localrsi_pretrain_runner', run_name='__main__', alter_sys=True)\n";

pub(super) fn python() -> OsString {
    std::env::var_os("LOCALRSI_PYTHON").unwrap_or_else(|| OsString::from("python3"))
}

/// A Python command with a scrubbed environment, isolated mode and no bytecode files.
pub(super) fn isolated_python(directory: &Path) -> Command {
    let mut command = Command::new(python());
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
    command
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

fn record(tag: u8, doc: &Doc, out: &mut Vec<u8>) {
    out.push(tag);
    out.extend_from_slice(&(doc.id.len() as u32).to_le_bytes());
    out.extend_from_slice(doc.id.as_bytes());
    out.extend_from_slice(&(doc.domain.len() as u16).to_le_bytes());
    out.extend_from_slice(doc.domain.as_bytes());
    out.extend_from_slice(&(doc.data.len() as u64).to_le_bytes());
    out.extend_from_slice(&doc.data);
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
    /// After a deadline or a protocol error the worker's state is unknown: it takes no request.
    broken: bool,
    pub(super) version: String,
    _dir: SocketDir,
}

impl Drop for Worker {
    fn drop(&mut self) {
        kill_group(self.pgid);
    }
}

impl Worker {
    pub(super) async fn start(seed: u64, memory_limit: u64) -> anyhow::Result<Self> {
        let package = package()?;
        let dir = SocketDir::create()?;
        let (listener, socket) = bind_private(&dir)?;
        let owner = fs::metadata(dir.path())?.uid();
        let mut command = isolated_python(dir.path());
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
        let mut worker = Self {
            stream,
            child,
            pgid,
            send_seq: 0,
            recv_seq: 0,
            next_id: 1,
            memory_limit,
            broken: false,
            version: String::new(),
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
        let written = timeout_at(deadline.min(Instant::now() + FRAME), async {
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

    /// The next frame. Its header must arrive within the silence window and the deadline, and
    /// its payload within the frame limit and the deadline.
    async fn recv(&mut self, deadline: Instant) -> anyhow::Result<(u8, u32, Vec<u8>)> {
        let mut head = [0u8; 32];
        let first = deadline.min(Instant::now() + SILENCE);
        match timeout_at(first, self.stream.read_exact(&mut head)).await {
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
        let rest = deadline.min(Instant::now() + FRAME);
        match timeout_at(rest, self.stream.read_exact(&mut payload)).await {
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
        let result = self.exchange(id, request, docs, deadline).await;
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
                record(*tag, doc, &mut one);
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
                    return Err(refuse(
                        Exit::Preflight,
                        "the pretrain runner exceeded its memory limit",
                    ));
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

    /// A worker that answers nothing is cut off at the deadline, not at its silence window.
    #[tokio::test]
    async fn a_deadline_bounds_the_whole_request() {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let child = Command::new("/bin/sleep")
            .arg("30")
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id().unwrap();
        let mut worker = Worker {
            stream: ours,
            child,
            pgid,
            send_seq: 0,
            recv_seq: 0,
            next_id: 1,
            memory_limit: 1 << 30,
            broken: false,
            version: String::new(),
            _dir: SocketDir::create().unwrap(),
        };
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

    /// A heartbeat above the Welcome limit ends the request with a resource refusal.
    #[tokio::test]
    async fn a_heartbeat_over_the_memory_limit_ends_the_worker() {
        let (ours, mut theirs) = UnixStream::pair().unwrap();
        let child = Command::new("/bin/sleep")
            .arg("30")
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id().unwrap();
        let mut worker = Worker {
            stream: ours,
            child,
            pgid,
            send_seq: 0,
            recv_seq: 0,
            next_id: 1,
            memory_limit: 1000,
            broken: false,
            version: String::new(),
            _dir: SocketDir::create().unwrap(),
        };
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
}
