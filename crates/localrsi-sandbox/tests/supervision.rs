//! Workers that die, lie or hang (`04` sections 7.2 and 7.4, FR-032). Most are shell scripts,
//! because no known program breaks the interpreter.
#![cfg(unix)]

mod support;

use std::{
    collections::HashMap,
    fs,
    num::NonZeroUsize,
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    process::Command,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use async_trait::async_trait;
use localrsi_sandbox::{CrashLog, WorkerSandbox};
use localrsi_types::{
    error::{SandboxError, SandboxLimitKind, StoreError},
    id::ContentHash,
    sandbox::*,
};
use support::*;

/// Says hello, then waits for the first bytes of a job.
const READY: &str = r#"printf '\016\000\000\000{"ready":true}'
dd bs=4 count=1 >/dev/null 2>&1"#;

/// `(name, what the script does after its start)`.
const FAKES: [(&str, &str); 10] = [
    ("aborts", "kill -ABRT $$"),
    ("runs_out_of_memory", "exit 65"),
    ("runs_out_of_cpu", "kill -XCPU $$"),
    ("exits", "exit 0"),
    ("babbles", r"printf '\005\000\000\000hello'; exec sleep 60"),
    (
        "sends_a_huge_header",
        r"printf '\377\377\377\377'; exec sleep 60",
    ),
    (
        "sends_a_huge_table",
        r#"printf '\025\000\000\000{"table":99999999999}'; exec sleep 60"#,
    ),
    (
        "sends_no_arrow",
        r#"while :; do printf '\013\000\000\000{"table":3}abc'; sleep 1; done"#,
    ),
    (
        "changes_its_mind",
        r#"printf '\013\000\000\000{"table":1}a\013\000\000\000{"table":1}b'; exec sleep 60"#,
    ),
    ("hangs", "exec sleep 60"),
];

/// Writes all scripts before the first process starts, so that none is open for writing in a
/// child that was forked meanwhile.
fn fake(name: &str) -> WorkerSandbox {
    static HOME: OnceLock<PathBuf> = OnceLock::new();
    let home = HOME.get_or_init(|| {
        let home = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fake-workers");
        fs::create_dir_all(&home).unwrap();
        let write = |name: &str, script: String| {
            let path = home.join(name);
            fs::write(&path, format!("#!/bin/sh\n{script}\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        };
        for (name, script) in FAKES {
            write(name, format!("{READY}\n{script}"));
        }
        let unlimited = r#"printf '\017\000\000\000{"ready":false}'"#;
        write("has_no_memory_limit", unlimited.to_owned());
        home
    });
    WorkerSandbox::new(home.join(name), NonZeroUsize::MIN)
}

fn identity() -> TransformSpec {
    body("return {'y': columns['x']}")
}

async fn run(sandbox: &WorkerSandbox) -> Result<TransformResult, SandboxError> {
    let limits = SandboxLimits {
        wall_ms: 1_500,
        ..SandboxLimits::default()
    };
    sandbox.execute(&identity(), &limits, ints(0..3)).await
}

/// A run store in memory.
#[derive(Default)]
struct Log {
    crashes: Mutex<HashMap<ContentHash, u32>>,
    broken: AtomicBool,
}

impl Log {
    fn check(&self) -> Result<(), StoreError> {
        if self.broken.load(Ordering::SeqCst) {
            return Err(StoreError::Busy);
        }
        Ok(())
    }
}

#[async_trait]
impl CrashLog for Log {
    async fn crashes(&self, code: ContentHash) -> Result<u32, StoreError> {
        self.check()?;
        Ok(self
            .crashes
            .lock()
            .unwrap()
            .get(&code)
            .copied()
            .unwrap_or(0))
    }

    async fn crashed(&self, code: ContentHash) -> Result<u32, StoreError> {
        self.check()?;
        let mut crashes = self.crashes.lock().unwrap();
        let count = crashes.entry(code).or_default();
        *count += 1;
        Ok(*count)
    }
}

/// `11f`, P2-L2: a program that has crashed once is blocked by its next crash also when the process
/// was started again in between.
#[tokio::test]
async fn p2_l2_a_crash_counts_in_the_next_process() {
    let log = Arc::new(Log::default());
    let process = || fake("aborts").with_crash_log(log.clone());
    let first = run(&process()).await;
    assert!(
        matches!(first, Err(SandboxError::WorkerCrashed)),
        "{first:?}"
    );
    let resumed = process();
    let second = run(&resumed).await;
    assert!(matches!(second, Err(SandboxError::Blocked)), "{second:?}");
    assert_eq!(log.crashes(identity().code_hash).await.unwrap(), 2);
    // From then on no process starts a worker for it.
    for sandbox in [resumed, process()] {
        let next = run(&sandbox).await;
        assert!(matches!(next, Err(SandboxError::Blocked)), "{next:?}");
    }
    assert_eq!(log.crashes(identity().code_hash).await.unwrap(), 2);

    // A crash that the log cannot take counts in this process, and nothing runs whose past cannot be
    // read.
    let log = Arc::new(Log::default());
    let sandbox = fake("aborts").with_crash_log(log.clone());
    assert!(run(&sandbox).await.is_err());
    log.broken.store(true, Ordering::SeqCst);
    let second = run(&sandbox).await;
    assert!(matches!(second, Err(SandboxError::Blocked)), "{second:?}");
    let unknown = run(&fake("aborts").with_crash_log(log.clone())).await;
    assert!(
        matches!(unknown, Err(SandboxError::WorkerCrashed)),
        "{unknown:?}"
    );
    log.broken.store(false, Ordering::SeqCst);
    assert_eq!(log.crashes(identity().code_hash).await.unwrap(), 1);
}

#[tokio::test]
async fn a_program_that_kills_two_workers_is_blocked() {
    for name in ["aborts", "exits", "babbles", "sends_a_huge_header"] {
        let sandbox = fake(name);
        let first = run(&sandbox).await;
        assert!(
            matches!(first, Err(SandboxError::WorkerCrashed)),
            "{name}: {first:?}"
        );
        for _ in 0..2 {
            let next = run(&sandbox).await;
            assert!(
                matches!(next, Err(SandboxError::Blocked)),
                "{name}: {next:?}"
            );
        }
        // Only this program, and only in this run.
        let other = body("return {'y': [1, 2, 3]}");
        let other = sandbox
            .execute(&other, &SandboxLimits::default(), ints(0..3))
            .await;
        assert!(
            matches!(other, Err(SandboxError::WorkerCrashed)),
            "{name}: {other:?}"
        );
    }
}

#[tokio::test]
async fn deaths_at_a_limit_are_limits() {
    for (name, expected) in [
        ("runs_out_of_memory", SandboxLimitKind::Memory),
        ("runs_out_of_cpu", SandboxLimitKind::Cpu),
        ("sends_a_huge_table", SandboxLimitKind::Output),
        ("hangs", SandboxLimitKind::Wall),
    ] {
        let sandbox = fake(name);
        // Not a crash, however often it happens.
        for _ in 0..3 {
            let started = Instant::now();
            assert_eq!(limit(&run(&sandbox).await), Some(expected), "{name}");
            assert!(started.elapsed().as_secs() < 5);
            assert!(sandbox.idle_workers().is_empty());
        }
    }
}

#[tokio::test]
async fn outputs_are_not_trusted() {
    let wrong = run(&fake("sends_no_arrow")).await;
    assert!(
        matches!(wrong, Err(SandboxError::OutputMismatch { .. })),
        "{wrong:?}"
    );
    let sandbox = fake("changes_its_mind");
    for _ in 0..2 {
        let changed = run(&sandbox).await;
        assert!(
            matches!(changed, Err(SandboxError::NonDeterministic)),
            "{changed:?}"
        );
    }
}

/// SBX-03: a build that forgot the allocator has no sandbox, not an unlimited one.
#[tokio::test]
async fn without_a_memory_limit_nothing_runs() {
    let result = run(&fake("has_no_memory_limit")).await;
    assert!(
        matches!(result, Err(SandboxError::NotImplemented(_))),
        "{result:?}"
    );
}

#[tokio::test]
async fn a_worker_that_dies_while_idle_is_nobodys_fault() {
    let sandbox = sandbox(1);
    run(&sandbox).await.unwrap();
    for _ in 0..3 {
        let [idle] = sandbox.idle_workers()[..] else {
            panic!("one idle worker");
        };
        let killed = Command::new("kill")
            .args(["-9", &idle.to_string()])
            .status();
        assert!(killed.unwrap().success());
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        run(&sandbox).await.unwrap();
        assert_ne!(sandbox.idle_workers(), [idle]);
    }
}

/// `08` section 7: a worker serves 256 jobs.
#[tokio::test]
async fn a_worker_is_replaced_after_256_jobs() {
    let sandbox = sandbox(1);
    let limits = SandboxLimits::default();
    let mut workers = Vec::new();
    for _ in 0..=256 {
        assert_eq!(sandbox.evaluate("1 + 1", &limits).await.unwrap(), "2");
        workers.extend(sandbox.idle_workers());
    }
    // The 256th job retires its worker, so nothing is idle after it.
    let first = workers[0];
    assert_eq!(workers.iter().filter(|w| **w == first).count(), 255);
    assert_eq!(workers.len(), 256);
    assert_ne!(workers[255], first);
}

/// What the operating system knows about a process: `(environment, directory, open files)`.
#[cfg(target_os = "linux")]
fn inspect(pid: u32) -> (String, PathBuf, Vec<String>) {
    let process = PathBuf::from(format!("/proc/{pid}"));
    let files = fs::read_dir(process.join("fd")).unwrap();
    let files = files.map(|f| f.unwrap().file_name().into_string().unwrap());
    let environment = fs::read(process.join("environ")).unwrap();
    (
        String::from_utf8(environment).unwrap(),
        fs::read_link(process.join("cwd")).unwrap(),
        files.collect(),
    )
}

#[cfg(target_os = "macos")]
fn inspect(pid: u32) -> (String, PathBuf, Vec<String>) {
    let run = |program: &str, arguments: &[&str]| {
        let output = Command::new(program).args(arguments).output().unwrap();
        String::from_utf8(output.stdout).unwrap()
    };
    let pid = pid.to_string();
    // `ps` prints the environment after the command.
    let command = run("ps", &["-Eww", "-o", "command=", "-p", &pid]);
    let (_, environment) = command.split_once("__sandbox-worker").unwrap();
    let field = |text: String, prefix: char| -> Vec<String> {
        let lines = text.lines().filter_map(|line| line.strip_prefix(prefix));
        lines.map(str::to_owned).collect()
    };
    let directory = field(run("lsof", &["-a", "-p", &pid, "-d", "cwd", "-Fn"]), 'n');
    let files = field(run("lsof", &["-a", "-p", &pid, "-d", "0-9999", "-Ff"]), 'f');
    (
        environment.trim().to_owned(),
        PathBuf::from(&directory[0]),
        files,
    )
}

/// SBX-12.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_worker_starts_with_nothing_but_its_streams() {
    // The parent has more than that.
    let _open = fs::File::open(env!("CARGO_MANIFEST_DIR")).unwrap();
    assert!(std::env::vars().next().is_some());
    let sandbox = sandbox(1);
    run(&sandbox).await.unwrap();
    let (environment, directory, mut files) = inspect(sandbox.idle_workers()[0]);
    files.sort();
    assert_eq!(files, ["0", "1", "2"]);
    assert_eq!(environment, "");
    assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
    assert!(fs::write(directory.join("x"), "x").is_err());
    sandbox.shutdown().await;
    drop(sandbox);
    assert!(!directory.exists());
}
