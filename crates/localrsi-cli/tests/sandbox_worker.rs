//! Supervision of real `localrsi __sandbox-worker` processes (SBX-03, SBX-04, SBX-12): one that
//! aborts, one that uses too much memory and one that never ends are killed and replaced, while
//! this process keeps running. With `LOCALRSI_BIN`, the workers are that binary, which is how the
//! Phase 3B gate tests the stripped release build (`07`, section 7.4).

use std::{num::NonZeroUsize, process::Command, time::Instant};

use localrsi_sandbox::WorkerSandbox;
use localrsi_types::{
    error::{SandboxError, SandboxLimitKind},
    sandbox::SandboxLimits,
};

const FOREVER: &str = "while True:\n    pass";
/// 500 MB in a few milliseconds, then a normal end. Without `monty-alloc` as the global allocator
/// it succeeds between two looks of the parent (`07` section 7.4, Q-2).
const GROW: &str = "x = []\nfor i in range(5):\n    x.append('a' * 100000000)\nlen(x)";

fn sandbox() -> WorkerSandbox {
    let binary = std::env::var_os("LOCALRSI_BIN");
    let binary = binary.unwrap_or_else(|| env!("CARGO_BIN_EXE_localrsi").into());
    WorkerSandbox::new(binary.into(), NonZeroUsize::MIN)
}

fn limits() -> SandboxLimits {
    SandboxLimits::default()
}

/// The parent does not watch the size, so only the worker can enforce a memory limit.
fn unwatched() -> WorkerSandbox {
    sandbox().with_rss_ceiling(u64::MAX)
}

/// Runs a small program and returns the worker that is idle afterwards.
async fn healthy(sandbox: &WorkerSandbox) -> u32 {
    let value = sandbox.evaluate("sum([1, 2, 3])", &limits()).await.unwrap();
    assert_eq!(value, "6");
    let idle = sandbox.idle_workers();
    assert_eq!(idle.len(), 1);
    idle[0]
}

fn exists(pid: u32) -> bool {
    let ps = Command::new("ps").args(["-p", &pid.to_string()]).output();
    ps.unwrap().status.success()
}

/// `bad` must end with `limit` (`None`: a crash), its worker must be gone, and a new one works.
async fn is_replaced(
    sandbox: WorkerSandbox,
    bad: Option<(&str, SandboxLimits)>,
    limit: Option<SandboxLimitKind>,
) {
    let old = healthy(&sandbox).await;
    assert!(exists(old));
    let started = Instant::now();
    let result = match bad {
        Some((source, limits)) => sandbox.evaluate(source, &limits).await,
        None => sandbox.abort_worker().await,
    };
    match (result, limit) {
        (Err(SandboxError::Limit { limit: found }), Some(limit)) => assert_eq!(found, limit),
        (Err(SandboxError::WorkerCrashed), None) => {}
        (result, limit) => panic!("{result:?}, expected {limit:?}"),
    }
    assert!(started.elapsed().as_secs() < 5);
    assert!(sandbox.idle_workers().is_empty());
    assert!(!exists(old), "worker {old} is still there");
    let new = healthy(&sandbox).await;
    assert_ne!(old, new);
    assert_eq!(healthy(&sandbox).await, new, "a good worker is kept");
}

#[tokio::test]
async fn a_worker_that_aborts_is_replaced() {
    is_replaced(sandbox(), None, None).await;
}

#[tokio::test]
async fn the_interpreter_stops_at_128_mib() {
    let bad = Some((GROW, limits()));
    is_replaced(unwatched(), bad, Some(SandboxLimitKind::Memory)).await;
}

/// The interpreter's own limit is out of reach here, so the allocator ends the process.
#[tokio::test]
async fn the_allocator_stops_what_the_interpreter_lets_through() {
    let loose = SandboxLimits {
        memory_bytes: 4 << 30,
        cpu_ms: 60_000,
        ..limits()
    };
    let bad = Some((GROW, loose));
    is_replaced(unwatched(), bad, Some(SandboxLimitKind::Memory)).await;
}

/// The program stops growing below both worker limits and then spins. Only the parent, which
/// watches the resident size, can end it before the deadline.
#[tokio::test]
async fn the_parent_kills_a_worker_that_is_too_large() {
    let source = "x = []\nfor i in range(900):\n    x.append('a' * 100000)\nwhile True:\n    pass";
    let patient = SandboxLimits {
        cpu_ms: 60_000,
        wall_ms: 60_000,
        ..limits()
    };
    let sandbox = sandbox().with_rss_ceiling(60 << 20);
    let bad = Some((source, patient));
    is_replaced(sandbox, bad, Some(SandboxLimitKind::Memory)).await;
}

#[tokio::test]
async fn an_endless_loop_stops_at_the_cpu_limit() {
    let short = SandboxLimits {
        cpu_ms: 300,
        ..limits()
    };
    let bad = Some((FOREVER, short));
    is_replaced(sandbox(), bad, Some(SandboxLimitKind::Cpu)).await;
}

/// The worker would run for a minute. The parent does not wait for it.
#[tokio::test]
async fn an_endless_loop_is_killed_at_the_wall_deadline() {
    let deaf = SandboxLimits {
        cpu_ms: 60_000,
        wall_ms: 300,
        ..limits()
    };
    let bad = Some((FOREVER, deaf));
    is_replaced(sandbox(), bad, Some(SandboxLimitKind::Wall)).await;
}

/// `RLIMIT_CPU` is 5 s for the life of a process. The parent retires a worker after 3 s, so no
/// job is ever hit by it.
#[tokio::test]
async fn a_worker_is_retired_before_its_lifetime_cpu_limit() {
    let sandbox = sandbox();
    let first = healthy(&sandbox).await;
    let work = "n = 0\nfor i in range(1000000):\n    n += i\nn";
    let long = SandboxLimits {
        cpu_ms: 60_000,
        wall_ms: 60_000,
        ..limits()
    };
    for _ in 0..500 {
        let value = sandbox.evaluate(work, &long).await.unwrap();
        assert_eq!(value, "499999500000");
        if sandbox.idle_workers() != [first] {
            assert_ne!(healthy(&sandbox).await, first);
            return;
        }
    }
    panic!("the first worker was never retired");
}

#[tokio::test]
async fn an_error_of_the_program_keeps_its_worker() {
    let sandbox = sandbox();
    let worker = healthy(&sandbox).await;
    let raised = sandbox.evaluate("1 / 0", &limits()).await;
    assert!(
        matches!(raised, Err(SandboxError::Runtime { exception, .. }) if exception == "ZeroDivisionError")
    );
    let syntax = sandbox.evaluate("def", &limits()).await;
    assert!(matches!(syntax, Err(SandboxError::Syntax { .. })));
    let deep = sandbox
        .evaluate("def f():\n    return f()\nf()", &limits())
        .await;
    assert!(matches!(
        deep,
        Err(SandboxError::Limit {
            limit: SandboxLimitKind::Recursion
        })
    ));
    assert_ne!(
        healthy(&sandbox).await,
        worker,
        "a limit always costs the worker"
    );
}
