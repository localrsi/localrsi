//! Many jobs at once: workers never exceed their number, every job gets its own answer, and no
//! process stays behind. The tests count the children of this process, so they take turns.
#![cfg(unix)]

mod support;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use localrsi_sandbox::WorkerSandbox;
use localrsi_types::{
    error::{SandboxError, SandboxLimitKind},
    sandbox::*,
};
use support::*;
use sysinfo::{Pid, ProcessRefreshKind, ProcessStatus, ProcessesToUpdate, System};
use tokio::{sync::Mutex, task::JoinSet, time::sleep};

static TURN: Mutex<()> = Mutex::const_new(());

/// `(children, of which zombies)`.
fn children() -> (usize, usize) {
    let mut system = System::new().unwrap();
    let kind = ProcessRefreshKind::nothing();
    system.refresh_processes_specifics(ProcessesToUpdate::All, true, kind);
    let own = Pid::from_u32(std::process::id());
    let children = system.processes().values();
    let children: Vec<_> = children.filter(|p| p.parent() == Some(own)).collect();
    let dead = children
        .iter()
        .filter(|p| p.status() == ProcessStatus::Zombie);
    (children.len(), dead.count())
}

/// Waits until `done`, for at most 5 s.
async fn eventually(done: impl Fn() -> bool) -> bool {
    for _ in 0..100 {
        if done() {
            return true;
        }
        sleep(Duration::from_millis(50)).await;
    }
    false
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    Clean,
    Raises,
    Memory,
    Loop,
    Wall,
    Recursion,
    Prints,
    Aborts,
    Busy,
}

const KINDS: [Kind; 12] = [
    Kind::Clean,
    Kind::Memory,
    Kind::Clean,
    Kind::Loop,
    Kind::Raises,
    Kind::Clean,
    Kind::Aborts,
    Kind::Recursion,
    Kind::Busy,
    Kind::Clean,
    Kind::Prints,
    Kind::Wall,
];

/// Runs one job and says what was wrong with its outcome.
async fn check(sandbox: &WorkerSandbox, kind: Kind, i: i64) -> Result<(), String> {
    let mut limits = SandboxLimits {
        cpu_ms: 10_000,
        wall_ms: 60_000,
        ..SandboxLimits::default()
    };
    let source = match kind {
        Kind::Clean => format!("return {{'y': [v + {i} for v in columns['x']]}}"),
        Kind::Raises => "1 / 0".to_owned(),
        Kind::Memory => "s = 'ab'\nwhile True:\n    s = s + s".to_owned(),
        Kind::Loop => {
            limits.cpu_ms = 100;
            "while True:\n    pass".to_owned()
        }
        Kind::Wall => {
            limits.wall_ms = 100;
            "while True:\n    pass".to_owned()
        }
        Kind::Recursion => "return transform(columns)".to_owned(),
        Kind::Prints => "while True:\n    print('a' * 100)".to_owned(),
        // Enough CPU time over the test that workers are retired for it.
        Kind::Busy => {
            "n = 0\nfor i in range(2000000):\n    n += i\nreturn {'y': [n] * 3}".to_owned()
        }
        Kind::Aborts => {
            let result = sandbox.abort_worker().await;
            return match result {
                Err(SandboxError::WorkerCrashed) => Ok(()),
                other => Err(format!("{kind:?}: {other:?}")),
            };
        }
    };
    let result = sandbox.execute(&body(&source), &limits, ints(0..3)).await;
    let expected = |values: [i64; 3]| {
        let expected = ints(values);
        matches!(&result, Ok(r) if r.batch.column(0) == expected.column(0))
    };
    let good = match kind {
        Kind::Clean => expected([i, i + 1, i + 2]),
        Kind::Busy => expected([1_999_999_000_000; 3]),
        Kind::Raises => matches!(result, Err(SandboxError::Runtime { .. })),
        Kind::Memory => limit(&result) == Some(SandboxLimitKind::Memory),
        Kind::Loop => limit(&result) == Some(SandboxLimitKind::Cpu),
        Kind::Wall => limit(&result) == Some(SandboxLimitKind::Wall),
        Kind::Recursion => limit(&result) == Some(SandboxLimitKind::Recursion),
        Kind::Prints => limit(&result) == Some(SandboxLimitKind::Output),
        Kind::Aborts => false,
    };
    if good {
        Ok(())
    } else {
        Err(format!("{kind:?} {i}: {result:?}"))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_mix_of_good_and_hostile_jobs() {
    const JOBS: i64 = 240;
    const WORKERS: usize = 4;
    let _turn = TURN.lock().await;
    let sandbox = Arc::new(sandbox(WORKERS));
    let mut jobs = JoinSet::new();
    for i in 0..JOBS {
        let (sandbox, kind) = (sandbox.clone(), KINDS[i as usize % KINDS.len()]);
        jobs.spawn(async move { check(&sandbox, kind, i).await });
    }
    let (mut done, mut most) = (0, 0);
    let mut wrong = Vec::new();
    while let Some(outcome) = jobs.join_next().await {
        wrong.extend(outcome.unwrap().err());
        done += 1;
        if done % 5 == 0 {
            most = most.max(children().0);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!((2..=WORKERS).contains(&most), "{most} workers at once");
    // Killed workers were waited for before their jobs returned.
    let idle = sandbox.idle_workers().len();
    assert_eq!(children(), (idle, 0));
    sandbox.shutdown().await;
    assert_eq!(children(), (0, 0));
    // It still works.
    check(&sandbox, Kind::Clean, 1).await.unwrap();
    drop(sandbox);
    assert!(
        eventually(|| children() == (0, 0)).await,
        "{:?}",
        children()
    );
}

/// Callers beyond the number of workers wait, and their time limit does not run meanwhile.
#[tokio::test]
async fn callers_wait_for_a_worker() {
    let _turn = TURN.lock().await;
    let sandbox = sandbox(2);
    let limits = SandboxLimits {
        cpu_ms: 10_000,
        wall_ms: 1_500,
        ..SandboxLimits::default()
    };
    // Each job holds a worker for its whole wall time.
    let forever = body("while True:\n    pass");
    let quick = body("return {'y': columns['x']}");
    let started = Instant::now();
    let blocked = async || limit(&sandbox.execute(&forever, &limits, ints(0..3)).await);
    let waiting = async || {
        let result = sandbox.execute(&quick, &limits, ints(0..3)).await;
        assert!(result.is_ok(), "{result:?}");
        started.elapsed()
    };
    let (a, b, c, d, waited) = tokio::join!(blocked(), blocked(), blocked(), blocked(), waiting());
    assert_eq!([a, b, c, d], [Some(SandboxLimitKind::Wall); 4]);
    assert!(waited > Duration::from_millis(3_000), "{waited:?}");
}

/// A caller that gives up takes its worker with it.
#[tokio::test]
async fn a_cancelled_job_leaves_no_process() {
    let _turn = TURN.lock().await;
    let sandbox = sandbox(1);
    for _ in 0..5 {
        let forever = body("while True:\n    pass");
        let limits = SandboxLimits::default();
        let job = sandbox.execute(&forever, &limits, ints(0..3));
        assert!(
            tokio::time::timeout(Duration::from_millis(200), job)
                .await
                .is_err()
        );
    }
    assert!(
        eventually(|| children() == (0, 0)).await,
        "{:?}",
        children()
    );
    check(&sandbox, Kind::Clean, 1).await.unwrap();
}

/// SBX-12 and N-9: jobs of 3 s in total retire a worker, long before `RLIMIT_CPU` ends one.
#[tokio::test]
async fn cpu_time_adds_up_over_jobs() {
    let _turn = TURN.lock().await;
    let sandbox = sandbox(1);
    let busy = body("n = 0\nfor i in range(1000000):\n    n += i\nreturn {'y': [n] * 3}");
    let limits = SandboxLimits::default();
    // The first call runs twice, so it does not count.
    sandbox.execute(&busy, &limits, ints(0..3)).await.unwrap();
    sandbox.shutdown().await;
    let (mut first, mut used) = (None, Duration::ZERO);
    for _ in 0..1000 {
        let result = sandbox.execute(&busy, &limits, ints(0..3)).await.unwrap();
        used += Duration::from_micros(result.receipt.cpu_us);
        let Some(worker) = sandbox.idle_workers().pop() else {
            assert!((2_500..5_000).contains(&used.as_millis()), "{used:?}");
            return;
        };
        assert_eq!(*first.get_or_insert(worker), worker, "after {used:?}");
    }
    panic!("never retired, after {used:?}");
}

/// Small transforms on two workers, as the swarm runs them (`08` section 7).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn throughput() {
    const JOBS: i64 = 1_000;
    let _turn = TURN.lock().await;
    let sandbox = Arc::new(sandbox(2));
    let spec = body("return {'y': [v * v for v in columns['x']]}");
    let limits = SandboxLimits::default();
    sandbox.execute(&spec, &limits, ints(0..100)).await.unwrap();
    let started = Instant::now();
    let mut jobs = JoinSet::new();
    for i in 0..JOBS {
        let (sandbox, spec) = (sandbox.clone(), spec.clone());
        jobs.spawn(async move { sandbox.execute(&spec, &limits, ints(i..i + 100)).await });
    }
    while let Some(result) = jobs.join_next().await {
        assert_eq!(result.unwrap().unwrap().batch.num_rows(), 100);
    }
    let rate = JOBS as f64 / started.elapsed().as_secs_f64();
    println!("{rate:.0} transforms of 100 rows in a second");
    assert!(rate > 50.0, "{rate}");
}
