//! End to end over loopback: one coordinator, several `serve_worker` clients, mutual TLS and
//! bearer tokens.

mod common;

use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use common::*;
use futures_util::StreamExt as _;
use localrsi_cluster::{
    Coordinator, CoordinatorConfig, WorkerClient, broadcast_of, join, joined_coordinator,
    serve_worker,
};
use localrsi_types::{
    cluster::*,
    error::{Classify as _, ClusterError, ErrorClass, InferenceError},
    id::BatchId,
    inference::*,
    redact::*,
    store::ProjectStore,
};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

struct Worker {
    backend: Arc<FakeBackend>,
    identity: PathBuf,
    cancel: CancellationToken,
    task: JoinHandle<Result<(), ClusterError>>,
}

struct Cluster {
    dir: tempfile::TempDir,
    clock: Arc<TestClock>,
    project: Arc<MemoryProject>,
    coordinator: Coordinator,
}

impl Cluster {
    async fn start(bind: &str, dir: tempfile::TempDir, project: Arc<MemoryProject>) -> Self {
        let clock = TestClock::running();
        let config = CoordinatorConfig {
            bind: bind.parse().unwrap(),
            identity_dir: dir.path().join("main/cluster"),
            job_id: JOB,
            max_staleness: 2,
        };
        let store: Arc<dyn ProjectStore> = project.clone();
        let coordinator = Coordinator::bind(config, store, clock.clone())
            .await
            .unwrap();
        Self {
            dir,
            clock,
            project,
            coordinator,
        }
    }

    async fn new() -> Self {
        Self::start("127.0.0.1:0", tempfile::tempdir().unwrap(), Arc::default()).await
    }

    async fn worker(&self, name: &str, slots: u32, delay: Duration) -> Worker {
        let project = self.dir.path().join(name);
        let identity = project.join("cluster");
        let code = self.coordinator.invite().await.unwrap();
        let address = self.coordinator.pairing_address().unwrap();
        join(address, &code, name, identity.clone()).await.unwrap();
        let coordinator = joined_coordinator(&identity).unwrap();
        assert_eq!(coordinator, self.coordinator.address());
        let backend = FakeBackend::new(project, slots, delay);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(serve_worker(
            coordinator,
            identity.clone(),
            backend.clone(),
            m4_max(),
            cancel.clone(),
        ));
        eventually("worker ready", || {
            let nodes = self.coordinator.nodes();
            nodes
                .iter()
                .any(|node| node.name == name && node.state == NodeState::Ready)
        })
        .await;
        Worker {
            backend,
            identity,
            cancel,
            task,
        }
    }

    fn lora(&self, version: u64, bytes: usize) -> LoraAdapterRef {
        lora(&self.dir.path().join("main"), version, bytes)
    }

    async fn publish(&self, version: u64) -> LoraAdapterRef {
        let adapter = self.lora(version, 4_000);
        let broadcast = broadcast_of(JOB, adapter.clone(), 2);
        self.coordinator.publish(broadcast).await.unwrap();
        adapter
    }
}

async fn collect(stream: CompletionStream) -> Result<Vec<CompletionChunk>, InferenceError> {
    stream.collect::<Vec<_>>().await.into_iter().collect()
}

fn text(chunks: &[CompletionChunk]) -> String {
    chunks
        .iter()
        .filter_map(|chunk| match chunk {
            CompletionChunk::Text { delta } => Some(delta.get().as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn three_workers_share_the_turns_and_each_step_runs_once() {
    let cluster = Cluster::new().await;
    let mut workers = vec![];
    for name in ["mac-a", "mac-b", "mac-c"] {
        workers.push(cluster.worker(name, 4, Duration::from_millis(20)).await);
    }
    let batches = cluster
        .coordinator
        .generate((0..90).map(|n| task(n, 0)).collect())
        .await
        .unwrap();

    let mut steps = HashSet::new();
    let mut ids = HashSet::new();
    let mut by_node: BTreeMap<_, usize> = BTreeMap::new();
    for batch in &batches {
        assert_eq!((batch.job_id, batch.adapter_version), (JOB, 0));
        assert!(ids.insert(batch.batch_id));
        *by_node.entry(batch.node_id).or_default() += batch.rollouts.len();
        for rollout in &batch.rollouts {
            assert!(steps.insert(rollout.step_id), "a step came back twice");
            assert_eq!(rollout.completion.tokens(), [1, 2, 3]);
        }
    }
    assert_eq!(steps, (0..90).map(step).collect());
    assert_eq!(by_node.len(), 3, "every worker pulled turns: {by_node:?}");
    let requests: usize = workers
        .iter()
        .map(|worker| worker.backend.seen().len())
        .sum();
    assert_eq!(requests, 90);
    let stats = cluster.coordinator.lease_stats();
    assert_eq!((stats.granted, stats.accepted), (90, 90));
    assert_eq!((stats.expired, stats.fenced, stats.returned), (0, 0, 0));

    for worker in workers {
        worker.cancel.cancel();
        worker.task.await.unwrap().unwrap();
    }
    eventually("all lost", || {
        let nodes = cluster.coordinator.nodes();
        nodes.iter().all(|node| node.state == NodeState::Lost)
    })
    .await;
}

/// CP-142: a turn longer than one lease survives on heartbeats alone. Takes 7.5 s by design.
#[tokio::test(flavor = "multi_thread")]
async fn a_worker_renews_the_lease_of_a_long_turn() {
    let cluster = Cluster::new().await;
    let _worker = cluster
        .worker("mac-a", 1, Duration::from_millis(7_500))
        .await;
    let batches = cluster
        .coordinator
        .generate(vec![task(1, 0)])
        .await
        .unwrap();
    assert!(batches[0].generation_ms >= 7_000);
    let stats = cluster.coordinator.lease_stats();
    assert_eq!((stats.granted, stats.expired, stats.fenced), (1, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn fr_082_turns_of_a_killed_worker_move_to_another() {
    let cluster = Cluster::new().await;
    let doomed = cluster.worker("doomed", 4, Duration::ZERO).await;
    doomed.backend.behave(Behavior::Hang);
    let generating = cluster
        .coordinator
        .generate((0..4).map(|n| task(n, 0)).collect());
    let failing = async {
        eventually("turns taken", || doomed.backend.seen().len() == 4).await;
        // Like `kill -9`: nothing is returned.
        doomed.task.abort();
        cluster.worker("healthy", 4, Duration::ZERO).await
    };
    let (batches, healthy) = tokio::join!(generating, failing);
    let batches = batches.unwrap();
    let healthy_id = cluster
        .coordinator
        .nodes()
        .iter()
        .find(|node| node.name == "healthy")
        .unwrap()
        .node_id;
    assert!(batches.iter().all(|batch| batch.node_id == healthy_id));
    assert_eq!(batches.iter().map(|b| b.rollouts.len()).sum::<usize>(), 4);
    assert_eq!(healthy.backend.seen().len(), 4);
    assert_eq!(cluster.coordinator.lease_stats().accepted, 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn fr_081_batches_are_tagged_with_their_lag_and_dropped_past_the_limit() {
    let cluster = Cluster::new().await;
    let worker = cluster.worker("mac-a", 2, Duration::ZERO).await;
    let v1 = cluster.publish(1).await;
    let batch = cluster
        .coordinator
        .generate(vec![task(1, 1)])
        .await
        .unwrap()
        .remove(0);
    assert_eq!(batch.adapter_hash, Some(v1.adapter_hash));
    assert_eq!(worker.backend.seen(), [(step(1), 1)]);

    let client = WorkerClient::connect(cluster.coordinator.address(), worker.identity.clone())
        .await
        .unwrap();
    let numbered = |n: u8| RolloutBatch {
        batch_id: BatchId([n; 16]),
        ..batch.clone()
    };
    // Lag 0, 1 and 2 are inside the limit of 2, and lag 3 is not.
    assert_eq!(client.submit_batch(&numbered(1)).await.unwrap(), (true, 0));
    assert_eq!(client.submit_batch(&numbered(1)).await.unwrap(), (true, 0));
    let lags = |limit| -> Vec<(BatchId, u64)> {
        let taken = cluster.coordinator.take_batches(limit);
        assert!(taken.iter().all(|tagged| tagged.recompute_logprobs));
        let tag = |tagged: &localrsi_cluster::TaggedBatch| {
            (tagged.batch.batch_id, tagged.adapter_version_lag)
        };
        taken.iter().map(tag).collect()
    };
    assert_eq!(lags(9), [(BatchId([1; 16]), 0)]);

    cluster.publish(2).await;
    assert_eq!(client.submit_batch(&numbered(2)).await.unwrap(), (true, 0));
    assert_eq!(lags(9), [(BatchId([2; 16]), 1)]);

    cluster.publish(3).await;
    assert_eq!(client.submit_batch(&numbered(3)).await.unwrap(), (true, 1));
    assert_eq!(client.submit_batch(&numbered(4)).await.unwrap(), (true, 1));
    let tagged = cluster.coordinator.take_batches(1).remove(0);
    assert_eq!(tagged.adapter_version_lag, 2);
    // Everything the importance ratio needs is untouched.
    assert_eq!(tagged.batch, numbered(3));

    // Batch 4 becomes too old while it waits, and batch 5 is too old on arrival.
    cluster.publish(4).await;
    assert_eq!(client.submit_batch(&numbered(5)).await.unwrap(), (false, 2));
    assert_eq!(lags(9), []);
    let report = cluster.coordinator.staleness();
    assert_eq!((report.stale_dropped, report.duplicate), (2, 1));
    // `generate` counted one batch of lag 0 as well.
    assert_eq!(report.lag_histogram, [2, 1, 1]);

    // Tasks that name a version past the limit, or one that does not exist, are refused.
    for version in [1, 5] {
        let error = cluster.coordinator.generate(vec![task(9, version)]).await;
        assert!(matches!(
            error,
            Err(ClusterError::StaleAdapter { current: 4, .. })
        ));
    }
    // A batch may not claim steps of someone else, or a version from the future.
    let mut foreign = numbered(6);
    foreign.adapter_version = 4;
    foreign.adapter_hash = Some(cluster.lora(4, 4_000).adapter_hash);
    foreign.rollouts[0].step_id = step(77);
    assert_eq!(client.submit_batch(&foreign).await.unwrap(), (false, 2));
    foreign.adapter_version = 5;
    assert!(client.submit_batch(&foreign).await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn versions_only_grow_and_publish_checks_the_file() {
    let cluster = Cluster::new().await;
    let _worker = cluster.worker("mac-a", 1, Duration::ZERO).await;
    cluster.publish(2).await;
    for version in [1, 2] {
        let broadcast = broadcast_of(JOB, cluster.lora(version, 4_000), 2);
        assert!(matches!(
            cluster.coordinator.publish(broadcast).await,
            Err(ClusterError::StaleAdapter { current: 2, .. })
        ));
    }
    let mut damaged = cluster.lora(3, 4_000);
    damaged.adapter_hash.0[0] ^= 1;
    assert!(matches!(
        cluster
            .coordinator
            .publish(broadcast_of(JOB, damaged, 2))
            .await,
        Err(ClusterError::AdapterCorrupt)
    ));
    let mut foreign = broadcast_of(JOB, cluster.lora(3, 4_000), 2);
    foreign.job_id.0[0] ^= 1;
    assert!(cluster.coordinator.publish(foreign).await.is_err());
    let mut other_base = cluster.lora(3, 4_000);
    other_base.base_weights_hash.0[0] ^= 1;
    let refused = cluster
        .coordinator
        .publish(broadcast_of(JOB, other_base, 2));
    assert!(matches!(refused.await, Err(ClusterError::Refused { .. })));
    assert_eq!(cluster.coordinator.status()[0].adapter_version_lag, 0);
}

/// FR-080 and NFR-033 with the adapter of `B5`: 30.67 MB, 30 chunks, 3 peers. Counts bytes. The
/// time share on a real LAN is measured by `B5`, because loopback says nothing about it.
#[tokio::test(flavor = "multi_thread")]
async fn nfr_033_a_30_mb_adapter_reaches_three_workers_with_little_overhead() {
    const SIZE: usize = 30_670_848;
    let cluster = Cluster::new().await;
    let mut workers = vec![];
    for name in ["mac-a", "mac-b", "mac-c"] {
        workers.push(cluster.worker(name, 1, Duration::ZERO).await);
    }
    let adapter = cluster.lora(1, SIZE);
    let broadcast = broadcast_of(JOB, adapter.clone(), 2);
    assert_eq!(broadcast.chunks, 30);
    cluster.coordinator.publish(broadcast).await.unwrap();
    eventually("all peers", || {
        cluster.coordinator.broadcasts()[0].confirmed == 3
    })
    .await;

    let report = cluster.coordinator.broadcasts().remove(0);
    assert_eq!(
        report.payload_bytes,
        3 * adapter.size_bytes,
        "sent once per peer"
    );
    let framing = report.framing_overhead().unwrap();
    assert!(framing > 0.0 && framing < 0.02, "{framing}");
    let expected = std::fs::read(cluster.dir.path().join("main").join(&adapter.path)).unwrap();
    for worker in &workers {
        let installed = worker
            .identity
            .with_file_name("adapters")
            .join(adapter.adapter_hash.to_string())
            .join("adapters.safetensors");
        assert!(
            std::fs::read(installed).unwrap() == expected,
            "byte for byte"
        );
        assert_eq!(
            worker
                .backend
                .loaded
                .lock()
                .unwrap()
                .get(&adapter.adapter_hash),
            Some(&1)
        );
    }
    // The rounds that the coordinator recommends keep this very broadcast below 2%.
    let elapsed = report.elapsed_ms.unwrap();
    assert!(report.overhead(50 * elapsed + 1).unwrap() < 0.02);
    assert!(
        cluster
            .coordinator
            .shortest_round_ms(adapter.size_bytes)
            .unwrap()
            > 0
    );
    println!("framing {framing:.7}, {elapsed} ms on loopback");
}

#[tokio::test(flavor = "multi_thread")]
async fn turns_run_on_the_version_they_name_and_a_late_node_syncs_first() {
    let cluster = Cluster::new().await;
    let early = cluster.worker("early", 2, Duration::ZERO).await;
    let v1 = cluster.publish(1).await;
    let v2 = cluster.publish(2).await;
    let backend = cluster.coordinator.turn_backend(descriptor(), 1);
    for (n, adapter) in [(1, None), (2, Some(v1.clone())), (3, Some(v2.clone()))] {
        let stream = backend.complete(request(n, adapter)).await.unwrap();
        assert_eq!(text(&collect(stream).await.unwrap()), answer(step(n)));
    }
    assert_eq!(
        early.backend.seen(),
        [(step(1), 0), (step(2), 1), (step(3), 2)]
    );

    // It is `Ready` only with the current version, and only two versions stay loaded.
    let late = cluster.worker("late", 2, Duration::ZERO).await;
    assert_eq!(late.backend.loaded.lock().unwrap().len(), 1);
    cluster.publish(3).await;
    eventually("old version unloaded", || {
        let loaded = early.backend.loaded.lock().unwrap();
        loaded.len() == 2 && !loaded.contains_key(&v1.adapter_hash)
    })
    .await;
    let error = backend.complete(request(4, Some(v1))).await.err().unwrap();
    assert_eq!(error.class(), ErrorClass::Permanent);
    let unpublished = cluster.lora(9, 4_000);
    let error = backend.complete(request(5, Some(unpublished))).await;
    assert!(matches!(error, Err(InferenceError::Adapter { .. })));

    // `load_adapter` of the backend is a publish.
    let v4 = cluster.lora(4, 4_000);
    backend.load_adapter(&v4).await.unwrap();
    backend.load_adapter(&v4).await.unwrap();
    let stream = backend.complete(request(6, Some(v4))).await.unwrap();
    assert_eq!(text(&collect(stream).await.unwrap()), answer(step(6)));
}

struct Shout;

impl Redactor for Shout {
    fn redact_str<'a>(&self, input: &'a str) -> (std::borrow::Cow<'a, str>, RedactionReport) {
        (
            input.replace("answer", "[gone]").into(),
            RedactionReport::default(),
        )
    }
    fn redact_json(
        &self,
        raw: &str,
    ) -> Result<(String, RedactionReport), localrsi_types::error::RedactError> {
        Ok((raw.replace("SELECT", "[gone]"), RedactionReport::default()))
    }
    fn stream(&self) -> Box<dyn RedactionStream> {
        unreachable!("the cluster redacts whole answers")
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_turn_backend_behaves_like_a_local_one() {
    let mut cluster = Cluster::new().await;
    cluster.coordinator = cluster.coordinator.with_redactor(Arc::new(Shout));
    let backend = cluster.coordinator.turn_backend(descriptor(), 1);
    assert_eq!(
        (backend.slots(), backend.descriptor().id.as_str()),
        (0, "m")
    );
    assert_eq!(
        backend.health().await.unwrap_err().class(),
        ErrorClass::Transient
    );
    let mut hurried = request(0, None);
    hurried.deadline_ms = 50;
    assert!(matches!(
        backend.complete(hurried).await,
        Err(InferenceError::Deadline)
    ));

    let worker = cluster.worker("mac-a", 3, Duration::ZERO).await;
    backend.health().await.unwrap();
    assert_eq!(backend.slots(), 3);

    // Tool calls and token traces survive the trip, and worker text is redacted again.
    worker.backend.behave(Behavior::ToolCall);
    let mut traced = request(1, None);
    traced.token_logprobs = true;
    let chunks = collect(backend.complete(traced).await.unwrap())
        .await
        .unwrap();
    assert!(matches!(&chunks[0], CompletionChunk::Tokens { trace } if trace.tokens().len() == 3));
    assert_eq!(text(&chunks), answer(step(1)).replace("answer", "[gone]"));
    assert!(matches!(
        &chunks[2],
        CompletionChunk::ToolCall { id, name, arguments_json }
            if id == "c1" && name == "run_sql" && arguments_json.get() == r#"{"sql":"[gone] 1"}"#
    ));
    assert!(matches!(
        &chunks[3],
        CompletionChunk::Finished { reason: FinishReason::ToolCall, usage }
            if usage.completion_tokens == 3
    ));
    assert_eq!(chunks.len(), 4);

    worker.backend.behave(Behavior::Fail);
    let stream = backend.complete(request(2, None)).await.unwrap();
    let error = collect(stream).await.unwrap_err();
    assert_eq!(error.class(), ErrorClass::Permanent);

    // Dropping the stream stops the generation on the worker.
    worker.backend.behave(Behavior::Hang);
    let stream = backend.complete(request(3, None)).await.unwrap();
    let running = worker.backend.running.clone();
    let count = || running.load(std::sync::atomic::Ordering::SeqCst);
    eventually("generating", || count() == 1).await;
    let twice = backend.complete(request(3, None)).await;
    assert!(matches!(twice, Err(InferenceError::Unsupported { .. })));
    drop(stream);
    eventually("cancelled", || count() == 0).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn workers_survive_a_restart_of_the_coordinator() {
    let cluster = Cluster::new().await;
    let worker = cluster.worker("mac-a", 2, Duration::ZERO).await;
    cluster.publish(3).await;
    let first = cluster
        .coordinator
        .generate(vec![task(1, 3)])
        .await
        .unwrap();
    cluster.coordinator.shutdown().await;
    let address = cluster.coordinator.address().to_string();
    let Cluster { dir, project, .. } = cluster;

    let cluster = Cluster::start(&address, dir, project).await;
    let ready = || cluster.coordinator.nodes()[0].state == NodeState::Ready;
    eventually("reconnected", ready).await;
    // The new process does not know version 3. The worker says nothing about it either.
    assert_eq!(cluster.coordinator.nodes()[0].adapter_version, 0);
    // A checkpoint may lead to other weights under a number that was used before.
    let file = lora_file(4_000, 99);
    let mut again = cluster.lora(3, 4_000);
    std::fs::write(cluster.dir.path().join("main").join(&again.path), &file).unwrap();
    again.adapter_hash = localrsi_cluster::adapter_hash(&file);
    let broadcast = broadcast_of(JOB, again.clone(), 2);
    cluster.coordinator.publish(broadcast).await.unwrap();
    let second = cluster
        .coordinator
        .generate(vec![task(1, 3)])
        .await
        .unwrap();
    assert_eq!(second[0].adapter_hash, Some(again.adapter_hash));
    assert_ne!(
        first[0].batch_id, second[0].batch_id,
        "batch IDs are never reused"
    );
    assert_eq!(worker.backend.seen(), [(step(1), 3), (step(1), 3)]);
    cluster.clock.advance(0);
    assert_eq!(cluster.project.nodes().await.unwrap().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drained_worker_finishes_its_turn_and_a_revoked_one_stops() {
    let cluster = Cluster::new().await;
    let drained = cluster
        .worker("drained", 1, Duration::from_millis(300))
        .await;
    let generating = cluster.coordinator.generate(vec![task(1, 0)]);
    let draining = async {
        eventually("turn taken", || drained.backend.seen().len() == 1).await;
        cluster.coordinator.drain("drained").unwrap();
    };
    let (batches, ()) = tokio::join!(generating, draining);
    assert_eq!(batches.unwrap().len(), 1);
    drained.task.await.unwrap().unwrap();
    assert_eq!(cluster.coordinator.lease_stats().returned, 0);

    let revoked = cluster.worker("revoked", 1, Duration::ZERO).await;
    cluster.coordinator.revoke("revoked").await.unwrap();
    assert!(matches!(
        revoked.task.await.unwrap(),
        Err(ClusterError::Refused { .. })
    ));
}
