# 02. System Architecture

| Field | Value |
| :--- | :--- |
| Status | Reconciled in the Phase 3 review (`07-SPEC-REVIEW.md`) |
| Owns | Workspace topology, crate dependency graph, concurrency and memory model, durable execution, sidecar protocol, cluster modes, Decision Program execution |
| Implements | FR-033 to FR-050, FR-076, FR-079 to FR-090; NFR-001 to NFR-005, NFR-011, NFR-025 to NFR-030, NFR-032, NFR-033, NFR-035, NFR-038 (architecture part) |
| Depends on | `01-PRD-FR-NFR.md` for scope and thresholds |
| Companion | `03-CRATE-CONTRACTS.md` owns exact Rust types, SQL and manifests. `04` owns the guard and the Vault, `05` the math, `06` the benchmarks |

**MUST**, **MUST NOT** and **SHOULD** are normative. Rules are numbered `ARC-*` for use in test names and commits. If this document and `03` disagree on a signature, `03` wins. If they disagree with a `CLAUDE.md` invariant, the invariant wins.

## 0. Evidence

Each number here carries one of these labels:

| Label | Meaning |
| :--- | :--- |
| **[measured]** | Run on 2026-12-22 with a throwaway harness outside this repository: Rust 1.97.1, Apple M3 Pro, 18 GB. The machine was busy (load average 12 to 47), so memory figures are usable and latency figures are not |
| **[derived]** | Arithmetic from stated inputs |
| **[source]** | Read in published source or vendor documentation (section 14) |
| **[target]** | A requirement from `01` that only the benchmark in `06` can confirm |

Findings that changed the design:

| # | Finding | Consequence |
| :--- | :--- | :--- |
| A-1 | **[measured]** A first harness kept a full prompt per busy slot and decompressed messages into 1 MiB buffers. It peaked at 49 to 62 MB with 500 to 1,000 agents, which breaks NFR-001. With at most 8 prompts in memory and exact-size buffers, 1,000 agents peaked at 15.5 to 16.6 MB | ARC-20, ARC-21 |
| A-2 | **[measured]** `fsync` took 5.4 ms at the median on the busy machine. A sync per step cannot meet a 5 ms p99 (NFR-011) | ARC-31: two durability classes. Process death never loses a commit; power loss is covered at the points where it matters |
| A-3 | **[source]** `monty` says that an abort inside it ends the host process, and that `max_memory` is ignored unless its own allocator is installed | All `monty` code runs in supervised worker processes of the same binary (D-6, `04` SBX-01) |
| A-4 | **[source]** DataFusion 56.0.0 requires `sqlparser` 0.63 and Arrow 60 | Both are pinned to DataFusion's versions. One SQL parser in the workspace |
| A-5 | **[measured]** `serde_json` in its default mode reads some floats back one bit off, which changes hashes | `float_roundtrip` is mandatory (NFR-022, NFR-029) |
| A-6 | **[measured]** A 7,000-token rollout batch is 48.4 KB on the wire | Confirms the 50 KB uplink figure for Mode A |

---

## 1. Overview

```text
                         ┌─────────────────────── localrsi (one process) ────────────────────────┐
 files / S3 / Postgres ──┤ data-fabric ─ SQL guard ─► DiscoveryHandle ─► swarm: Scouts, Skeptics │
                         │      │                                          │        │            │
                         │      └─► SealedVault ──(moved once)──► Vault Gate        │            │
                         │                                          │      │        ▼            │
                         │            verifier (pure math) ◄────────┴──────┴── inference router ─┼──► MLX, llama.cpp,
                         │                  │                                                    │    vLLM, Ollama, API
                         │                  ▼                                                    │
                         │   state.db  vault-ledger.db  memo.db  project.db ──► program runner   │
                         └──────┬───────────────────────┬──────────────────────────┬─────────────┘
                          pipe  │                  UDS  │                    gRPC  │ mTLS
                                ▼                       ▼                          ▼
                     __sandbox-worker (monty)   rlvr-mlx, rlvr-cuda, ml-zoo   rollout workers
```

Four ideas shape everything else.

1. **The core decides, models propose.** Models write text. Rust owns SQL execution, statistics, rewards, counting and promotion.
2. **Capabilities are values.** Reaching data requires holding a handle. `DiscoveryHandle` can be cloned into agents. `SealedVault` cannot be cloned, is consumed by its one use, and is moved into the gate during start-up.
3. **State is on disk, not in memory.** An agent in memory is a cursor into SQLite. That gives both the 50 MB budget and crash recovery.
4. **Crates meet at traits.** Most library crates depend only on `localrsi-types`. `localrsi-cli` wires them together, so workstreams can build in parallel.

---

## 2. Workspace topology

```text
Cargo.toml                     # workspace: resolver 3, edition 2024, rust-version 1.97
crates/
  localrsi-types/              # traits, wire types, errors, Arrow schemas. No I/O, no logic
  localrsi-redact/             # secret scanner; address classification
  localrsi-sql-vault/          # AST guard, vault rewriter, memo cache, SealedVault trait
  localrsi-sandbox/            # monty: worker pool and worker body
  localrsi-verifier/           # statistics, falsifiers, grounding, reward, MILP, conformal
  localrsi-probe/              # hardware facts, model catalog, tier planner
  localrsi-specialize/         # audit, routing, GEPA, RFT/DPO/GRPO/self-play orchestration
  localrsi-cluster/            # gRPC coordinator and worker, JACCL planning
    proto/cluster.proto
  localrsi-tui/                # observatory
  localrsi-data-fabric/        # DataFusion, Postgres, partitioning, ontology, sidecar host
  localrsi-inference/          # OpenAI-compatible router, fake and replay backends
  localrsi-swarm/              # scheduler, stores, archive, Vault Gate, compiler, program runner
    migrations/{state,vault_ledger,memo,project,postgres}/
  localrsi-cli/                # the only binary: `localrsi`
workers/                       # optional; started on first use through `uv`
  rlvr-mlx/                    # Apple Silicon: SFT, DPO, GRPO, distillation
  rlvr-cuda/                   # NVIDIA: the same operations
  ml-zoo/                      # LightGBM, TabPFN v2
  protocol/                    # shared Python framing module, imported by all three
```

| Crate | Layer | Requirements | Implements (traits from `03`) |
| :--- | :--- | :--- | :--- |
| `types` | 0 | NFR-040 | Defines them |
| `redact` | 1 | FR-027 to FR-030 | `Redactor`, `RedactionStream` |
| `sql-vault` | 1 | FR-017 to FR-025 | `SealPolicy`, `SealedSql`, `MemoCache`; defines `SealedVault` |
| `sandbox` | 1 | FR-031, FR-032 | `SandboxExecutor` (`WorkerSandbox`, the only one) |
| `verifier` | 1 | FR-051 to FR-060 | `Verifier`, `Analytics` |
| `probe` | 1 | FR-001 to FR-006 | `HardwareProbe`, `TierPlanner` |
| `specialize` | 1 | FR-061 to FR-078 | `TrainerBackend`, `RolloutPool` (local) |
| `cluster` | 1 | FR-079 to FR-084 | `RolloutPool` (LAN) |
| `tui` | 1 | FR-093 | None |
| `data-fabric` | 2 | FR-007 to FR-016, FR-026 | `DataSource`, `SealedVault`, `SidecarHost` |
| `inference` | 2 | FR-033 to FR-039 | `InferenceBackend` (router, fake, replay) |
| `swarm` | 2 | FR-040 to FR-050, FR-085 to FR-090 | `RunStore`, `VaultLedger`, `MemoStore`, `PredictionLedger`, `ProjectStore`, `VaultGate` |
| `cli` | 3 | FR-091, FR-092, FR-094 to FR-096 | `Clock`; composition root |

**Python workers.** None is needed for `probe`, `discover`, Tier 0, `compile`, `watch`, `tui` or `serve` (NFR-038).

| Worker | Used by | Operations | Main libraries |
| :--- | :--- | :--- | :--- |
| `rlvr-mlx` | Tiers 1 to 3 on Macs, Mode B, Mode C distillation | `preflight`, `train`, `train_step`, `score_tokens` | `mlx`, `mlx-lm`, `mlx-tune` 0.6.0 for loading and LoRA layers. The loss is ours (`05` TR-32) |
| `rlvr-cuda` | Tiers 1 to 3 on NVIDIA, Tier 5 | Same | Unsloth, TRL 1.20.0 |
| `ml-zoo` | `specialize`, tabular route | `fit_tabular`, `predict_tabular` | LightGBM, TabPFN v2 weights, `pyarrow` |

Each worker is a `uv` project with a committed `uv.lock`. `localrsi` never installs one without asking (NFR-036, NFR-038).

---

## 3. Crate dependency graph

```text
Layer 3   cli ───────────────► all twelve crates below

Layer 2   data-fabric ───────► sql-vault, redact, types
          swarm ─────────────► sql-vault, redact, types
          inference ─────────► redact, types

Layer 1   redact   sql-vault   sandbox   verifier   probe   specialize   cluster   tui
             └──────────┴──────────┴─────────┼─────────┴─────────┴───────────┴───────┘
                                             ▼
Layer 0                                    types
```

Exact edges, excluding `cli`, which depends on all twelve:

| Crate | Internal dependencies |
| :--- | :--- |
| `types` | none |
| `redact`, `sql-vault`, `sandbox`, `verifier`, `probe`, `specialize`, `cluster`, `tui` | `types` |
| `data-fabric` | `types`, `redact`, `sql-vault` |
| `inference` | `types`, `redact` |
| `swarm` | `types`, `redact`, `sql-vault` |

**[measured]** A topological sort of `cargo metadata` output for this exact workspace gives 13 crates, 28 edges, 4 layers and no cycle.

| Rule | Requirement |
| :--- | :--- |
| ARC-01 | A library crate depends on another library crate only where a caller must not be able to substitute the implementation: `data-fabric` → `sql-vault` (every query is sealed), `data-fabric` and `inference` → `redact` (raw text enters there; also shared address rules), `swarm` → `redact` (final barrier before the store) and `swarm` → `sql-vault` (owns `SealedVault`). Every other collaboration goes through `Arc<dyn Trait>` |
| ARC-02 | `localrsi-cli` is the only crate that names concrete implementations of other crates' traits |
| ARC-03 | These paths MUST NOT exist, directly or transitively: `swarm` → `inference` (FR-047, FR-086, VLT-32); `verifier`, `specialize`, `inference`, `cluster` → `sql-vault` (FR-074: they cannot name the Vault handle); `verifier`, `cluster`, `tui` → `data-fabric` |
| ARC-04 | CI runs the topological sort and the ARC-03 checks on `cargo metadata`. A new internal edge needs a contract-change note (`03`, section 1) |
| ARC-05 | `localrsi-types` has no I/O, no runtime and no algorithm. Only constructors that enforce an invariant, hashing of its own documents, and the sidecar frame header have code |

**Where the Vault types live.** `SealedVault` and `SealedSql` are in `localrsi-sql-vault`, not in `localrsi-types`. If they were in `types`, every crate could name them, and FR-074 would rest on review rather than on the compiler.

---

## 4. Processes, threads and tasks

### 4.1 Processes

| Process | Count | Started | Can reach |
| :--- | :--- | :--- | :--- |
| `localrsi` | 1 | By the user | Everything below, as described |
| `localrsi __sandbox-worker` | 0 to 2 | First transform, whether from an agent, a compiled program or the Vault Gate | Its stdin, stdout and stderr only |
| Python worker | 0 or 1 | First training or tabular job | Its socket, its run directory, the GPU |
| Model server | User-managed | By the user | Prompts it is sent |
| Rollout worker (`localrsi cluster join`) | 0 to n | On other machines | Prompts and adapters |

### 4.2 Runtime

| Rule | Requirement |
| :--- | :--- |
| ARC-10 | One multi-threaded `tokio` runtime. `worker_threads = min(4, performance cores)`, `max_blocking_threads = 16`. Agents wait far more than they compute, so more workers only add stacks |
| ARC-11 | **The signature is the contract.** A synchronous trait method is CPU-bound, and its caller uses `spawn_blocking`. An asynchronous trait method never blocks the thread that polls it |
| ARC-12 | Every `spawn_blocking` job ends by itself, through a deadline, node limit or input-size limit. A blocking job cannot be cancelled from outside |
| ARC-13 | Each run has a `CancellationToken` tree: run → phase → agent. Dropping a stream (`CompletionStream`, `TrainStream`) cancels the remote work |
| ARC-14 | Library code takes time from the injected `Clock` and randomness from a seeded `ChaCha8Rng`. OS randomness (`getrandom`) is used only for join codes, tokens and keys |

Work is separated into lanes so that one kind of load cannot starve another:

| Lane | Runs | Limit | Why it is separate |
| :--- | :--- | :--- | :--- |
| Async workers | Coordinator, effects of agents, HTTP, gRPC, timers | 4 threads | Never blocked. Agents are rows of an arena, not tasks (`08`, section 2) |
| Store writer | All SQLite writes of a run | 1 connection on its own thread (`sqlx`) | SQLite has one writer; batching beats contention |
| Store readers | Transcript and TUI reads | 2 read-only connections | WAL readers do not block the writer |
| CPU | Statistics, sealing above 8 KiB, redaction of blobs, `zstd` | Semaphore, `max(1, performance cores - 2)` | Leaves cores for the model server |
| Solver | HiGHS | 1 | Large, single-threaded for determinism (OPT-04) |
| Query | DataFusion, Postgres | 4 concurrent queries | 512 MiB memory pool per DataFusion query (SQL-54) |
| Sandbox | All `monty` code, in workers | 2 processes | Killed on a CPU, wall-time or memory limit, then replaced, without touching the host |

SQL sealing of a typical query takes tens of microseconds, so it runs inline. Above 8 KiB it goes to the CPU lane.

### 4.3 An agent

`08`, section 2, owns this. An agent is a 512-byte `AgentSlot` in an arena with one owner, the coordinator. It is not a `tokio` task: only its effects (model turn, query, transform, verification) are. Its durable state is `AgentSnapshot`. It holds no message text between steps. The states below are the durable ones; `08`, section 2.4, refines them.

```text
Ready ──► AwaitingModel ──► AwaitingTool ──► Ready            Sql, Transform
              │       └───► AwaitingVerifier ──► Ready        register + test, propose check
              └──► Finished | BudgetExhausted | Quarantined | Failed | Cancelled
```

One model step:

```text
 1  acquire slot                                  inference semaphore, at most 128
 2  store.begin_step(intent)                      intent + budget reservation, committed
 3  acquire prompt builder                        semaphore of 8
 4    load transcript blobs, build and send body
 5  release prompt builder                        the prompt no longer exists in memory
 6  read stream through RedactionStream           about 4 KB of text per step
 7  store.commit_step(outcome)                    blobs, usage, state, events in one transaction
 8  release slot
```

Waiting agents hold neither a slot nor a budget reservation, because the slot comes first.

### 4.4 Channels

Every channel is bounded. A full channel slows its producer or drops data that can be reread. `08`, section 7.2, owns the channels around the coordinator.

| Channel | Type | Capacity | When full |
| :--- | :--- | :--- | :--- |
| Effects → coordinator, coordinator → store writer, writer → coordinator, operator → coordinator | `08`, section 7.2 | | |
| Coordinator → TUI, `serve` | `broadcast` | 1,024 events | Slow reader gets `Lagged` and rereads `run_events` from its last `seq`. The swarm never waits for a viewer |
| Router → turn executor | `mpsc` | 32 chunks | HTTP read pauses |
| Coordinator → worker stream | `mpsc` | 64 messages | Task assignment pauses |
| Worker process → core | Socket plus one decoded frame | 8 MiB | Socket fills and the worker blocks on write |

---

## 5. Memory

### 5.1 Budget at 1,000 agents

NFR-001 covers the engine with a fake backend, an empty memo cache and no open data source. Query execution, the memo cache and model memory have their own limits (section 5.3).

`08`, section 2.3, replaces the table below with the account of the arena design: 40.49 MB at 128 lanes, without the libraries that this baseline leaves out. This table is the Phase 2 estimate that section 5.2 was measured against.

| Component | Bound | Worst case (MB) | Basis |
| :--- | :--- | :--- | :--- |
| Code, runtime, open stores | Harness only, without DataFusion, `tonic`, HiGHS and `monty` | 7.2 | [measured] |
| Agent state | 1,000 × 5.6 KB | 5.6 | [measured] slope |
| Completion text and HTTP buffers | 128 slots × 32 KiB | 4.2 | [derived] |
| Undecided bytes in redaction streams | 128 slots × 64 KiB (RED-03) | 8.4 | [derived], needs hostile output in every slot at once |
| Prompts under construction | 8 × 2 × 128 KiB (32K tokens, text and JSON) | 2.1 | [derived] |
| Store queue | 256 × 8 KiB | 2.1 | [derived] |
| SQLite page caches | `state.db`: 3 connections × 2 MiB. The other three databases: 512 KiB each | 7.9 | [derived] |
| Event ring | 1,024 × 144 B plus strings | 0.3 | [measured] type size |
| TUI buffers | Two 200 × 60 frames plus history | 1.0 | [derived] |
| **Total** | | **38.8** | Limit: 50 |

### 5.2 Measurement

The harness runs the real `localrsi-types` structs, the real `state.db` schema, one group-committing writer, two readers, an event subscriber, 128 slots, and transcripts of 20 to 23 messages of 4 KB. The model is a timer with seeded jitter.

| Agents | Peak RSS (MB) | Runs |
| :--- | :--- | :--- |
| 0, stores open | 6.8 to 7.2 | 11 |
| 100 | 11.6 | 1 |
| 500 | 14.6 to 15.3 | 5 |
| 1,000 | **15.5 to 16.6** | 4 |

- **Slope:** from the worst reading, (16.6 - 11.6) MB / 900 agents = **5.6 KB per agent**, against a limit of 50 KB (NFR-002). The agent future itself is 696 bytes.
- **Cross-check:** the machine was swapping, which can lower RSS. The macOS physical footprint, which includes compressed pages, was 15.8 MB in one run at 1,000 agents.
- **The full binary.** This harness did not link DataFusion, `tonic`, HiGHS or `monty`. Phase 3B measured the arena design of `08` inside the real binary on R-MAC: **18.27 MB** with 0 agents and **30.03 MB** at the peak with 1,000 agents over 10 minutes, the worst of 5 runs each (`07`, section 7.4). `SYS-1` reports it again for each release.
- **What it does not show:** the real scheduler, router and TUI are not written yet, and runs lasted under a minute. NFR-001 and NFR-003 are settled only by `SYS-1` and `SYS-8` in `06`.
- **Latency was not established.** Step overhead was 8 to 74 ms at the median on a machine whose bare `fsync` took 5.4 ms. NFR-011 needs a quiet machine.

### 5.3 Rules

| Rule | Requirement |
| :--- | :--- |
| ARC-20 | At most 8 full prompts exist at once. A prompt is built from blobs, sent and dropped before generation is awaited. Backends MUST NOT keep `CompletionRequest` after the body is written. Two exceptions are bounded: a router keeps the body for a retry for at most 1 s, counted from the first time it is sent and through every answer, settlement, backoff and wait for a slot after that, and a hybrid route keeps the request for its fallback until the frontier model answers. `CompletionRequest::guard` is shared by all copies and by the body, so the permit of the prompt is given back when the last of them is dropped, not after a fixed time. A turn that ends or is cancelled waits up to 1 s for the last copy, so that a transport that still holds the body holds the permit too |
| ARC-21 | Transcripts live in memory as 32-byte hashes. Text is stored once in `blobs`, compressed with `zstd` level 1. Decompression allocates exactly `raw_bytes` |
| ARC-22 | No unbounded channel, `Vec` or map in a loop that runs for the life of a swarm. Archive size, recent-event history and calibration windows have fixed capacities |
| ARC-23 | DataFusion is initialized on the first query. Each query gets a `GreedyMemoryPool` of 512 MiB. Results over `max_result_bytes` fail instead of truncating silently. All queries of an engine share one immutable session; the memory limit and the stop signal of a query are in its own task and plan, so nothing of it is left for the next one |
| ARC-23a | What a query allocates outside of its pool is bounded by numbers, because an allocator keeps the pages of the highest peak. Of the 4 queries that run at once, one at a time makes its plan. Operators work on batches of 512 rows, since most of them allocate for a whole batch before they see a row. Both are constants: the last bits of a sum depend on the batch. Nothing spills to disk |
| ARC-24 | The memo cache has an exact byte budget: 512 MiB in total by default (FR-025), of which 64 MiB is in memory and the rest in `memo.db` |
| ARC-25 | Memory limits for models and training come from `TierPlan`, never from constants (NFR-004) |

### 5.4 SQL memo cache

```text
seal(sql) ─► memo_key ─► memory LRU ─► memo.db ─► identical query in flight? join it ─► execute
```

- **Key** (VLT-42): hash of canonical sealed SQL, dataset fingerprint, partition, policy ID, allowlist version and row limit. The partition is in the key, so a Fit result never answers a Discovery query.
- **Accounting:** an entry costs its Arrow buffers' capacity plus 256 bytes. Insertion evicts from the cold end until the total fits. An entry above a quarter of the budget is not kept in memory.
- **Never cached:** Vault and inner-holdout results, errors and timed-out queries.
- **Coalescing:** a detached leader runs the query while at least one caller waits (`08`, section 7.1). A cancelled caller never takes the query away from the others.
- **Disposable:** deleting `memo.db` costs time, never correctness. For live Postgres the fingerprint contains the snapshot ID, so a new snapshot misses.

### 5.5 Binary size and start-up

Phase 3B on R-MAC: **37.16 MB** against NFR-035 (35 MB target, 40 MB limit), and a p95 of **6.59 ms** against NFR-005 (30 ms). R-LINUX is pending. The release profile optimizes for size, except for crates with a CPU budget (`03`, section 3.1). The rules that serve both:

| Rule | Requirement |
| :--- | :--- |
| ARC-26 | `--version` and `--help` return before the runtime, a database or a library is initialized. Every heavy library starts on first use |
| ARC-27 | DataFusion, `sqlx`, `reqwest` and `object_store` are built without default features (`03`, section 3). The scaffold commit adds a CI job that fails above 40 MB, before any feature work depends on the present set |
| ARC-28 | **Phase 3B gate.** The scaffold links the real `datafusion`, `highs`, `monty`, `tonic` and `sqlx`, and calls each once so the linker cannot drop it. It MUST show, on R-MAC and R-LINUX: stripped size at most 40 MB (target 35), cold start p95 under 30 ms, 0-agent RSS, and peak RSS under 50 MB with 1,000 fake agents. Wave 1 does not start until all pass or `07-SPEC-REVIEW.md` records a changed budget (section 7) |

---

## 6. Durable execution

### 6.1 Files

```text
.localrsi/                         0700
  project.db                       programs, prediction ledger, adapters, paired nodes
  vault-ledger.db                  M and looks per Vault. Append-only. Never deleted by any command
  memo.db                          disposable
  adapters/<hash>/                 LoRA safetensors
  cluster/                         CA and node certificates
  opening/<n>/                     copies of a source until its run has an ID; one process each
  replays/<run_id>/                scratch project of the last `--replay` of a run
  runs/<run_id>/                   0700
    state.db                       everything needed to resume this run
    lock                           held while a process writes this run
    partitions/{discovery,vault}/  file sources and snapshots
    receipt.json  report.md  transcripts.jsonl     written in phase Report
    artifacts/                     exported models, model cards, checkpoints
```

Files are `0600`, databases with their `-wal` and `-shm` files included. A directory that exists with a wider mode is closed when a command uses the project. One helper creates all of them (`localrsi-swarm`, `store::private`); it writes a document through a temporary file, syncs the file and the directory, and renames in between (NFR-018). It never opens a database that exists, and changes its mode by path: closing any handle to a file ends every lock that SQLite holds on it in this process, and the next process that looks at the run would then cut the index of its WAL or delete the WAL. One database per run keeps a run movable and deletable, and keeps two runs from sharing a write lock. `transcripts.jsonl` is exported from `blobs` and is enough for `--replay` on another machine.

**Backends.** SQLite is the default. The feature `postgres-store` puts the same tables in one Postgres schema named `localrsi`, for users who want run history in a shared database. Both pass the same transaction tests (`03`, section 7).

### 6.2 SQLite settings

| Setting | Value | Reason |
| :--- | :--- | :--- |
| `journal_mode` | `WAL` | Readers and the writer do not block each other |
| `synchronous` | `NORMAL`; `FULL` for a barrier transaction | Section 6.3. The setting belongs to the connection, so it is part of the command that begins each transaction |
| `fullfsync` | On for `vault-ledger.db` on macOS | Plain `fsync` on macOS does not flush the drive cache |
| `foreign_keys` | On | Receipts cannot point at missing hypotheses |
| `busy_timeout` | 5,000 ms | Another process may read or check the lock |
| `cache_size` | -2048 on `state.db`, -512 on the others | 2 MiB and 512 KiB per connection, counted in section 5.1 |
| `mmap_size` | 0 | Mapped pages would count against RSS |

### 6.3 Durability

| Class | Survives | Used for |
| :--- | :--- | :--- |
| Ordinary commit | `kill -9`, panic, out-of-memory kill (NFR-025) | Steps, events, archive, receipts |
| **Barrier** commit (synced) | The above, plus power loss and kernel panic | Phase changes, epoch closes, freeze, certification, adapter promotion, checkpoints, `begin_step` with a price above zero, and the entry of a try that may be billed (ARC-41b) |
| Vault ledger commit (`FULL`, plus `fullfsync` on macOS) | The above, plus loss of the drive cache | Every charge, before the first Vault read |

| Rule | Requirement |
| :--- | :--- |
| ARC-30 | The store writer commits up to 64 events or 50 ms of them together, and at once when it is idle and something waits. An effect starts only after the commit that announces it |
| ARC-31 | If any operation in the group is a barrier, the writer sets `synchronous = FULL` for that transaction, in one command with its `BEGIN IMMEDIATE`. It does so every time and remembers no level, so a caller that gives up a write cannot leave the next barrier without its sync. A sync of the WAL also makes all earlier ordinary commits durable. The close of an epoch is a barrier too (ARC-42) |

After power loss, the database is consistent and may miss the last ordinary steps. They run again. Money is still safe: the reservation of a paid step and the entry of each of its tries were barriers, so all that was lost is charged in full.

### 6.4 Run state machine

```text
Connect ► Seal ► Profile ► Scout ► Challenge ► Freeze ► Gate ► Report

status:  Running ⇄ Paused          budget, user, backend outage, low disk
         Running ► Completed | Failed | Cancelled
```

| Phase | Done when this is durable | Resume behavior |
| :--- | :--- | :--- |
| Connect | Run row with configuration | Reconnect, compare the fingerprint |
| Seal | `split_hash`, partition files | Find partitions by `split_hash`; rebuild if incomplete |
| Profile | Profile receipt | Recompute from Discovery |
| Scout | All Scouts terminal, or budget reached. Skeptics already work on candidates meanwhile (FR-041) | Continue each agent from `next_step` |
| Challenge | Two or more Skeptic verdicts and a battery report per candidate | Same |
| Freeze | `freezes` row | Read it. A different freeze is refused |
| Gate | Certificates and summary | Section 6.7 |
| Report | `receipt.json` renamed into place | Rebuild; output is identical |

| Rule | Requirement |
| :--- | :--- |
| ARC-32 | Phases only move forward, one at a time, by a compare-and-set on the stored phase |
| ARC-33 | Inside `localrsi-swarm`, each phase is a type (`Stage<Scout>` and so on) whose only exit returns the next one. `Gate` is a local variable of the phase driver and a parameter of `Stage<Gating>::certify`, so no stage holds it and code in earlier phases cannot call it (FR-041) |
| ARC-34 | `BudgetExhausted` in Scout or Challenge moves on to Freeze with what exists (FR-050). In any other phase it pauses the run |
| ARC-35 | `specialize` and `train` use the same phases. Scout is training and Challenge is validation. Unused phases are entered and left |

### 6.5 Step protocol

Effects such as model calls and queries cannot share a transaction with SQLite. The protocol makes each **state transition** happen exactly once and each **effect** at least once.

```text
begin_step   INSERT step 'started' + reserve budget            ─┐ one transaction
effect       model call, query, transform, verifier             │ may run again after a crash
commit_step  blobs + outcome + settle budget + agent + events  ─┘ one transaction
```

`begin_step` returns one of three answers:

| Stored state | Answer | Meaning |
| :--- | :--- | :--- |
| None | `Execute { attempt: 1 }` | Run the effect |
| `started`, attempt n < 3 | `Execute { attempt: n + 1 }` | The process died during it. The old reservation is charged in full. `attempt` counts deaths of the process or of a sandbox worker, not retries after a transient error |
| `started`, attempt 3 | `Quarantined` | It killed the process three times. The agent stops; the swarm goes on |
| `ok` or `error` | `Replay(outcome)` | Use the stored result |

**Idempotency keys** are content hashes, so a resumed process computes the same ones:

| Key | Derived from | Protects |
| :--- | :--- | :--- |
| `RunId` | Config hash, seed, run ordinal | Creating a run twice |
| `StepId` | Run, agent, step index, kind, input hash | Every effect |
| `HypothesisId` | Run and canonical hypothesis (MT-01) | M |
| `freeze_hash` | The frozen finalists | Ledger charge and certificates |
| `BatchId` | Node, job, assignment ordinal | Rollout upload |
| `PredictionId` | Program, `as_of`, horizon | Ledger entry |

**Hypothesis registration.** `register_hypothesis` commits before the verifier sees the data. If the process dies between the two, the hypothesis counts and has no result, which is the honest direction (NFR-026). A query that returned 50 segments, one of which is claimed, registers 50 (MT-04): one claim and 49 `implicit` rows. M always equals the number of rows.

### 6.6 Exclusive ownership

| Rule | Requirement |
| :--- | :--- |
| ARC-36 | With SQLite, the process takes `File::try_lock` on `runs/<id>/lock`. The kernel releases it on death, so a crashed run can be resumed at once |
| ARC-37 | Each acquisition increments `lease_epoch`. The first statement of every write transaction checks the epoch. A process that lost its lease, for example after the laptop slept, gets `LeaseLost` and stops |
| ARC-38 | With Postgres the lease has a 15 s lifetime, renewed every 5 s, because no file lock exists |

### 6.7 Gate

The order is what makes the count honest:

```text
1  freeze       state.db        barrier. One freeze per run, immutable. Includes the Discovery screen
2  charge       vault-ledger.db synced, before any read. Returns M_prior and the number of earlier looks
3  evaluate     SealedVault::evaluate consumes the handle
4  certify      vault falsifiers ► direction and minimum effect ► correction with D_k at level α_k
5  store        certificates and summary, barrier
```

`05`, section 5, defines the screen, `D_k` and `α_k`. A finalist that fails a falsifier, the direction or the minimum effect enters the correction with `p = 1` (MT-09). With no finalists, step 2 records `M_run`, step 3 is skipped, the Vault stays closed and no look is used.

| Crash after | On resume |
| :--- | :--- |
| 1 | Charge and continue |
| 2 or 3 | The same `freeze_hash` returns the stored charge. The same finalists are evaluated again. No new look at different claims is possible (VLT-53) |
| 4 | Same. The result is identical, because the inputs are |
| 5 | Certificates are read, and the Vault is not opened |

### 6.8 Crash matrix

| Failure | Detected by | Result |
| :--- | :--- | :--- |
| `kill -9` anywhere | Next start | Resume from the last commit; at most one attempt per slot is repeated |
| Power loss | Next start | Same, from the last barrier or later |
| Model server down | `Connect` or `Saturated` error | Retry with backoff from 1 s to 60 s; after 2 minutes the run pauses and probes every 30 s (NFR-027) |
| Sandbox worker dies | Pipe closes | New worker. The second crash of the same code blocks it |
| Python worker dies | Socket closes, or 5 s without heartbeat | Restart from the checkpoint, at most 3 times (TR-53) |
| Rollout node lost | Stream closes, or 6 s without heartbeat | Tasks reassigned within 30 s (FR-082) |
| Disk below 2 GB | Check before each group commit, at most once per second | Pause |
| Postgres source restarts | Query error class | Step retried; the snapshot is gone, so a run without `--snapshot` reports possible drift |

### 6.9 Budget governor

A run has optional limits for wall time, tokens, spend and trajectories. Spend is an integer number of micro-dollars.

```text
begin_step:   refuse if settled + reserved + price(prompt + max_tokens) > max_spend
commit_step:  reserved -= reservation;  settled += actual
interrupted:  reserved -= reservation;  settled += reservation
```

| Rule | Requirement |
| :--- | :--- |
| ARC-39 | The check and the reservation are one conditional `UPDATE`. 128 concurrent steps cannot overshoot together |
| ARC-40 | A priced backend without `max_spend` is a configuration error. A local model has price 0 and needs no limit |
| ARC-40a | A model that is not on this machine has a price only if the built-in table or the operator (`--price-in`, `--price-out`) says so. Without one the run is refused, with and without a limit: unknown is not zero. `localrsi_swarm::discover` refuses a `RemoteApi` route with price 0 unless `Route::price` states it |
| ARC-40b | A route is reserved at the price of the dearest model that may serve it, so Skeptics of a hybrid run are reserved at the frontier price. A step is settled at what the governor counted for it: the cost the provider reports, else its tokens at the price of the model that answered, else, for a turn that broke off, the whole reservation |
| ARC-41 | Provider usage above the reservation is recorded as reported, and the run pauses if that crosses the limit. `max_tokens` is always sent, so this happens only if a provider ignores it |
| ARC-41a | The spend of a run is in `state.db`. Before the first call of a resumed run, the dollar governor of the new process is given what is settled, and for each step whose end nobody saw the larger of its reservation and the sum of its tries (ARC-41b). `specialize` and `train` record no spend per call, so with a priced model they refuse to go on after an interruption (exit 3) |
| ARC-41b | **One entry per request.** A router may send several requests for one step: a retry after a failure that is billed, and a fallback from the frontier model to the cheap one. Before each request that may be billed, its largest cost is in `step_attempts`, and that commit is a barrier. If the entry cannot be written, the request is not sent. A try that was not billed is settled at 0 before the next one begins, and the commit with the end of the step deletes its entries. So a crash during the second try charges both. The governor keeps the cost of an open step until that commit, however many other steps end meanwhile. An entry has an ID that is unique in the run and never used again, also after the entry is deleted: a cost that comes late changes its own entry or nothing. **Every** end of a step counts all of its tries: a result, a turn that the reaper ends (CP-37), a step that is quarantined after a crash (CP-123), and an agent that is stopped by an illegal event (CP-08). What such a step cost beyond its reservation is in micro-dollars with 64 bits |
| ARC-41c | **Connecting costs nothing.** The startup test (FR-036) sends completions only to a model that is free and on this machine. A model with a price, or one that its server runs somewhere else, is asked only what a server answers without a completion, and every feature that would need one stays off. This is the same test that decides whether a request goes into `step_attempts`, so there is no request that costs something and that no budget has seen |

### 6.10 Replay

`--replay` swaps in the replay backend, which answers by `StepId` from `transcripts.jsonl`. Everything else runs again. Findings, M, `freeze_hash` and certificate hashes are identical (NFR-029), because:

| Rule | Requirement |
| :--- | :--- |
| ARC-42 | **Epochs** (`08`, section 2.6). There is no barrier for in-flight steps. An epoch closes after a fixed number of applied turns, or on one of the recorded reasons in `epochs.closed_by`. At the close, the archive offers, rewards and migrations of its turns are applied in `StepId` order. A turn sees shared state as of the epoch that was closed when it started (`visible_epoch`), and counts in the epoch in which it ends (`applied_epoch`). Every close writes `state_hash` and `search_hash`, so a replay is checked epoch by epoch |
| ARC-43 | Ties go to the smaller ID. Every random choice comes from `ChaCha8Rng` keyed by seed, agent and step |
| ARC-44 | Nothing that depends on timing enters a hash: no timestamp, duration, cache outcome, event order or registration order. Finding codes (`F-0001`) are given at the freeze, by position in the sorted finalist list |
| ARC-45 | A budget stop depends on timing, so it is recorded. `transcripts.jsonl` ends with each agent's last step, and replay stops each agent there. A `StepId` missing before that point is a mismatch, and the first one is named (FR-096) |

---

## 7. Python workers

### 7.1 Lifecycle

```text
core                                                worker
 │ bind socket in a private 0700 directory
 │ spawn `uv run --project workers/<name> --frozen`, own process group
 │ write 32-byte one-time token to stdin ─────────► read token
 │ accept; check peer user ID          ◄─────────── connect
 │                                     ◄─────────── Hello { token, versions }
 │ Welcome { memory limit, seed }      ───────────►
 │ Request, Data..., EndOfData         ───────────►
 │                                     ◄─────────── Reply / Data ...  Heartbeat every 1 s
 │                                     ◄─────────── Reply { Done | Failed }
 │ Shutdown ► 10 s ► SIGTERM ► 5 s ► SIGKILL to the process group
```

| Rule | Requirement |
| :--- | :--- |
| ARC-50 | The core binds before it spawns, so there is no race and no port. The token travels through stdin, never through arguments or the environment, which other processes can read |
| ARC-51 | The peer's user ID must equal ours. The process ID is not compared, because `uv` is the direct child and Python its child |
| ARC-52 | The socket path MUST be under 104 bytes, the macOS limit. The core uses `$TMPDIR/lrsi-<8 hex>/s` and removes it after connecting |
| ARC-53 | One request at a time per worker. Startup timeout 120 s (first import of ML libraries), heartbeat timeout 5 s, progress timeout set per request |
| ARC-54 | The worker's heartbeat runs on its own thread and reports resident and accelerator memory. A worker that computes is alive; a worker that hangs is caught by the progress timeout |

### 7.2 Frames

32-byte little-endian header, then the payload:

| Offset | Size | Field |
| :--- | :--- | :--- |
| 0 | 4 | Magic `LRSI` |
| 4 | 2 | Protocol version, 1 |
| 6 | 1 | Kind |
| 7 | 1 | Flags, 0 |
| 8 | 4 | Request ID, 0 for connection-level frames |
| 12 | 4 | Reserved, 0. Aligns the payload to 32 bytes |
| 16 | 8 | Sequence number, without gaps, per direction |
| 24 | 8 | Payload length |

| Kind | Direction | Payload | Limit |
| :--- | :--- | :--- | :--- |
| 1 `Hello`, 2 `Welcome`, 3 `Request`, 7 `Reply`, 8 `Heartbeat` | As in section 7.1 | JSON | 1 MiB |
| 4 `Data` | Both | One or more whole Arrow IPC stream messages | 8 MiB |
| 5 `File` | Both | JSON: path, length, `blake3` | 1 MiB |
| 6 `EndOfData`, 9 `Cancel`, 10 `Shutdown` | `EndOfData` both ways, others core → worker | Empty | 0 |

The length is checked against the limit for its kind **before** memory is allocated. A bad magic, version, flag, gap in sequence or excess length closes the connection.

### 7.3 What zero-copy means here

There is no serialization step. Rust writes Arrow buffers with vectored writes. Python reads each frame into one aligned buffer and `pyarrow` creates arrays that point into it. NumPy and MLX views on fixed-width columns share that memory. The kernel still copies once into the socket and once out.

Above 64 MiB the data goes through an Arrow IPC **file** in the run directory. The receiver checks the hash, maps it read-only and touches only the pages it needs. The sender deletes it after `Done`.

Column schemas for training batches and predictions are Rust functions in `localrsi_types::columns` (`03`). The worker compares the schema of the first batch and fails on a difference.

### 7.4 Isolation and limits

| Limit | macOS | Linux |
| :--- | :--- | :--- |
| GPU or unified memory | `mx.set_memory_limit(0.80 G)`, cache limit 1 GiB (TR-51) | `torch.cuda.set_per_process_memory_fraction` |
| Resident memory | Core polls each second; above the limit it sends `Cancel`, then kills after 10 s | `systemd-run --user --scope -p MemoryMax=` when available, otherwise as on macOS |
| Files | `RLIMIT_NOFILE` 1,024; working directory is the run's private directory | Same |
| Environment | Only `PATH`, `HOME`, `TMPDIR`, `LANG` and the Hugging Face cache path | Same |

The worker never receives a connection string, a partition path or a Vault value (VLT-33). `RLIMIT_AS` is not used: MLX and CUDA reserve far more address space than they use.

**Crash handling.** After an out-of-memory error or a lost heartbeat, the core restarts the worker from the last checkpoint with half the micro-batch and twice the accumulation, at most 3 times (TR-53). A worker that exits during `Hello` is not restarted; its last 4 KB of stderr are redacted and shown.

The sandbox worker uses the same frames over stdin and stdout, without the token.

---

## 8. Multi-Mac cluster

| | Mode A: async RLVR | Mode B: data-parallel LoRA | Mode C: large teacher |
| :--- | :--- | :--- | :--- |
| Splits | Rollouts from training | One training batch | One model's weights |
| Link | Any LAN, 1 GbE or better | Thunderbolt 5 full mesh, RDMA on | Same as B |
| Transport | `tonic` gRPC over mutual TLS | `mlx.distributed`, `jaccl` backend | exo, or `mlx_lm` under `mlx.launch` |
| Machines | Mixed is fine; slow nodes do less | Identical chips and memory advised | Memory adds up |
| Losing a node | Tasks move | Job ends, resumes from checkpoint | Endpoint fails, run pauses |
| `ClusterMode` | `AsyncLan` | `JacclDataParallel` | `ShardedInference` |

### 8.1 Mode A

```text
  coordinator Mac                                     rollout Macs
  ┌──────────────────────────────┐    tasks, adapters   ┌───────────────────────┐
  │ database, SQL guard, rewards │ ───────────────────► │ localrsi cluster join │
  │ RunStore, trainer (rlvr-mlx) │                      │ + local model server  │
  │                              │ ◄─────────────────── │ no data, no SQL       │
  └──────────────────────────────┘   about 50 KB batches └───────────────────────┘
```

A worker only generates text. When the model asks for a query, the turn ends and returns to the coordinator, which seals the SQL, runs it and sends the next turn as a new task (FR-084, TR-45).

**Pairing** (FR-079).

```text
1. `cluster init`     coordinator prints a code: 128 random bits in base32. Valid 10 minutes, one use
2. `cluster join`     worker sends name, key-signing request, nonce and MAC = blake3_keyed(code, ...)
3. coordinator        checks the MAC, signs the certificate with its CA, answers with its own MAC
4. both               close the pairing port. All later traffic is mutual TLS
```

The pairing port is plaintext, but the code never crosses it. Both directions are authenticated by the MAC, and the worker's private key never leaves the worker. A node's identity comes from its certificate, never from a message field.

**Session.** One bidirectional stream per worker carries heartbeats (2 s), tasks and adapter announcements. Batches use a separate call that is idempotent on `batch_id`. Adapters use a server stream that resumes at any chunk.

| Rule | Requirement |
| :--- | :--- |
| ARC-60 | A joining worker sends its model hash, tokenizer hash and slots, then scores 8 fixed sequences. A different base or tokenizer is refused. A mean log-probability difference above 0.05 per token makes the trainer recompute that node's values (TR-42) |
| ARC-61 | A task names the exact adapter version. The worker fetches a missing version before it starts |
| ARC-62 | Rollouts more than 2 versions behind are dropped and counted. A trajectory whose sequence ratio exceeds 3 is dropped as well (TR-41) |
| ARC-63 | A worker without a heartbeat for 6 s is `Lost`. Its tasks go to others, at most 30 s after the loss. A late result for a reassigned task is ignored through `StepId` |
| ARC-64 | Batches are written to `rollout_batches` before they are acknowledged. A coordinator restart loses none |

**Uplink.** A batch is packed token IDs and `f32` log-probabilities. **[measured]** 1,000 tokens: 7.1 KB; 4,000: 27.7 KB; 7,000: 48.4 KB.

**Downlink.** The base model is frozen and identical on every node, so the LoRA weights *are* the difference between the base and the tuned model. The full adapter is sent each time. A delta between two adapters would save nothing, because every value changes at every step.

| Base | Rank 16, `q k v o`, fp16 | 1 GbE | 10 GbE | Shortest round for 3 peers at under 2% (1 GbE) |
| :--- | :--- | :--- | :--- | :--- |
| Qwen3-4B | 23.6 MB | 0.20 s | 0.02 s | 30 s |
| Qwen3-8B | 30.7 MB | 0.26 s | 0.03 s | 39 s |
| Mistral 24B | 39.3 MB | 0.33 s | 0.03 s | 50 s |

**[derived]** at 118 MB/s for 1 GbE, from `round ≥ 50 · peers · size / bandwidth`.

```text
publish:  announce (version, blake3, chunks) ► worker pulls 1 MiB chunks ► verify ► write temp file
          ► fsync ► rename ► load into the model server between requests ► report the new version
```

A worker that is generating finishes with the old version. `publish` returns when the first node serves the new one.

**Speed-up.** Let `τ` be update time divided by single-node rollout time for one round. With `k` identical nodes, one of which also trains while its rollouts pause (TR-54):

```text
speedup(k) ≤ min( k, (1 + τ) / τ )
```

NFR-032 asks for 3.4 on four Macs, which requires `τ ≤ 0.417`. If training is slower than that, adding Macs does not help, and the coordinator says so. Database time on the coordinator also counts, so `B5` reports it separately.

### 8.2 Mode B

Planned. In v0.1 `train --cluster jaccl` checks the mesh, writes the hostfile and refuses with exit 3, because `rlvr-mlx` trains on one Mac. The rest of this section is the design. It needs Thunderbolt 5 on every Mac, for example M4 Max or M3 Ultra. A 192 GB M2 Ultra has Thunderbolt 4 and uses Mode A.

`mlx.distributed` runs one Python process per Mac. Each holds the full frozen base and the same adapter. Each computes gradients on its share of the batch, and `all_sum` adds the LoRA gradients once per step.

```text
rank i:  g_i = grad(loss, shard_i)
all:     g   = mx.distributed.all_sum(g_i) / ranks
rank i:  adapter = adam(adapter, g)            same seed, same order, same result
```

Only gradients cross the link: `4 bytes × P`, or 61 MB per step for Qwen3-8B at rank 16. Over 1 GbE that is 0.5 s or more per exchange, which is why Mode B needs Thunderbolt 5 and Mode A does not.

| Rule | Requirement |
| :--- | :--- |
| ARC-65 | `cluster jaccl plan` MUST verify, and name each failure: macOS 26.2 or later; Thunderbolt 5 on every node; a cable between **every pair** (JACCL needs a full mesh); equal MLX versions; RDMA devices in `ibv_devices` on each node (TR-46) |
| ARC-66 | The user enables RDMA by hand (TR-47). `localrsi` checks and explains, and never changes the setting |
| ARC-67 | `train --cluster jaccl` (Mode B) and `cluster jaccl launch` (Mode C) run the same checks as `plan`, exit 5 if one fails, then write `<project>/cluster/jaccl-hosts.json`. Mode C runs `mlx.launch --backend jaccl --hostfile <file>` with an argument list, never through a shell. Mode B refuses with exit 3 in v0.1, names the hostfile, and never trains on one Mac instead. The MLX versions are not measured yet, so the checks do not pass from the command line (`01`, FR-083) |
| ARC-68 | `MLX_METAL_FAST_SYNCH` stays unset. MLX documents possible deadlocks |
| ARC-69 | All ranks compare a hash of the adapter every 50 steps (TR-48). A difference stops the job |
| ARC-70 | Rank 0 is the ordinary `rlvr-mlx` worker and talks to the core. Other ranks have no socket and no data access. If any rank dies, all stop, and the job resumes from the last checkpoint, on fewer Macs if the user chooses |

Hostfile, one entry per Mac. `rdma[j]` is this Mac's device facing Mac `j`:

```json
[
  {"ssh": "mac-a.local", "ips": ["10.0.0.1"], "rdma": [null, "rdma_en5"]},
  {"ssh": "mac-b.local", "ips": [],           "rdma": ["rdma_en5", null]}
]
```

MLX can also run this job with `--backend ring` over any network. That would usually be slower than Mode A, so v0.1 has no command for it. Without Thunderbolt 5, use Mode A.

### 8.3 Mode C

Started with `cluster jaccl launch`, or outside `localrsi` with exo. A model too large for one Mac is sharded with exo, or with `mlx_lm` under JACCL. Both expose an OpenAI-compatible endpoint, so to `localrsi` the cluster is one `InferenceBackend` with kind `ClusterShard`. No other code changes.

```text
teacher (sharded) ─► trajectories ─► the same verifiers and reward ─► keep verified ones
                                                                          │
student on one Mac ◄── LoRA ◄── TrainMethod::Distill ◄────────────────────┘
```

| Rule | Requirement |
| :--- | :--- |
| ARC-71 | A teacher trajectory is subject to the same filters as a student's (`05`, section 10.3). Teacher text is never trusted because of its size |
| ARC-72 | Distillation requires `ModelDescriptor::outputs_may_train`. Otherwise it is refused, with the license named |
| ARC-73 | Teacher inference and student training do not overlap on the same Macs. The scheduler finishes generation, stops the shards, then trains |
| ARC-74 | Mode C can also serve `discover` directly, with the large model as Scout |

---

## 9. Decision Programs

### 9.1 Compilation

`compile` turns one **certified** finding into `F-0007.localrsi.yaml`. Uncertified findings are refused. The output is byte-identical for the same receipt (FR-085): field order is declaration order, nodes are sorted topologically with ties by ID, and no timestamp is written.

A program is typed data. It has no expression language and no node that can call a model, so a file that parses costs no tokens by construction.

| Node | Input → output | Executed by |
| :--- | :--- | :--- |
| `sql` | → table | `DataSource` with scope `Production`; the guard runs again (FR-086) |
| `transform` | table → table | `monty`, in a sandbox worker process like all other `monty` code (SBX-01) |
| `stat` | table → record | `Verifier::test` |
| `linear` | one-row table → record | Dot product |
| `rule` | record → `fired` | Conjunction of typed comparisons |

```yaml
schema_version: 1
program_id: 148de9c5a7a44d19e56cd9ae1a554bf6
finding: F-0007
hypothesis_id: aaa9402664f1a41f40ebbc52c9993eb6
source_receipt: 454349e422f05297191ead13e21d3db520e5abef52055e4964b82fb213f593a1
certificate: 2e7d2c03a9507ae265ecf5b5356885a53393a2029d241394997265a1a25aefc6
body:
  inputs:
    - table: { schema: null, name: orders }
      columns:
        - { name: churned, logical_type: { type: int } }
        - { name: created_ms, logical_type: { type: int } }
        - { name: first_response_hours, logical_type: { type: float } }
  nodes:
    - id: groups
      kind: sql
      query: >-
        SELECT CASE WHEN first_response_hours > 24 THEN 'a_slow' ELSE 'b_fast' END AS grp,
               count(*) AS n, sum(churned) AS successes
        FROM orders GROUP BY 1
    - id: test
      kind: stat
      input: groups
      shape: grouped_counts
      test: { method: two_proportion_z }
      direction: greater
    - id: alert
      kind: rule
      input: test
      all:
        - { field: effect, op: gt, value: 0.02 }
        - { field: p_value, op: lt, value: 0.001 }
      action: escalate_slow_response
  drift: []
  prediction:
    target: churn_rate_gap_7d
    node: test
    field: effect
    horizon_ms: 604800000
    outcome_query: >-
      SELECT avg(churned) FILTER (WHERE first_response_hours > 24)
           - avg(churned) FILTER (WHERE first_response_hours <= 24) AS actual
      FROM orders WHERE created_ms >= $as_of AND created_ms < $resolves_at
    half_width: 0.013
    coverage: 0.8
    min_coverage: 0.7
    window: 50
```

The hashes here are illustrative. The full schema is the `CompiledProgram` type in `03`. Unknown fields are errors.

### 9.2 Execution

```text
run_program(program, as_of):
  1  check hashes; check input columns and types          missing or changed ► SchemaDrift, stop
  2  score due predictions: run outcome_query, append outcome
  3  execute nodes in order; independent `sql` nodes run in parallel
  4  compare drift guards (population stability index)   above max_psi ► Degraded, continue
  5  evaluate rules ► fired actions
  6  build the prediction interval point ± half_width, append it to the ledger
  7  update health; print or pass JSON to the notify command (FR-090)
```

`$as_of` and `$resolves_at` are replaced by integer literals in the AST, not in the text. `watch` runs this on a cron schedule with a time zone. A missed run executes once after wake, and an overlapping run is skipped (FR-088).

The program runner is in `localrsi-swarm`, which has no path to `localrsi-inference`. That is the FR-086 guarantee that no inference client is linked into the execution path.

### 9.3 Prediction ledger

Each prediction is written before its outcome exists. Entries of a program form a hash chain:

```text
record_hash(n) = blake3( prev_hash(n - 1), canonical JSON of the draft )
```

| Table | Contents | Guard |
| :--- | :--- | :--- |
| `programs` | Program body, health, last run | Health may change |
| `predictions` | `seq`, `as_of`, `resolves_at`, point, interval, inputs hash, `prev_hash`, `record_hash` | Append-only triggers. `UNIQUE (program_id, prev_hash)` prevents a fork. `CHECK (recorded_ms < resolves_at_ms)` prevents hindsight |
| `prediction_outcomes` | Actual value, covered, absolute error | Append-only. One per prediction |

Changing, deleting or inserting an old record breaks the chain, and `verify_chain` returns the first bad `seq`. The chain shows edits by anyone who does not recompute all later hashes. It does not stop the machine's owner from rebuilding the whole ledger.

**Self-scoring.** Over the last `window` scored predictions, coverage is the share of outcomes inside their interval.

| Health | Condition |
| :--- | :--- |
| `warming` | Fewer than `window` scored predictions |
| `healthy` | Coverage at least `min_coverage`, no drift |
| `degraded` | Coverage below `min_coverage`, or a drift guard fired |
| `schema_drift` | An input is missing or changed type. The program does not run |

A degraded program still runs and says so. Certifying it again is a new `discover` run. If the Vault overlaps the earlier one, M accumulates and the run is a further look, with a smaller `α_k` and the full `M` as denominator (`05`, MT-13 and MT-14).

---

## 10. Who can hold what

| Holder | `DiscoveryHandle` | Inner holdout | `SealedVault` | Model client | Secrets |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Scout, Skeptic | Yes | No | No | Yes | No |
| Reward process | No | Yes | No | No | No |
| Vault Gate | No | No | **Yes, once** | No | No |
| Verifier | No | No | No | No | No |
| Program runner | No; `Production` source | No | No | No | No |
| Python worker | Arrow data only | No | No | Is a model | No |
| Rollout node | No | No | No | Local server | Its own key |
| `data-fabric` | Creates all | Creates | Creates | No | Connection string |

`InnerHoldoutHandle` is a different type from `DiscoveryHandle`, and each constructor refuses the other's scope. For the isolation level of each source type, see `04` section 3.7. Files and snapshots are `physical`. Live Postgres is `rewriter` (guard subqueries with an `OFFSET 0` fence, and sanitized errors). A middle level, `database_role`, is reserved and not produced in v0.1. The CLI recommends `--snapshot` for live Postgres. The level is in every report and certificate.

---

## 11. Determinism and receipts

| Source of variation | Control |
| :--- | :--- |
| Thread timing | Shared state changes only when an epoch closes, in `StepId` order (ARC-42). What depends on the machine is an input that the control log records |
| Random choices | `ChaCha8Rng` keyed by seed, agent and step (ARC-43) |
| Hash map order | `BTreeMap` or sorted `Vec` in every hashed document |
| Floating-point sums | Sorted input, compensated summation (NUM-04, NUM-05) |
| Float text | Shortest round-trip form, exact parsing (A-5) |
| Clock, event order, registration order | Never hashed (ARC-44) |
| Model output | Not deterministic across backends. Replay uses recorded text |
| Solver | One thread, fixed seed, node limit (OPT-04) |

Every run ends with a `RunReceipt` that contains configuration, seed, dataset fingerprint, split hash, code version, model and adapter hashes, backend version, hardware, M, the certification summary and a hash over all of it (NFR-030).

---

## 12. Requirement trace

| Requirement | Section |
| :--- | :--- |
| FR-033 to FR-039 | 4.2, 4.3; trait `InferenceBackend` |
| FR-040, FR-041, NFR-025 | 6.3 to 6.5 |
| FR-042, FR-043 | 6.10; tables `archive_cells`, type `CellKey` |
| FR-044, NFR-026 | 6.5 |
| FR-045, FR-050 | 6.4, 6.9 |
| FR-047, FR-048 | 6.7 |
| FR-074 | 3 (ARC-03), 10 |
| FR-075, FR-076 | 7.4, 6.3 |
| FR-079 to FR-084, NFR-032, NFR-033 | 8 |
| FR-085 to FR-090 | 9 |
| FR-096, NFR-029 | 6.10, 11 |
| NFR-001 to NFR-003 | 5 |
| NFR-005, NFR-035 | 5.5 |
| NFR-011 | 4.2, 6.3 |
| NFR-027 | 6.8 |
| NFR-030 | 11 |
| NFR-038 | 2 |

---

## 13. Review items and their outcome

Decided in the Phase 3 review. `07-SPEC-REVIEW.md`, section 2, lists every file each decision touched.

| # | Item | Outcome |
| :--- | :--- | :--- |
| R-1 | `CLAUDE.md` called `localrsi-sandbox` an *in-process* sandbox | All `monty` code runs in worker processes of the same binary, certified programs and the gate included. There is no in-process executor. The crate map says so |
| R-2 | Invariant 4 says no agent holds a connection *capable* of reading the Vault. On live Postgres the pool inside `data-fabric` is capable | Agents hold no connection at all. `--snapshot` is recommended for every live Postgres source and stays a flag. Direct access stays supported with the `OFFSET 0` fence. The level (`physical`, `database_role`, `rewriter`) is in each report and certificate, and `--min-isolation` can require more |
| R-3 | `01` described Tier 4B as inference only | Mode B, data-parallel LoRA over JACCL, is in scope for Thunderbolt 5 Macs. Training a *sharded* model stays excluded. `01` is aligned |
| R-4 | `01` showed a rule as a text expression (`when: ...`) | Rules are typed comparisons. The sample in `01` is replaced |
| R-5 | `04` section 3.7 made the Vault's method `pub(crate)`, but the handle and the gate are in different crates | Accepted: `SealedVault` is a public trait in `localrsi-sql-vault`. The dependency graph limits who can name it (ARC-03), and one-time use is enforced by `self: Box<Self>`. VLT-31 says so |
| R-6 | `04` named `tokio-postgres`, and NET-09 wanted the password cleared on drop | `sqlx` 0.9.1 is the only SQL client. It keeps the password for pool refills, so clearing covers only our own copy. Both rules are reworded |
| R-7 | `04` SBX-13 allowed only Discovery data in the sandbox | Exception added: the gate runs the frozen code on Vault rows in a worker process, and output goes only to the verifier |
| R-8 | Finding codes such as `F-0007` | Confirmed: assigned at the freeze, because registration order depends on timing and would break replay. Earlier phases show hypothesis IDs |
| R-9 | NFR-011 (5 ms p99) was not reachable on a busy machine with a sync per step | ARC-31 accepted: ordinary commits are not synced, barriers are. `SYS-7` confirms the 5 ms in the real process (`G-B4-09`, `06`, section 5.5) |
| R-10 | HiGHS compiles from C++ source | Accepted for source builds. NFR-036 lists the prerequisites of `cargo install`. Release binaries and Homebrew need none |
| R-11 | The crate map in `CLAUDE.md` lacked `watch` and `tui` | Added |
| R-12 | `rustls` 0.23.49 marks its `ring` provider as deprecated, because `ring` has no post-quantum key exchange | Keep `ring` in v0.1, with one documented `#[expect(deprecated)]` in `cli`. Revisit after v0.1: `aws-lc-rs` would change features of `sqlx`, `reqwest`, `tonic`, `rcgen` and `object_store` together, and add to binary size |
| R-13 | The memory and size of the real binary with every dependency linked are unknown (sections 5.2, 5.5) | Measured on R-MAC in Phase 3B, within the limits (`07`, section 7.4). R-LINUX is pending |

---

## 14. Sources

- MLX distributed: [JACCL, hostfile format, `mlx.launch`, full mesh and RDMA requirements](https://ml-explore.github.io/mlx/build/html/usage/distributed.html). Apple [TN3205, RDMA over Thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt.md).
- [exo API](https://github.com/exo-explore/exo/blob/main/docs/api.md); [`mlx-lm` server and LoRA](https://github.com/ml-explore/mlx-lm).
- [`monty`](https://github.com/pydantic/monty) and [`monty-pool`](https://crates.io/crates/monty-pool): crash isolation and memory-limit notes.
- [`sqlx` changelog](https://docs.rs/crate/sqlx/latest/source/CHANGELOG.md); [cancellation discussion 4271](https://github.com/launchbadge/sqlx/discussions/4271).
- SQLite: [WAL](https://www.sqlite.org/wal.html), [`synchronous`](https://www.sqlite.org/pragma.html#pragma_synchronous).
- [Arrow IPC format](https://arrow.apache.org/docs/format/Columnar.html#serialization-and-interprocess-communication-ipc).
- Crate versions and their Rust requirements: [crates.io index](https://index.crates.io/).
