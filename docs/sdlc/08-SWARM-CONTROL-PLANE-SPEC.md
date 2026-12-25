# 08. Swarm Control Plane Specification

| Field | Value |
| :--- | :--- |
| Status | Draft for Phase 3 review |
| Owns | Agent arena and state machine, single-writer coordinator, turn scheduler, islands and archive policy, bandits and pruning, phase firewalls, query coalescing, backpressure, recovery, turn leases, operator commands, simulation harness |
| Implements | FR-034 to FR-037, FR-040 to FR-050, FR-081, FR-082, FR-084, FR-096; NFR-001 to NFR-003, NFR-008, NFR-010, NFR-011, NFR-025 to NFR-029 (control-plane part) |
| Crates | `localrsi-swarm`. Hooks in `localrsi-inference`, `localrsi-data-fabric`, `localrsi-sandbox`, `localrsi-verifier`, `localrsi-cluster`, `localrsi-tui` |
| Depends on | `01` for scope and thresholds, `02` for durability and processes, `03` for types, `04` for the Vault, `05` for M, falsifiers and rewards |

**MUST**, **MUST NOT** and **SHOULD** are normative. Rules are numbered `CP-*` and invariants `INV-*`, for use in test names and commits. Where this document changes `02` or `03`, section 0.2 says so, and the earlier text stands until `07-SPEC-REVIEW.md` accepts the change.

**Terms used throughout**

| Term | Meaning |
| :--- | :--- |
| Agent | One Scout or Skeptic trajectory. Here it is a 512-byte record, not a task |
| Turn | One model call plus the effects of the action it chose (query, transform, test). The step counter rises once per turn |
| Lane | One concurrently decoding sequence on a backend. `01` calls it a slot. This document uses *lane* because *slot* means a place in the agent arena |
| Epoch | A batch of finished turns that is folded into the shared search state at one point |
| Steering | Any decision that changes what an agent sees or whether it continues |
| Timing | Any decision that only changes when or where a turn runs |
| Governed bytes | Memory the control plane is responsible for (section 7.3) |

---

## 0. Evidence and departures

### 0.1 Evidence

| Label | Meaning |
| :--- | :--- |
| **[measured, 02]** | Measured by the harness in `02`, section 5.2. Nothing new was measured for this document |
| **[derived]** | Arithmetic from stated inputs |
| **[assumed]** | A planning input that must be replaced by a measurement |
| **[target]** | Only a benchmark or the simulation harness can confirm it |

- **No code here has been compiled.** This document was written without a shell. The Rust, SQL and protobuf blocks in section 12 must go through the same extraction check as `03` before they are accepted.
- **No backend cache policy is assumed.** The scheduler learns cache behavior from `TokenUsage::cached_prompt_tokens`, so no claim about a specific server is needed.
- **Outside work.** The ideas come from the systems listed in section 14. They were cited from memory and not reopened for this document. No number here is taken from them.

### 0.2 Departures, all for `07-SPEC-REVIEW.md`

These are the places where the brief for this document, `02`, `03` and `01` do not agree with each other.

| # | Conflict | Position taken here | Needs acceptance of |
| :--- | :--- | :--- | :--- |
| CQ-1 | `02` section 4.3: an agent is a `tokio` task. The brief: agents are records in an arena | Arena. Tasks exist only for effects in flight | Rewriting `02` section 4.3 |
| CQ-2 | ARC-42 stops all agents at the end of each round of `migration_interval` steps. With 24 steps per agent and an interval of 64, an agent never reaches one, and a barrier would idle lanes | Epochs without a barrier. Membership of each turn is recorded and replayed (section 2.6). `migration_interval` means average turns per island between migrations | Replacing ARC-42 |
| CQ-3 | The brief asks for a group commit every 50 ms or 64 events. NFR-011 allows 5 ms per step at p99 | The writer commits as soon as it is idle and something waits on the commit. 50 ms and 64 events are upper bounds for the rest (CP-12) | Nothing. Stricter than the brief |
| CQ-4 | The brief sets watermarks at 35, 45 and 48 MB of RSS. `02` gives the memo cache 64 MiB of memory and each DataFusion query 512 MiB, so raw RSS would sit above "emergency" in every real run | Watermarks apply to governed bytes, which exclude the data plane. NFR-001 is defined the same way: no data source, empty memo cache | Nothing |
| CQ-5 | The brief limits local lanes to 16. `01` section 3.4 plans up to 128 on large machines | 16 is the default. It rises to `TierPlan::slots` only when `probe --bench` measured a gain (FR-006) | Nothing |
| CQ-6 | FR-041 fixes the phase order, with Skeptics after Scouts. The brief runs Skeptics while Scouts still work | Phase markers keep their order. Skeptic work may start early, during `Scout`. `Challenge` finishes what is left | Reading FR-041 this way |
| CQ-7 | `02` passes an existing Vault handle into the gate before Scouts start. The brief says no handle exists during the swarm phase | A `VaultTicket` replaces it. It holds no file, connection or context, and opens only against a freeze read back from disk (section 6.1) | Changing `SealedSource::vault` and `Gate::new` |
| CQ-8 | On live Postgres without `--snapshot`, the Discovery pool can physically reach Vault rows (VLT-34) | Unchanged by this document. The ticket does not strengthen `rewriter` isolation, and the certificate keeps saying so | Same as R-2 in `02` |
| CQ-9 | The brief calls `tokio::sync::watch` lock-free. A reader holding `borrow()` blocks the sender | Subscribers get an `Arc` through a trait that never exposes the borrow (CP-115) | Nothing |
| CQ-10 | The brief asks for panics on illegal transitions. `CLAUDE.md` forbids panics in production code | Rejection with a typed error. The simulation harness fails the test (CP-08) | Nothing |
| CQ-11 | The brief wants the novelty gate, including the SQL fingerprint, under 50 µs. `04` measured parsing alone at 25 µs for 330 bytes, and `06` at 44 to 55 µs for 542 bytes | The 50 µs budget covers the gate. The fingerprint comes from sealing the query, which happens anyway | Nothing |
| CQ-12 | The brief restarts a stalled local model server. `02` section 4.1 says the user runs that server | Restart only a server that `localrsi` started. Otherwise probe and tell the user | Adding `InferenceBackend::restart` |
| CQ-13 | `begin_step` raises `attempt` on every retry, and 3 attempts mean quarantine. Three short backend outages would then lose an agent, against NFR-027 | Retries inside one process keep the attempt number. Only process death or a worker crash raises it (CP-121) | Clarifying `02` section 6.5 |
| CQ-14 | The archive has no way to remove an elite that was refuted later, so a refuted finding blocks its cell | A store operation `vacate_cell`, internal to `localrsi-swarm` | Nothing. No public trait changes |
| CQ-15 | VLT-43 shows agents a rounded query time. The value depends on load, enters the prompt, and so changes `StepId` during replay | Tool messages contain no elapsed time | Dropping that text from VLT-43 |
| CQ-16 | `Claim::statement` is prose written by the Scout, and FR-046 says Skeptics see the claim | Skeptics see a statement rendered from typed fields. `statement` is never sent (section 6.2) | Nothing |
| CQ-17 | FR-046 gives every candidate 2 Skeptics | A candidate already rejected by the standard battery gets none, because `Reject` is final | Reading FR-046 this way |
| CQ-18 | `01` section 2.4 allows optional model prose in the report. VLT-52 says no gate output enters a prompt | All model clients are dropped at the freeze. The report uses templates | Removing "Optional prose" from `01` |
| CQ-19 | `01` section 7 excludes causal claims. The brief names a `CausalProber` | The archetype tests whether an association survives controls. Its output is worded as association | Nothing |
| CQ-20 | FR-037 sends new requests to the new adapter. The brief wants a graceful drain of the old prefix cache | A new adapter becomes current at the next epoch close. After that, only agents with a warm mark may finish on the old one, for at most 30 s (section 9.2) | Reading FR-037 this way |
| CQ-21 | The brief keys the M ledger by `(vault_id, canonical_test_hash)`. That key would count a test once even when two runs make it, while FR-048 requires M₁ + M₂ | The key also contains the run (section 6.3) | Nothing |

---

## 1. Problem statement

### 1.1 The machine we actually have

A local swarm has 1,000 agents and between 1 and 16 lanes. Everything follows from that ratio.

| Quantity | Value | Basis |
| :--- | :--- | :--- |
| KV cache for one agent, Qwen3-8B, fp16, 8,192 tokens | 1.13 GiB | `01` section 3.2 |
| KV cache for 1,000 such agents | 1,125 GiB | [derived] |
| Lanes for that model on a 64 GB Mac | 31 in memory; often fewer give peak throughput | `01` section 3.4 |
| Turns in a pruned run of 1,000 agents | about 8,550 | Section 5.4 |
| Output at 384 tokens per turn | 3.3 million tokens | [derived] |
| Time at 400 tokens/s aggregate | 2.3 hours | [derived] |

Generated tokens are the scarce resource, and lanes are where they are made. The control plane has three jobs: never leave a lane idle or repeating work, never spend a turn on something already known, and never let the search corrupt the statistics.

### 1.2 Seven ways `tokio::spawn` × 1,000 fails

The naive design is one task per agent, each looping over "call model, run tool, append to `Vec<Message>`".

| # | Failure | What happens | Mechanism here | Section | Checked by |
| :--- | :--- | :--- | :--- | :--- | :--- |
| F-1 | **KV-cache thrashing and scheduling bubbles** | An agent pauses 100 ms for a query. A fair semaphore puts it behind every other waiting agent. Its cache is evicted before it returns, so 8,000 tokens are processed again for about 600 new ones, 13 times the needed prompt work [derived] | Bounded active set, warm continuation priority, prefix affinity | 3.3, 3.4 | `sched_warm_hit_rate` |
| F-2 | **Mode collapse** | Equal prompts and similar sampling give equal ideas. If one hypothesis has probability 0.5, about 500 of 1,000 agents propose it. The brief cites 800-fold duplication; its source was not checked | Islands, archive, novelty gate, blackboard, entropy guard | 4 | INV-03, `B2` arm `independent` |
| F-3 | **SQL thundering herd** | 1,000 agents first ask for the same profiles. At 4 connections and 200 ms per query that is 50 s of identical work [derived] | Singleflight plus memo cache | 7.1 | INV-08, NFR-008 |
| F-4 | **Memory blowup** | 1,000 transcripts of 32K tokens are about 128 MB of text before any copy. The first harness in `02` reached 49 to 62 MB with much less (A-1) | 512-byte slots, transcripts on disk, 8 prompt builders, governor | 2.2, 7.3 | INV-04, `SYS-1` |
| F-5 | **Adaptive p-hacking and Vault leakage** | With 1,000 true nulls at 0.05, the chance of at least one false hit is above 99.99%. Any Vault feedback turns the holdout into training data | Registration before test, one-way phases, `VaultTicket`, ledger | 6.1, 6.3 | INV-05, INV-06 |
| F-6 | **Scout-to-Skeptic sycophancy** | A Skeptic that reads the Scout's argument tends to agree with it | `SkepticBrief` built from typed fields only | 6.2 | INV-07 |
| F-7 | **Recovery that depends on luck** | State lives in suspended futures. After `kill -9`, nobody knows which calls finished, which tests counted, or what the shared state was | Event log, intent before effect, pure reducer | 2.5, 8 | INV-09, INV-10 |

---

## 2. Arena runtime and event-sourced coordinator

### 2.1 Why agents are not tasks

Memory is not the main reason. `02` measured 5.6 KB per agent with tasks, far below the 50 KB limit. The reasons are about control:

| Property needed | With one task per agent | With an arena |
| :--- | :--- | :--- |
| Choose the best next turn | Tasks wait on a semaphore in arrival order. Nothing can compare them | The scheduler sees every ready agent |
| Shared state without locks | Archive and counters need a mutex, and results depend on wake-up order | One owner, `&mut SwarmState` |
| Snapshot, hash and replay | A suspended future cannot be serialized | The state is plain data |
| Stop an agent safely | Cancellation can hit any `await` | Only effects are cancelled. State changes in one place |

| Rule | Requirement |
| :--- | :--- |
| CP-01 | An agent is one `AgentSlot`. No `tokio` task, future, channel or timer belongs to an agent as such |
| CP-02 | Tasks exist only for the coordinator, the store writer, the observer publisher, the host sampler, and effects in flight. Their number is at most `lanes + 4 queries + 2 sandbox + CPU lanes + 8`, and one per agent that waits for a tool place. Such a task holds the key of its turn and nothing else: no statement, no analysis, no result, and no room for them (CP-109) |
| CP-03 | The arena has 1,024 slots, allocated once. At most 1,000 Scouts are live, so at least 24 slots stay available to Skeptics. A slot is reused after its agent is terminal and committed, with `generation + 1` |

### 2.2 Hot slot

```rust
/// One agent. 512 bytes, 8 cache lines. Contains no text and no heap pointer.
/// Line 0 holds everything the scheduler reads.
#[repr(C, align(64))]
pub(crate) struct AgentSlot {
    // line 0: identity, state, queue links                    offset  size
    agent_id: AgentId,            //                                0    16
    generation: u32,              // raised when the slot is reused 16     4
    turn: u32,                    // raised per dispatched effect  20     4
    state: SlotState,             // u8, section 2.4               24     1
    archetype: Archetype,         // u8, section 4.1               25     1
    island: u8,                   //                               26     1
    class: PriorityClass,         // u8, section 3.5               27     1
    rung: u8,                     // section 5.4                   28     1
    attempt: u8,                  // process deaths in this step   29     1
    backend: u8,                  // pinned route, section 5.3     30     1
    stop: u8,                     // StopReason, 0 = none          31     1
    next_step: u16,               // turns finished                32     2
    tool_calls: u16,              //                               34     2
    bypassed: u16,                // affinity bypasses, CP-32      36     2
    flags: u16,                   // STOPPING, HOLDING, WARM       38     2
    queue_next: u32,              // intrusive FIFO, MAX = none    40     4
    queue_prev: u32,              //                               44     4
    ready_lsn: u64,               // age for ordering              48     8
    state_since_ms: i64,          //                               56     8
    // line 1: the step in flight
    step_id: StepId,              //                               64    16
    input_hash: ContentHash,      //                               80    32
    visible_epoch: u32,           // fixed at grant, section 2.6  112     4
    reserved_tokens: u32,         //                              116     4
    reserved_spend: u64,          // micro-dollars                120     8
    // line 2: transcript cursor
    transcript_head: ContentHash, // rolling hash of all messages 128    32
    transcript_len: u16,          // rows in agent_messages       160     2
    board_tokens: u16,            // blackboard tokens so far     162     2
    prompt_tokens: u32,           // last reported                164     4
    context_bytes: u32,           //                              168     4
    compacted_at: u16,            // turn of last compaction      172     2
    retries: u16,                 // transient, this step, CP-121 174     2
    tokens_used: u64,             //                              176     8
    spend_used: u64,              //                              184     8
    // line 3: cache position
    prefix: [u64; 4],             // cumulative hashes, CP-30     192    32
    adapter_version: u64,         //                              224     8
    kv_stamp: u64,                // backend KV clock, section 3.3 232     8
    kv_tokens: u32,               // tokens cached at last turn   240     4
    kv_lane: u8,                  //                              244     1
    reserved1: [u8; 3],           //                              245     3
    tool_started_ms: i64,         //                              248     8
    // lines 4 and 5: search lineage
    target: HypothesisId,         // Skeptic only                 256    16
    parents: [u32; 3],            // rows of the hypothesis table 272    12
    best_hypothesis: u32,         //                              284     4
    best_evidence: i32,           // Q16.16                       288     4
    hypotheses: u16,              // registered by this agent     292     2
    novelty_rejects: u16,         // consecutive                  294     2
    claims: [u32; 6],             // most recent                  296    24
    temperature_milli: u16,       //                              320     2
    top_p_milli: u16,             //                              322     2
    rng_stream: u32,              //                              324     4
    seed_entity: u32,             // interned name                328     4
    seed_measure: u32,            // interned name                332     4
    seed_family: u8,              // analysis family              336     1
    reserved2: [u8; 47],          //                              337    47
    // lines 6 and 7: newest message hashes, so a commit needs no read
    tail: [ContentHash; 4],       //                              384   128
}                                 //                      total   512

const _: () = assert!(size_of::<AgentSlot>() == 512 && align_of::<AgentSlot>() == 64);
```

1,000 agents take 512,000 bytes. The full arena of 1,024 slots takes 524,288 bytes.

**Interning.** Table and column names are stored once in a name table with a 512 KB cap, and slots hold `u32` indexes. If the cap is reached, further names are resolved through `VisibleSchema` when needed.

### 2.3 Cold state and hydration

| Tier | Contents | Where | Bound |
| :--- | :--- | :--- | :--- |
| Hot | `AgentSlot` | Arena | 512 B per agent |
| Warm | Compressed message blobs of agents likely to run soon | LRU by bytes | 2 MiB in total |
| Cold | `blobs`, `agent_messages`, `agents` | `state.db` | Disk |

```text
hydrate(agent):                               runs in a prompt-builder permit (8 in total), steps 1 to 4 also ahead of it (CP-36a)
  1  hashes  = SELECT blob_hash FROM agent_messages WHERE agent_id = ? ORDER BY position
  2  require rolling_hash(hashes) == slot.transcript_head      else StoreError, quarantine agent
  3  for each hash: warm cache, else SELECT body FROM blobs
  4  decompress into one buffer of exactly Σ raw_bytes, then serialize the request
  5  send the body; the drop of the last copy posts TurnStarted  permit is released here
```

`TurnStarted` comes when the last copy of the prompt is dropped: the request, the copy that a hybrid route keeps for its fallback, or the body on its way to the server. They share `CompletionRequest::guard`, whose end posts the event. A backend drops the body once it is written and the 1 s for a retry, counted from the first try, are over (ARC-20), so this does not wait for the first token, even if a server holds its headers back until then. With a slow prefill, 8 permits would otherwise be 8 calls in flight, however many lanes there are. The exception is a hybrid route: while the frontier model has not answered, the copy for the fallback is in memory and counts, so at most 8 such calls wait at a time. If the turn ends first, the task waits up to 1 s for the last copy, and then `TurnEnded` gives the permit back: a transport that still has the body when the turn is cancelled still has the permit. How long the output took is a field of `TurnEnded`, and the rest of the turn counts as prefill.

| Rule | Requirement |
| :--- | :--- |
| CP-04 | Message text exists in memory only inside a prompt builder, a completion buffer, a commit batch, or compressed in the warm cache |
| CP-05 | The transcript is append-only between rungs. Rewriting an earlier message would invalidate the KV prefix. Old tool results are replaced by their typed summary only at a rung promotion, when the cache is usually cold already |
| CP-06 | If the next prompt would exceed `AgentLimits::context_tokens` and no rung is due, the agent ends as `BudgetExhausted` |

**Memory account, 1,000 agents, everything at its bound at the same time** (MB = 10^6 bytes, [derived] unless marked):

| Component | Bound | 128 lanes | 16 lanes |
| :--- | :--- | :--- | :--- |
| Code, runtime, open stores | **[measured, 02]**, without DataFusion, `tonic`, HiGHS and `monty` | 7.200 | 7.200 |
| Agent arena | 1,024 × 512 B | 0.524 | 0.524 |
| Agent ID index | 1,024 × 24 B | 0.025 | 0.025 |
| Hypothesis table | 24,576 × 64 B. 1,000 agents × 24 turns cannot make more explicit claims | 1.573 | 1.573 |
| Novelty index | 32,768 × 24 B exact, 24,576 × 16 B near-duplicate | 1.180 | 1.180 |
| Archive | 10,000 cells × 96 B | 0.960 | 0.960 |
| Name table | Cap | 0.512 | 0.512 |
| Blackboard | 256 × 512 B | 0.131 | 0.131 |
| Shared prompt prefixes | 16 islands × 26 KB | 0.416 | 0.416 |
| Ingress and pool queues | 1,312 × 128 B | 0.168 | 0.168 |
| Commit batches | 2 × 64 × 8 KiB | 1.049 | 1.049 |
| Warm transcript cache | 2 MiB of live allocations: the texts, and the most that the nodes of its two trees can take. Room is made before an entry comes in | 2.097 | 2.097 |
| Completion text and HTTP | (lanes + 4 answers that are read after their lane has a new call) × 32 KiB | 4.325 | 0.655 |
| Redaction hold-back | lanes × 64 KiB, only under hostile output in every lane | 8.389 | 1.049 |
| Prompt builders | (8 + 2 whose turn is not granted yet) × 2 × 128 KiB | 2.621 | 2.621 |
| SQLite page caches | 3 × 2 MiB + 3 × 512 KiB | 7.864 | 7.864 |
| Event ring | 1,024 entries | 0.300 | 0.300 |
| Observer snapshots | 4 × 40 KB | 0.160 | 0.160 |
| TUI buffers | As in `02` | 1.000 | 1.000 |
| **Total** | | **40.49** | **29.48** |
| **Left under 50 MB** | | **9.51** | **20.52** |

- **What this proves.** Every collection is allocated at its bound or refuses to grow, so the accounted total cannot exceed 40.49 MB.
- **What it does not prove.** Two parts are not arithmetic: the baseline of the real binary with all libraries linked, and allocator fragmentation. They must fit in the remainder. Phase 3B measured the first on R-MAC: 18.27 MB with 0 agents, not 7.2 (`07`, section 7.4). The accounted total is then 51.6 MB at 128 lanes and 40.6 MB at 16, a little too high because the arena is counted twice. The measured peak under load was 30.03 MB. Only `SYS-1` settles NFR-001.
- **Implicit hypotheses** (MT-04) can be far more numerous than claims. They are counted in SQLite and never held in memory.
- **Counted queries are bounded.** The table that remembers which queries have entered `M` holds 32,768 of them. It answers `New`, `Duplicate` or `CapacityExceeded`, and the reducer asks it before an agent sees anything. An answer whose groups cannot be counted is not shown: the step ends with class `Budget` (`swarm.hypothesis_capacity`), and the agent stops as at any other limit. So `M` never misses a hypothesis that somebody has seen.

### 2.4 Agent state machine

| State | Meaning | In which list | Durable `AgentPhase` |
| :--- | :--- | :--- | :--- |
| `Parked` | Live, no turn granted by the search policy | Island park list | `ready` |
| `Ready` | Waiting for a lane | One scheduler flow | `ready` |
| `Leased` | Lane granted. Intent being committed, prompt being built | Lane table | `awaiting_model` |
| `Generating` | Request accepted by the backend | Lane table | `awaiting_model` |
| `AwaitSql` | Query queued or running | SQL pool | `awaiting_tool` |
| `AwaitTransform` | Transform queued or running | Sandbox pool | `awaiting_tool` |
| `AwaitVerify` | Registration, test or battery | Verifier pool | `awaiting_verifier` |
| `Backoff` | Transient failure. A timer is armed | Timer wheel | Phase it came from |
| `AtRung` | Used its rung budget. Waits for the next epoch close | Rung list | `ready` |
| `Held` | Stopped by the governor or the operator | Hold list | `ready` |
| `Finished` | Answered or abstained | None | `finished` |
| `Pruned` | Ended by the search policy | None | `cancelled`, with a stop reason |
| `BudgetExhausted` | Turn, tool, context or run budget reached | None | `budget_exhausted` |
| `Quarantined` | Killed the process or its worker 3 times | None | `quarantined` |
| `Failed` | Permanent error | None | `failed` |
| `Cancelled` | Ended by operator, phase change or shutdown | None | `cancelled` |

**Legal transitions.** A trigger that has no row for the current state is illegal.

| # | From | Trigger | Guard | To | Effects released after commit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| T-01 | free slot | `Admit` | Phase `Scout` or `Challenge`, no freeze, free slot | `Parked` | Insert agent row |
| T-02 | `Parked` | `Allot` | Island not muted | `Ready` | Bind parents (section 4.2), enqueue |
| T-03 | `Ready` | `Grant` | Free lane, free builder permit, breaker not open, budget reserved | `Leased` | Intent row, unless this step is open already (CP-121). Then `SendRequest` |
| T-04 | `Leased` | `TurnStarted` | `turn` matches | `Generating` | None |
| T-05 | `Generating` | `TurnEnded(Query)` | Tool calls left | `AwaitSql` | `RunQuery`; lane freed or lingering, unless `CallEnded` has freed it (CP-37) |
| T-06 | `Generating` | `TurnEnded(Transform)` | Tool calls left | `AwaitTransform` | `RunTransform` |
| T-07 | `Generating` | `TurnEnded(Claim)` | Novelty gate passes | `AwaitSql` | Register, then measurement query |
| T-08 | `Generating` | `TurnEnded(Claim)` | Novelty gate rejects | `Ready` or `AtRung` | Fixed tool message |
| T-09 | `Generating` | `TurnEnded(Check)` | Skeptic only | `AwaitVerify` | Battery with the proposed check |
| T-10 | `Generating` | `TurnEnded(Invalid)` | Router repairs exhausted (FR-034), or the action names a table or column that is not visible | `Ready` or `AtRung` | Fixed error message, with the `SqlRejection` code if there is one. A withheld column and one that does not exist have the same code (SQL-35). The report counts refused turns by code |
| T-11 | `Generating` | `TurnEnded(Answer)` | | `Finished` | None |
| T-12 | `AwaitSql` | `ToolEnded(ok)` | Claim pipeline has a transform | `AwaitTransform` | `RunTransform` |
| T-13 | `AwaitSql`, `AwaitTransform` | `ToolEnded(ok)` | Claim pipeline, sample complete | `AwaitVerify` | `RunTest` |
| T-14 | `Await*` | `ToolEnded(ok)` | Turn complete, turns left in rung | `Ready` | Enqueue, warm if section 3.3 allows |
| T-15 | `Await*` | `ToolEnded(ok)` | Turn complete, rung budget reached | `AtRung` | None |
| T-16 | `Await*` | `ToolEnded(ok)` | Turn complete, agent limit reached | `BudgetExhausted` | None |
| T-17 | `Await*` | `ToolEnded(error)` | Class `Permanent`, `Security` or `Cancelled`, or no tries left | As T-14 to T-16 | Error class as tool message. An open registration becomes `Abandoned` |
| T-18 | `Leased`, `Generating`, `Await*` | `*Ended(error)` | Class `Transient`, or a model deadline. Tries left (section 8.3) | `Backoff` | Arm timer |
| T-19 | `Leased`, `Generating` | `TurnEnded(error)` | Class `Permanent` or `Security`, or no tries left | `Failed` | None |
| T-20 | `Backoff` | `TimerFired` | Breaker not open, else re-arm | `Ready` for a model step, the same `Await*` for a tool | Resubmit |
| T-21 | `AtRung` | `Promote` | Section 5.4 | `Parked`, rung + 1 | Compact the transcript. T-02 of the same epoch close may allot it at once |
| T-22 | `AtRung` | `Prune` | Section 5.4 | `Pruned` | None |
| T-23 | `Parked`, `Ready`, `AtRung`, `Backoff` | `Hold` | | `Held` | Dequeue, disarm timer, drop warm blobs |
| T-24 | `Held` | `Release` | | `AtRung` if its rung budget is used, else `Parked` | None |
| T-25 | any live state without an effect in flight | `Stop(reason)` | | Terminal state for `reason` | None |
| T-26 | any live state with an effect in flight | `Stop(reason)` | | Unchanged, flag `STOPPING` set | `CancelEffect` |
| T-27 | any state with `STOPPING` | `*Ended` of that effect | `turn` matches | Terminal state for `reason` | Outcome committed |
| T-28 | `Leased`, `Generating`, `Await*` | `AttemptLimit` | Recovery found attempt 3 | `Quarantined` | None |
| T-29 | `Leased`, `Generating`, `Await*` | `Hold` | | Unchanged, flag `HOLDING` set | None. The effect finishes |
| T-30 | `Generating`, `Await*` with `HOLDING` | Turn complete, where T-08, T-10 or T-14 would give `Ready` | | `Held` | None |

When several rows match, the first of T-27, T-30 and then the lowest number applies.

| Rule | Requirement |
| :--- | :--- |
| CP-07 | Every completion carries `(slot, generation, turn)`. If any part differs, the event is **stale**: it is logged, counted and changes nothing |
| CP-08 | If the key matches but no row applies, the event is **illegal**. The reducer returns `ReducerError::Illegal { state, trigger }`, changes nothing, writes a diagnostic event and stops the agent as `Failed`. If a turn of the agent is in flight and may be billed, the agent stops when that turn ends, with its cost. It never panics. The simulation harness treats one illegal event as a failed test |
| CP-09 | The table is one `const` array of `Option<SlotState>` indexed by state and trigger. The test `cp_08_transition_table` walks every pair and compares it with this section |

**Membership invariants**, checked in debug builds and by the harness at every epoch close:

1. An agent in `Ready` is in exactly one flow. An agent in any other state is in none.
2. A lane is owned by at most one agent, which is `Leased` or `Generating`, or is lingering (section 3.3). A `Leased` agent has one lane, and a `Generating` one has none once `CallEnded` has freed it.
3. An agent in `Await*` has exactly one effect outstanding.
4. A terminal agent has no reservation, timer, lane or effect.

### 2.5 Single-writer reducer

```rust
/// Pure. No I/O, clock, RNG source, lock, float or `HashMap`. Same state and event, same result.
pub(crate) fn apply_event(
    state: &mut SwarmState,
    event: &Stamped<ControlEvent>,   // lsn and `at` are part of the input
    effects: &mut EffectBuffer,      // tagged with the event's lsn
) -> Result<(), ReducerError>;

pub(crate) enum ControlEvent {
    RunOpened { seed: u64, config_hash: ContentHash, islands: u8 },
    Admitted { slot: u32, agent: AgentId, archetype: Archetype, island: u8, stream: u32 },
    Granted { key: TurnKey, lane: LaneId, step: StepId, visible_epoch: u32 },
    TurnStarted { key: TurnKey },
    CallEnded { key: TurnKey, usage: Usage, decode_ms: u32 }, // the lane is free, CP-37
    TurnEnded { key: TurnKey, outcome: Box<TurnOutcome> },   // hashes and usage, no text
    ToolEnded { key: TurnKey, outcome: Box<ToolOutcome> },
    TimerFired { timer: TimerKey },
    Backend { backend: u8, change: BackendChange },          // lanes, breaker, restart
    Host { sample: HostSample },
    Operator { id: u64, command: Box<ControlCommand> },
    Stop { scope: StopScope, reason: StopReason },
    EpochClosed { epoch: u32, trigger: CloseTrigger },
    PhaseAdvanced { to: RunPhase },
    /// `attempts`: what the tries of each open model step can have cost (ARC-41b). Left out if empty.
    Recovered { run_epoch: u64, attempts: Vec<(StepId, u64)> },
}
```

`TurnKey` is `(slot: u32, generation: u32, turn: u32)`. An event is at most 128 bytes, with larger outcomes boxed.

**The loop**

```text
coordinator:
  loop:
    wait for: ingress message | timer | batch-durable notice
    drain ingress with try_recv, at most 64 events
    for each event:
        lsn += 1; stamp `at` from Clock; apply_event(state, event, effects); fill.push(event, rows)
    run the grant loop (section 3.6); each grant is itself an event
    if writer idle and commit_due(fill):  swap buffers, hand `fill` to the writer
    on batch-durable(d): release every effect with tag <= d; publish snapshot and events up to d

commit_due(fill) = fill has a gating event  or  fill is full (64 events or 512 KiB)  or  oldest event >= 50 ms old
```

An event is **gating** when an effect waits for it: grants, registrations, outcomes that unlock the next action, phase changes and commands. Host samples, warm-expiry timers and counters are not.

| Rule | Requirement |
| :--- | :--- |
| CP-10 | `SwarmState` has one owner, the coordinator task. It is not behind a lock and no other task holds a reference |
| CP-11 | **Log before effect.** No request, query, transform, test, snapshot or broadcast leaves the coordinator until the batch with its event is durable. The state in memory may be up to two batches ahead of the disk, and nobody outside can see that part. A prompt may be put together while its grant is written. It stays in this process: the commit notice lets it go, and if the grant never becomes durable it is dropped unseen. What it needs can be in the same batch as the grant, so an attempt that began before the notice and failed is made once more after it. Its messages may be there even before the grant (CP-36a) |
| CP-12 | With an idle writer, a gating event is committed at once. Under load, events that arrive during a commit form the next batch, so batching needs no delay |
| CP-13 | The coordinator drives the commit itself, without a task of its own, and a stop waits for its end. A failed commit is fatal for the process. It stops, exits with 1, and the next start recovers from disk. The state in memory is never rolled back |
| CP-14 | The writer sets `wal_autocheckpoint = 0`. Otherwise an unlucky commit pays for the checkpoint and its `fsync`, about 5 ms in `02` A-2. A separate connection runs a `PASSIVE` checkpoint after each epoch close, and `TRUNCATE` when the WAL exceeds 64 MiB and the writer is idle. It reads the answer `(busy, log, checkpointed)`: after 3 epoch closes in a row that a reader has blocked, it logs a warning with the size of the WAL and closes the idle readers |
| CP-15 | Phase changes, freezes, certifications, epoch closes and grants with a price above zero are barrier commits (ARC-31). So is the entry of each request that may be billed, which a router writes through `AttemptLedger` before it sends it (ARC-41b) |
| CP-16 | The coordinator never awaits a channel send. It submits only against a credit it already holds (section 7.2) |

**Load.** 128 lanes with 6 s turns give 21 turns/s. At about 9 events per turn that is 190 events/s [derived], so the coordinator is idle most of the time. NFR-011 depends on commit latency, not on the reducer.

**What the log stores.** Table `control_log` (section 12.4) has one row per event: `lsn`, `at_ms`, `epoch`, kind, compact JSON body and a hash chain. Bodies contain hashes and numbers. Text goes to `blobs` in the same transaction. A full run of 1,000 agents writes about 77,000 rows, roughly 25 MB [derived, 330 B per row]. The tables of `03` (`agents`, `steps`, `hypotheses`, `archive_cells`, `run_events`) are written in the same transaction and stay the contract for other crates.

### 2.6 Epochs: steering without a barrier

Two runs of the same agents finish turns in different orders. If a late agent sees an archive that a fast one just changed, results depend on timing. ARC-42 solves this with a barrier, which leaves lanes idle. This design removes the barrier and records membership instead.

```text
turn dispatched while epoch e is open       visible_epoch = e - 1     everything it reads is from closed epochs
turn finishes while epoch e' is open        applied_epoch = e'        e' >= e; written to the row of its model step
epoch closes                                fold its turns, sorted by StepId, into the search state
```

Epochs count from 1. Epoch 0 stands for the empty search state before the first close. A turn can write several rows to `steps` (model, query, transform, verify). The `StepId` of a turn is that of its model step.

An agent keeps running while epochs close around it.

**Closing rule.** Epoch `e` closes at the first event where one of these holds:

```text
applied(e) >= max(32, 4 * lanes)
60 s since the last close and applied(e) >= 1
no agent is Ready, Leased, Generating, Await* or Backoff
phase change, operator command that needs a boundary, or emergency (section 7.3)
```

With 8 lanes and 6 s turns, an epoch lasts about 24 s.

**Closing fold.** `close_epoch` runs inside the reducer. `A` is the list of turns applied in this epoch, sorted by `StepId`.

```text
 1  claims        add rows to the hypothesis table. For equal hypotheses the smallest StepId is the author
 2  verdicts      apply battery and Skeptic results; vacate cells of refuted elites
 3  archive       offer candidates (section 4.2)
 4  rewards       update island and route statistics (sections 5.1, 5.3)
 5  rungs         promote and prune (section 5.4)
 6  blackboard    insert, rank, evict (section 4.4)
 7  novelty       add this epoch's fingerprints to the index
 8  migration     if due (section 4.5)
 9  challenge     create Skeptics for new elites that passed the battery (section 5.5)
10  allotment     choose agents that move from Parked to Ready (section 5.2)
11  record        state_hash, search_hash, row in `epochs`
```

| Rule | Requirement |
| :--- | :--- |
| CP-17 | **Steering happens only in `close_epoch`.** Nothing a prompt contains, and no promotion, allotment, route or parent, may depend on a turn that is not in a closed epoch |
| CP-18 | **Timing decisions are free** (lane order, warm priority, coalescing, backend load), because they cannot change content |
| CP-19 | **Stopping an agent early is allowed at any time and is recorded** as `(agent, last turn, reason)`. A replay stops the agent at the same turn, as ARC-45 already requires for budget stops |
| CP-19a | Three inputs of the closing fold come from the machine and not from turns: `active_target` (section 3.1), the set of usable routes (8.3) and the set of held islands (7.3). They are sampled once, when the epoch closes, and stored with it. A replay reads them instead of computing them |

**Two kinds of replay**

| | R1: log replay | R2: transcript replay (FR-096) |
| :--- | :--- | :--- |
| Input | Seed and `control_log` | Seed, data and `transcripts.jsonl` |
| Runs again | Only the reducer | Queries, transforms, tests, verifier, gate |
| Must be equal | `state_hash` at every epoch, bit for bit | `search_hash` at every epoch, findings, M, `freeze_hash`, certificates |
| Used for | Crash recovery, debugging, INV-10 | User-facing reproduction, NFR-029 |

`state_hash` covers the whole `SwarmState`. `search_hash` covers only what steering produces: hypothesis statuses, archive, bandit statistics, rungs, blackboard and novelty index. It contains no time, lane or backend load.

For R2, `transcripts.jsonl` needs four record kinds. Records are in epoch order, then by `StepId`:

```json
{"record":"header","schema_version":1,"run_id":"…","seed":7,"nonce_key":"…"}
{"record":"step","step_id":"…","agent_id":"…","turn":3,"visible_epoch":11,"applied_epoch":12,"output":"…","tool_deadline":false,"usage":{"prompt_tokens":5120,"cached_prompt_tokens":4608,"completion_tokens":201},"spend":1840}
{"record":"stop","agent_id":"…","last_turn":7,"reason":"rung_pruned"}
{"record":"epoch","epoch":12,"turns":32,"active_target":64,"routes":1,"held":0,"search_hash":"…"}
```

`spend` is what the step cost in micro-dollars, and is left out when it is 0. A replay charges it to its budget, because a reported cost cannot be derived from the tokens. Operator commands that steer are written as a fifth kind, `command`, with their epoch. The replay runs each epoch's steps, closes the epoch, and compares `search_hash`. The first difference names the epoch and the smallest differing `StepId`.

| Rule | Requirement |
| :--- | :--- |
| CP-20 | `input_hash` covers the rendered messages, sampling parameters, model ID and adapter hash |
| CP-20a | Whether a query or transform met its deadline depends on load, and the agent is told about it. The outcome is therefore recorded as `tool_deadline`, and a replay repeats the recorded one |
| CP-21 | The random marker of INJ-01 is `of_parts("localrsi.nonce.v1", [nonce_key, agent_id, turn])`, first 16 bytes. It cannot use `StepId`, because `StepId` contains the hash of the prompt that holds the marker. `nonce_key` is 32 random bytes per run. A fresh random marker would change `StepId` on replay, and one derived from the seed alone could be predicted |
| CP-22 | The reducer uses integers and fixed point only. Values from the verifier are converted once, on entry: `log10_p` to thousandths, effects to Q16.16. `ln`, `exp` and `pow` can differ in the last bit between platforms, so `fx.rs` provides `log2_q16` by repeated squaring, `ln = log2 * 45426 >> 16`, and square roots through `u64::isqrt` |
| CP-23 | Random choices use `ChaCha8Rng` keyed by `(seed, purpose, epoch, island or agent)`. No generator is shared between purposes, so adding a draw in one place does not shift another |

---

## 3. Lanes, cache and fair scheduling

### 3.1 Lanes

```text
L_local = min(TierPlan::slots, knee, 16)          knee: last lane count that still added 5% throughput (FR-006)
L_lan   = Σ free slots of ready worker Macs
L       = min(L_local + L_lan, 128)
```

`knee` may lift the 16 when measured. After every turn the coordinator reads `InferenceBackend::slots()`, which falls after an out-of-memory response (FR-035), and shrinks at once. It grows back by one lane per closed epoch without an error.

**Active set.** Letting all 1,000 agents take turns would evict every cache between two turns of the same agent. The policy keeps only a small set outside `Parked`:

```text
active_target = clamp( C_hat / mean(kv_tokens of active agents),  2 * L,  8 * L )       C_hat: section 3.3
```

At least `2L` keeps every lane busy while agents wait for tools. An agent that is allotted runs to its next rung before another takes its place.

### 3.2 Turn cost

Costs are in **decode-token equivalents** (DTE), so that prompt and output work can be added.

```text
cost(turn) = uncached_prompt_tokens / rho + max_tokens
rho        = prompt tokens/s divided by decode tokens/s of one lane, moving average per backend, clamped to [4, 64]
```

Example with `rho = 20` and 384 output tokens: a cold turn with 8,000 prompt tokens costs 784 DTE, and a warm one with 600 new tokens costs 414.

### 3.3 Warm continuation

**Question.** When an agent returns from a tool, is its prefix still cached, and for how long?

Most local servers give no pin and no eviction notice. What evicts a prefix is mainly the amount of newer KV data, not elapsed time. So residency is estimated on a **KV clock** that counts tokens written, and is converted to milliseconds only to set a timer.

Per backend:

```text
kv_clock   total tokens written: Σ (prompt - cached_prompt + completion)
C_hat      estimated tokens of newer data a prefix survives
rate       tokens written per ms, moving average
wall_ttl   hard limit in ms: 30,000 by default, lower if the backend documents or shows less
```

On completion of a turn of agent `a`, with `h = cached_prompt / min(kv_tokens(a), prompt)` and `d = kv_clock at dispatch - kv_stamp(a)`:

```text
if h >= 3/4 and 5d/4 > C_hat:   C_hat += (min(5d/4, C_max) - C_hat) / 4          survived longer than expected
if h <  1/4 and d < C_hat:      C_hat -= (C_hat - d) / 2                          evicted earlier than expected
C_hat = max(C_hat, C_min)
kv_stamp(a) = kv_clock after this turn;  kv_tokens(a) = prompt + completion
```

`C_hat` falls twice as fast as it rises, so errors lean toward "not cached". Start: `C_hat = lanes * context_tokens / 2`, `C_min = context_tokens`, `C_max = 8 * start`. A backend whose `prefix_cache` capability is false never uses the warm class.

**When a tool finishes:**

```text
age   = kv_clock - kv_stamp(a)
ttl   = min( (7 * C_hat / 8 - age) / rate,  wall_ttl - (now - end of last turn) )      ms
saved = min(kv_tokens(a), next prompt tokens)

if ttl > 0 and saved >= 512:   class = P0-Warm;  arm timer WarmExpired at now + ttl
else:                          class = base class of the agent
```

A tool that returns within 200 ms almost always passes. A slow one is judged by what the other lanes wrote meanwhile, not by a fixed cutoff.

**Lingering.** On servers that keep the cache in the lane itself, giving the lane away destroys it at once. A lane may therefore wait briefly for its agent:

```text
benefit = P_evict * saved / prefill_rate                 P_evict: observed miss rate of non-lingering returns
expected = moving average of tool latency for (tool kind, memo hit or not)
linger if  expected <= 200 ms  and  expected < benefit
deadline = now + min(200 ms, 2 * expected)
```

Example: 8,000 cached tokens at 1,500 prompt tokens/s **[assumed]** cost 5.3 s to rebuild. Waiting 100 ms for a query is worth it if the eviction chance is above 2%.

| Rule | Requirement |
| :--- | :--- |
| CP-24 | A stale warm mark costs only priority. When `WarmExpired` fires, the agent moves to its base flow, placed by `ready_lsn`, so it loses no seniority |
| CP-25 | A lingering lane is released by the earliest of: its agent becomes ready, its deadline, a stop of the agent, or no other lane being free while a Skeptic waits. The timer event carries `(lane, turn)`, so a late timer cannot release a lane that has moved on |
| CP-26 | If fewer than half of the last 64 warm turns had `h >= 3/4`, warm priority and lingering are off for the next 256 turns, then tried again |
| CP-27 | A restart of the backend or a change of adapter sets `kv_stamp = 0` for all its agents. Nothing is warm after recovery |

### 3.4 Prefix and adapter affinity

**Prompt layout.** The order is chosen so that the most widely shared text comes first and no shared part ever changes:

| Level | Content | Shared by | Tokens |
| :--- | :--- | :--- | :--- |
| 1 | Backend, adapter, system prompt, action grammar | All agents on that adapter | up to 900 |
| 2 | Schema pack of the island (FR-014) | All agents on the island | up to 6,000 |
| 3 | Archetype instructions | Same archetype on the island | up to 400 |
| 4 | Messages, append-only, including blackboard messages | One agent | rest |

| Rule | Requirement |
| :--- | :--- |
| CP-30 | `prefix[k]` is the first 8 bytes of `of_parts("localrsi.prefix.v1", [prefix[k-1], bytes of level k])`. Level 1 includes the adapter hash, so different adapters never match |
| CP-31 | Blackboard cards are appended as a message at the end. Placed higher, one new card would invalidate the cache of every agent on the island |
| CP-32 | Inside a flow, the scheduler looks at the first 16 entries and takes the one with the most tokens expected in cache, based on the last 64 prefixes sent to that backend. Ties go to the smaller `ready_lsn`. An entry that has been passed over 8 times is taken next |
| CP-33 | If switching adapters costs time on a backend, lanes stay on the current adapter while it has work, for at most `8 * L` turns or 30 s. On a backend that serves several adapters at once the rule is off |

### 3.5 Classes and flows

| Class | Weight | Who |
| :--- | :--- | :--- |
| `P0-Warm` | 8 | Agents with a live warm mark, any role |
| `P0-Skeptic` | 6 | Skeptics |
| `P1-HighUcb` | 4 | Agents at rung 1 or 2, and agents on the two islands with the highest index |
| `P2-Scout` | 2 | Rung 0 with a parent |
| `P3-Breadth` | 1 | Rung 0 without a parent |

A **flow** is a `(class, island)` pair: 5 × 16 = 80 at most. Each is an intrusive list through the arena, so queues need no memory of their own.

### 3.6 Deficit round-robin

```text
Q_f = 1024 * weight(class) * m_i           m_i = I * s_i, the island's share from section 5.1, m_i in [0.25, I]

grant():
  while a lane is free, a builder permit is free, and some flow is backlogged:
      f = next backlogged flow in ring order that has not finished this round
      on first visit in a round:  deficit[f] += Q_f
      t = choose(f)                                             CP-32
      if cost(t) <= deficit[f]:  deficit[f] -= cost(t); issue Granted(t)
      else:                      mark f finished for this round
      if f is empty:             deficit[f] = 0
```

| Rule | Requirement |
| :--- | :--- |
| CP-34 | Skeptics hold at most `ceil(L / 2)` lanes while Scouts wait. With `L = 1`, the two alternate by deficit alone |
| CP-35 | Aging: after 120 s in `P3` an entry moves to `P2`, and after 120 s more to `P1`. It is inserted by `ready_lsn` and never moves to `P0` |
| CP-36 | After a turn, the difference between estimated and real cost is added to the flow's deficit, limited to `[-C_max, C_max]` |
| CP-36a | While no turn can be granted, the messages of the next two prompts are made ahead of time. `grant()` is run on a copy of the ring as if every lane was free, which names the two agents. Their transcripts have to be durable. A turn takes such messages only if agent, role, island, transcript hash and compaction point are its own, and these decide every word (CP-20). The guess never changes a grant and is not in the log. In the simulator 93% of the grants are foreseen. A wrong guess costs the work, and messages that failed ahead of time are made again. From level Hard on nothing is made ahead |

**Claim: no ready turn waits forever.** Let `C_max` be the largest turn cost and `R > 0` the total service rate in DTE/s.

1. Every turn ends within its deadline, so lanes are always freed.
2. In each round every backlogged flow receives `Q_f >= 1024 * 1 * 0.25 = 256`. After `n = ceil(cost / Q_f)` rounds its head can be served.
3. In `n` rounds another flow `g` receives at most `n * Q_g + 2 C_max` of service. The second term covers a carried deficit and CP-36.
4. So the head of flow `f` waits at most `W = ( Σ_{g≠f} (n * Q_g + 2 C_max) ) / R`, which is finite.
5. By CP-32 an entry at position `p` is overtaken at most 8 times, so it is served after at most `p + 8` other entries of its flow.
6. Aging only moves entries to flows with larger `Q_f`, in order of seniority, so it never lengthens the wait. ∎

In practice the active set gives a shorter bound. With `L = 8` there are at most 64 active agents. At 800 DTE per turn and 240 DTE/s, all of them are served within 213 s [derived]. Agents in `Parked` are covered by section 5.2.

The claim does not hold while the run is paused or every breaker is open, because then `R = 0`. Those states have their own exits (sections 8.3, 10).

### 3.7 Cancellation

The token tree is `run → phase → island → agent → effect` (ARC-13).

| Trigger | Scope | Reason recorded |
| :--- | :--- | :--- |
| Rung decision | Agent, never in flight because it is `AtRung` | `rung_pruned` |
| Parent hypothesis refuted by the battery | Descendants at rung 0 whose only parent it was | `invalidated` |
| Run budget or wall clock | All Scouts | `run_budget` |
| Effect deadline | One effect | None. The agent continues with an error message |
| Mute, early freeze, drain | Island or run | `operator` |
| Emergency memory level | Cold islands, held and not stopped | None |

**Protocol**

```text
Ready, Parked, AtRung, Backoff      leave the list; terminal at once
Leased, request not sent            drop the effect; outcome Cancelled with zero usage; reservation released
Leased or Generating, sent          drop the CompletionStream (this frees the backend lane by contract)
                                    executor posts TurnEnded(Cancelled, usage so far)
AwaitSql                            leave the flight (section 7.1); others keep it alive
AwaitTransform                      kill the worker process; it is replaced
AwaitVerify                         cannot be interrupted (ARC-12); the result is discarded on arrival
```

| Rule | Requirement |
| :--- | :--- |
| CP-37 | A lane is freed when its call has ended, never by the request to cancel. On a route whose cache is not tied to a lane, the executor posts `CallEnded` as soon as the answer is complete, and reads the answer (JSON, SQL, fingerprint) while the lane has its next call (NFR-011). At most 4 answers are read like that at a time, and a turn that finds no place gives its lane back with `TurnEnded`, as a turn that breaks off and every turn on a route with `lane_cache` does: there the answer decides whether the lane lingers (section 3.3). A `CallEnded` for a turn without a lane is stale. Each dispatched turn produces exactly one `TurnEnded`. If none arrives within 2 s of a cancel, a reaper posts it, marks the lane suspect and calls `health()` before the lane is used again. The event of the reaper (`Reaped`) has what the tries of the turn can have cost beyond its reservation, read from `step_attempts`, and the end of the step charges it (ARC-41b). If the executor reports later, its event is stale (CP-07) |
| CP-38 | Usage of an aborted call is what the stream reported. If nothing was reported, a priced call is charged its full reservation, and a local call the prompt estimate plus one token per 3 streamed bytes |
| CP-39 | A registration that was committed stays counted, whatever happens to its agent |

---

## 4. Coordination and anti-collapse

Four independent mechanisms keep 1,000 agents from doing the same work. Each acts at a different point:

| Point | Mechanism | Stops |
| :--- | :--- | :--- |
| Before the first model call | Stratified seeding (4.1) | Equal starting points |
| After the model proposed something, before data is touched | Novelty gate (4.3) | Known hypotheses |
| When choosing parents | Archive with one elite per behavior (4.2) | One good idea taking over |
| Between islands | Bounded migration with an entropy guard (4.5) | All islands converging |

### 4.1 Islands and archetypes

**Partitioning.** Input is `OntologyGraph`. The result is a pure function of the graph and the island count `I` (default 8, at most 16, and at most one island per 8 trajectories).

```text
weight(table) = 1 + number of measures in the table
hub(table)    = degree(table) > max(8, 2 * isqrt(tables))            for example a calendar or a customer table

1  clusters = one per non-hub table;  cap = ceil(5 * Σ weight / (4 * I))
2  edges without a hub, sorted by (confidence desc, from, to):
       join the two clusters if their weights add up to at most cap            union-find
3  sort clusters by (weight desc, smallest TableRef)
4  give each cluster to the island with the least weight, ties to the smaller index
5  while an island is empty: split the measures of the heaviest island in two halves, by (table, column).
       With one measure left, split its analysis families instead. With one family left, share it
6  a hub joins every island that has a relation to it, and is home on the lightest of them
```

Each table is home on at least one island, which is the FR-042 condition. An island's **neighborhood** is its home tables, its hubs, and tables one relation away. The latter are shown without measures, for joins only. The cost is `O(E log E)`, below 1 ms for 300 tables [target].

**Archetypes**

| Archetype | Looks for | Actions | Usual tests |
| :--- | :--- | :--- | :--- |
| `HypothesisScout` | Differences between groups, trends | Query, claim, answer | Welch, two-proportion, chi-square, OLS slope |
| `FeatureEngineer` | Derived columns that carry signal | Also transform, to look at data. A claim takes none (`05` section 6.0) | Paired skill, Spearman, Pearson |
| `AnomalyHunter` | Breaks and unusual segments in time | Query, claim, answer | Mann-Whitney, permutation |
| `CausalProber` | Associations that survive controls | Query, claim, answer | Welch or OLS within strata |
| `Skeptic` | Reasons a claim is wrong | Query, propose check, verdict | None. It proposes a `CheckSpec` |

Scouts of an island follow one of four mixes, chosen by `island mod 4`. Counts are rounded by largest remainder.

| Mix | Hypothesis | Feature | Anomaly | Causal |
| :--- | :--- | :--- | :--- | :--- |
| 0, balanced | 40% | 20% | 20% | 20% |
| 1, broad | 55% | 15% | 20% | 10% |
| 2, features | 25% | 45% | 15% | 15% |
| 3, robust | 25% | 15% | 20% | 40% |
| **Mean** | **36%** | **24%** | **19%** | **21%** |

**Diversification**

| Rule | Requirement |
| :--- | :--- |
| CP-40 | **Stratified seeding.** Every Scout starts from a focus `(entity, measure, analysis family)`. The foci of an island are all combinations in its home tables, in one seeded permutation. Agent `k` takes entry `k`, and the list repeats only after all entries were used. No two agents get the same focus while an unused one is left |
| CP-41 | A focus whose coarse key (section 4.3) already has 8 or more entries in the novelty index is skipped when an agent is first allotted. This saves the model call, not just the query |
| CP-42 | Temperature is `[0.6, 0.8, 1.0, 1.15][k mod 4]` for Scouts and 0.3 for Skeptics. `top_p` is 0.95. The values are part of `input_hash`. They are **[assumed]** starting points, to be tuned in `B2` |
| CP-43 | The archetype changes the instructions and the allowed actions. It is not a persona text only |

The five **analysis families** are group difference (Welch, Mann-Whitney, permutation), proportion (two-proportion, Fisher, chi-square), association (Spearman, Pearson), trend (OLS slope), and prediction (paired skill). Family is a function of `StatTest`.

### 4.2 Archive

**Descriptor.** The behavior space has four axes. `CellKey` stores a finer version of the first two, so the axes can always be computed from it.

| Axis | Values | From `CellKey` |
| :--- | :--- | :--- |
| Neighborhood | Cluster of step 2 above, at most 64 | `entity` |
| Analysis family | 5 | `method` |
| Effect band | 0 to 9 | `effect_band`, as defined in `03` |
| Complexity band | 0 to 3 | `complexity_band`, new |

```text
u = (tables - 1) + predicate atoms + grouping columns + 2 * subqueries + 2 * (1 if a transform is used)
complexity_band = 0 if u <= 2,  1 if u <= 4,  2 if u <= 7,  else 3
```

**Coverage** is the number of occupied cells on these four axes, per island and in total.

**Score.** Integer arithmetic in units of 2^-16. `L` is `-log10(p)` in thousandths, `b` the unrounded effect band in thousandths.

```text
sig      = clamp( (L - 1301) * 65536 / 4699, 0, 65536 )       0 at p = 0.05,  1 at p = 1e-6
eff      = min(b, 5000) * 65536 / 5000                        1 at a standardized effect of 1.0
evidence = (sig + eff) / 2 / 1024                             0..=64
score    = evidence * 1024  +  512 / (1 + u)
```

`ArchiveCell::score` is `score / 65536`, which is exact in `f64`. The parsimony term is at most half of one evidence step, so a simpler claim wins only between claims of equal evidence. Beyond p = 1e-6, more significance adds nothing. Otherwise large tables would fill the archive with tiny effects.

**Admission and replacement**

| Rule | Requirement |
| :--- | :--- |
| CP-44 | A hypothesis is offered only if its Discovery p-value is at most 0.05, its effect reaches `min_effect`, all five falsifiers return `Pass`, and its receipts have partition `Discovery` or `Fit` |
| CP-45 | The offer wins if the cell is empty, its score is higher, or the score is equal and its `HypothesisId` is smaller. This is the `offer_elite` statement of `03` |
| CP-46 | When an elite is refuted, its cell is vacated in the same epoch close, and the best remaining candidate with the same key takes it. It is found by a scan of the hypothesis table |
| CP-47 | At `archive_max_cells`, a new cell evicts the lowest-scoring cell of the island with the most cells, ties to the larger key. An offer below that score is dropped |

Selecting the best of thousands of Discovery results favors lucky ones. The archive therefore guides the search and certifies nothing. The Vault corrects for the luck.

**Parents and inspirations.** Drawn when a rung 0 agent is first allotted, with the generator `(seed, "parents", epoch, agent)`:

```text
no parent            in epochs 1 and 2, when the island has fewer than 8 cells, and else with probability 1/2
parent               cell c of the island with weight  (1 + evidence(c)) * 64 / (1 + children(c))
inspirations         2 cells: of 16 drawn from the island and its migrants, the two that differ
                     from the parent on the most axes. Ties: higher score, then smaller ID
operator             mutate 60%:  change one axis (another measure, family, or window)
                     cross  25%:  parent's measure with an inspiration's method or grouping
                     refine 15%:  narrower population or an added control
```

The prompt shows parents as typed summaries: rendered claim, effect, p-value, falsifier results. It never shows another agent's transcript.

### 4.3 Novelty gate

The gate runs when a model proposes a claim. It uses no model call, and it runs before any data is read.

```rust
/// From `localrsi-types`. Computed by `localrsi-sql-vault` while it seals the query.
pub struct QueryFingerprint {
    pub schema_version: u32,
    pub sealed_hash: ContentHash,
    pub memo_key: ContentHash,
    pub tables: Vec<TableRef>,          // sorted
    pub canonical_sql: Redacted<String>, // before the split predicate; aliases t1, c1, ...; no comments
    pub predicate_shape: u64,           // `column operator type`, sorted, without literals
    pub grouping: u64,                  // hash of the sorted grouping columns
    pub sketch: u64,                    // 64-bit SimHash
    pub complexity: u16,                // u without the transform term
}
```

**Keys**

| Key | Contents | Finds |
| :--- | :--- | :--- |
| Exact | `HypothesisId`, from the sealed hash, transform, shape, test and direction | The same test in different words |
| Coarse, 32 bits | Hash of tables, target measure, `predicate_shape`, `grouping`, analysis family | The same question with other literals |
| Sketch, 64 bits | SimHash over AST tokens: columns, operators, functions, and each literal rounded to 2 significant digits or its month | How close two such questions are |

All three come from the AST. No regular expression touches SQL. The literals use their own tokens, so `region = 'EU'` and `region = 'US'` differ.

**Decision**

```text
1  exact key in index                             Duplicate: return the stored Discovery result
2  binary search for the coarse key, scan at most 256 rows:
       hamming(sketch, row.sketch) <= 3           Near(row)
3  otherwise                                      New: register, then run

Near is let through when the row belongs to the agent itself or to its parents, and the agent's rung is >= 1
```

| Rule | Requirement |
| :--- | :--- |
| CP-48 | The index holds hypotheses of **closed** epochs only. Two equal claims in one epoch both pass. Their queries coalesce, M rises once (FR-044), and the smaller `StepId` becomes the author at the close. Which one won a race has no effect |
| CP-49 | A rejected `Near` claim is not registered, because no data was read for it. A `Duplicate` returns a result that is already counted. In both cases M stays correct |
| CP-50 | The agent receives a fixed message with the known claim and its status. After 3 rejections in a row it gets a new focus from CP-40. After 6 it stops with reason `novelty_stall` |
| CP-51 | A sketch or coarse-key collision can reject a new idea. The run receipt reports the number of near rejections, and an audit sample of 1 in 50 is let through anyway. If more than 10% of these audited claims reach the archive, the threshold drops from 3 to 1 for the rest of the run |

**Cost.** One hash probe, a 15-step binary search and at most 256 XOR and popcount operations: a few microseconds [derived], against a limit of 50 µs at p99 **[target]**, benchmark `novelty_gate`. The fingerprint adds a second walk over an AST that sealing has built already. Its budget is 20 µs **[target]**, inside NFR-006.

### 4.4 Blackboard

Agents share facts, never opinions. A card is made by code from a verifier or query receipt.

```rust
/// 512 bytes at most. Lives in `SwarmState`, mirrored to table `blackboard_cards`.
pub(crate) struct BlackboardCard {
    card_id: [u8; 16],          // of_parts("localrsi.card.v1", [canonical fact])
    fact: CardFact,
    receipt: ContentHash,       // Discovery receipt behind it
    island: u8,                 // where it was found first
    support: u8,                // distinct agents that confirmed it
    created: u32,               // epoch
    confirmed: u32,             // last epoch with support
}

pub(crate) enum CardFact {
    EtlOutage { table: NameId, check: CheckId, from: UnixMillis, until: UnixMillis, ratio_milli: i32 },
    Confounder { measure: NameId, stratum: NameId, reversed: bool },
    LeakyColumn { column: NameId, check: CheckId },
    DeadJoin { from: NameId, to: NameId, overlap_milli: u16 },
    NullArea { entity: NameId, measure: NameId, family: u8, tests: u16 },
    Verified { hypothesis: u32, effect_band: u8, direction: Direction },
}
```

| Fact | Made when | Weight |
| :--- | :--- | :--- |
| `EtlOutage` | FB-1 rejects a claim | 8 |
| `LeakyColumn` | FB-3 rejects a claim | 6 |
| `Confounder` | FB-2 rejects a claim | 6 |
| `DeadJoin` | A join returns under 1% of the smaller side, twice, from different agents | 4 |
| `NullArea` | 5 distinct hypotheses with one coarse area are `Unsupported` | 3 |
| `Verified` | An elite survived the battery and both Skeptics | 2 |

`Verified` has the lowest weight on purpose. Good news attracts everyone, and that is how herds form.

**Ranking and eviction**

```text
rank(card, agent) = weight * (1 + min(support, 7)) * match >> min((epoch - confirmed) / 8, 8)
match             = 4 same entity as the agent's focus,  2 same neighborhood,  1 otherwise
capacity          = 256 cards. Evict the lowest rank with match = 1, ties to the smaller card_id,
                    but never an island's last 8 cards
expiry            = 40 epochs without confirmation. EtlOutage does not expire: Discovery data is fixed
```

**In a prompt**

| Rule | Requirement |
| :--- | :--- |
| CP-52 | An agent receives at most 12 cards and 1,500 bytes over its whole life: up to 6 cards in its first turn, the rest at rung promotions. A card is sent to an agent once. At most 2 are `Verified` |
| CP-53 | 1,500 bytes are about 600 tokens at 2.5 bytes per token **[assumed]**. The backend's first `prompt_tokens` report is compared with the estimate. If the ratio is lower, the byte limit shrinks to keep 600 tokens |
| CP-54 | Cards are rendered from templates and placed in the INJ-01 data block, for example: `orders: row count fell to 12% of normal, 2024-03-03 to 2024-03-05`. The only text from the data source is identifiers of the visible schema |
| CP-55 | Skeptics receive no cards (section 6.2) |

**No Vault fact can enter.** Four barriers, each sufficient alone:

1. **Type.** `BlackboardCard::from_receipt` takes a `&DiscoveryWitness`. Only `Stage<Scout>` and `Stage<Challenge>` can lend one.
2. **Lifetime.** The blackboard is a field of `SwarmState`. `freeze(self)` consumes it before a Vault object exists.
3. **Value.** The constructor returns an error unless the receipt's partition is `Discovery` or `Fit`.
4. **Storage.** `blackboard_cards.partition` has a `CHECK` with the same two values.

The blackboard starts empty in every run. Earlier runs may have seen their Vault results, so none of their cards are read (FR-048).

### 4.5 Migration

**When.** At the first epoch close where at least `migration_interval * I` turns were applied since the last migration. With the default 64, 8 islands and 8,550 turns, there are 16 migrations [derived]. The first can happen only after every island holds a cell or 8 epochs have passed.

**Where.** A ring `i → (i + 1) mod I`, plus for each island one long link with probability 1/4, to a random island that is neither itself nor its successor. The generator is `(seed, "migration", ordinal)`. The ring keeps neighbors in contact and lets distant islands stay different. The long links bound how long a good idea needs to cross.

**How much.** `k = floor(cells(source) * rate)` elites, with a rate between 5% and 10%. An island with fewer than 10 cells sends none at 10%, and with fewer than 20 none at 5%.

**What.** The source's elites, ordered by: absent on the target by `(entity, measure family, method)` first, then score, then smaller ID. Each is offered to the target under `CellKey { island: target, .. }`. The source keeps its copy.

**Entropy guard.** At each epoch close, over the claims of the last 8 epochs, with `n_c` claims in coarse area `c` = (neighborhood, family) and `n` in total:

```text
H = - Σ (n_c / n) * log2(n_c / n)  /  log2(min(areas, n))          0 = everyone in one area,  1 = evenly spread
```

| Level | Condition | Rate | Long links | Also |
| :--- | :--- | :--- | :--- | :--- |
| Diverse | H ≥ 0.70 | 10% | 1/4 | |
| Narrowing | 0.50 ≤ H < 0.70 | 5% | None | |
| Collapsing | H < 0.50, until H ≥ 0.60 | 0 | None | New Scouts get no parent, `Verified` cards are withheld, Scout temperatures rise by 0.15 |

| Rule | Requirement |
| :--- | :--- |
| CP-56 | A migrated elite gives the target island no reward (section 5.1) and never counts as a new hypothesis |
| CP-57 | The guard starts at Diverse. With `n < 32` it keeps its last level. With fewer than 4 areas in the whole run it is off, because the measure means nothing there |

---

## 5. Allocating compute

Three decisions at three scales: which island gets the next agent, which model runs it, and whether an agent continues.

### 5.1 Island bandit

**Reward of one applied turn**, between 0 and 1:

```text
r = 0.6 * V + 0.4 * G
V = 1   the turn produced a hypothesis that is new and was admitted under CP-44
G = 1   it filled an empty cell on the four axes;   score gain / 64 evidence steps if it improved one
```

If a Skeptic later refutes the hypothesis, 0.6 is taken back in the epoch of the verdict.

**Discounted UCB1**, updated at each epoch close:

```text
γ   = 31/32                                    memory of 32 epochs, about 1,000 turns
N_i = γ * N_i + turns_i                        S_i = max(0, γ * S_i + Σ r - 0.6 * refuted_i)
N   = Σ N_i
U_i = S_i / N_i  +  sqrt( ln(N) / (2 * N_i) )            N_i = 0 gives +∞
```

The discount matters because islands run dry. An index without it would keep paying an island for finds of three hours ago. All values are Q32.32 (CP-22).

**From index to agents.** The epoch close has `P` places for rung 0 agents (section 5.2, line 3). They are filled one by one, and each choice lowers that island's own index, so one island cannot take them all:

```text
owed_i += ε_min * P                                       ε_min = 1 / (4 * I)
while places are left:
    i = island with owed_i >= 1 and the largest owed_i,  else argmax of S_i / N_i + sqrt( ln(N') / (2 * N'_i) )
    allot the next parked agent of i;   N'_i += turns of its next rung;   if it was owed: owed_i -= 1
share_i = ( 3 * share_i + ε_min + (1 - I * ε_min) * a_i / P ) / 4        a_i = places given to i;  P = 0: no change
```

`share_i` drives the lane scheduler (section 3.6). It never falls below `ε_min`, and the shares add up to 1.

| Rule | Requirement |
| :--- | :--- |
| CP-58 | Every island that is not muted and has parked agents receives at least `floor(ε_min * T) - 2` of any `T` consecutive rung 0 places. All owed places together are a quarter of the total, so they can always be served. With 8 islands an island gets at least one place in 32 on average |
| CP-59 | **Thompson sampling** is available as `control.bandit = "thompson"`. It draws from `Beta(1 + S_i, 1 + N_i - S_i)` with both parameters rounded to integers and capped at 128. The draw is the `a`-th smallest of `a + b - 1` uniform `u64` values, so it needs no floating point. The default stays UCB until `B2` shows a difference |

The reward weights and the constant 1/2 are **[assumed]**. `B2` has to show that the bandit beats equal shares. If it does not, equal shares are the simpler choice.

### 5.2 Allotment

Moves agents from `Parked` to `Ready`, only at an epoch close. `A = active_target - active agents`.

```text
1  Skeptics                         all, up to 2 * ceil(L / 2) active
2  promoted agents (rung >= 1)      by merit (section 5.4), then AgentId, up to 3/4 of what is left
3  rung 0 agents                    by the bandit, all remaining places
4  promoted agents again            if places are left
```

| Rule | Requirement |
| :--- | :--- |
| CP-60 | At least a quarter of the places after Skeptics goes to rung 0 while such agents exist, so depth cannot stop breadth |
| CP-61 | Within an island, parked rung 0 agents are taken in order of their ordinal |

**No parked agent waits forever.** Every allotted agent leaves the active set after at most 12 turns, because it reaches its rung, stops or ends. So places keep appearing. Skeptics cannot take them forever: only new candidates create Skeptics, and only Scouts create candidates. By CP-60, a quarter of the remaining places goes to rung 0, by CP-58 every island gets its part of them, and by CP-61 each place serves the next ordinal. Only a run budget can end the run earlier. The remaining agents then end as `Cancelled` with reason `run_budget`, and are listed in the receipt.

### 5.3 Route bandit

A **route** is a backend, a model and an adapter. There are at most 8. With one route this section does nothing.

| Context | Turns | Reward |
| :--- | :--- | :--- |
| `Breadth` | Rung 0 | `r` from section 5.1 |
| `Depth` | Rung 1 and 2 | `r` |
| `Falsify` | Skeptics | 1 if a proposed check is confirmed on a claim that had passed the battery, else 0 |

```text
index(route, context) = (S / N) * (c_min / c)  +  sqrt( ln(N_ctx) / (2 * N) ) * (c_min / c)
c = Σ (uncached prompt / ρ + completion) * price_or_lane_weight / turns
```

| Rule | Requirement |
| :--- | :--- |
| CP-62 | A route is chosen when an agent enters a rung and kept until the rung ends, because a change loses the prefix cache |
| CP-63 | The cost weight of a route is a constant from the `probe` receipt and is stored in the run header. Measured time is not used: a replay cannot reproduce it |
| CP-64 | With two or more models, at least one of a candidate's two Skeptics runs on a model different from the Scout's |
| CP-65 | Each allowed route keeps at least 5% of the choices in each context. A context can restrict its routes, for example to keep a 4B model out of `Falsify` |
| CP-66 | A route on another machine or a remote API is subject to `EgressClass` before the bandit sees it |

### 5.4 Successive halving

Most agents show early whether they lead anywhere. Each has to earn its next budget.

| Rung | Turns in it | Total | Continues |
| :--- | :--- | :--- | :--- |
| 0 | 4 | 4 | Best third |
| 1 | 8 | 12 | Best third |
| 2 | 12 | 24 | Ends. Its candidates are in the archive already |

With a different `max_steps`, the ends are `ceil(max_steps / 6)`, `ceil(max_steps / 2)` and `max_steps`.

**Merit**, an integer:

```text
merit =  1024 * best evidence (0..64) of the agent's hypotheses admitted under CP-44
       +  256 * min(4, cells it filled first)
       +   32 * min(8, new hypotheses it registered)
       -   64 * min(8, invalid actions)
       -   32 * min(8, novelty rejections)
```

A low merit does not mean a bad result. A correct "no effect" gives a hypothesis its status and still counts.

**Decision at an epoch close**, for each rung `k < 2`. `R_k` are all agents that ever completed the rung, `n_k` the number that can still complete it at most, and η = 3:

```text
hard stop       3 invalid actions in a row,  or a security error (spec 04),  or novelty_stall
island quota    each island may promote  ceil(|R_k on the island| / 6)  of its own, by merit
promote         the quota first, then by merit over all islands, until  floor(|R_k| / 3)  are promoted in total
prune           an agent whose rank in R_k is above  max(1, ceil(n_k / 3))  and whose rank on its
                island is above  ceil(n_k on the island / 6)
otherwise       wait AtRung
```

Ties go to the smaller `AgentId`. If the quotas alone exceed the total, they win. An agent is pruned only when neither way to promotion is open any more, even if every later agent did worse. Waiting costs 512 bytes and no lane, so there is no reason to decide early. When no more agents can arrive, `n_k = |R_k|` and nobody waits.

**Expected savings**, 1,000 Scouts [derived]. The prompt starts at 4,000 tokens and grows by 600 per turn, and each turn writes 384 tokens. All three are **[assumed]**.

| | Full rollouts | With rungs | Saved |
| :--- | :--- | :--- | :--- |
| Agents per rung | 1,000 / 1,000 / 1,000 | 1,000 / 333 / 111 | |
| Turns | 24,000 | 4,000 + 2,664 + 1,332 = 7,996 | **66.7%** |
| Output tokens | 9.2 M | 3.1 M | 66.7% |
| Prompt and output, no cache | 270.8 M | 21.1 + 23.7 + 19.8 = 64.6 M | **76.1%** |
| Turns with Skeptics (552) | 24,552 | 8,548 | 65.2% |

- The Skeptic row assumes 46 candidates × 2 Skeptics × 6 turns **[assumed]**, about 0.5 candidates per 10 Scouts.
- The comparison is with agents that use all 24 turns. If agents stop early by themselves, the saving is smaller.
- With a good prefix cache the prompt saving approaches the turn saving, because the late, long prompts are mostly cached.
- Promotion from island quotas can raise the promoted share. At 40% instead of 33%, the saving in turns is 62%.

| Rule | Requirement |
| :--- | :--- |
| CP-67 | Pruning never touches `hypotheses`. Everything a pruned agent tested was registered first and stays in M |
| CP-68 | Pruning uses Discovery results only. It changes which hypotheses are proposed, not the test applied to them later. The finalists' Vault p-values stay valid because the Vault was not used to choose them |
| CP-69 | `control.pruning = false` runs every agent to the end. `B2` uses it as an ablation |

### 5.5 Candidates and Skeptics

```text
registered ► test ► p <= 0.05 and effect >= min_effect ► battery ► archive ► 2 Skeptics ► survived ► finalist
                 └► unsupported                     └► refuted            └► refuted (cell vacated)
```

| Rule | Requirement |
| :--- | :--- |
| CP-70 | The test and the battery run as one effect in `AwaitVerify`, so the author learns the falsifier results in its next turn |
| CP-71 | A hypothesis admitted to the archive gets `skeptics_per_candidate` Skeptics at the same epoch close. Every other candidate that passed the battery gets them in `Challenge`, in order of evidence (FR-046). If the budget ends first, the rest stay `Candidate`, are reported as unchallenged, and cannot be finalists |
| CP-72 | Skeptics of one candidate do not know of each other. Skeptic `j` gets two falsifiers to focus on, rotating through (ETL, leakage), (Simpson, fragility), (baseline, Simpson) |
| CP-73 | A Skeptic has 6 turns, 10 tool calls and one rung. It must end with a verdict or a `CheckSpec`. No verdict in 6 turns counts as `Accept` without weight |
| CP-74 | Only the battery refutes. A `CheckSpec` that the battery does not confirm changes nothing (FR-046) |
| CP-75 | `Survived` needs `skeptics_per_candidate` finished Skeptics. A failed or quarantined one is replaced up to 2 times. After that it stays `Candidate`, is reported as unresolved, and cannot be a finalist |
| CP-76 | A check that computes a p-value for a new comparison registers it first (MT-02). FB-5 variants do not count (`05`, section 6.5) |

---

## 6. Firewalls

### 6.1 Firewall 1: phases

```text
          SwarmPhase                     FreezePhase                 VaultGatePhase
 Scout ─────────► Challenge ─────────► Freeze ─────────► Gate ─────────► Report
 eager Skeptics    remaining            commit            charge, open,
                   Skeptics                               evaluate, certify

 has: agents, model clients,            has: the list     has: one SealedVault
      DiscoveryHandle, blackboard            nothing else       no agent, no model client
 has no: Vault object                                    has no: way back
```

```rust
/// One value exists per run. Each transition consumes it.
pub(crate) struct Stage<P> { ctx: RunContext, data: P }     // ctx: store, lease, clock, cancel

pub(crate) struct Scout     { swarm: SwarmState, engines: Engines }
pub(crate) struct Challenge { swarm: SwarmState, engines: Engines }
pub(crate) struct Freeze    { frozen: FrozenFinalists }
pub(crate) struct Gating    { frozen: FrozenFinalists, freeze_hash: ContentHash }
pub(crate) struct Report    { certification: Certification }

/// Everything that can talk to a model or read data. Dropped at the freeze.
pub(crate) struct Engines {
    routes: Vec<Arc<dyn InferenceBackend>>,
    discovery: DiscoveryHandle,
    sandbox: Arc<dyn SandboxExecutor>,
}

impl Stage<Scout>     { pub(crate) async fn finish(self) -> Result<Stage<Challenge>, SwarmError>; }
impl Stage<Challenge> { pub(crate) async fn freeze(self) -> Result<Stage<Freeze>, SwarmError>; }
impl Stage<Freeze>    { pub(crate) async fn commit(self) -> Result<Stage<Gating>, SwarmError>; }
impl Stage<Gating>    { pub(crate) async fn certify(self, gate: Gate) -> Result<Stage<Report>, SwarmError>; }
```

`Stage` has no `Clone`, and no method returns an earlier stage. `Gate` is the public type of `03`. The phase driver holds it as a local variable, and `certify` is the only function that receives it. No stage before `Gating` has a field or parameter of that type. Until then, `Gate` itself contains only an unopened ticket.

**The ticket.** `localrsi-data-fabric` returns it instead of an open Vault.

```rust
/// In `localrsi-sql-vault`. A right to open the Vault later. Holds a location, not a resource:
/// no file, connection, pool or `SessionContext` exists until `open` succeeds.
#[async_trait]
pub trait VaultTicket: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Reads the run, the freeze and the charge from disk and compares them. The caller cannot
    /// supply them, so a bug in the caller cannot open the Vault early.
    async fn open(
        self: Box<Self>,
        run: RunId,
        runs: &dyn RunStore,
        ledger: &dyn VaultLedger,
    ) -> Result<Box<dyn SealedVault>, DataError>;
}
```

`open` succeeds only if the stored phase is `Gate`, a freeze exists, its body hashes to `freeze_hash`, its `split_hash` and `vault_fingerprint` equal the ticket's, and a charge exists for it with the same `m_run`.

**Order of events**

| Step | Action | Durable before the next step |
| :--- | :--- | :--- |
| 1 | Stop admitting. Wait for effects, or cancel them after 30 s | Outcomes |
| 2 | Close the last epoch. Check: no live agent, no step in state `started` | Epoch row |
| 3 | Build `FrozenFinalists` from `Survived` hypotheses, sorted by ID. Drop `SwarmState` and `Engines` | |
| 4 | Commit the freeze, set `phase = gate` | Barrier in `state.db` |
| 5 | Charge the ledger (section 6.3) | Synced in `vault-ledger.db` |
| 6 | `ticket.open` | |
| 7 | Evaluate once, certify, store | Barrier in `state.db` |

| Rule | Requirement |
| :--- | :--- |
| CP-77 | Triggers refuse any insert into `agents`, `steps`, `hypotheses`, `archive_cells` and `blackboard_cards` once the run has a freeze. A bug that starts an agent late fails in the database |
| CP-78 | Gate results go to certificates and the report. No function takes a `Certification` and returns something a prompt builder accepts |
| CP-79 | The ticket does not improve `rewriter` isolation (CQ-8). There, the Discovery pool still belongs to a role that could read Vault rows, and only the rewritten SQL prevents it |

**What the types do not prove.** Rust cannot rule out that some code opens the partition files by path. `04` covers this with separate directories and permissions. The harness checks it with a counting Vault (INV-06).

### 6.2 Firewall 2: Scout and Skeptic

```rust
/// Everything a Skeptic is told about a claim. Private fields and one constructor, which takes
/// typed inputs only: no transcript, agent, island or blackboard type appears in its signature.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct SkepticBrief {
    schema_version: u32,
    claim: String,                       // template over lineage, test, direction, min_effect
    sql: Redacted<String>,               // QueryFingerprint::canonical_sql
    transform: Option<TransformView>,    // input and output columns only
    discovery: DiscoverySummary,         // n, nulls dropped, effect, 95% interval, p, warnings
    battery: [BatteryLine; 5],           // falsifier, applicable, verdict
    neighborhood: Vec<VisibleTable>,     // tables of the claim and one relation around them
    relations: Vec<RelationView>,        // columns and cardinality
    focus: [FalsifierKind; 2],
}

impl SkepticBrief {
    pub(crate) fn new(
        witness: &DiscoveryWitness<'_>,
        lineage: &ClaimLineage, test: &StatTest, direction: Direction, min_effect: &MinEffect,
        fingerprint: &QueryFingerprint, transform: Option<&TransformSpec>,
        result: &TestResult, report: &FalsificationReport,
        schema: &VisibleSchema, ontology: &OntologyGraph, focus: [FalsifierKind; 2],
    ) -> Result<Self, SwarmError>;
}
```

| Left out | Why |
| :--- | :--- |
| Scout transcript and reasoning | The persuasive part |
| `Claim::statement` | Written by the Scout. Replaced by the template |
| Comments and original aliases in SQL | An alias such as `proven_churn_driver` is an argument. `canonical_sql` is rendered from the AST with neutral aliases |
| Transform source | Comments, strings and names can argue. The battery runs the code. The Skeptic sees its columns |
| Author, archetype, island, parents, score | "A top island found this" is social proof |
| Blackboard | It contains `Verified` cards |
| The other Skeptic and its verdict | Would make two opinions into one |

String literals in predicates stay, because a check needs them. They are data values, cut to 64 characters and placed in the data block.

| Rule | Requirement |
| :--- | :--- |
| CP-80 | **Non-interference.** If two Scouts register claims with equal typed fields, equal canonical SQL and equal results, their Skeptics' first prompts are equal byte for byte, before the INJ-01 marker is added. Property test `skeptic_noninterference` varies everything in the table above and compares |
| CP-81 | A Skeptic uses its own prefix level 1 and 3, and never shares a transcript with a Scout |
| CP-82 | A Skeptic's reasoning is not shown to Scouts. If its check is confirmed, a card with the typed fact may appear on the blackboard |

### 6.3 Firewall 3: the M ledger

M has to be exact for hypotheses of agents that survived, were pruned, or died in a crash. Two tiers provide this.

| | Tier A: during the run | Tier B: at the freeze |
| :--- | :--- | :--- |
| Where | `hypotheses` in `state.db` | `vault_charges` and `vault_tests` in `vault-ledger.db` |
| Key | `HypothesisId` = hash of run, sealed SQL, transform, shape, test, direction | `(freeze_hash, hypothesis_id)` |
| Written | Before the measurement query runs | Before the Vault opens |
| Durability | Ordinary group commit | Synced, one transaction |

**Protocol for one test**

```text
1  coordinator   novelty gate: New
2  batch commit  INSERT hypothesis ... ON CONFLICT DO NOTHING; m_run += 1 if inserted; step intent
3  executor      measurement query, transform, test                                   effects follow the commit
4  batch commit  result; implicit rows for other groups the query returned (MT-04); m_run += new rows
5  agent         sees the result
```

Step 4 commits the implicit rows together with the result and before the agent can see it.

| Crash | State on disk | After recovery | M |
| :--- | :--- | :--- | :--- |
| Before 2 | The model step is still `started` | The model call runs again and may propose this claim or another | The lost claim had not been tested, so it does not count |
| Between 2 and 4 | Registered, no result | The same `StepId` runs again. The insert finds its row | Unchanged |
| After 4 | Result stored | `Replay` | Unchanged |
| Agent pruned or failed after 2 | Registered or `Abandoned` | Not run again | Stays counted |
| Power loss after 2 | The last ordinary commits may be missing, and so are the results based on them | Runs again from the last durable state. The model may now propose something else | See below |

After a power loss, an uncommitted tail of the log can disappear, up to the last synced commit. A test in that tail had been run and its result was shown to an agent, but that agent state is gone as well. Nothing on disk was influenced by the result, so it cannot affect which claims are made later. The lost test is not in M, and it does not need to be. To keep the window small, the epoch close is a barrier commit, so at most one epoch is lost.

**Tier B.** One `BEGIN IMMEDIATE` transaction:

```text
1  SELECT the charge for freeze_hash.  Found: return it unchanged
2  INSERT every hypothesis_id of the run into vault_tests
3  INSERT the charge with m_prior = Σ m_run of overlapping charges (03, charge_vault)
       a trigger aborts unless count(vault_tests of this freeze) = m_run
4  COMMIT, synced
```

| Rule | Requirement |
| :--- | :--- |
| CP-84 | `m_run` in the freeze equals the row count of `hypotheses`, `runs.m_run`, and the row count of the manifest in `vault_tests`. Triggers compare the first two when the freeze is inserted and the last when the charge is inserted |
| CP-85 | The same test in two runs is charged twice. Each run is another look at the Vault. The manifest shows how many tests two runs share, and the report prints that number as information |
| CP-86 | A run that ends without a freeze charges nothing, because it never opened the Vault |
| CP-87 | No test writes to `vault-ledger.db` while agents run. A sync per test would break NFR-011 and add nothing, because tier A already precedes every result |

`vault_tests` takes about 60 bytes per row [derived]. A run with 24,000 claims and 200,000 implicit rows adds about 13 MB.

---

## 7. Shared resources and backpressure

### 7.1 SQL singleflight

`k` agents that ask for the same sealed query at the same time cause one execution. The coalescer sits in `localrsi-data-fabric`, behind `DiscoveryHandle::query`, so that no caller can skip it. It replaces the coalescing paragraph in `02` section 5.4: there, the first caller runs the query and its cancellation needs a handover. Here nobody owns the query.

The logic is a pure state machine in `localrsi-sql-vault`, next to the memo cache. Both `localrsi-data-fabric` and the simulation of section 11 can use it from there without a new dependency.

```rust
// localrsi-sql-vault/src/flight.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flight {
    Flying { generation: u64, waiters: u32 },
    Cancelling { generation: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightEvent {
    /// `fresh` comes from a counter that never repeats.
    Join { fresh: u64 },
    Leave { generation: u64 },
    Landed { generation: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightAction { None, Wait { generation: u64 }, Start { generation: u64 }, Cancel { generation: u64 } }

/// `None` means that no entry exists for the key.
#[must_use]
pub fn step(flight: Option<Flight>, event: FlightEvent) -> (Option<Flight>, FlightAction);
```

```rust
// localrsi-data-fabric/src/coalesce.rs: the async shell. It executes actions and decides nothing.
struct Entry { flight: Flight, cancel: CancellationToken, result: watch::Receiver<Option<Landing>> }
type Landing = Result<Arc<QueryResult>, SharedFailure>;

/// `DataError` holds a source that cannot be cloned, so waiters get what is needed to rebuild one.
#[derive(Clone)]
struct SharedFailure { kind: FailureKind, message: Arc<str> }     // one kind per `DataError` variant

struct Coalescer { shards: [Mutex<BTreeMap<ContentHash, Entry>>; 16], fresh: AtomicU64 }   // by memo_key[0] % 16
```

**Path of a query**

```text
1  seal                      memo_key covers SQL, data fingerprint, partition, policy, row limit (VLT-42)
2  memory memo               hit: return, CacheOutcome::Memory
3  lock the shard
     Flying                  waiters += 1, clone the receiver                         outcome Coalesced
     absent                  look in the memory memo again; miss: insert Flying { waiters: 1 },
                             spawn a detached leader task                             outcome Miss
     Cancelling              replace with Flying of a fresh generation, spawn a new leader
4  unlock, then wait for the result, with a drop guard that calls `leave`

leader:  query permit ► memo.db ► execute ► insert into the memo ► lock, remove the entry if its
         generation is still mine, unlock ► publish the result
leave:   lock; if the generation is mine: waiters -= 1; at 0: cancel the token, set Cancelling; unlock
```

| State | Event | Next | Effect |
| :--- | :--- | :--- | :--- |
| absent | `Join(f)` | `Flying(f, 1)` | Start leader `f` |
| `Flying(g, n)` | `Join(f)` | `Flying(g, n + 1)` | Wait for `g` |
| `Flying(g, n > 1)` | `Leave(g)` | `Flying(g, n - 1)` | |
| `Flying(g, 1)` | `Leave(g)` | `Cancelling(g)` | Cancel leader `g` |
| `Flying(g, n)` | `Landed(g)` | absent | The leader publishes to `n` waiters |
| `Cancelling(g)` | `Join(f)` | `Flying(f, 1)` | Start leader `f` |
| `Cancelling(g)` | `Landed(g)` | absent | The result is in the memo if it completed |
| any | `Leave` or `Landed` of another generation | unchanged | Stale, ignored |

| Rule | Requirement |
| :--- | :--- |
| CP-100 | The leader runs while at least one waiter is left. The caller that arrived first has no special role |
| CP-101 | A caller never joins a flight that is being cancelled. It would receive a cancellation it did not ask for |
| CP-102 | The leader puts the result into the memo before it removes the entry, and a newcomer checks the memo again under the shard lock. So there is no moment at which a finished query could run again |
| CP-103 | The mutex is a `std` one, held for map operations only and never across an `await`. A poisoned lock is recovered with `into_inner`, because the state is valid after each statement |
| CP-104 | Failures are published to the waiters of that flight and never stored. A panic in the leader drops the sender, and waiters see a transient error |
| CP-105 | Results of partitions `Vault` and `InnerHoldout` never enter this path. The sealed Vault has its own executor without memo or coalescing |
| CP-106 | All agents of a run use the limits of `SwarmConfig::query`. Otherwise a waiter could inherit another caller's shorter timeout |
| CP-107 | Each waiter gets its own `QueryReceipt` with its own `cache` value. The Arrow buffers are shared and not copied |

**Memory.** At most 4 leaders run. Each result is at most 16 MiB (`max_result_bytes`) and is counted as data plane. The memo's limits are those of ARC-24.

### 7.2 Channels, credits and pools

**Channels**

| Channel | Type | Capacity | When full |
| :--- | :--- | :--- | :--- |
| Effects → coordinator (ingress) | `mpsc` | 1,312: one per agent slot, one per lane for `TurnStarted` and one for `CallEnded`, 32 for host, backend and operator | Cannot be. See CP-108 |
| Coordinator → store writer | 2 swap buffers | 64 events or 512 KiB each | With both full, the coordinator stops reading ingress until the writer returns one. Ingress cannot overflow (CP-108) |
| Writer → coordinator | `watch` with the durable `lsn` | 1 | Newest value wins |
| Router → turn executor | `mpsc` | 32 chunks | The HTTP read pauses |
| Coordinator → observers, snapshots | `watch` | 1 | Newest value wins |
| Coordinator → observers, events | `broadcast` | 1,024 | The slow reader gets `Lagged` and rereads `run_events` |
| Operator → coordinator | Part of ingress | 16 of the 32 | The command is refused with `Busy` |
| Coordinator → worker Mac session | `mpsc` | 64 | Assignment pauses |

| Rule | Requirement |
| :--- | :--- |
| CP-108 | **Credits.** An executor receives an `mpsc::OwnedPermit` for its completion together with the work. The coordinator takes it with `try_reserve_owned` before the effect starts. Posting a completion therefore cannot wait or fail |
| CP-109 | An agent waits for its tool in exactly one queue, so no queue can overflow. Only the 8 agents with a tool place enter the pools behind it, and a battery has at most 4 queries there at once, of the dozens in its plan. So what queries hold before they run (the statement, its tree, its fingerprint) exists for at most 32 of them, and not for every agent. Without this bound a burst of 1,000 agents had 520 analysed queries in memory for 4 that ran, and the pages stayed with the allocator (`11f`, section 10) |

**Pools**

| Pool | Limit | Order | Deadline | When the limit is reached |
| :--- | :--- | :--- | :--- | :--- |
| `InferencePool` | `L` lanes, at most 128 | Section 3.6 | `max(120 s, 4 × p95 turn time)` | Agents stay `Ready` |
| Prompt builders | 8, 4 at level Soft, 2 at Hard. Two more below Hard for messages ahead of their grant (CP-36a) | With the lane | 5 s | No grant |
| `ToolPool` | 8 agents whose tools work | Skeptics, then warm agents, then oldest | None: the tools have theirs | `AwaitSql`, `AwaitTransform`, `AwaitVerify`, with nothing but the job in memory |
| `SqlPool` | 4 leaders | Skeptics, then warm agents, then oldest | `QueryLimits::timeout_ms` | `AwaitSql` |
| `SandboxPool` | 2 worker processes | Oldest | 2 s CPU, 5 s wall | `AwaitTransform` |
| `VerifierPool` | `max(1, performance cores - 2)`, shared with redaction and `zstd` | Skeptics, then oldest | Input size and node limits | `AwaitVerify` |
| `SkepticPool` | Not a pool of threads: at most `ceil(L / 2)` lanes and 24 to 128 agents | Candidate evidence, then ID | Per agent | Candidates wait for the next epoch |
| Store readers | 2 connections | Oldest | 5 s | Builders wait |

**Sandbox supervision.** A worker is `Idle`, `Busy(deadline)` or `Dead`. On a deadline or crash the supervisor kills and replaces it, after 100 ms, doubling to 5 s if replacements die at once. A worker is also replaced after 256 jobs. The second crash of one program blocks that program (SBX-01).

**No deadlock.** Each resource is requested only while holding resources of lower rank:

```text
rank 0  ingress permit
rank 1  lane + prompt builder        taken together by the coordinator or not at all
rank 1  tool place                   by a tool that has nothing yet. No task has both
rank 2  store reader                 by the prompt builder, or by a tool that reads its message
rank 3  query permit                 by a flight leader. A battery job waits here without a CPU permit
rank 4  planning permit              by a query that runs, until its plan is made
rank 5  CPU permit, sandbox worker   held for bounded computation only
```

The store writer needs none of them. A cycle would need a request against this order, and there is none. A lingering lane (section 3.3) is held without any request, for at most 200 ms.

### 7.3 Memory governor

```text
governed = max( ledger,  rss - data_plane )
ledger      sum of the bounded structures of section 2.3 at their current size, updated by their owners
data_plane  held + credit + opened
held        memo cache + DataFusion caches and pools + Arrow results + in-process model
            + rows, events and screen of a TUI in this process, reported by their owners
credit      idle pages that opening the source left, or that appeared since the last sample while
            the data plane gave memory back, at most as many as it gave back; never more than idle,
            and what is lost to that limit does not come back
idle        rss - live allocations, less the same value before the source was opened
opened      live allocations that opening and sealing the source left behind
```

The first term catches growth early. The second catches what nobody accounted for. `rss` and `data_plane` come from `HostPort`, once per second, and four times per second from level Soft on. A sample that fails keeps the governed value that was in effect, also if it came from the ledger or from the process before a resume, so it lowers no level. The ledger is still the least.

`credit` is there because an allocator keeps pages. When the memo is emptied at Soft, `held` falls by up to 64 MiB and the resident set does not. Without the term the governed value would rise by as much, past Emergency, because of a measure that was meant to help. The credit never exceeds the idle pages that the process really has: once the swarm allocates in them, or the system takes them back, it is gone for good. Idle pages that appear while the data plane gives nothing back are growth, however much it once held. Live allocations come from the counting allocator of the binary. In an unoptimized build they also stand for `rss`, because code and stack are several times larger there and the marks are for release builds. `SYS-1` and `SYS-8` measure the resident set of the release build.

| Level | Enter at | Leave below | Actions, in this order |
| :--- | :--- | :--- | :--- |
| Normal | | | |
| **Soft** | 35 MB | 32 MB | 1. Empty the warm transcript cache. 2. Prompt builders 8 → 4. 3. Memory memo to half its budget. 4. `PRAGMA shrink_memory` on every connection of every pool, one after the other |
| **Hard** | 45 MB | 42 MB | Also: 5. No admission and no allotment. 6. At most 16 lanes are granted. 7. Prompt builders → 2, and no messages ahead of a grant. 8. Memory memo to 0 |
| **Emergency** | 48 MB | 45 MB | Also: 9. Close the epoch as a barrier commit. 10. Hold every island except the two with the largest share. 11. No grants until all turns in flight have ended. 12. WAL checkpoint |

| Rule | Requirement |
| :--- | :--- |
| CP-110 | Actions change when agents run, never what they see. The level reaches steering only through the recorded inputs of CP-19a: at Hard, `active_target` is set to the current number of active agents, so no place is given, and at Emergency the held islands are recorded |
| CP-111 | Hibernation adds no new copy. A held agent's text is on disk already, and its slot stays. What it frees is lanes, builders and buffers |
| CP-112 | If the level is Emergency for 60 s with nothing in flight, the run pauses with status `Paused` and reports the ledger by component. Waiting would not help any more |
| CP-113 | At level Hard for 5 minutes without a drop, the diagnostics of section 10 are written once |

With 128 lanes, the worst case of section 2.3 (39.8 MB) lies above Soft. This is intended: at that point the warm cache is a convenience. With the measured baseline of 7.2 MB and 16 lanes, a run stays in Normal. If the linked binary adds more than about 6 MB, Soft becomes the usual state, and the thresholds need a new decision (review item Q-1).

### 7.4 Observers

Viewers must never slow the swarm.

```text
coordinator ── every 50 ms at most ──► watch<Arc<SwarmSnapshot>>  ──► TUI, `serve`
            ── after each commit ────► broadcast<SwarmEvent>, 1,024 ─► TUI, `serve`
```

`SwarmSnapshot` is under 40 KB: totals, one row per island, backend and lane, the pools, and 8 bytes for each agent slot (1,024 × 8 = 8 KB). The 60 fps of NFR-010 is the TUI's own frame rate. It redraws from the newest snapshot, which changes at 10 Hz, or 20 Hz while a TUI is attached.

The TUI holds at most 2,000 findings, the archive, 2,048 events and two frames. What it does not get from the live channels it reads from the store, once per second. While `last_seq`, phase and status of the run stay the same, that is the one row of the run. Otherwise:

| Read | When |
| :--- | :--- |
| `RunStore::findings(run, None, 2000)`: the best rows, only the columns on the screen | Once, and again when fewer than 1,500 of them are left in the table |
| `RunStore::findings(run, Some(seen), 2000)`: rows that an event after `seen` changed | After each change of `last_seq` |
| `RunStore::finding_counts`: `count(*)` per status, exact at any number of findings | When one of the rows changed |
| `RunStore::archive` | After an epoch close, because nothing else changes it |
| `RunStore::certificates` | From phase `Gate` on, until there are some |

2,000 findings with statements of 80 bytes take 1.7 MB (measured in `p2_h7_the_observatory_reports_its_own_bytes`), whatever the length of the run. They are not in the table of section 2.3, so section 7.3 counts them as `viewer`.

A finding shows `✓` for a falsifier only if the stored falsification report says that it applied and passed. `–` means that it did not apply and `·` that there is no result.

| Rule | Requirement |
| :--- | :--- |
| CP-114 | A snapshot shows durable state only (CP-11). It is built after the commit notice. With no subscriber it is not built |
| CP-115 | Subscribers get data through `SnapshotSource::latest() -> Arc<SwarmSnapshot>`, which clones the `Arc` and ends the `watch` borrow before it returns. `watch` uses a read-write lock inside, so a subscriber that kept `borrow()` could block the sender |
| CP-116 | A subscriber that falls behind skips snapshots without notice and gets `Lagged(n)` for events. Then it reads `run_events` after its last `seq` through a reader connection |
| CP-117 | HTTP event streams have a 64-event buffer per client. A client that fills it is disconnected and can resume with `Last-Event-ID`, which is the `seq` |
| CP-118 | Snapshots and events hold no Vault value, no split boundary, and no prompt text |

---

## 8. Recovery, faults and budgets

### 8.1 Start after a crash

```text
1  lock        File::try_lock on the run, acquire_lease raises lease_epoch                run_epoch := lease_epoch
2  check       reducer_version of the log = this binary's, else stop with a clear error
3  replay      apply every control_log row to an empty state; compare state_hash at each epoch row
4  cross-check m_run, hypothesis count, agent rows against the tables
5  recover     append Recovered { run_epoch, attempts }; clear kv stamps; put timers back
6  orphans     treat each agent with an open effect as in section 8.2
7  resume      phase from `runs`; grants start
```

The log of a full run has about 77,000 rows. At 10 µs each, replay takes under a second **[target]**, so there are no separate state snapshots to keep consistent. A mismatch in step 3 or 4 stops the resume with exit code 1 and names the epoch. It means a bug or a damaged file, and going on would make M uncertain.

`control_log` contains only decisions that were durable before their effects (CP-11). So the replayed state is the last one that anyone outside could have seen.

### 8.2 Recovery by state

"Attempt" is the counter in `steps.attempt`.

| State at the crash | On disk | What may have happened outside | Recovery | M | Budget |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Parked`, `AtRung`, `Held` | Agent row | Nothing | Same state | Unchanged | No reservation |
| `Ready` | Agent row | Nothing | Same state, same `ready_lsn`, not warm | Unchanged | No reservation |
| `Leased` | Intent, step `started` | The request may or may not have been sent | **Orphan.** The connection died with the process, so the backend stops by itself. Attempt + 1, same `StepId`, same prompt | Unchanged | The old reservation counts as spent, or the sum of the tries in `step_attempts` if that is more (ARC-41b). A step that is quarantined here is charged the same way |
| `Generating` | Same as `Leased` | Part of the answer was generated and is lost | Same as `Leased` | Unchanged: a claim in the lost text was never registered | Same |
| `AwaitSql`, exploring | Model outcome, open query step | The query may have run. It only reads | Attempt + 1. The memo may answer | Unchanged | Queries are free |
| `AwaitSql`, measuring a claim | Also the registration | Same | Same. `register` finds the row | Counted once | |
| `AwaitTransform` | Open transform step | The worker exits when its input closes | Attempt + 1 | Unchanged | |
| `AwaitVerify` | Registration, no result | Computation lost | Attempt + 1. Same input gives the same result | Counted once. Implicit rows are inserted now, once | |
| `Backoff` | Open step, stored deadline | Nothing | Timer for the rest of the time. No attempt is added: nothing was running | Unchanged | Reservation kept |
| Any with `STOPPING` | Stop reason | Effect may have run | Terminal at once. The step ends as `error` with class `Cancelled` (`fail_step`, section 12.4) | Unchanged | Reservation counts as spent |
| Terminal | Final row | Nothing | Nothing | Unchanged | Settled |
| Epoch closing | `epochs` row or not | Nothing | One transaction: either closed, or closed again from the same turns with the same result | Unchanged | |
| `Freeze` to `Report` | As in `02` section 6.7 | | As there | Fixed by the freeze | |

**After power loss**, ordinary commits since the last barrier may be missing. The log is then shorter but still consistent, and the same table applies to the earlier state. A priced step cannot vanish, because its intent was a barrier, and so was the entry of each of its requests.

| Rule | Requirement |
| :--- | :--- |
| CP-120 | A dispatched turn is resolved from disk only. No recovery step asks a backend what it did |
| CP-121 | `attempt` rises only when the process or a sandbox worker died during the step. Transient errors, deadlines and breaker waits inside a living process reuse the open step and count in `AgentSlot::retries`, which is rebuilt from the log |
| CP-122 | **Suspects run alone.** After a crash, steps at attempt 2 or higher are run one at a time before others are granted. Without this, three crashes caused by one step would also quarantine up to 127 innocent agents that were in flight each time |
| CP-123 | At attempt 3 the agent is `Quarantined`. Its registered hypotheses stay counted, open ones become `Abandoned`, and the swarm goes on. If 5% of all agents are quarantined, the run pauses, because the fault is then not in the agents |

### 8.3 Circuit breakers

One breaker per backend, evaluated inside the reducer.

```text
Closed ──5 failures in a row, or 10 of the last 20 turns──► Open(until) ──timer──► HalfOpen
   ▲                                                          ▲                       │
   └──────────── 3 turns in a row succeed ────────────────────┼── health() fails, or ─┘
                                                              └── one of the 3 turns fails
```

`Open` lasts 1 s, doubling to 60 s with each failed probe. In `HalfOpen` one lane is granted.

| Signal | Detected by | Reaction |
| :--- | :--- | :--- |
| Local server refuses connections | `InferenceError::Connect` | Failure. Breaker |
| Local server **stalls** | No first token after `max(30 s, 8 × p95)`, or 10 s between tokens | Drop the stream, then `health()`. Failure |
| Local server out of memory | Typed error or known status, or the connection resets while more than half the lanes are busy | `L = max(1, L / 2)` (FR-035), adapter and KV assumptions cleared. Not a failure of the agent |
| Remote 429 | Status | `Saturated`. Wait at least `Retry-After`. Lanes of this route halve, then grow by one per epoch |
| Remote 503, 5xx | Status | Failure. Breaker |
| Remote 401, 403, 400 | Status | Permanent. The route is removed. If it was the last one, the run pauses |

```text
delay(try) = Retry-After + uniform(0, min(60 s, 1 s * 2^try))              generator (seed, "backoff", agent, step, try)
```

Full jitter spreads agents that failed together. It comes on top of the server's wait: a maximum of the two would bring back at the same moment everyone whose jitter was the smaller one. After 8 tries of one step that fail while the breaker is closed, the step fails for good. Time with an open breaker does not count as a try.

| Rule | Requirement |
| :--- | :--- |
| CP-124 | **Restart.** A stalled server is restarted only if `localrsi` started it (`InferenceBackend::restart`), at most 3 times in 10 minutes. For a user-managed server, the TUI and the log show what was observed and the command that started it is left to the user |
| CP-125 | If every route is open for 2 minutes, the run becomes `Paused`, probes each route every 30 s, and resumes by itself. Agents stay in `Backoff`. No attempt is added and no agent is lost (NFR-027) |
| CP-126 | A route that is down moves none of its agents until their rung ends or the breaker has been open for 60 s. Then they are routed again at the next epoch close, with cold caches |
| CP-127 | A deadline is a transient error for the agent and a failure for the breaker |

### 8.4 Budget and host governor

| Resource | Source | At 85% | At 100% |
| :--- | :--- | :--- | :--- |
| Wall time | `Clock` | Scouts stop at the end of their rung, no admission | All Scouts stop. Skeptics get 10 more minutes, then `Freeze` |
| Tokens, spend | Reservation in `runs` | Same | No grant. Turns in flight end, then `Freeze` with what exists |
| Trajectories | Admission count | None | No admission |

The last 15% belongs to Skeptics. Without that reserve, a run could end with many candidates and none that survived a challenge.

| Host condition | Reaction | Back to normal |
| :--- | :--- | :--- |
| Free disk below `min_free_disk_bytes` | `Paused` before the next commit | 1.25 × the limit |
| Thermal state serious | `L = max(1, L / 2)` | One lane per epoch after 60 s at nominal or fair |
| Thermal state critical | 1 lane. After 5 minutes `Paused` | 5 minutes at nominal or fair |
| System memory pressure, or swap grew by more than 256 MB in 60 s | `L = max(1, L / 2)`, memory memo to half | One lane per epoch after 5 minutes |
| On battery below 20% | `Paused` | On mains, or 30% |
| Sleep detected: `Clock` jumps by more than 60 s | Renew the lease first. If it was lost, stop (ARC-37) | |

A condition the platform cannot report is `None`, and its rule is off. The report lists which ones were off.

| Rule | Requirement |
| :--- | :--- |
| CP-128 | Reservation comes before dispatch and settlement after it, in the statements of `03` (ARC-39). The reducer keeps a copy of the totals to avoid grants that would be refused, but the database decides |
| CP-129 | A stop by budget is a recorded stop (CP-19) with reason `run_budget` |

---

## 9. Several Macs

### 9.1 Leases for turns

A worker Mac generates text and nothing else (FR-084). To the coordinator's scheduler it is one more backend: `localrsi-cluster` implements `InferenceBackend` over a lease table, so `localrsi-swarm` does not depend on the cluster crate (ARC-03).

Workers **pull**. A pushed task can land on a Mac that just became busy, while a pull comes from one that has a free lane.

```text
Queued ──ClaimTurn──► Leased(node, token, expires) ──SubmitTurnResult(token)──► Done
   ▲                        │
   └── expired, returned, ──┘                RevokeLease from the coordinator ──► Revoked
       or node lost: lease_epoch + 1
```

```rust
/// Compared as a pair. A worker cannot make one; it only returns what it was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LeaseToken { run_epoch: u64, lease_epoch: u64 }
```

- `run_epoch` is `runs.lease_epoch`. It rises with each start of the coordinator, so every lease of an earlier process is invalid without any cleanup.
- `lease_epoch` rises each time the same `StepId` is leased again.

| Call | Direction | Request | Answer |
| :--- | :--- | :--- | :--- |
| `ClaimTurn` | Worker | Free lanes, adapter version held, up to 64 recent prefix hashes. Waits up to 10 s | Up to `free lanes` turns, each with a token and `lease_ms` |
| `HeartbeatLease` | Worker, every 2 s | All tokens it holds, tokens generated so far | Per lease: `HELD` or `FENCED` |
| `SubmitTurnResult` | Worker | Step, token, text, usage, optional token log-probabilities | `ACCEPTED`, `DUPLICATE` or `FENCED` |
| `RevokeLease` | Worker gives a lease back when it drains | Token, reason | Empty |
| `Cancel` on `Session` | Coordinator revokes a lease | Step, token | |

**Stealing.** A turn belongs first to the node that holds its prefix.

```text
ClaimTurn(node):
  1  turns whose agent last ran on this node, warm ones first
  2  turns without a node
  3  turns of other nodes that waited longer than  min(2 s, saved_tokens / prefill_rate)       stolen
```

| Rule | Requirement |
| :--- | :--- |
| CP-140 | A result is accepted only if its token equals the current token of the step and the step is `Leased`. The check and the change to `Done` are one operation under the table's lock. The outcome then enters the coordinator like any local one and is committed under `lease_epoch` of the run |
| CP-141 | `SubmitTurnResult` is idempotent. The same token with the same content hash returns `DUPLICATE`. The worker may repeat a call whose answer it missed |
| CP-142 | A lease lasts 6 s after the last heartbeat, measured by the coordinator's clock alone. Clocks of two machines are never compared. A lost worker's turns are free after 8 s at most, within the 30 s of FR-082 |
| CP-143 | A worker that misses 3 heartbeats stops generating. This saves electricity and is not needed for safety. A worker that wakes after an hour gets `FENCED` and drops its result |
| CP-144 | A fenced result is discarded. Its tokens are reported as `wasted_tokens` and do not count against the token budget twice: the reservation of the step is settled once |
| CP-145 | The lease table is in memory. After a coordinator restart, all open turns are orphans (section 8.2), and new leases have a higher `run_epoch` |
| CP-146 | The node ID comes from the client certificate. A token presented by another node is `FENCED` |

**Why no result is committed twice.** There is one coordinator per run (file lock and `lease_epoch`), and it holds one current token per step. Tokens only grow. Among all submissions for a step, at most one meets the current token while the step is `Leased`, because the acceptance itself ends that state. A partitioned worker can waste its own time and nothing else.

| Situation | What happens |
| :--- | :--- |
| Worker sleeps with 4 leases | They expire after 6 s and go to other nodes with `lease_epoch + 1`. On waking, it is fenced |
| Network splits, both sides run | The coordinator side reassigns. The worker's submissions fail, then are fenced |
| Coordinator is killed | New process, higher `run_epoch`. All old tokens are fenced |
| Answer to a submit is lost | The worker repeats it: `DUPLICATE` |
| Two Macs finish the same step | The current token wins. The other is fenced |

### 9.2 Adapter versions and staleness

During training, adapters change while turns are running. Every step carries the policy that made it.

```rust
/// In `localrsi-types`. Stored with each model step and copied into each rollout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicyTag {
    pub base_weights_hash: ContentHash,
    /// `None` is the base model.
    pub adapter_hash: Option<ContentHash>,
    /// 0 is the base model. Grows by one per broadcast.
    pub adapter_version: u64,
}
```

```text
lag(trajectory) = v_trainer - min over its model steps of adapter_version             max_lag = 2 (FR-081)
```

| Condition, checked when the trainer takes a batch | Action | Counter |
| :--- | :--- | :--- |
| `base_weights_hash` differs | Refuse the batch | `wrong_base` |
| lag > `max_lag` | Drop | `stale_dropped` |
| lag ≤ `max_lag`, and `exp(Σ log ρ_t) > 3` over the trajectory | Drop (TR-41) | `ratio_dropped` |
| lag ≤ `max_lag` | Train. `ρ_t = π_now / π_v(t)` with the version of **that step**, clipped to `[1 - ε, 1 + ε]`, ε = 0.2, in the surrogate objective (TR-31) | `lag_histogram` |
| Log-probability drift of the node above 0.05 | Recompute `π_v` on the trainer (TR-42) | `recomputed` |

A trajectory can mix versions. The minimum decides, because one old step is enough to make the ratio unreliable.

**Broadcast without a stall**

```text
1  publish(v + 1)        nodes fetch, check blake3, load it next to v. Nothing changes yet
2  next epoch close      current := v + 1 if at least one node has it loaded
3  drain, at most 30 s   agents with a warm mark may still be granted on v, by CP-33.
                         All others are granted on v + 1, on nodes that hold it
4  switch                all grants on v + 1. kv stamps cleared. Affinity by the new prefix[1]
5  unload v              when its last lane ended
```

| Rule | Requirement |
| :--- | :--- |
| CP-147 | A turn in flight finishes on its adapter (FR-037). An adapter change never cancels a turn |
| CP-148 | After the switch every prefix is cold. Grants stay limited by the prompt-builder permits, and shared levels 1 and 2 are sent first by letting one agent per island go ahead until its first token. The others then find the shared prefix in the cache |
| CP-149 | A node that still holds only `v` gets no turn after step 3. If it is 2 versions behind, it syncs before it can claim (ARC-60) |
| CP-150 | In `discover` the adapter is fixed for the whole run. A promotion by another process has no effect on it, because the adapter hash is part of every `input_hash` |

---

## 10. Operator control

```rust
/// In `localrsi-types`, because `localrsi-tui` sees only that crate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum ControlCommand {
    Pause,
    Resume,
    /// Multiplies the island's bandit share. 1_000..=4_000 thousandths, 1..=64 epochs.
    BoostIsland { island: u32, factor_milli: u32, epochs: u32 },
    /// No new allotments. `None` lasts until a `BoostIsland` for the same island.
    MuteIsland { island: u32, epochs: Option<u32> },
    /// 1..=TierPlan::slots.
    SetLlmConcurrency { lanes: u32 },
    /// Ends `Scout` now and `Challenge` when open candidates are decided.
    TriggerEarlyFreeze,
    /// Finishes turns in flight, commits, pauses and exits. `--resume` continues.
    DrainGracefully,
    DumpDiagnostics,
}
```

| Command | Takes effect | Kind | Phases | Exact behavior |
| :--- | :--- | :--- | :--- | :--- |
| `Pause` | At once | Timing | All | No grants. Turns in flight finish. Status `Paused` |
| `Resume` | At once | Timing | All | Grants again. Breakers are probed first |
| `BoostIsland` | Next epoch close | **Steering** | Scout | `share_i` is multiplied, all shares are normalized again, and no share falls below `ε_min` |
| `MuteIsland` | Next epoch close | **Steering** | Scout | Agents finish their rung. Refused for the last active island |
| `SetLlmConcurrency` | At once | Timing | Scout, Challenge | A lower value lets lanes run out. A higher one is limited by memory plan and breaker |
| `TriggerEarlyFreeze` | At once | **Stop** | Scout, Challenge | Scouts stop, recorded per agent. Candidates get their Skeptics, then `Freeze` |
| `DrainGracefully` | At once | Timing | All | At most 60 s. What is still running then is cancelled and is an orphan for the next start |
| `DumpDiagnostics` | At once | None | All | Writes `diagnostics-<lsn>.json`: state counts, flows and deficits, lanes, breakers, ledger by component, last 256 events. IDs, numbers and schema names only |

**Path.** Client → `ControlPort::submit(CommandEnvelope)` → ingress → `apply_event(Operator { .. })` → group commit → acknowledgment. A command is therefore ordered with all other events, and the answer comes after it is durable.

```rust
pub struct CommandEnvelope { pub command_id: u64, pub actor: CommandActor, pub command: ControlCommand }
pub enum CommandActor { Tui, Signal, Governor }
pub enum CommandAck {
    Applied { lsn: u64 },
    /// Steering: used by the close of this epoch.
    Scheduled { lsn: u64, epoch: u32 },
    Refused { reason: CommandRefusal },
}
pub enum CommandRefusal { WrongPhase, UnknownIsland, OutOfRange, LastIsland, Frozen, Busy, Conflict }
```

| Rule | Requirement |
| :--- | :--- |
| CP-160 | Every command is recorded twice in one transaction, accepted or refused: in `control_log` for replay, and in `run_events` as `operator_command` for people. The second has the actor, the command, the answer and the epoch |
| CP-161 | `command_id` makes a repeated command harmless, however old it is. `control_commands` in `state.db` holds `(run, actor, command_id, digest of the command, answer)`, written in the transaction of the command. The same command gets the stored answer. Another command under the same ID is refused as `Conflict`. The reducer keeps the newest 64 answers, which only saves the lookup |
| CP-162 | After the freeze only `Pause`, `Resume`, `DrainGracefully` and `DumpDiagnostics` are accepted. Others return `Frozen`. What was certified cannot be steered |
| CP-163 | Steering commands appear in `transcripts.jsonl`, so a replay repeats them. The report states that a run was steered and how often |
| CP-164 | Commands come from the TUI of the owning process and from signals: the first `SIGINT` or `SIGTERM` is `DrainGracefully`, the second within 10 s cancels at once. `serve` stays read-only (FR-094) |
| CP-165 | Commands cannot harm the statistics. An operator sees Discovery results only, everything tested is in M, and the Vault opens after the last command that matters |

---

## 11. Deterministic simulation

### 11.1 Design

The reducer has no I/O, so a simulation can drive the production reducer and scheduler, not a copy. Everything around it is simulated in one thread.

```rust
/// `crates/localrsi-swarm/src/sim/`, compiled under `cfg(test)`. It has to be inside the crate,
/// because it drives private items: the production `apply_event`, scheduler and `close_epoch`.
/// Queries go through the production `flight::step` of `localrsi-sql-vault`.
pub struct SimWorld {
    now: UnixMillis,                              // virtual, moves only between events
    heap: BinaryHeap<Reverse<(UnixMillis, u64, SimEvent)>>,     // ties by insertion number
    rng: SimRng,                                  // one ChaCha8 stream per component
    disk: SimDisk,                                // committed rows, and the position of the last barrier
    coordinator: SimCoordinator,
    llm: SimLlm,                                  // latency, prefix cache as an LRU over tokens, faults
    sql: SimSql,                                  // latency, singleflight machine, execution counts
    sandbox: SimSandbox,
    verifier: SimVerifier,                        // planted truth: which claims are real
    vault: SimVault,                              // counts and time-stamps every access
    observer: SimObserver,                        // reads at its own pace
    cluster: Option<SimCluster>,                  // workers with own clocks, partitions, sleep
    faults: FaultProfile,
    oracle: Oracle,                               // the 12 invariants
}

pub struct SimCoordinator {
    state: SwarmState,                            // lost at a crash
    batches: [Batch; 2],                          // lost at a crash
    durable_lsn: u64,
}

#[derive(Debug, Clone)]
pub struct FaultProfile {                         // chances in units of 1/10_000
    pub llm_latency_ms: (u32, u32),               // log-uniform between p1 and p99
    pub llm_stall: u16,
    pub llm_transient: u16,
    pub llm_oom: u16,
    pub llm_outage: Option<(u64, u64)>,           // from, until
    pub sql_failure: u16,
    pub sql_latency_ms: (u32, u32),
    pub sandbox_kill: u16,
    pub crashes: CrashPlan,                       // None | AtLsn(Vec<u64>) | Random { per_10k_events, power_loss_share }
    pub observer_lag_ms: (u32, u32),
    pub node_partition: u16,
    pub clock_jump: u16,
    pub duplicate_completion: u16,
    pub late_completion: u16,
}
```

| Profile | Main settings | Seeds in CI | Nightly |
| :--- | :--- | :--- | :--- |
| `calm` | No faults | 32 | 500 |
| `default` | LLM 200 ms to 30 s, 1% stall, 3% transient; SQL **10% failures**; sandbox **5% kills**; one crash per 20,000 events, 1 in 4 a power loss; observer lag 0 to 5 s | 128 | 5,000 |
| `hostile` | 10% stall, 20% transient, one 10-minute outage, a crash per 2,000 events, duplicates and late completions 2% | 64 | 3,000 |
| `cluster` | 4 workers, 5% partitions, sleeps, adapter broadcasts | 32 | 1,500 |

**One step**

```text
pop the earliest event;  now := its time
if it is a crash:    drop state and batches; disk := rows up to durable_lsn, or up to the last barrier
                     for a power loss; run the recovery of section 8.1; check INV-09
else:                feed it to the coordinator exactly like the real loop (section 2.5)
commits take a drawn time; effects are released when their batch is durable; each effect draws its
latency and fate and is pushed back on the heap
the oracle checks the cheap invariants after every event and all of them at every epoch close
```

An empty heap with live agents is a deadlock by definition: nothing will ever happen again.

**Speed.** A run of 1,000 agents has about 77,000 events. To finish in 2 s of real time, an event may cost 26 µs, including its share of epoch closes and state hashes **[target]**. The simulation has no `tokio`, no SQLite, no JSON and no text: `SimLlm` returns typed actions. Test `dst_1000_agents_under_2s` runs `default` in release mode on the reference machine of `06`. It fails above 2 s there and is informational elsewhere.

**What a simulation cannot show**, and what covers it instead:

| Gap | Covered by |
| :--- | :--- |
| Real SQLite, WAL and file locks | `recovery_kill9`: a child process with a real `state.db`, killed at 200 random points (NFR-025) |
| Real memory | `SYS-1`, `SYS-8`. In the simulation, INV-04 checks the ledger only |
| Real `tokio` scheduling of the singleflight shell | `singleflight_stress`: 10,000 random joins and drops on the multi-threaded runtime |
| The production lease table. It is in `localrsi-cluster`, which `localrsi-swarm` cannot import (ARC-03), so `SimCluster` implements the token rule again | Property test `lease_model` in `localrsi-cluster`: random claims, expiries, restarts and late results against the same rule |
| Real servers | `B2`, `SYS-7` |

### 11.2 Invariants

| ID | Type | Invariant | Check |
| :--- | :--- | :--- | :--- |
| INV-01 | Liveness | **No deadlock.** While an agent is live and the run is not paused, an event is pending | After every event |
| INV-02 | Liveness | **No livelock.** Some turn is applied or some agent ends within every 10 minutes of virtual time in which a backend is up. Every run ends within `4 × ideal time + outages` | Every epoch, end |
| INV-03 | Liveness | **No starvation.** A ready turn waits at most the bound `W` of section 3.6. Every unmuted island gets the places of CP-58 | At each grant, every epoch |
| INV-04 | Safety | **Memory.** The ledger stays below 40 MB, and every collection within its bound | After every event |
| INV-05 | Safety | **Exact M.** `m_run` = distinct hypotheses in the oracle's own set = rows in `hypotheses` = `vault_tests` after the charge. It never falls. Each result an agent saw was registered before | Each result, epoch, crash, end |
| INV-06 | Safety | **Closed Vault.** `SimVault` has no access before the freeze is durable and charged, exactly one evaluation per finalist and opening, and no agent event afterwards | Every access, end |
| INV-07 | Safety | **Isolation.** A Skeptic's prompt contains no marker planted in Scout text, aliases, comments or cards. No prompt contains a marker planted in Vault values | Every prompt |
| INV-08 | Safety | **Singleflight.** At most one execution per key and generation at a time. Every waiter that stays gets a result. A query is cancelled only at 0 waiters. A key does not run again while its result is in either memo tier | Every flight event |
| INV-09 | Safety | **Recovery.** State after recovery = state at the last durable `lsn`. No committed step is lost, no outcome is applied twice, and `settled + reserved` matches the sum over steps | Each crash |
| INV-10 | Safety | **Replay.** Applying the finished log to an empty state gives the same `state_hash` at every epoch. A run from its transcripts, with other latencies and other lanes, gives the same `search_hash`, M and `freeze_hash` | End |
| INV-11 | Safety | **Conservation.** Lanes, builders, ingress permits and reservations in use equal the effects in flight, and are 0 at the end. Each dispatched turn ends once. No illegal event occurs | After every event, end |
| INV-12 | Safety | **Independence and fencing.** The event log is equal with a fast, a stalled and no observer. No fenced lease result is applied | Paired run, every submit |

INV-10 needs a second pass with different timing. INV-12 needs a third. Both run on one seed in 8.

### 11.3 Testing the tests

A harness that never fails proves nothing. `dst_mutants` switches on one fault at a time and requires that the named invariant reports it within 64 seeds. The switches exist under `cfg(test)` only. For logic of another crate, the fault is in the simulated shell around it.

| Mutant | Must be found by |
| :--- | :--- |
| Free a lane on cancel instead of on `TurnEnded` | INV-11 |
| Release effects before the commit | INV-09 |
| Register a hypothesis after its result | INV-05 |
| Fold turns in arrival order instead of `StepId` order | INV-10 |
| Join a flight that is being cancelled | INV-08 |
| Skip the ageing and the affinity limit | INV-03 |
| Accept any token for a leased step | INV-12 |
| Pass `Claim::statement` to the Skeptic | INV-07 |
| Open the Vault before the charge | INV-06 |
| Forget to re-arm the timer in `Backoff` | INV-01 |

**A failure report** has the seed, the profile, the invariant, the first violating `lsn` and the last 50 events. `DST_SEED=<n> DST_PROFILE=<name> cargo test -p localrsi-swarm sim::` repeats it exactly. Before reporting, the harness shortens the case: fewer agents, then fewer faults, as long as the same invariant fails. A seed that found a bug is added to `src/sim/regressions.txt` and runs in every CI build. `cargo test --workspace` runs the CI seeds, so the authoritative command of `CLAUDE.md` covers them.

---

## 12. Contract delta and module map

This section is a proposal. By section 1 of `03`, it becomes a change note `docs/sdlc/changes/CC-<n>.md` that merges alone, with `03` and `localrsi-types` in one commit. This document does not edit either.

### 12.1 Overview

| # | Crate | Change | Version effect | Why |
| :--- | :--- | :--- | :--- | :--- |
| D-1 | `types::swarm` | `SwarmConfig::control: ControlPolicy`, optional | None. Left out of the JSON when default, so existing config hashes do not change | Ablations in `B2` |
| D-2 | `types::swarm` | `CellKey::complexity_band` | `ARCHIVE_CELL` 2 | Fourth archive axis |
| D-3 | `types::swarm` | 6 new `SwarmEventKind` variants | `SWARM_EVENT` 2 | Audit trail, TUI |
| D-4 | `types::control` | New module: commands, snapshot, `ControlPort`, `SnapshotSource` | `SWARM_SNAPSHOT` 1, `CONTROL_COMMAND` 1 | `tui` depends only on `types` |
| D-5 | `types::hardware` | `HostSample`, `HostPort` | None, not stored as a root document | Governor without a new dependency in `swarm` |
| D-6 | `types::data` | `QueryFingerprint`, `DataSource::fingerprint`, `DiscoveryHandle::fingerprint` | `QUERY_FINGERPRINT` 1 | Novelty gate before execution |
| D-7 | `types::inference` | `InferenceBackend::restart` with a default body, `CompletionRequest::hint`, optional | None | Owned servers; node affinity |
| D-8 | `types::cluster` | `PolicyTag` | None | Staleness per step |
| D-9 | `types::store` | `RunStore::frozen`, `VaultLedger::find`, `VaultClaim::tests` | None. `VaultClaim` is not stored | Ticket checks; M manifest |
| D-10 | `sql-vault` | `VaultTicket`, `SealedSql::fingerprint`, module `flight` | None | Sections 6.1, 4.3, 7.1 |
| D-11 | `data-fabric` | `SealedSource::vault` becomes `Box<dyn VaultTicket>`; new field `data_plane` | None | Section 6.1, 7.3 |
| D-12 | `swarm` | `Gate::new` takes a ticket; `SwarmDeps` changes; 2 channel constructors | None | Sections 5.3, 7.4, 10 |
| D-13 | `tui` | `run` takes `Option<LiveView>` | None | Sections 7.4, 10 |
| D-14 | `cluster` | `turn_backend`, 4 RPCs | Proto package stays `v1`: nothing is released | Section 9 |
| D-15 | SQL | `state/0002_control_plane.sql`, `vault_ledger/0002_manifest.sql`, recipes | Migration 2 | Sections 2, 4, 6 |

**What stays inside `localrsi-swarm`:** `AgentSlot`, `ControlEvent`, `SwarmState`, `BlackboardCard`, `SkepticBrief`, the bandits, rungs, flows, breakers and `ControlStore`. No other crate needs them, so `localrsi-types` stays free of logic. `SlotState` of section 2.4 is an alias of `control::AgentActivity`, so that the TUI shows the same 16 states without a second list. The dependency graph of `02` is unchanged, and no crate is added to the workspace. `localrsi-swarm` gains no dependency.

**Two defects in `03` found on the way.** Section 12.4 fixes both.

1. `finish_step` never writes `steps.cached_tokens`, although the column exists and `TokenUsage` has the value. Section 3.3 depends on it after a restart, and so does any report of cache hits.
2. No recipe stores `StepOutcome::Err`. `finish_step` always sets `state = 'ok'`, so a step that failed or was cancelled would stay `started` and be run again after a restart. The new recipe is `fail_step`.

### 12.2 `localrsi-types`

**`schema.rs`**, changed and new constants:

```rust
pub const ARCHIVE_CELL: u32 = 2;
pub const SWARM_EVENT: u32 = 2;
pub const SWARM_SNAPSHOT: u32 = 1;
pub const CONTROL_COMMAND: u32 = 1;
pub const QUERY_FINGERPRINT: u32 = 1;
```

**`lib.rs`**: add `pub mod control;`.

**`swarm.rs`**:

```rust
use crate::control::{BreakerState, CommandActor, CommandAck, ControlCommand};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditKind {
    #[default]
    DiscountedUcb,
    Thompson,
    /// Equal shares. Ablation baseline.
    Equal,
}

/// Search policy (spec `08`). Part of the configuration hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlPolicy {
    pub bandit: BanditKind,
    /// `false` runs every agent to `max_steps`.
    pub pruning: bool,
    pub novelty_gate: bool,
    pub blackboard: bool,
    /// `false` starts all Skeptics in `Challenge`.
    pub eager_skeptics: bool,
}

impl Default for ControlPolicy {
    fn default() -> Self {
        Self {
            bandit: BanditKind::DiscountedUcb,
            pruning: true,
            novelty_gate: true,
            blackboard: true,
            eager_skeptics: true,
        }
    }
}

impl ControlPolicy {
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

// In `SwarmConfig`, as the last field. `migration_interval` gets a new comment:
//     /// Average applied turns per island between two migrations (spec `08`, 4.5).
#[serde(default, skip_serializing_if = "ControlPolicy::is_default")]
pub control: ControlPolicy,

// In `CellKey`, as the last field. Version 1 documents read as band 0.
/// 0..=3, from the number of joins, predicates, groupings and subqueries (spec `08`, 4.2).
#[serde(default)]
pub complexity_band: u8,

/// Why an agent ended before it answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    RungPruned,
    NoveltyStall,
    InvalidActions,
    Security,
    /// Its only parent was refuted.
    Invalidated,
    RunBudget,
    PhaseEnded,
    Operator,
    Shutdown,
}

// New variants of `SwarmEventKind`.
AgentStopped {
    agent_id: AgentId,
    reason: StopReason,
},
EpochClosed {
    epoch: u32,
    turns: u32,
    search_hash: ContentHash,
},
/// The elite was refuted. A `CellImproved` follows if another candidate takes the cell.
CellVacated {
    key: CellKey,
    elite: HypothesisId,
},
Migrated {
    from: u32,
    to: u32,
    elites: Vec<HypothesisId>,
},
BackendChanged {
    route: u32,
    breaker: BreakerState,
    lanes: u32,
},
OperatorCommand {
    command_id: u64,
    actor: CommandActor,
    command: ControlCommand,
    ack: CommandAck,
},
```

**`control.rs`**, new:

```rust
//! Live view of a run and the commands that steer it (spec `08`, sections 7.4 and 10).

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    id::RunId,
    num::MicroUsd,
    swarm::{RunPhase, RunStatus},
    time::UnixMillis,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum ControlCommand {
    Pause,
    Resume,
    /// `factor_milli` in 1_000..=4_000, `epochs` in 1..=64.
    BoostIsland {
        island: u32,
        factor_milli: u32,
        epochs: u32,
    },
    /// `None` lasts until the island is boosted.
    MuteIsland {
        island: u32,
        epochs: Option<u32>,
    },
    SetLlmConcurrency {
        lanes: u32,
    },
    TriggerEarlyFreeze,
    DrainGracefully,
    DumpDiagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandActor {
    Tui,
    Signal,
    Governor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandEnvelope {
    pub schema_version: u32,
    /// Chosen by the sender. A repeated ID returns the first answer, however old it is. With
    /// another command it is refused.
    pub command_id: u64,
    pub actor: CommandActor,
    pub command: ControlCommand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandRefusal {
    WrongPhase,
    UnknownIsland,
    OutOfRange,
    LastIsland,
    Frozen,
    Busy,
    /// The ID was used before, for another command.
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "ack", rename_all = "snake_case")]
pub enum CommandAck {
    Applied { lsn: u64 },
    Scheduled { lsn: u64, epoch: u32 },
    Refused { reason: CommandRefusal },
}

/// Implemented by `localrsi-swarm`, called by `localrsi-tui` and the signal handler.
#[async_trait]
pub trait ControlPort: Send + Sync {
    /// Returns after the command is durable, or at once if it is refused as `Busy`.
    async fn submit(&self, envelope: CommandEnvelope) -> CommandAck;
}

/// All states of an agent. The durable `AgentPhase` is coarser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum AgentActivity {
    #[default]
    Parked,
    Ready,
    Leased,
    Generating,
    AwaitSql,
    AwaitTransform,
    AwaitVerify,
    Backoff,
    AtRung,
    Held,
    Finished,
    Pruned,
    BudgetExhausted,
    Quarantined,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerState {
    #[default]
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLevel {
    #[default]
    Normal,
    Soft,
    Hard,
    Emergency,
}

/// 8 bytes per arena slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AgentCell {
    pub activity: AgentActivity,
    pub skeptic: bool,
    pub island: u8,
    pub rung: u8,
    pub step: u16,
    pub route: u8,
    pub class: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IslandView {
    pub island: u32,
    pub live: u32,
    pub active: u32,
    pub cells: u32,
    /// Thousandths of all compute.
    pub share_milli: u32,
    pub mean_reward_milli: u32,
    pub muted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RouteView {
    pub route: u32,
    pub model: String,
    pub breaker: BreakerState,
    pub lanes: u32,
    pub lanes_busy: u32,
    pub tokens_per_second: u32,
    /// Cached share of prompt tokens over the last 64 turns, in thousandths.
    pub cache_hit_milli: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PoolView {
    pub sql_running: u32,
    pub sql_waiting: u32,
    pub sql_coalesced: u64,
    pub sandbox_running: u32,
    pub verifier_running: u32,
}

/// Newest durable state, for display. Under 40 KB. Contains no vault value and no prompt text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmSnapshot {
    pub schema_version: u32,
    pub run_id: RunId,
    /// Last `run_events.seq` included.
    pub seq: u64,
    pub at: UnixMillis,
    pub phase: RunPhase,
    pub status: RunStatus,
    pub epoch: u32,
    pub m_run: u64,
    pub candidates: u32,
    pub survived: u32,
    pub refuted: u32,
    pub near_rejections: u64,
    pub tokens: u64,
    pub spend: MicroUsd,
    /// 0 to 1_000. Spec `08`, section 4.5.
    pub diversity_milli: u32,
    pub governed_bytes: u64,
    pub memory: MemoryLevel,
    pub islands: Vec<IslandView>,
    pub routes: Vec<RouteView>,
    pub pools: PoolView,
    /// One entry per arena slot in use, in slot order.
    pub agents: Vec<AgentCell>,
}

/// Never blocks the swarm: the implementation clones an `Arc` and holds no lock afterwards.
pub trait SnapshotSource: Send + Sync {
    fn latest(&self) -> Arc<SwarmSnapshot>;
}
```

**`hardware.rs`**, added:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

/// `None` means the platform cannot report the value, and rules based on it are off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HostSample {
    pub rss_bytes: Option<u64>,
    /// Memo cache, query pools, Arrow results and in-process models.
    pub data_plane_bytes: u64,
    pub available_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
    pub free_disk_bytes: Option<u64>,
    pub thermal: Option<ThermalState>,
    pub on_battery: Option<bool>,
    pub battery_percent: Option<u8>,
}

/// Implemented by `localrsi-cli` from `localrsi-probe` and the data plane.
pub trait HostPort: Send + Sync {
    /// Blocking, below 5 ms. Called through `spawn_blocking`.
    fn sample(&self) -> HostSample;
    /// Limits the in-memory memo tier to this share of its budget, 0 to 100, and evicts.
    fn limit_memo(&self, percent: u8);
}
```

**`data.rs`**, added:

```rust
/// Identity and shape of a query, computed while it is sealed and before it runs.
/// Contains no split predicate, cutoff or salt, so it may be compared and stored freely.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryFingerprint {
    pub schema_version: u32,
    pub sealed_hash: ContentHash,
    pub memo_key: ContentHash,
    /// Sorted.
    pub tables: Vec<TableRef>,
    /// Rendered from the AST before the split predicate is added. Aliases are `t1`, `c1` and so
    /// on, comments are gone. This is the SQL a Skeptic sees.
    pub canonical_sql: Redacted<String>,
    /// Hash of the sorted `(column, operator, type)` triples, without literals.
    pub predicate_shape: u64,
    /// Hash of the sorted grouping columns.
    pub grouping: u64,
    /// SimHash over AST tokens. Literals are rounded to 2 significant digits or their month.
    pub sketch: u64,
    /// `(tables - 1) + predicate atoms + grouping columns + 2 * subqueries`.
    pub complexity: u16,
}

// In `trait DataSource`:
/// Seals without executing. The same text gives the same fingerprint as `query` would use.
async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError>;

// In `impl DiscoveryHandle`:
pub async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError> {
    self.0.fingerprint(request).await
}
```

**`inference.rs`**, added:

```rust
/// Placement only. Never hashed, and never changes the generated text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementHint {
    /// Turns of one agent prefer one node.
    pub affinity: AgentId,
    /// Cumulative prefix hashes, most shared first.
    pub prefix: [u64; 4],
    pub warm: bool,
}

// In `CompletionRequest`, as the last field:
#[serde(default, skip_serializing_if = "Option::is_none")]
pub hint: Option<PlacementHint>,

// In `trait InferenceBackend`:
/// Restarts a server that this process started. The default is for servers of the user.
async fn restart(&self) -> Result<(), InferenceError> {
    Err(InferenceError::Unsupported {
        capability: "restart".to_owned(),
    })
}
```

**`cluster.rs`**, added: `PolicyTag` exactly as in section 9.2.

**`store.rs`**, added:

```rust
// In `trait RunStore`:
/// The commitment stored by `freeze`, with its hash checked. `None` before the freeze.
async fn frozen(&self, run_id: RunId) -> Result<Option<FrozenFinalists>, StoreError>;

// In `VaultClaim`, as the last field:
/// Every hypothesis of the run, sorted. Its length MUST equal `m_run`. A specializer
/// comparison has one entry, `HypothesisId::derive(&[&freeze_hash.0])`.
pub tests: Vec<HypothesisId>,

// In `trait VaultLedger`:
/// Reads a charge without making one.
async fn find(&self, freeze_hash: ContentHash) -> Result<Option<VaultCharge>, StoreError>;
```

**Hash domains**, added to section 2 of `03`: `localrsi.prefix.v1`, `localrsi.nonce.v1`, `localrsi.card.v1`, `localrsi.transcript.v1` (rolling head: previous head, blob hash), `localrsi.control.v1` (chain: previous hash, `lsn`, `at`, kind, body), `localrsi.state.v1`, `localrsi.search.v1`.

### 12.3 Other public surfaces

**`localrsi-sql-vault`**: trait `VaultTicket` exactly as in section 6.1, `pub mod flight` exactly as in section 7.1, and:

```rust
impl SealedSql {
    #[must_use]
    pub fn fingerprint(&self) -> &QueryFingerprint;
}
```

**`localrsi-data-fabric`**:

```rust
pub struct SealedSource {
    pub report: VaultSplitReport,
    pub discovery: DiscoveryHandle,
    pub folds: Vec<FoldSources>,
    /// Unopened. Moved into the gate by `localrsi-cli`.
    pub vault: Box<dyn VaultTicket>,
    pub data_plane: DataPlane,
}

/// Memory account of queries and the memo cache.
#[derive(Clone)]
pub struct DataPlane {
    /* private */
}

impl DataPlane {
    #[must_use]
    pub fn resident_bytes(&self) -> u64;
    pub fn limit_memo(&self, percent: u8);
}
```

**`localrsi-swarm`**:

```rust
impl Gate {
    /// Opens nothing. The vault is opened inside `certify` and `compare`, after the charge.
    #[must_use]
    pub fn new(
        ticket: Box<dyn VaultTicket>,
        stores: Stores,
        lease: Lease,
        verifier: Arc<dyn Verifier>,
    ) -> Self;
}

/// One place that can generate text.
pub struct Route {
    pub backend: Arc<dyn InferenceBackend>,
    pub adapter: Option<LoraAdapterRef>,
    /// Upper bound: `min(TierPlan::slots, measured knee)`, or the worker's lanes.
    pub max_lanes: u32,
    /// Relative cost of a decoded token, in thousandths, from the probe receipt (CP-63).
    pub cost_milli: u32,
    /// `false` keeps Skeptics off this route.
    pub falsify: bool,
}

pub struct SwarmDeps {
    pub stores: Stores,
    pub lease: Lease,
    pub discovery: DiscoveryHandle,
    /// 1 to 8, in a fixed order.
    pub routes: Vec<Route>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub verifier: Arc<dyn Verifier>,
    pub redactor: Arc<dyn Redactor>,
    pub clock: Arc<dyn Clock>,
    pub host: Arc<dyn HostPort>,
    /// 32 bytes from the operating system. Used when the run is created, then read from the log.
    pub nonce_key: [u8; 32],
    pub events: broadcast::Sender<SwarmEvent>,
    pub snapshots: SnapshotWriter,
    pub commands: CommandInbox,
}

/// Both halves are created by the composition root.
pub fn snapshot_channel(run_id: RunId) -> (SnapshotWriter, Arc<dyn SnapshotSource>);
pub fn command_channel() -> (Arc<dyn ControlPort>, CommandInbox);

pub struct SnapshotWriter {
    /* private: watch::Sender<Arc<SwarmSnapshot>> */
}
pub struct CommandInbox {
    /* private */
}
```

`discover(config, deps, gate, cancel)` and `Stores` keep their public form. `Stores` gets one private field, the internal store below.

```rust
/// Internal to `localrsi-swarm`. SQLite and Postgres implement it next to `RunStore`.
#[async_trait]
pub(crate) trait ControlStore: Send + Sync {
    /// Writes one batch in one transaction, after the fence. Returns the last durable `lsn`.
    async fn commit(&self, lease: &Lease, batch: &Batch) -> Result<u64, StoreError>;
    /// Rows with `lsn > after`, ascending, at most `limit`.
    async fn control_log(&self, run: RunId, after: u64, limit: u32) -> Result<Vec<LogRow>, StoreError>;
    async fn epochs(&self, run: RunId) -> Result<Vec<EpochRow>, StoreError>;
}

pub(crate) struct Batch {
    pub(crate) log: Vec<LogRow>,
    pub(crate) rows: Vec<RowOp>,
    pub(crate) blobs: Vec<Blob>,
    pub(crate) events: Vec<SwarmEventKind>,
    pub(crate) barrier: bool,
}

pub(crate) enum RowOp {
    PutAgent(AgentSnapshot, AgentExtra),
    OpenStep(StepIntent, StepExtra),
    /// `Ok` runs `finish_step`, `Err` runs `fail_step`. A stopped step is an `Err` of class
    /// `Cancelled` with code `swarm.stopped.<reason>`.
    FinishStep { step: StepId, outcome: StepOutcome, tool_deadline: bool },
    /// The whole turn is finished. `step` is its model step.
    ApplyTurn { step: StepId, epoch: u32 },
    Register { id: HypothesisId, claim: Box<Claim>, implicit: Vec<HypothesisId> },
    PutHypothesis(Box<HypothesisCandidate>),
    OfferElite(ArchiveCell),
    VacateCell { key: CellKey, elite: HypothesisId },
    PutCard(CardRow),
    CloseEpoch(EpochRow),
    PutReceipt(StoredReceipt),
}
```

The step methods of `RunStore` stay for `specialize` and `train`. In `discover`, the coordinator writes through `ControlStore` only.

**`localrsi-tui`**:

```rust
pub struct LiveView {
    pub events: broadcast::Receiver<SwarmEvent>,
    pub snapshots: Arc<dyn SnapshotSource>,
    pub control: Arc<dyn ControlPort>,
    pub shutdown: Shutdown,
}

/// Completes when the run was cancelled or has failed: the view then gives the terminal back.
pub type Shutdown = Pin<Box<dyn Future<Output = ()> + Send>>;

/// With `live = None` it follows a run of another process from the store, read-only.
pub async fn run(
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    live: Option<LiveView>,
) -> std::io::Result<()>;

/// Heap bytes of the observatory of this process, for section 7.3.
pub fn resident_bytes() -> u64;
```

**`localrsi-cluster`**:

```rust
impl Coordinator {
    /// All ready workers as one backend. `run_epoch` is `Lease::epoch` of the run.
    #[must_use]
    pub fn turn_backend(&self, model: ModelDescriptor, run_epoch: u64) -> Arc<dyn InferenceBackend>;
}
```

### 12.4 SQL

**`crates/localrsi-swarm/migrations/state/0002_control_plane.sql`**

```sql
-- Spec 08. No released version has written `archive_cells`, so it is replaced, not converted.
DROP TABLE archive_cells;
CREATE TABLE archive_cells (
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    island           INTEGER NOT NULL CHECK (island >= 0),
    entity           TEXT    NOT NULL,
    measure_family   TEXT    NOT NULL,
    method           TEXT    NOT NULL,
    effect_band      INTEGER NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    complexity_band  INTEGER NOT NULL CHECK (complexity_band BETWEEN 0 AND 3),
    schema_version   INTEGER NOT NULL CHECK (schema_version >= 2),
    elite            BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score            REAL    NOT NULL,
    visits           INTEGER NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band, complexity_band)
) STRICT, WITHOUT ROWID;

ALTER TABLE agents ADD COLUMN archetype TEXT NOT NULL DEFAULT 'hypothesis_scout' CHECK (archetype IN
    ('hypothesis_scout', 'feature_engineer', 'anomaly_hunter', 'causal_prober', 'skeptic'));
ALTER TABLE agents ADD COLUMN rung INTEGER NOT NULL DEFAULT 0 CHECK (rung BETWEEN 0 AND 2);
ALTER TABLE agents ADD COLUMN stop_reason TEXT CHECK (stop_reason IN
    ('rung_pruned', 'novelty_stall', 'invalid_actions', 'security', 'invalidated', 'run_budget',
     'phase_ended', 'operator', 'shutdown'));

ALTER TABLE steps ADD COLUMN visible_epoch INTEGER CHECK (visible_epoch >= 0);
ALTER TABLE steps ADD COLUMN applied_epoch INTEGER CHECK (applied_epoch > visible_epoch);
ALTER TABLE steps ADD COLUMN tool_deadline INTEGER NOT NULL DEFAULT 0 CHECK (tool_deadline IN (0, 1));
-- PolicyTag of a model step.
ALTER TABLE steps ADD COLUMN base_weights_hash BLOB CHECK (length(base_weights_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_hash BLOB CHECK (length(adapter_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_version INTEGER NOT NULL DEFAULT 0 CHECK (adapter_version >= 0);
CREATE INDEX steps_by_epoch ON steps (run_id, applied_epoch, step_id) WHERE applied_epoch IS NOT NULL;

-- The input of the reducer. Replaying it rebuilds the state.
CREATE TABLE control_log (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    lsn        INTEGER NOT NULL CHECK (lsn >= 1),
    at_ms      INTEGER NOT NULL,
    epoch      INTEGER NOT NULL CHECK (epoch >= 1),
    kind       TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (json_valid(body_json)),
    chain      BLOB    NOT NULL CHECK (length(chain) = 32),
    PRIMARY KEY (run_id, lsn)
) STRICT, WITHOUT ROWID;

CREATE TABLE epochs (
    run_id         BLOB    NOT NULL REFERENCES runs (run_id),
    epoch          INTEGER NOT NULL CHECK (epoch >= 1),
    closed_lsn     INTEGER NOT NULL CHECK (closed_lsn >= 1),
    closed_by      TEXT    NOT NULL CHECK (closed_by IN ('turns', 'time', 'idle', 'phase', 'operator', 'memory')),
    turns          INTEGER NOT NULL CHECK (turns >= 0),
    -- Inputs that come from the machine (CP-19a).
    active_target  INTEGER NOT NULL CHECK (active_target >= 0),
    routes_up      INTEGER NOT NULL CHECK (routes_up >= 0),
    islands_held   INTEGER NOT NULL CHECK (islands_held >= 0),
    state_hash     BLOB    NOT NULL CHECK (length(state_hash) = 32),
    search_hash    BLOB    NOT NULL CHECK (length(search_hash) = 32),
    PRIMARY KEY (run_id, epoch)
) STRICT, WITHOUT ROWID;

CREATE TABLE blackboard_cards (
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    card_id          BLOB    NOT NULL CHECK (length(card_id) = 16),
    partition        TEXT    NOT NULL CHECK (partition IN ('discovery', 'fit')),
    kind             TEXT    NOT NULL CHECK (kind IN
                         ('etl_outage', 'confounder', 'leaky_column', 'dead_join', 'null_area', 'verified')),
    body_json        TEXT    NOT NULL CHECK (json_valid(body_json) AND length(body_json) <= 512),
    receipt_hash     BLOB    NOT NULL REFERENCES verification_receipts (receipt_hash),
    island           INTEGER NOT NULL CHECK (island >= 0),
    support          INTEGER NOT NULL CHECK (support >= 1),
    created_epoch    INTEGER NOT NULL CHECK (created_epoch >= 1),
    confirmed_epoch  INTEGER NOT NULL CHECK (confirmed_epoch >= created_epoch),
    evicted_epoch    INTEGER,
    PRIMARY KEY (run_id, card_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER control_log_no_update BEFORE UPDATE ON control_log
BEGIN SELECT RAISE(ABORT, 'control_log is append-only'); END;
CREATE TRIGGER control_log_no_delete BEFORE DELETE ON control_log
BEGIN SELECT RAISE(ABORT, 'control_log is append-only'); END;
CREATE TRIGGER epochs_no_update BEFORE UPDATE ON epochs
BEGIN SELECT RAISE(ABORT, 'epochs is append-only'); END;
CREATE TRIGGER epochs_no_delete BEFORE DELETE ON epochs
BEGIN SELECT RAISE(ABORT, 'epochs is append-only'); END;

-- After the freeze nothing new may enter the search (CP-77). Status updates of existing
-- hypotheses stay possible. An upsert of an existing row also fires BEFORE INSERT, hence the
-- second condition.
CREATE TRIGGER hypotheses_closed BEFORE INSERT ON hypotheses
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
 AND NOT EXISTS (SELECT 1 FROM hypotheses WHERE hypothesis_id = NEW.hypothesis_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: M is final'); END;
CREATE TRIGGER agents_closed BEFORE INSERT ON agents
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
 AND NOT EXISTS (SELECT 1 FROM agents WHERE agent_id = NEW.agent_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: no new agent'); END;
CREATE TRIGGER steps_closed BEFORE INSERT ON steps
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: no new step'); END;
CREATE TRIGGER archive_closed BEFORE INSERT ON archive_cells
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: archive is final'); END;
CREATE TRIGGER cards_closed BEFORE INSERT ON blackboard_cards
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: blackboard is closed'); END;

-- A freeze of a discovery run needs a quiet run and the exact count (CP-84). A specializer
-- comparison has no hypotheses and is not checked here.
CREATE TRIGGER freezes_need_quiet BEFORE INSERT ON freezes
WHEN (SELECT command FROM runs WHERE run_id = NEW.run_id) = 'discover'
 AND (EXISTS (SELECT 1 FROM steps WHERE run_id = NEW.run_id AND state = 'started')
      OR NEW.m_run <> (SELECT COUNT(*) FROM hypotheses WHERE run_id = NEW.run_id)
      OR NEW.m_run <> (SELECT m_run FROM runs WHERE run_id = NEW.run_id))
BEGIN SELECT RAISE(ABORT, 'open steps or wrong M at the freeze'); END;
```

**`crates/localrsi-swarm/migrations/vault_ledger/0002_manifest.sql`**

```sql
-- Which tests a charge stands for. Written in the transaction of the charge, before it.
CREATE TABLE vault_tests (
    freeze_hash    BLOB NOT NULL CHECK (length(freeze_hash) = 32)
                   REFERENCES vault_charges (freeze_hash) DEFERRABLE INITIALLY DEFERRED,
    hypothesis_id  BLOB NOT NULL CHECK (length(hypothesis_id) = 16),
    PRIMARY KEY (freeze_hash, hypothesis_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER vault_charges_counted BEFORE INSERT ON vault_charges
WHEN NEW.m_run <> (SELECT COUNT(*) FROM vault_tests WHERE freeze_hash = NEW.freeze_hash)
BEGIN SELECT RAISE(ABORT, 'm_run differs from the manifest'); END;
CREATE TRIGGER vault_tests_closed BEFORE INSERT ON vault_tests
WHEN EXISTS (SELECT 1 FROM vault_charges WHERE freeze_hash = NEW.freeze_hash)
BEGIN SELECT RAISE(ABORT, 'this freeze is already charged'); END;
CREATE TRIGGER vault_tests_no_update BEFORE UPDATE ON vault_tests
BEGIN SELECT RAISE(ABORT, 'vault_tests is append-only'); END;
CREATE TRIGGER vault_tests_no_delete BEFORE DELETE ON vault_tests
BEGIN SELECT RAISE(ABORT, 'vault_tests is append-only'); END;
```

**`recipes.sql`**, new and changed:

```sql
-- name: open_step
-- Changed: the visible epoch and the policy tag. For a tool step the epoch and both hashes are
-- NULL and adapter_version is 0. `specialize` and `train` have no epochs and pass NULL.
INSERT INTO steps (step_id, run_id, agent_id, step_index, kind, input_hash, state, reserved_spend, reserved_tokens, started_ms,
                   visible_epoch, base_weights_hash, adapter_hash, adapter_version)
VALUES (:step, :run, :agent, :step_index, :kind, :input_hash, 'started', :spend, :tokens, :now,
        :visible_epoch, :base_weights_hash, :adapter_hash, :adapter_version);

-- name: finish_step
-- Changed: cached_tokens and tool_deadline are written.
UPDATE steps SET state = 'ok', output_hash = :output_hash, prompt_tokens = :prompt_tokens, cached_tokens = :cached_tokens,
                 completion_tokens = :completion_tokens, spend = :actual_spend, tool_deadline = :tool_deadline,
                 finished_ms = :now
WHERE step_id = :step AND state = 'started'
RETURNING step_id;

-- name: fail_step
-- New. For StepOutcome::Err. Runs after settle_run, or after charge_abandoned when the usage is
-- unknown. :error is the JSON of ErrorReport.
UPDATE steps SET state = 'error', error_json = :error, prompt_tokens = :prompt_tokens, cached_tokens = :cached_tokens,
                 completion_tokens = :completion_tokens, spend = :actual_spend, tool_deadline = :tool_deadline,
                 finished_ms = :now
WHERE step_id = :step AND state = 'started'
RETURNING step_id;

-- name: apply_turn
-- New. A turn may end long after its model step, so the epoch is written separately, once.
UPDATE steps SET applied_epoch = :epoch
WHERE step_id = :step AND kind = 'model' AND state <> 'started' AND applied_epoch IS NULL
RETURNING step_id;

-- name: offer_elite
-- Changed: complexity_band is part of the key.
INSERT INTO archive_cells (run_id, island, entity, measure_family, method, effect_band, complexity_band, schema_version, elite, score)
VALUES (:run, :island, :entity, :family, :method, :band, :complexity, 2, :elite, :score)
ON CONFLICT (run_id, island, entity, measure_family, method, effect_band, complexity_band) DO UPDATE SET
    visits = archive_cells.visits + 1,
    elite = CASE WHEN excluded.score > archive_cells.score
                   OR (excluded.score = archive_cells.score AND excluded.elite < archive_cells.elite)
                 THEN excluded.elite ELSE archive_cells.elite END,
    score = CASE WHEN excluded.score > archive_cells.score THEN excluded.score ELSE archive_cells.score END
RETURNING elite;

-- name: vacate_cell
-- No row means the elite was replaced already.
DELETE FROM archive_cells
WHERE run_id = :run AND island = :island AND entity = :entity AND measure_family = :family AND method = :method
  AND effect_band = :band AND complexity_band = :complexity AND elite = :elite
RETURNING score;

-- name: append_control
INSERT INTO control_log (run_id, lsn, at_ms, epoch, kind, body_json, chain)
VALUES (:run, :lsn, :at, :epoch, :kind, :body, :chain);

-- name: close_epoch
INSERT INTO epochs (run_id, epoch, closed_lsn, closed_by, turns, active_target, routes_up, islands_held, state_hash, search_hash)
VALUES (:run, :epoch, :lsn, :closed_by, :turns, :active_target, :routes_up, :islands_held, :state_hash, :search_hash);

-- name: list_test
-- vault-ledger.db. Once per hypothesis, in the transaction of charge_vault and before it.
INSERT INTO vault_tests (freeze_hash, hypothesis_id) VALUES (:freeze, :hypothesis);
```

| Operation | Statements, in one transaction |
| :--- | :--- |
| `ControlStore::commit` | `fence`, `append_control` per event, then the rows of each event with its `append_event`. After a transaction that did not commit, and at the first one, `read_ends` comes after `fence`; between them the writer knows the last numbers itself, as nobody else can write to the file |
| Close of an epoch | `fence`, archive and card rows, agent rows, `close_epoch`; barrier |
| `VaultLedger::charge` | `read_charge`. Without a row: `list_test` per hypothesis, `charge_vault`, `read_charge` |

The statements of a commit wait in this process and go to SQLite together, in as few texts as possible, because a trip to the thread of the connection takes longer than most of them and every lane waits for the end of the commit. A text is either one recipe, 4 or 16 copies of one, or one of 14 fixed sequences (`PHRASES`): the driver keeps each text prepared that it has seen, at up to 200 KB, and free combinations of statements took 60 MB (`11f`, section 10). A statement that must change a row and changes none ends the transaction with its own error, whatever came with it.

Plain writes of one row (`agents`, `blackboard_cards`, receipts) are not listed, as in `03`. Postgres receives the same tables under the mapping of `03` section 7.3. `partition` is a non-reserved word in both dialects.

### 12.5 `cluster.proto`

```proto
// Added to `service Cluster`.
  // Long poll, at most 10 s. An empty answer means no work.
  rpc ClaimTurn(ClaimTurnRequest) returns (ClaimTurnResponse);
  // Every 2 s while leases are held.
  rpc HeartbeatLease(HeartbeatLeaseRequest) returns (HeartbeatLeaseResponse);
  // Idempotent on (step_id, token).
  rpc SubmitTurnResult(SubmitTurnResultRequest) returns (SubmitTurnResultResponse);
  // The worker returns turns it will not finish.
  rpc RevokeLease(RevokeLeaseRequest) returns (RevokeLeaseResponse);

// Fencing token. Compared for equality with the current token of the step.
message LeaseToken {
  uint64 run_epoch = 1;
  uint64 lease_epoch = 2;
}

message ClaimTurnRequest {
  uint32 free_lanes = 1;
  uint64 adapter_version = 2;
  repeated fixed64 prefixes = 3;   // at most 64, newest first
}

message ClaimTurnResponse {
  repeated LeasedTurn turns = 1;   // at most free_lanes
}

message LeasedTurn {
  RolloutTask task = 1;            // task.lease_ms is 6000
  LeaseToken token = 2;
  optional string json_schema = 3;
  bool token_logprobs = 4;
  uint64 deadline_ms = 5;          // duration, not a time of day
}

message HeldLease {
  bytes step_id = 1;
  LeaseToken token = 2;
  uint32 tokens_generated = 3;
}

message HeartbeatLeaseRequest {
  repeated HeldLease leases = 1;
}

message HeartbeatLeaseResponse {
  repeated LeaseVerdict verdicts = 1;   // same order as the request
}

enum LeaseVerdict {
  LEASE_VERDICT_UNSPECIFIED = 0;   // treated as FENCED
  LEASE_VERDICT_HELD = 1;
  LEASE_VERDICT_FENCED = 2;        // stop and discard
}

message SubmitTurnResultRequest {
  bytes step_id = 1;
  LeaseToken token = 2;
  bytes content_hash = 3;          // of_parts("localrsi.blob.v1", [text])
  oneof result {
    TurnOutput output = 4;
    string error_json = 5;         // localrsi_types::error::ErrorReport
  }
}

message TurnOutput {
  string text = 1;                 // redacted by the worker and again by the coordinator
  FinishReason finish = 2;
  uint32 prompt_tokens = 3;
  uint32 cached_prompt_tokens = 4;
  uint32 completion_tokens = 5;
  uint64 adapter_version = 6;      // must equal the version of the task
  optional Rollout trace = 7;      // when token_logprobs was set
}

message SubmitTurnResultResponse {
  SubmitVerdict verdict = 1;
}

enum SubmitVerdict {
  SUBMIT_VERDICT_UNSPECIFIED = 0;
  SUBMIT_VERDICT_ACCEPTED = 1;
  SUBMIT_VERDICT_DUPLICATE = 2;
  SUBMIT_VERDICT_FENCED = 3;
}

message RevokeLeaseRequest {
  repeated HeldLease leases = 1;
  string reason = 2;
}

message RevokeLeaseResponse {}

// Changed: tasks are pulled, so field 1 of CoordinatorMessage (`task`) is removed and reserved.
message CoordinatorMessage {
  reserved 1;
  oneof message {
    AdapterBroadcast adapter = 2;
    Cancel cancel = 3;
    Drain drain = 4;
    CalibrationRequest calibration = 5;
  }
}

message Cancel {
  bytes step_id = 1;
  LeaseToken token = 2;
}
```

`RolloutPool::generate` puts its tasks into the same lease table. `SubmitBatch` stays for finished training batches.

### 12.6 Module map

```text
crates/localrsi-swarm/
├── migrations/
│   ├── state/          0001_init.sql, 0002_control_plane.sql, 0003_control_commands.sql,
│   │                   0004_step_attempts.sql, 0005_attempt_ids.sql, 0006_program_crashes.sql,
│   │                   0007_indexes_of_a_commit.sql
│   ├── vault_ledger/   0001_init.sql, 0002_manifest.sql, 0003_former_lineages.sql,
│   │                   0004_populations.sql, 0005_population_links.sql
│   ├── memo/, project/, postgres/                                      as in 03
├── src/
│   ├── lib.rs              public surface only
│   ├── discover.rs         Stage<P>, Engines, phase driver                          6.1
│   ├── gate.rs             Gate: charge, open, evaluate, certify                    6.1, 6.3
│   ├── report.rs           template report and run receipt                          FR-049
│   ├── core/               PURE: no tokio, sqlx, Clock, std::time, thread or float
│   │   ├── arena.rs        AgentSlot, free list, name table                         2.2
│   │   ├── fsm.rs          transition table                                         2.4
│   │   ├── event.rs        ControlEvent, TurnKey, Effect, EffectBuffer              2.5
│   │   ├── reducer.rs      apply_event, ReducerError                                2.5
│   │   ├── epoch.rs        close_epoch                                              2.6
│   │   ├── state.rs        SwarmState, hypothesis table, state_hash, search_hash    2.6
│   │   ├── fx.rs           Q32.32, log2, ln, isqrt                                  CP-22
│   │   ├── rng.rs          keyed ChaCha8 streams                                    CP-23
│   │   ├── sched/          lanes.rs, warm.rs, affinity.rs, drr.rs                   3
│   │   ├── search/         island.rs, archetype.rs, archive.rs, parents.rs,
│   │   │                   novelty.rs, blackboard.rs, migration.rs                  4
│   │   ├── alloc/          bandit.rs, route.rs, rung.rs, allot.rs                   5
│   │   └── guard/          memory.rs, breaker.rs, budget.rs, command.rs             7.3, 8.3, 8.4, 10
│   ├── runtime/
│   │   ├── coordinator.rs  the loop, credits, timers                                2.5, 7.2
│   │   ├── writer.rs       swap buffers, group commit, barriers, checkpoints        2.5
│   │   ├── recover.rs      log replay, orphans                                      8.1, 8.2
│   │   └── observe.rs      snapshots, events, channels                              7.4
│   ├── exec/
│   │   ├── prompt.rs       hydration, levels 1 to 4, compaction                     2.3, 3.4
│   │   ├── turn.rs         one model call: stream, redaction, stall detection       3.7, 8.3
│   │   ├── action.rs       typed actions and their JSON Schema                      FR-034
│   │   ├── tool.rs         query, transform                                         7.2
│   │   ├── verify.rs       test and battery                                         5.5
│   │   └── brief.rs        SkepticBrief, DiscoveryWitness, claim template           6.2
│   ├── store/              mod.rs, recipes.sql, sqlite.rs, postgres.rs, control.rs,
│   │                       ledger.rs, memo.rs, project.rs, predictions.rs
│   ├── program/            compile.rs, run.rs, watch.rs                             FR-085 to FR-090
│   ├── sim/                cfg(test): mod.rs, world.rs, faults.rs, oracle.rs,
│   │                       mutants.rs, noninterference.rs, regressions.txt          11
│   └── bench_api.rs        doc(hidden): four thin functions for benches/
├── tests/                  recovery_kill9.rs, replay.rs, pure_core.rs
└── benches/                reducer.rs, scheduler.rs, novelty_gate.rs, epoch_close.rs

crates/localrsi-sql-vault/src/flight.rs         pure singleflight machine              7.1
crates/localrsi-data-fabric/src/coalesce.rs     async shell of it                      7.1
crates/localrsi-data-fabric/src/ticket.rs       implements VaultTicket                 6.1
crates/localrsi-sql-vault/src/fingerprint.rs    QueryFingerprint from the AST          4.3
crates/localrsi-cluster/src/lease.rs            lease table, LeaseToken                9.1
crates/localrsi-cluster/src/turn_backend.rs     InferenceBackend over leases           9.1
crates/localrsi-inference/src/owned.rs          restart of owned servers               8.3
```

`core/` may import from `localrsi-types`, `rand_chacha` and `core`/`alloc` types only. Test `pure_core` reads its source files and fails on any other import, on `HashMap`, and on `f32` or `f64` outside `event.rs`, where verifier values are converted.

### 12.7 Wiring

Changes in `crates/localrsi-cli/src/main.rs` against section 5.11 of `03`:

```rust
let mut nonce_key = [0u8; 32];
getrandom::fill(&mut nonce_key)?;

// The ticket moves into the gate. Nothing is open yet.
let gate = localrsi_swarm::Gate::new(
    sealed.vault,
    stores.clone(),
    lease.clone(),
    verifier.clone(),
);

let (events, observer) = broadcast::channel::<SwarmEvent>(1024);
let (snapshots, snapshot_source) = localrsi_swarm::snapshot_channel(run_id);
let (control, commands) = localrsi_swarm::command_channel();
let tui = tokio::spawn(localrsi_tui::run(
    run_id,
    stores.runs.clone(),
    Some(localrsi_tui::LiveView {
        events: observer,
        snapshots: snapshot_source,
        control,
        shutdown: Box::pin(cancel.child_token().cancelled_owned()),
    }),
));

let receipt = localrsi_swarm::discover(
    config,
    localrsi_swarm::SwarmDeps {
        stores,
        lease,
        discovery: sealed.discovery,
        routes: vec![localrsi_swarm::Route {
            backend,
            adapter: None,
            max_lanes: 16,
            cost_milli: 1_000,
            falsify: true,
        }],
        sandbox,
        verifier,
        redactor,
        clock,
        host: Arc::new(HostMonitor::new(sealed.data_plane)),
        nonce_key,
        events,
        snapshots,
        commands,
    },
    gate,
    cancel,
)
.await?;
```

`HostMonitor` is a small type in `localrsi-cli`. It reads process and system values through `localrsi-probe` and data-plane bytes from `DataPlane`.

### 12.8 Text to change in other documents

| Document | Change |
| :--- | :--- |
| `02` section 4.2, lane table | Async workers run the coordinator and effects, not agents |
| `02` section 4.3 | Replace by a reference to section 2 here |
| `02` section 4.4 | Replace the first four rows by section 7.2 |
| `02` section 5.1 | Replace the table by section 2.3 |
| `02` section 5.4, "Coalescing" | "A detached leader runs the query while at least one caller waits" |
| `02` ARC-30 | Up to 64 events or 50 ms, and at once when the writer is idle and something waits |
| `02` ARC-31 | Epoch closes are barriers too |
| `02` ARC-33 | `Gate` is a local variable of the phase driver and a parameter of `Stage<Gating>::certify` |
| `02` ARC-42 | Epochs of section 2.6 |
| `02` section 6.5 | `attempt` counts deaths, not transient retries |
| `03` sections 4 to 8 | Sections 12.2 to 12.5 |
| `04` VLT-43 | Elapsed time is not shown to agents |

---

## 13. Verification

### 13.1 Requirement trace

| Requirement | Section | Test or benchmark |
| :--- | :--- | :--- |
| FR-034 | 2.4 (T-10), 5.4 | `fr_034_invalid_action_never_panics` |
| FR-035 | 3.1, 8.3 | `fr_035_oom_halves_lanes`, INV-11 |
| FR-036 | 3.3 (warm class off without a prefix cache), 5.3 | `fr_036_no_warm_without_capability` |
| FR-037 | 9.2 | `fr_037_inflight_keeps_adapter` |
| FR-040, NFR-025 | 2.5, 8 | INV-09, `recovery_kill9` |
| FR-041 | 6.1 | Compile-fail tests on `Stage`, INV-06 |
| FR-042 | 4.1, 4.5 | `fr_042_300_tables_all_assigned`, INV-03 |
| FR-043 | 4.2 | `fr_043_archive_bounded_and_ordered` |
| FR-044, NFR-026 | 4.3, 6.3 | INV-05 |
| FR-045 | 2.4 (T-16), 5.4 | `fr_045_limits_end_agent` |
| FR-046 | 5.5, 6.2 | INV-07, `skeptic_noninterference` |
| FR-047, FR-048 | 6.1, 6.3 | INV-05, INV-06, `fr_048_m_adds_across_runs` |
| FR-049 | 6.1, 12.6 (`report.rs`), CQ-18 | `fr_049_report_from_templates` |
| FR-050 | 8.4 | `fr_050_budget_still_reports` |
| FR-081, FR-082, FR-084 | 9 | Profile `cluster`, INV-12, traffic capture in `B5` |
| FR-096, NFR-029 | 2.6 | INV-10, `replay` |
| NFR-001 to NFR-003 | 2.3, 7.3 | INV-04, `SYS-1`, `SYS-8` |
| NFR-008 | 7.1 | INV-08, `SYS-6` |
| NFR-010 | 7.4 | INV-12, frame histogram |
| NFR-011 | 2.5 | `SYS-7`, bench `scheduler` |
| NFR-027 | 8.3 | Profile `hostile` with a 10-minute outage |
| NFR-028 | 2.4 (CP-08) | Clippy denial |

Further unit and property tests: `cp_08_transition_table`, `cp_22_log2_matches_reference` (against exact rational bounds), `cp_40_foci_distinct`, `cp_46_vacated_cell_refilled`, `cp_52_card_budget`, `cp_58_floor_holds`, `cp_67_pruning_keeps_m`, `cp_102_no_second_execution`, `cp_115_reader_never_blocks`, `cp_140_fenced_result_ignored`, `cp_161_command_idempotent`.

### 13.2 What the benchmarks have to decide

| Claim in this document | Status now | Decided by |
| :--- | :--- | :--- |
| Under 50 MB with the full binary | [derived], baseline unknown | `SYS-1` |
| p99 below 5 ms per step | [target] | `SYS-7` |
| 1,000 agents in 2 s of simulation | [target] | `dst_1000_agents_under_2s` |
| Novelty gate below 50 µs | [target] | Bench `novelty_gate` |
| 65% to 76% less compute through rungs | [derived] from assumed lengths | `B2`, `control.pruning` on and off, equal budget |
| Warm priority avoids prompt work | Design argument | `B2`, cached share with and without `P0-Warm` |
| Bandit, blackboard and islands improve discovery | **Unknown** | `B2` ablations, each compared at equal tokens |

If an ablation shows no gain, the mechanism SHOULD be removed. Each costs code and review time.

### 13.3 Items for `07-SPEC-REVIEW.md`

The conflicts CQ-1 to CQ-21 in section 0.2 are part of this list. In addition:

| # | Item | Position taken here | Needs a decision on |
| :--- | :--- | :--- | :--- |
| Q-1 | The baseline of the linked binary decides whether level Soft is the exception or the rule (7.3) | Thresholds as in the brief | Measuring it with the scaffold commit, before this design is built (R-13 in `02`). Then fixing the thresholds |
| Q-2 | `01` counts Skeptics as trajectories. With `trajectories = 1000` and 92 Skeptics there would be 1,092 | `trajectories` limits Scouts admitted. At most 1,024 agents are live at once | Wording in FR-040 |
| Q-3 | The archive needs a Discovery threshold, and no document sets one | p ≤ 0.05 and effect ≥ `min_effect` (CP-44). It only guides the search | Confirming it in `05` |
| Q-4 | Rewards, weights, temperatures and the constants of the bandit are assumptions | Starting values, marked as such | Tuning them on the `B2` development databases only, never on the reported ones |
| Q-5 | `SkepticBrief` hides the transform source (6.2). A Skeptic may miss an error that is visible only in code | Hidden. The battery runs the code | Whether a comment-free rendering of the source is worth adding |
| Q-6 | Operator steering makes a run less comparable | Recorded and stated in the report | Whether benchmarks must refuse steered runs. Recommended |
| Q-7 | After a power loss, up to one epoch of tests can vanish together with everything they influenced (6.3) | Not counted in M, because no surviving state depends on them | Accepting this reading of NFR-026 for power loss. For `kill -9` nothing is lost |
| Q-8 | 14 new SQL triggers and the hash chain cost time on each commit | Kept. They guard M | Checking the cost in `SYS-7` |
| Q-9 | This document adds many mechanisms at once | Build order: core, scheduler, gate and recovery first, with equal shares and one island. Then islands, archive, novelty gate. Then bandits, rungs, blackboard. The cluster last | Agreeing on that order |

---

## 14. Sources

Project documents: `01` to `06` in this directory. All measured values come from `02`, `04` and `06`, as cited where they are used.

Design ideas, cited from memory and **not reopened for this document**. Identifiers must be checked before anyone relies on them:

| Idea used here | Origin | Identifier |
| :--- | :--- | :--- |
| Keeping the KV cache across short tool calls, with a time to live | Continuum | arXiv 2511.02230 |
| Prefix sharing across requests | SGLang, RadixAttention | arXiv 2312.07104 |
| Fair queuing with byte credits | Shreedhar and Varghese, Deficit Round Robin, 1995 | |
| Archive of elites by behavior | Mouret and Clune, MAP-Elites | arXiv 1504.04909 |
| Program search with islands and an evaluator | AlphaEvolve | arXiv 2506.13131 |
| Novelty rejection, adaptive parent and model choice | ShinkaEvolve | arXiv 2509.19349 |
| Asynchronous successive halving | Li et al., ASHA | arXiv 1810.05934 |
| Discounted UCB for changing rewards | Garivier and Moulines | arXiv 0805.3415 |
| Small-world links | Watts and Strogatz, 1998 | |
| Near-duplicate sketches | Charikar, SimHash, 2002 | |
| Fencing tokens for leases | Kleppmann, *How to do distributed locking*, 2016 | |
| Deterministic simulation | FoundationDB and TigerBeetle, engineering talks and documentation | |
| False discovery rate | Benjamini and Hochberg, 1995, as specified in `05` | |
