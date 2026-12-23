# 13. Phase v0.3 Master Specification — Extracted Swarm Kernel, 20,000-Agent Scale & Public Open-Science Pilot

| Field | Value |
| :--- | :--- |
| Status | **APPROVED — Jointly Co-Designed & Signed Off (Antigravity × Codex `gpt-6.3-astra`, Round 3c `VERDICT: APPROVED`)** |
| Supersedes | Round 1 Draft `10-V02-V03-MAXIMAL-RFC.md` (Part II) & amends `09` FR-103 (separate Search & Fleet policy reducers), incorporating all accepted critiques from `10b-ASTRA-CODESIGN-REVIEW.md` and Round 3 audit patches 18–26, 28–31 |
| Target Release | **`v0.3.0`** (Extracted `localrsi-kernel`, Verified 20k Distributed Profile, Public Declarative-Recipe Federation Pilot) |
| Governing Law | One deterministic execution kernel, two distinct policy reducers (`SearchPolicy` vs. `FleetPolicy`), honest separately reported resource/throughput envelopes, and zero untrusted peer authority over rankings, weights, or publication. |

---

## 0. Mandatory v0.1 / v0.2 Implementation Prerequisites

Before v0.3.0 workstreams open, all v0.2.0 repair prerequisites in `12-V02-MASTER-SPEC.md` §1.1 MUST be green, including:
- Exact capacity-bounded `M` accounting (mandatory from `v0.2.0`, §2.2 below) and durable command idempotency.
- Durable frozen paired comparisons and `Gate::compare` implemented before claiming operational specialization (`localrsi-swarm/src/gate.rs:271-281`, `localrsi-specialize/src/pipeline.rs:944-950`).
- Real-model predicate grading and `G-B1-05`/`07`/`09` instrumentation implemented before release scoring, with B1 scoring versioned for online decisions without silently applying legacy BH truncation (`localrsi-cli/src/bench/b1.rs:480-505,847-864`). Unmeasured gates cannot pass.

---

## 1. Kernel Extraction Architecture (`localrsi-kernel`)

### 1.1 One Execution Core, Two Separate Policy Reducers (Amends `09` FR-103)

Search and Fleet workloads have fundamentally incompatible termination & isolation semantics:
- **`SearchPolicy`** drains and seals a finite candidate family via epochs, rungs, MAP-Elites, challenges, and a quiet-state proof (`Final = FrozenManifest`). Only the trusted host application validates the durable manifest, commits the family charge, and opens the zero-LLM Gate — **the kernel can never construct a certificate**.
- **`FleetPolicy`** processes continuous independent work items (`Final = ItemDisposition`: resolved / escalated / abstained / dead-lettered) with per-item deadlines, tenant fairness, and delayed outcome ledgers. **Its build has NO Gate capability at all** (enforced at compile time and runtime!). Search-to-Fleet handoffs use a new item ID + checked handoff receipt.

### 1.2 Enforceable DAG & Typed Extension Contract (Zero Domain Dependencies in `localrsi-kernel`)

- **`localrsi-kernel` is a neutral leaf** with zero domain dependencies, including aggregate `localrsi-types`. `localrsi-swarm` remains the compatibility host.
- **`DomainExtension` (`Cartridge` / `ResearchTemplate` adapter)** is the trusted typed adapter invoked strictly **outside** reduction, erasing validated genomes to bounded facts while retaining typed verifier evidence. No third-party in-process code is permitted.
- Journal mode, cartridge, schema, policy, code, and receipt digests on every run. Retain the v1 reader. Require a second cartridge implemented without common-reducer branching to prove neutrality.

```rust
/// Pure deterministic state-machine policy (monomorphized only for SearchPolicy & FleetPolicy).
pub trait Policy {
    type Event;
    type State;
    type Final;
    fn reduce(
        state: &mut Self::State,
        event: &Stamped<Self::Event>,
        out: &mut IntentBuffer,
    ) -> Result<(), Reject>;
    fn finish(state: &Self::State) -> Result<Self::Final, Reject>;
}

/// Trusted typed DomainExtension / Cartridge adapter invoked strictly OUTSIDE reduction.
/// Raw rows stay in workers; validated genomes erase to bounded facts while keeping typed verifier evidence.
pub trait Cartridge: Send + Sync {
    fn validate(&self, action: &BoundedAction) -> Result<Plan, Reject>;
    fn describe(&self, plan: &Plan) -> Result<(NoveltyKeys, Descriptor), Reject>;
    /// Strictly rendered bounded fields — NEVER raw Actor prose/CoT!
    fn brief(&self, evidence: &PublicFacts) -> Result<AuditorBrief, Reject>;
    fn verify(&self, receipt: &CheckedReceipt) -> Result<VerdictFacts, Reject>;
}

/// Executes journal-committed intents only AFTER durable WAL commit.
pub trait Executor: Send + Sync {
    fn submit(&self, intent: CommittedIntent, reply: ReplyPermit) -> Result<(), Busy>;
}
```

### 1.3 Concrete Refactoring Seam From v0.1 (`411f219`)

1. **Leaf Primitives First:** Keep frozen v1 wire contracts untouched (`03`); introduce private adapters first, then extract neutral IDs, digests, monotone log positions, bounded buffers, DRR, timers, leases, budget tickets, and replay framing into `localrsi-kernel`.
2. **Exact `AgentSlot` Size & Alignment (`core/arena.rs:32,116`):** Preserve `size_of::<AgentSlot>() == 512` and `align_of::<AgentSlot>() == 64`. Assert `384` common bytes plus `128` indexed mode bytes within that aggregate budget.
3. **Fix Two v0.1 Operational Gaps Before Extracting `FleetPolicy`:**
   - **Durable Command Idempotency:** Replace the 64-entry evicting ring in `core/state.rs:47` with durable `(run, actor, command_id, payload_digest, ack)` storage (ring becomes a read cache only; conflicting IDs rejected).
   - **Control-Plane Priority Under Backlog:** Reserve 1 operator-command turn every `64` arrivals in `coordinator.rs::run_until` so a saturated data queue cannot starve `Pause` / `Drain` (`pause ack p99 < 250 ms`).
4. **Dual-Reducer Migration Proof:** Run both v1 `localrsi-swarm` and extracted `localrsi-kernel + SearchPolicy` across `1,000` golden v1 event/crash logs, proving 100% epoch-by-epoch state & scientific receipt parity before deleting legacy duplication. Keep `FleetPolicy` verified via a synthetic acceptance-test fixture in v0.3.0 (deferring live support/sales/contributed-code cartridges until kernel & 20k gates pass).

---

## 2. The Honest 20,000-Agent Distributed Capacity Model

**Reference Distributed Profile:** **`20,000` Scout trajectories, `20,480` total slots (including `480` dedicated audit/Skeptic reserve), `32` logical squads (`640` slots/squad), `256` aggregate remote decode lanes.**
*(All coordinator, worker, accelerator, and database memory/throughput figures are reported separately — never conflated!)*

### 2.1 Memory, Admission Limits & Arena Budgeting

- **Versioned Admission Limits (`cli.rs:133`, `discover.rs:285-306`, `core/state.rs:42`, `core/reducer.rs:2323`):** Version CLI and runtime admission limits together. Validate slot, route, lane, reply-credit, and Skeptic limits on startup. Reserve audit credits independently.
- **Slots:** `20,480 × 512 B = 10,485,760 B` (`10.0 MiB` exact, including mode payload; never instantiate 64 full 1,024-slot arenas!). A 256-byte cold-slot design is a separate experimental layout requiring revised acceptance tests — it is NOT assumed in the v0.3.0 baseline.
- **Widen Lane Sentinel:** Remove the v0.1 `128`-lane cap & `kv_lane = 255` sentinel (`scheduler/lanes.rs:5`, `reducer.rs:346`) with shard-local or explicit `Option<u16>` lane IDs and startup bound validation.
- **Versioned `INV-04` Memory Profiles (`runtime/memory.rs:8-16,107-125`, `sim/oracle.rs:307`, `08` INV-04):**
  - Version `INV-04` by preregistered profile while preserving existing local limits (`Compact Local Profile <= 64 lanes`: governed control-plane bytes `< 40 MiB`).
  - Preflight distributed governed bytes, entry/exit hysteresis thresholds, and recovery before starting a distributed run.
  - On the **Distributed Coordinator Profile (`256` remote lanes)**: Coordinator peak RSS **`< 85 decimal MB`**, active hydrated transcripts bounded by byte permits to **`<= 8 MiB`** (streamed `zstd` decompression with raw-size ceiling + cold-disk quota even for incompressible traces). At `256` lanes completion buffers consume **`8 MiB`** and redaction holdback consumes another **`16 MiB`**; budget builders, prefetch, warm cache, indexes, and disk separately. Report total process-tree RSS and accelerator memory separately.
- **Global Snapshot Coalescing (`observe.rs`):** Replace 163 KB raw cell snapshots at 20 Hz with changed-page digests verified against full reference + coalesced aggregate views + on-demand paged agent detail (`<= 40 KB` TUI frame contract preserved).

### 2.2 `O(1)` Indexed Scheduler, Squad Topology & Exact Capacity-Bounded `M`

- **Zero Head-of-Line Blocking & Topology Invariants:**
  - Partition ready flows by `(route_eligibility, priority_class)` with occupancy bitsets, free-lane sets, ready Scout counts, and adapter wait counts so 16 blocked-route entries can NEVER hide a runnable 17th entry. Maintain a suspect queue, bounded affinity probes (`<= 8` eligible affinity bypasses), and aging.
  - Execute ONE logged checked DRR decision per grant (eliminating the v0.1 double-plan in `Kernel::grant` + `Reduce::granted`) — **choice p99 `< 5 µs` across 1M grant traces including 90% blocked routes**.
  - Keep island masks squad-local. Use one global registry, `<= 2` migrants per squad every four closes, deterministic `(epoch, squad, StepId)` merge, recorded missing-shard decisions, and global card-byte limits.
- **Exact Capacity-Bounded `M` Accounting (Mandatory From `v0.2.0`! `runtime/tool.rs:257-261`, `core/hyps.rs:157-166,214-230`, `core/reducer.rs:1136-1147`):**
  - Register before measurement and commit every implicit comparison before visibility. A standalone grouped query returning `G` candidate groups accounts for `G`, subtracting one only when an explicit matching registration already exists. Full-key equality decides uniqueness. Bloom filters and truncated tags never determine `M`. Preserve failed and pruned registrations.
  - Replace the 24,576 explicit claim cap & 32,768 64-bit tag silent-`false` overflow with explicit `New | Duplicate | CapacityExceeded` backed by a durable full-key run-scoped uniqueness index and exact ordinal manifests for grouped outputs. Backpressure or fail **before display** — never let a table disagree with its own $M$.
- **Novelty Scaling:** Replace middle-inserting `near: Vec<(u32, u32, u32)>` (which moves ~30 GB across 100k keys) with per-bucket append pages + immutable sorted epoch runs — maintaining **novelty p99 `< 50 µs` at 100,000 keys** (including amortized compaction & epoch-close cost).

### 2.3 Realistic Turn Economics, Rung Versioning & Pretraining Separation

- **Honest Turn Budget & Rung Migration (`09` SC-04–05, SC-11–12):** Plan capacity against the 4-rung schedule with `10%` late-start hedge (`09 C.2.2`: **71,056 Scout turns** = `85.20%` savings vs 480,000 unpruned, plus up to `12,000` Skeptic turns). Version rung arrays, reducer, SQLite and PostgreSQL migrations, receipts, and replay together (`0..3`, removing v0.1's `min(2)` & SQL `CHECK` cap). Audit sampled prunes, log late entrants, and compare fixed-resource brackets so ASHA doesn't bias toward fast hosts.
- **Decode Throughput Reality:** `~27.3M` Scout output tokens + `~291M` input tokens requires **`1,895–7,580` useful output tok/s** across the elastic mesh to finish in **4 to 1 hours** (18.95 hours at 400 tok/s). Report total billed input/output tokens and GPU-seconds alongside turn counts.
- **Pretraining Has Its Own Compute Budget:** Eliminate per-call Fit/Inner re-encoding (`template.rs:489`, which would ship 19.5 TiB at 20k starts) by pinning **immutable Discovery shards + per-worker cache attestations** on workers, evaluating hard gates before every rung promotion, and reporting trainer-seconds separately from text-swarm hours.

### 2.4 Durable Storage, Sharded Crash Recovery, Data Plane & Cloud Rate Limits

- **WAL, Sharding & Writer Cache Budgets:** Use one writer per SQLite WAL file (keeping one physical writer until measured contention demands sharding). Budget writer caches explicitly, including **`64 MiB` for `32 × 2 MiB` caches**. Preserve immediate gating flushes + `FULL` barriers for paid attempts, manifest commits, freezes, charges, and publication (applying 200 ms timers ONLY to discardable telemetry). Replace serial `store/control.rs` & `store/ledger.rs` loops with bounded prepared bulk inserts & streaming sorted manifests. Ship a **real Postgres control-store implementation + parity suite** before advertising Postgres state scaling.
- **Atomic Cross-Shard Crash Protocol:** Local squad journals append with `(run_epoch, squad, local_lsn)` fences and write immutable epoch summaries. Stage and verify sorted manifests, then atomically bind count and digest. Freeze requires a quiet count-matched global barrier. A **single durable authority** commits `(shard_watermarks, policy_inputs, manifest_root, budget_transfers, next_global_epoch)` before migrations or global effects become visible. Lost authority prohibits new paid or Gate effects. On restart: discard uncommitted summaries, replay local tails after recovery, recover all authorized paid attempts, deduplicate by effect ID, and NEVER roll back a committed Vault charge because another shard failed. Any recovery snapshot binds its committed LSN, epoch, manifest, and state digest.
- **Data Plane Coordination & Isolation:** Replace uncoordinated `512 MiB` per-query DataFusion pools (`engine.rs:398`) with **global query & byte permits across squads**, bounded Arrow frames with cancellation, plan/cardinality limits, and zero unprotected spill. Singleflight keys MUST include `tenant`, `authorization`, `partition`, `snapshot`, `normalized input`, `code`, `seed`, and `budget`. Demand-ranked Discovery triage cubes use TTL + immutable snapshot/schema/policy keys (exact recomputation mandatory before inference). On Postgres: pin consistent snapshot or `--snapshot`, reject lagging replicas, cap global reads.
- **Single-Owner Cloud Congestion & Spend Controller (Fixing Synchronized 30s 429 Herds):**
  - One retry owner per `(account, provider, model)` + parent account cap. Share request, token, and in-flight limits across processes; disable independent retry loops; persist controller decisions for replay.
  - Apply seeded jitter **strictly AFTER** `Retry-After` floor (`server_wait + jitter`, NEVER `max(server_wait, jitter)`). Halve concurrency **once per congestion epoch**, probe 1 request, then additive-increase (`+1` lane per clean interval), capping retries at `<= 10%` of offered requests.
  - Reserve worst-case input, output, reasoning, and fees per attempt in durable integer units before every send: **`settled + outstanding + unconfirmed <= cap`** across leased sub-budgets. Reconcile late invoices, NEVER reclaim ambiguous remote charges by timeout, and refuse any cloud model lacking an explicit upper price. Retain default-deny egress and pre-egress redaction.

### 2.5 Winner's Curse & 3-Tier Nested Holdout at `M = 100,000`

- Reject ad-hoc $\sqrt{2 \ln N}$ subtraction (it is only an upper bound on expected Gaussian max, not a valid selection correction).
- Use **`40% Fit / 5% Dev-Fast / 15% Inner / 40% Sealed`** grouped by document/entity families before splitting, and instrument every partition read:
  - `Fit` trains models.
  - `Dev-Fast` supplies cheap-rung merit only (Rung 0–1 triage).
  - `Inner` supplies later ranking, reward, and screening (bounded shortlist refits on fresh `Inner` seeds against resource-matched fixed compute/byte baselines with bounded receipts, simultaneous effect intervals or independent replication, paired lower-confidence ranking, and published rank stability).
  - Freeze champion (or bounded shortlist) BEFORE opening `Sealed` once under `12-V02-MASTER-SPEC.md` §2 (`e-LOND`). Report every decision (never cherry-pick the best passing Vault number).
  - **Explicit Repowering Requirement:** The `15%` Inner split example has only **`~55%` pre-pruning power** on borderline effects and requires explicit repowering (tracking signal attrition at generation, pruning, screening, audit, and confirmation).

---

## 3. Minimal Safe Public Open-Science Pilot (Byzantine-Hardened)

### 3.1 Why `p_audit = 5%` & Peer LoRA Averaging Are Rejected

- A `5%` independent audit misses a single fraudulent submission **95% of the time** (`59.9%` across 10 frauds) and collapses under Sybils.
- Peer gradient/LoRA averaging is vulnerable to backdoor triggers (`Bagdasaryan et al.`), and LoRA factors `(B, A)` have non-unique gauge symmetry $(BQ)(Q^{-1} A) = BA$ making coordinate-wise Trimmed Mean / Krum mathematically ill-posed.

### 3.2 The Defensible v0.3.0 Public Recipe Pilot

1. **Strict Air-Gap Separation & Admission Controls:** Private `localrsi` remains `--allow-egress none`. Public federation ships ONLY as an explicitly enabled public-project profile with isolated identity, directories, stores, credentials, separate caches, and process. Require explicit worker authentication, peer identity checks, a signed project allowlist, operator enrollment, organization/project quotas, bounded queues, effective-genome deduplication, and reserved exploration.
2. **Declarative Scalar Proposals ONLY:** Public participants submit strictly validated canonical recipe messages (`<= 16 KiB`, JSON/YAML depth `<= 8`, zero unknown/duplicate keys, finite bounded scalar hyperparameters, checked resource bounds). Bind single-use work ID, assignment, expiry, nonce, recipe, and schema to a signed evaluator manifest. Close submissions before choosing hidden seeds. **No enterprise import, automatic upload, arbitrary transforms, executables, kernels, bytecode, URLs, paths, checkpoints, weights, gradients, peer tensors, or free-text trajectories** ever enter execution or training.
3. **Hardened Worker Sandbox Admission (Fixing `template.rs` Gaps Now):** Root-confined regular-file admission (no symlink traversal), total corpus & streaming read caps, scrubbed child environment, pinned import root, full-frame + progress deadlines (not header-only!), cancellation, and process-group cleanup.
4. **100% Trusted Dual-Evaluator Authority:** Peers never verify peers for ranking, scheduling, training, or publication authority; scheduling uses trusted reruns exclusively, and every candidate influencing ranking or downstream learning undergoes trusted retraining/reproduction. Evaluators receive read-only inputs, no broker credentials, and enforced resource limits inside **networkless, unprivileged trusted evaluators** pinned to exact hardware class, library versions, deterministic flags, and fresh private challenge slices on licensed public data. Publishable claims require identical baseline and plan, fresh successful replication by **two independently administered trusted evaluators**, calibrated hardware tolerances, and signed append-only decisions (either evaluator may veto; hold publication if either evaluator is unavailable; threshold-straddling results and benign cross-hardware numerical disagreements are quarantined as `inconclusive`, NEVER auto-slashed). A `5%` sample is used solely to size spam/junk queues.

---

## 4. Hard v0.3.0 Go/No-Go Scorecard (`PREREG.toml`)

**Binding Benchmark Contract:** All existing `06` gates remain binding. Commit `PREREG.toml` before scoring. Use quiet release-build `R-MAC` and `R-LINUX` hosts, five runs unless explicitly overridden, worst-run resource measurements, and all statistical seeds. Publish failed runs, raw counts, distributions, and confidence bounds. Missing evidence is **NO-GO**. Disable failed optional profiles. Online certification requires joint evidence-and-ledger acceptance. The 20k claim requires scientific quality, recovery, bounded spend, and throughput demonstrated together. Retain all 10 existing fault mutants from `08` §11.3, requiring detection within `64` seeds.

### 4.1 Extracted Kernel & Scale Correctness Gate

| Release | Deliverable | Pass every applicable condition |
| :--- | :--- | :--- |
| **v0.3.0** | Extracted kernel and correctness at scale | Zero forbidden dependency paths. Search replay parity on 1,000 golden logs and zero Fleet certificates by compile-time and runtime tests. All 12 DST invariants and their fault mutants exercised over ≥10,000 schedules. ≥1,000 forced crashes across intents, shard summaries, spend, freeze and publication. Zero lost acknowledged barriers, stale accepted leases, duplicate external effects or cap overruns. At $M=100{,}000$ per dataset rerun all B1 gates, including ≥60% recall. Verify exact manifests at 24,577 explicit claims and 32,769 distinct grouped queries. |

*(All 10 existing fault mutants from `08` §11.3 remain binding and must be detected within `64` seeds.)*

### 4.2 Performance & Federation Profile Scorecard

| Profile | Required observation | Failure disposition |
| :--- | :--- | :--- |
| 20,480 slots, 32 squads, 256 remote lanes | Exactly 10,485,760 slot bytes including mode state. Coordinator peak RSS <85 MB, active transcript budget ≤8 MiB. On the separate 64-lane compact profile, governed bytes <40 MiB. Report total process-tree RSS and device memory. No emergency pause under the declared workload. | Reduce lanes or scope the profile. No total-system 85 MB claim. |
| Scheduler and topology | ≥1 million grant opportunities per trace, including 90% blocked routes, adapter swaps, recovery and saturated commands. Choice p99 <5 µs, novelty p99 <50 µs at 100k keys, pause acknowledgement p99 <250 ms. No starvation in continuously eligible flows, ≤8 eligible affinity bypasses and ≤2 percentage points loss of rare-signal recall vs flat search. | Keep the flat topology if it wins. Require compaction and epoch-close cost in the end-to-end trace. |
| Storage | ≥25,000 committed control events/s for 30 minutes on a pinned storage host with real log, projections, blobs, readers and checkpoints. Require a second 30-minute trace at expected production load with p99 gating enqueue-to-durable <5 ms. Report both latencies, write amplification and FULL barrier fraction. No WAL growth across the last three completed checkpoint cycles with readers released. | If only production load passes, withdraw the 25k/s claim. Never relax durability to meet throughput. |
| Data plane | 20,000 frozen representative probes including high-cardinality misses. Zero wrong exact answers or cross-partition hits. Existing ≥10× physical-query reduction on its reference workload. Claim 50× only at ≤400 equivalent calls including builds, ≤2% of baseline scanned bytes and <10% p95 regression on a concurrent PG workload. Claim sub-ms cubes only at ≥75% hit rate and hit p99 <1 ms. | Cap fan-out and ship measured reductions only. |
| Elastic run | Finish 20,000 Scouts plus required audits and Gate in ≤4 h on a published mesh, ≤5% idle eligible lane-time while ready work exists, ≥82% measured token savings vs matched full runs and all scientific gates intact. Under a 60 s 429 burst and 50% capacity drop recover ≥90% of the new allowed rate within 120 s of clearance, with ≤10% retries, zero early retries and zero overspend including uncertain calls. | Require a separate ≤1 h receipt to advertise the fast end of the range. Report pretraining separately. |
| Public pilot | Reject or quarantine all 100,000 invalid envelopes and all injected stale, duplicate, oversized and unauthorized jobs. Zero private bytes or credentials in broker traces. Two independent trusted reruns for 100% of published claims. Zero unchecked influence under a 90% Sybil submission mix. Include honest numerical disagreement fixtures with zero automatic slashes. | Disable the broker. Keep local Search available. |

---

## 5. Agentic SDLC Execution Contract (`03` §1, `02` ARC-04, `09` §0)

Before implementation begins on any v0.3.0 workstream:
1. Land reviewed contract-change notes for every new crate (`localrsi-kernel`), workspace edge, wire schema, CLI command/flag change, hash domain, and SQLite/PostgreSQL migration.
2. Update `01-PRD-FR-NFR.md`, `02-ARCHITECTURE.md`, `03-CRATE-CONTRACTS.md`, `07-SPEC-REVIEW.md`, and `scripts/check_workspace_invariants.py` consistently before merging code.
3. Assign stable requirement IDs, owning workstreams, dependencies, and executable acceptance tests to every deliverable.
4. **Never edit published migrations** — always append strictly ordered, forward-versioned migrations with legacy replay readers intact.

---

## 6. Fleet Legibility Addendum — `HumanDisplayOnly` Anti-Claudish Law & Oversight Kernel Invariants

*(Applies uniformly to both `SearchPolicy` and `FleetPolicy` across `localrsi-kernel` at 1k–20k agent scale.)*

1. **Type-Level `HumanDisplayOnly` Wire Invariant ("Anti-Claudish Law"):**
   - Inter-agent messages and blackboard/handoff artifacts (`BlackboardCard`, `AuditorBrief`, `FleetHandoff`, `VerdictFacts`) MUST contain ONLY closed-schema enums, canonical AST/plan hashes, typed IDs, and bounded numeric receipts.
   - Any free-text narrative emitted by an agent for operator convenience MUST be wrapped in a sealed `HumanDisplayOnly(String)` newtype that implements display/serialization ONLY for TUI, dossier (`report.html`), and human logs — **never** `IntoPrompt` or `IntoAgentContext`. No free-text output from Agent A may ever enter Agent B's prompt, structurally eliminating emergent private dialects ("Claudish") and inter-agent persuasion drift at the wire-protocol level.
2. **Typed `RuleProvenance` Enforcement Inside `localrsi-kernel`:**
   - Every kernel rejection, pruning decision, circuit break, quarantine, or `FleetPolicy` escalation MUST carry a non-empty `RuleProvenance` bound to a human-reviewed compiled rule ID or signed policy digest. Ad-hoc agent-generated strings can NEVER construct a blocking rejection or escalate a policy gate.
3. **Zero-LLM 20k-Agent Traffic & Behavioral Anomaly Monitor (`localrsi audit-run`):**
   - Maintain bounded O(1)-memory streaming counters in the single-writer reducer + offline journal analyzer (`audit-run`) to surface fleet-level pathologies across 20,000 trajectories without human reading of raw transcripts: retry storms, circular handoffs, coordinated abstention/collusion, specification-probing bursts, and per-`RuleProvenance` veto distributions.
   - Require `0` unattributed blocks (100% `RuleProvenance` coverage) and `0` `HumanDisplayOnly` leaks into downstream agent prompts in the v0.3.0 DST & CI gate suite.

