# Phase 5 — Codex (`gpt-6.3-astra`) Pre-Merge Verification of `P5-C2b`

## Round 1 Pre-Merge Audit (`d26ec68..14c49aa`)

VERDICT: BLOCKERS_REMAIN

Reviewed all 21 commits in `d26ec68..14c49aa`, covering 140 changed files. The branch substantially improves the original audit findings, but several correctness and accounting guarantees remain incomplete.

### High-severity blockers

Paths below are relative to `crates/localrsi-` unless otherwise indicated.

| Severity | Finding | Defect and recommended fix |
|---|---|---|
| High | **H-4** `swarm/src/core/reducer.rs:390-405`, `inference/src/router.rs:364,437-461`, `swarm/src/discover.rs:565-570` | SQLite reserves one estimated step while the router bills individual attempts. A billable reset, retry and crash before `TurnEnded` can leave two charges covered by one durable reservation. Persist the conservative reservation before **each** dispatch, including fallback, and reconcile outstanding attempts on recovery. |
| High | **H-2** `data-fabric/src/fabric.rs:226-236,520-523`, `swarm/src/store/recipes.sql:138-154` | Lineage hashes column names. Adding an unrelated column changes both lineage and Vault fingerprint for the same population. In-memory execution of the ledger SQL confirmed prior counts can return from `(1,1)` to `(0,0)`. Bind lineage to stable entity keys or temporal membership and retain historical links. |
| High | **H-1** `cli/src/discover.rs:633-638`, `cli/src/opening.rs:134-145` | Completed-run resume compares only dataset fingerprints. A changed ontology or another run's receipt for the same dataset can be accepted. Validate the receipt run ID, split and complete source identity from `data-fabric/src/fabric.rs:413-427` before returning it. |
| High | **P2-M2** `cli/src/host.rs:92-96` | Historical data-plane peak credit never expires. Using the existing test fixture, after memo eviction, RSS/heap of 60/26 MB gives 35 MB governed. Subsequent native growth to 85/26 MB still gives 35 MB before the ledger floor. Retire returned-page credit and distinguish allocator retention from native resident growth. |
| High | **P2-M2** `swarm/src/runtime/turn.rs:271-276`, `inference/src/hybrid.rs:345-371` | The prompt permit is released after one second even while hybrid fallback retains the original prompt. Slow responses can exceed the intended concurrent prompt-memory bound. Release permits through explicit ownership/drop notifications covering every retained copy. |
| High | **P2-H6** `cli/src/bench/soak.rs:553,668-677,750-760` | Missing RSS observations are silently discarded. Four flat samples spanning seven hours can satisfy the release duration and slope checks despite almost the entire measurement window being absent. Require minimum sample coverage, monotonic timestamps and bounded sampling gaps before evaluating either soak profile. |

### Additional defects

| Severity | Finding | Defect and recommended fix |
|---|---|---|
| Medium | **H-3** `cli/src/model.rs:153-169,183-191` | Explicit zero pricing checks the provider preset alone, whereas catalog lookup also recognizes hosted Ollama models. Apply consistent hosted-model classification to both pricing paths. |
| Medium | **H-4** `inference/src/budget.rs:668-671,797-807`, `cli/src/model.rs:251` | Step-cost history expires after 4,096 insertions. A long-running retry can lose earlier charges before settlement, with missing history interpreted as zero. Pin active accounting entries through durable settlement. |
| Medium | **P2-H7** `swarm/src/store/observe.rs:39-42,67-72` | The incremental query still scans the run's status index. With one changed finding, measured SQLite work grew from approximately 80k to 160k to 320k VM instructions at 5k, 10k and 20k findings. Drive the query from changed IDs and handle freeze separately. |
| Medium | **P2-L2** `sandbox/src/programs.rs:62-79` | When all 4,097 open entries have crashed once, eviction forgets 512 first-crash records. Their next crash no longer triggers FR-032 blocking. Keep durable run-scoped crash counts separately from the bounded cache. |
| Medium | **P2-M2** `swarm/src/runtime/coordinator.rs:635-639` | Missing RSS becomes zero before applying the ledger floor. A failed sample can consequently relax memory pressure. Preserve the previous governor level until a valid measurement arrives. |
| Medium | **RED-02** `redact/src/value.rs:442-445`, `redact/src/stream.rs:32-35,55-58` | Consecutive existing markers have unbounded lookahead. Beyond `HOLD_MAX`, subsequent small pushes can rescan the retained prefix quadratically. Maintain incremental recognition state and enforce the hold bound. |
| Medium | **RED-02** `redact/src/json.rs:67` | Sorting collected replacement positions introduces worst-case O(k log k) work. Allocate positions in opening order and fill them on close to preserve strict linearity. |
| Medium | **M-1** `cli/src/bench/soak.rs:539` | `stderr.log` uses ordinary `File::create`, yielding 0644 under umask 022, although its parent is private. Use the existing private-file creation helper. |

### SYS-7 diagnosis

**`gap_buckets_ms = []` means zero eligible finish-to-start observations.** The child returned a valid trace. A failed child would produce `null` buckets.

- `cli/src/bench/soak.rs:91,302-327,641` excludes finishes during the 30-second dev warm-up and requires at least 100 observations to populate `steps`.
- Governor pauses, insufficient dispatches or stalled progress can explain the empty histogram. Low battery is plausible in release builds, although debug builds suppress battery readings (`cli/src/host.rs:147-157`).
- The exact cause requires that run's SYS-8 `model_calls` and pause diagnostics. Preserve these diagnostics in the receipt.
- `cli/src/bench/mod.rs:417-428` intentionally permits dev void results while nightly refuses them.

**HostMonitor does not establish a strict real-swarm <50 MB guarantee.** Its attribution remains heuristic, and the historical-credit defect can conceal genuine resident growth.

### Verified closed

| Audit area | Verified behavior |
|---|---|
| P2-M2 components | DataFusion 8/2/1 MiB cache caps, query-pool metering and graduated memo eviction implemented. |
| P2-M3, P2-L1 | Checkpoint results inspected, stalled checkpoints reported, pooled SQLite connections receive `shrink_memory`. |
| P2-L2 component | Already-blocked programs survive LRU eviction. |
| P2-H6 components | Real coordinator soak, raw-measurement evaluation, load checks and nightly void refusal wired into CI. |
| H-1/H-2 components | Fresh source-bound IDs and renamed-directory ledger continuity implemented. |
| H-3/H-4 components | Unknown catalog pricing refused, hybrid frontier pricing and ordinary settled-spend recovery implemented. |
| M-1/M-3 | Primary private storage and atomic-write machinery implemented. Mode B validates the mesh and hostfile and refuses unavailable distributed training. |
| 10b | Additive retry jitter, explicit capacity exhaustion, durable command deduplication and payload mismatch refusal, cross-device corpus refusal. |
| P2-H7/M17/L19/L20 | Bounded result sets, grouped counts, epoch archive refresh, inapplicable rendering, panic redaction and specified Unicode filtering. |
| P2-M1/L18 | Single bounded sampler, `statvfs`, subprocess deadlines, absolute probe paths and Linux cgroup limits. |
| P2-M13–M16 | Existing redaction vectors, including S47–S72, streaming and idempotence tests passed. |

**Validation scope:** 185 tests passed using existing binaries, including 127 redaction tests. Ledger and observation SQL were independently exercised in memory. No files were modified. A clean rebuild, eight-hour soak, release throughput measurement and dedicated secret-bypass testing were not performed.

**Merge recommendation:** Resolve the six High findings and add regression tests before approval.
