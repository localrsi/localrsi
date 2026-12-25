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


---

# P5-C2b — Round 2 pre-merge verification

**Recommendation: Hold the merge.** Four Round 1 High findings remain incomplete, and the real-swarm Emergency stall is an additional merge blocker.

I verified `HEAD = 3a6a255`, `main = d26ec68`, and all 15 remediation commits in `74832a0..3a6a255`. I reviewed the implementation, regression tests, migrations, and updated specifications.

I independently reran **79 focused regression tests, all passing**, including the killed-process spend test, hybrid fallback, PostgreSQL lineage, prompt ownership, and TUI shutdown tests. Additional independent checks exposed failures outside those regression cases.

The working tree remains clean. No repository files were modified.

## Part 1 — Round 1 remediation

### Summary

| Round 1 finding | Severity | Round 2 assessment |
|---|---|---|
| H-4 — Per-attempt durable spend | High | **BLOCKER** |
| H-2 — Population-bound lineage | High | **BLOCKER** |
| H-1 — Completed-run identity | High | **BLOCKER** |
| P2-M2 — Returned-page credit | High | Closed for the reported defect |
| P2-M2 — Prompt permit lifetime | High | Core fix sound, remaining ARC-20 issue |
| P2-H6 — Soak measurement integrity | High | **BLOCKER** |
| H-3 — Hosted-model pricing | Medium | Closed |
| H-4 — Active step-cost pinning | Medium | Closed for the reported defect |
| P2-H7 — Incremental findings query | Medium | Closed |
| P2-L2 — First-crash retention | Medium | Partial |
| P2-M2 — Missing RSS samples | Medium | Partial |
| RED-02 — Streaming markers | Medium | Closed |
| RED-02 — JSON container ordering | Medium | Closed |
| M-1 — Private soak log | Medium | Closed |

Paths below are relative to `crates/localrsi-` unless otherwise indicated.

---

## 1. H-4 — Durable spend accounting

**High · BLOCKER · `e358675`**

The principal implementation is substantially correct.

- Each priced router dispatch reserves its upper bound before sending.
- SQLite uses a synchronized, lease-fenced transaction.
- Router retries and hybrid fallbacks receive individual entries.
- Recovery incorporates outstanding attempts and previously failed turns.
- Active step costs survive history eviction.

The real killed-process regression and all three SQLite router integration tests passed independently.

Relevant implementation:

- `inference/src/router.rs:388-415`
- `swarm/src/store/control.rs:1022-1037`
- `swarm/src/store/access.rs:230-260`
- `swarm/src/discover.rs:563-577`
- `swarm/src/core/reducer.rs:2296-2305`

However, three accounting paths remain unsound.

### H-4a — Priced capability requests escape accounting

**Independently reproduced through the CLI.**

I used a synthetic dataset, a loopback mock serving `mock-model:cloud`, explicit positive pricing, and a budget of one micro-dollar.

| Observation | Result |
|---|---:|
| Chat completion requests received | 10 |
| Agent requests received | 0 |
| Receipt spend | 0 |
| CLI exit | 0 |

The router correctly identifies the hosted model when establishing billing. The capability probe skips completion requests only for `BackendKind::RemoteApi`. A hosted Ollama-style model can retain another backend kind and proceed through direct capability requests before the journal is installed.

**Evidence**

- `cli/src/model.rs:449-471`
- `inference/src/router.rs:128-160`
- `inference/src/capability.rs:85-100,119-138,354-359`
- `cli/src/discover.rs:739-751`
- `swarm/src/discover.rs:609-611`

**Required fix:** Suppress billable capability completions for every priced or remotely hosted model, using the same classification as billing. Alternatively, account for them durably before dispatch. Add a regression asserting zero completion requests when the available budget cannot fund one.

### H-4b — Attempt numbers can be reused while settlement is outstanding

**Independently reproduced using the branch's SQLite migration and SQL recipes.**

Settlement at stream termination is asynchronous. A failed turn can delete its attempt rows while retaining the same `StepId` for a subsequent turn. The next reservation derives its number from the remaining rows.

I executed the following sequence in memory.

| Operation | Result |
|---|---:|
| Reserve first attempt | Attempt 1 |
| Forget failed turn's attempts | Rows deleted |
| Reserve next turn for the same step | Attempt 1 again |
| Apply delayed settlement from the first turn | New row updated |
| Outstanding reservation | 300 µUSD |
| Value returned by recovery SQL | **10 µUSD** |

The SQL sequence is confirmed. The exact concurrent scheduling required to encounter it in production was not forced through the full coordinator.

**Evidence**

- `inference/src/turn.rs:131-135,360-369`
- `inference/src/journal.rs:80-85`
- `swarm/src/store/control.rs:390,1040-1060`
- `swarm/src/store/recipes.sql:71-90`
- `swarm/src/core/reducer.rs:680-687`

**Required fix:** Give every attempt a durable identity that cannot be reused within the run. A monotonically allocated identifier or a persisted turn generation combined with the attempt number would work. Late settlement must affect only its original entry.

### H-4c — Forced termination and quarantine can lose charges

The reaper aborts an outstanding task and settles the step using its original reservation. It does not reconcile the journal's outstanding attempts. Final settlement then deletes those entries.

Separately, crash recovery reaching quarantine clears `STEP_OPEN` without settling accumulated `wasted_spend` from preceding failed turns.

**Evidence**

- `swarm/src/runtime/coordinator.rs:371-376`
- `swarm/src/core/reducer.rs:1774-1803,2296-2310`
- `swarm/src/store/state.rs:1210-1221`
- `swarm/src/discover.rs:567-574`

These are code-path findings. The existing crash tests exercise ordinary recovery, without forcing these combinations.

**Required fix:** Reconcile all outstanding billable attempts at every terminal transition, including reaping and quarantine. Preserve previously accumulated failed-turn costs in both the reducer and durable totals. Add fault-injection regressions for both paths.

Also replace or explicitly bound the `u32` saturation of failed-turn spend at `swarm/src/core/arena.rs:119-124`. The current representation silently truncates accumulated costs above approximately $4,294.97.

---

## 2. H-2 — Population-bound Vault lineage

**High · BLOCKER · `3a6a255`**

The population sketch is a useful supplementary matching mechanism. It does not establish the required continuity guarantee.

The included regressions for ordinary added, dropped and renamed columns passed, including the live PostgreSQL and exported-file comparison.

### Confirmed end-to-end reset

I extended the existing two-table orders fixture with constant columns and ran two discoveries against the same project. Both runs reached certification. The second dataset differed by exactly one additional constant column on the orders table.

| Measurement | First run | Second run |
|---|---:|---:|
| Constant columns on orders | 31 | 32 |
| M registered | 1 | 1 |
| Finalists | 1 | 1 |
| Prior M | 0 | **0** |
| Vault look | 1 | **1** |
| Certified | 1 | 1 |

The expected second result was prior M of 1 and look 2.

I also inspected the actual `vault_charges` rows. Both recorded `(m_prior, uses_prior, m_run, finalists) = (0, 0, 1, 1)`.

The implementation sorts attributes alphabetically and retains only the first 32. The added column displaced the informative attribute from the sketch. The remaining constant attributes supplied no evidence.

**Evidence**

- `data-fabric/src/population.rs:28-42,264-296`
- `data-fabric/src/fabric.rs:227-238,524-532`
- `swarm/src/store/recipes.sql:164-180`
- `cli/tests/identity_and_spend.rs:482-532`

### Additional robustness failures

I compiled and exercised the actual sketch matching functions independently.

| Case | Observed result | Assessment |
|---|---|---|
| Identical 128 short keys, identical binary attribute with three rare values, one added constant column | No match | False negative |
| Identical zero-padded 16-character sequential identifiers, every measured attribute different | Match | False positive |

Other limitations include:

- Only two key candidates survive selection. Introducing additional high-cardinality keys can displace the original handles.
- Key length alone is insufficient evidence of uniqueness.
- `ResourceLimit` during sampling permits execution to continue without the relevant population evidence.
- Only the newest 64 sketches per historical lineage are compared. An older matching population can become unreachable unless previously linked.
- A 64-character attribute prefix and 32-bit cell digest discard distinctions. The statistical evidence calculation does not establish independence between correlated attributes and identifiers.

**Evidence**

- `data-fabric/src/population.rs:59-89,123-157,179-192,220-240,271-297`
- `data-fabric/src/survey.rs:429-435`
- `swarm/src/store/ledger.rs:126-175`

The updated limitations in `docs/sdlc/04-SECURITY-VAULT-SPEC.md:496-497` do not resolve the contradiction with MT-06 in `docs/sdlc/05-VERIFICATION-RLVR-SPEC.md:258`.

**Required fix:** Establish a stable population identity anchored to reviewed entity keys or temporal membership. Record durable, versioned identity links and retain the sketches for supplementary matching. When continuity cannot be established confidently, require an explicit dataset-lineage decision or conservatively carry forward compatible historical charges.

A silent reset to zero is unacceptable for a certification system.

The reproduced wide-table case should become a mandatory end-to-end regression.

---

## 3. H-1 — Completed-run resume identity

**High · BLOCKER · `574a345`**

The ordinary completed-run path now correctly validates:

- Derived run ID.
- Stored configuration and configuration hash.
- Dataset fingerprint.
- Reviewed ontology and source identity.
- Receipt ownership and split hash.
- Stored split consistency.

The provided integration tests passed.

However, the validation is conditional on the exported `receipt.json` existing.

### Confirmed fallback failure

I completed a discovery with an ontology withholding `amount`, then changed the ontology to withhold `channel`.

| Resume condition | Exit | Model calls |
|---|---:|---:|
| Original receipt file present | 3 | 0 |
| Original receipt file moved aside | **0** | **10** |

The second invocation returned the completed run's old SQLite receipt despite the changed ontology.

`opening::finished` returns `None` when the file is missing. Execution consequently enters the ordinary discovery path. The swarm later sees `Completed` and returns its database receipt without performing the complete source identity comparison.

**Evidence**

- `cli/src/opening.rs:136-177`
- `cli/src/discover.rs:637-660,739-751`
- `swarm/src/discover.rs:205-211,240-245`
- `swarm/src/store/control.rs:1119-1136`

**Required fix:** For every completed run, validate the requested identity before checking receipt availability or establishing model connections. Prefer the authoritative stored receipt and validate any exported copy against it. A missing export should either be regenerated from a validated record or produce a controlled refusal.

Add the missing-export and changed-ontology combination to `cli/tests/identity_and_spend.rs:346-415`.

---

## 4. P2-M2 — Returned-page credit

**High · Original defect closed · `7875eef`**

The revised accounting fixes the historical-credit reproduction from Round 1.

I reran the governor regression tests covering both directions.

| Scenario | Governed memory |
|---|---:|
| Memo resident at 60 MB | 35 MB |
| Memo emptied, allocator retains pages | 35 MB |
| Operating system reclaims pages | 35 MB |
| Subsequent native RSS grows from 60 to 85 MB | **60 MB** |
| Rust allocations reuse retained pages | Governed bytes increase |

`Account::settle` restricts credit to observed idle pages, retires credit when those pages disappear, and restricts delayed attribution to the next sample with corresponding live-heap shrinkage.

**Evidence**

- `cli/src/host.rs:85-124`
- `cli/src/host.rs:226-307`
- `data-fabric/src/meter.rs:102-110`

This closes the specific permanent-credit defect.

The remaining difficulty is attribution. Native allocations and allocator fragmentation are not individually observable through these counters. The independently reproduced physical-memory stall is therefore a separate blocker, discussed in Part 2.

---

## 5. P2-M2 — PromptGuard ownership

**High · Core remediation sound, remaining contract issue · `49f2213`, `6d9a38f`**

The implementation now has a genuine shared ownership mechanism.

- Request clones share the guard.
- The serialized request body owns the guard.
- Hybrid fallback retains the original permit.
- The TLS request body cannot be cloned by `reqwest` for automatic replay.
- The last-copy notification is synchronized against turn termination.
- Guard state is excluded from serialization and request equality.

The `localrsi-types` declaration aligns with `03-CRATE-CONTRACTS.md`, including field ordering and `#[serde(skip)]`.

**Evidence**

- `types/src/inference.rs:164-208`
- `docs/sdlc/03-CRATE-CONTRACTS.md:4199-4242`
- `swarm/src/runtime/turn.rs:113-145,187-220`
- `inference/src/router.rs:80-99,359-364`
- `inference/src/hybrid.rs:344-378`
- `inference/src/transport.rs:138-144,159-166`

The independent tests confirmed eight retained prompts remain limited to eight beyond 1.6 seconds, followed by admission of 24 concurrent calls once the retained copies drop.

### Remaining ARC-20 issue

The retry body's one-second retention timer runs only while `dispatch()` is awaiting a response. A fast retryable response exits that function before the timer fires. The router may then retain the body through a retry delay of several seconds and subsequent admission waits.

- `inference/src/router.rs:292-305,489-504`
- `inference/src/config.rs:95-107`
- `inference/src/retry.rs:21-29`
- `docs/sdlc/02-ARCHITECTURE.md:275`

The guard correctly retains the permit during this wait, preventing the original unbounded-copy problem. Eight delayed retries can nevertheless occupy all prompt builders beyond the documented retention limit.

Enforce an absolute retention deadline covering dispatch, retry backoff and reacquisition. Return longer waits to the swarm's durable backoff mechanism.

I would also add a cancellation regression in which a transport retains its body beyond turn termination, since `Permit::end` disables the final-copy callback at that point.

---

## 6. P2-H6 — Soak measurement integrity

**High · BLOCKER · `bb95445`**

The patch correctly introduces monotonicity checking, minimum observation counts, distinct sampling slots, bounded gaps and preserved diagnostics.

The original four-samples-over-seven-hours reproduction is rejected.

### Confirmed out-of-window coverage error

`Coverage::of` and `Fit::of` filter samples using only the lower bound of the measurement window. Samples at or beyond the window end can populate additional slots.

I compiled the actual coverage and regression functions and supplied flat, strictly ordered samples with gaps of at most ten seconds.

| Profile | Genuine occupied slots | Implementation count | Result |
|---|---:|---:|---|
| Dev | 9 / 12 | 10 / 12 | Coverage accepted |
| Nightly | 287 / 360 | 288 / 360 | **Slope passed** |
| Release | 4,031 / 5,040 | 4,032 / 5,040 | **Slope passed** |

Each example included a terminal sample one millisecond beyond the planned end. Every genuine window had less than 80% coverage.

These are independent checks of the fit and coverage functions. A complete gate additionally requires its load and receipt checks.

**Evidence**

- `cli/src/bench/soak.rs:675-680`
- `cli/src/bench/soak.rs:785-815`
- `cli/src/bench/soak.rs:884-891`
- `cli/src/bench/soak.rs:968-987`
- `docs/sdlc/06-BENCHMARK-SPEC.md:850-859`

**Required fix:** Use a single validated measurement interval for coverage and fitting. Count only slots inside the planned window. A terminal observation may establish the right boundary, but must never create an extra slot. Reject or explicitly exclude later observations from fitting.

Add boundary regressions for exactly one slot below the coverage threshold and samples after the declared end.

The diagnostics themselves are correctly preserved at `cli/src/bench/soak.rs:703-766`. They materially improved the ability to diagnose the runtime stall.

---

## 7. Eight Medium findings

| Finding | Verification |
|---|---|
| **H-3** | **Closed.** Explicit pricing and catalog classification share hosted-model detection. The regression covers hosted Ollama names, remote endpoints, cloud presets and local exceptions. `cli/src/model.rs:146-190,641-679`. The separately identified capability-dispatch issue remains under H-4. |
| **H-4 active cost pinning** | **Closed.** Open entries and router holds prevent eviction. Settlement follows durable batch completion. The regression bills more than 8,192 intervening steps. `inference/src/budget.rs:775-802,1066-1109`, `swarm/src/runtime/coordinator.rs:536-543`. |
| **P2-H7** | **Closed.** Changed IDs drive indexed primary-key lookups. Freeze processing has its own branch. Independent query-plan and result tests passed. `swarm/src/store/observe.rs:67-123,442-484`. |
| **P2-L2** | **Partial.** All 4,097 first-crash records survive cache pressure. The crash map is process-local and has no independent size bound. A resumed run creates a fresh sandbox and loses that history. `sandbox/src/programs.rs:26-79,120-138`, `sandbox/src/lib.rs:79-92,184-195`. Persist run-scoped crash counts and keep only a bounded hot cache. |
| **P2-M2 missing RSS** | **Partial.** The previous RSS-derived component is retained. However, if the ledger caused a higher level and subsequently shrinks during missing samples, the effective governed value can fall. The coordinator also initializes the remembered value to `None` on reconstruction. `swarm/src/runtime/coordinator.rs:181-187,233-235,653-655,977-1000`. Preserve the previous effective pressure floor until a valid reading arrives. |
| **RED-02 streaming** | **Closed for the reported marker defect.** Recognition advances incrementally after fixed-size groups. Long marker runs, byte-sized chunks, tail handling and idempotence tests passed. `redact/src/value.rs:426-463`, `redact/src/stream.rs:30-38,82-129`. |
| **RED-02 JSON** | **Closed.** Opening-order entries are filled on close and consumed sequentially. The comparison sort is gone. Deep nesting and measured doubling regressions passed. `redact/src/json.rs:63-75,176-224,303-310,593-616`. |
| **M-1** | **Closed.** Private-file creation is used. The regression also tightens an existing `0666` log to `0600` and checks truncation. `cli/src/bench/soak.rs:648-653,1157-1175`. |

## 8. Runtime and test fixes

| Commit | Assessment |
|---|---|
| `2bed10a` — Live TUI cancellation | **Closed.** Cancellation and failure end the live view, while successful completion preserves interactive inspection. The bounded handover test passed. `cli/src/discover.rs:779-828`, `tui/src/lib.rs:153-189`. |
| `7875eef` — Parallel test serialization | **Sound.** The shared mutex serializes memory-intensive in-process swarm fixtures. Production behavior is unaffected. `cli/src/host.rs:17-21`, `cli/src/train_tests.rs:289-310`, `cli/src/bench/b1/tests.rs:237-239`. |
| `860e9ac` — Serve readiness | **Closed.** The test now requires an HTTP 200 from `/healthz`, detects early process termination and bounds startup. Independently passed. `cli/tests/e2e.rs:647-691`. |
| `380b485` — PostgreSQL localhost | **Closed.** The disposable PostgreSQL server listens on localhost addresses. The live PostgreSQL population test ran successfully in this environment. `data-fabric/tests/postgres.rs:24-28,303-365`. |

One minor test-hygiene issue remains. The intentionally stalled drawing thread in `tui/src/tests/feeds.rs:217-224,245-250` loops indefinitely after detachment. Give the test a separate cleanup signal so it does not leave a sleeping thread for the rest of the test process.

---

# Part 2 — Real 1,000-agent Emergency stall

## Independent reproduction

I independently executed the existing release binary's `__swarm-soak` child using the dev profile parameters, with temporary storage and external RSS sampling.

| Measurement | Your run | Independent run |
|---|---:|---:|
| Total model calls | 476 | 453 |
| Eligible window gaps | 0 | 0 |
| Emergency time | 59 / 59 s | 59.003 / 59.003 s |
| Peak governed memory | 62.00 MB | 65.50 MB |
| Process RSS | 95.45 MB | 95.86 MB |
| Paused time | — | 27.00 s |
| Hottest thermal state | — | Nominal |
| Minimum battery | — | 99% |

The independently measured RSS progression was:

| Elapsed | RSS |
|---:|---:|
| 1 s | 62.37 MB |
| 2 s | 88.75 MB |
| 3 s | 95.34 MB |
| 5 s | 95.83 MB |
| 30 s | 95.85 MB |
| 60 s | 95.86 MB |
| 90 s | 95.86 MB |

This confirms a repeatable startup-related resident-memory problem on this host. The flat period coincides with an inactive swarm, so it cannot establish leak freedom under sustained load.

## 9. Should this block the merge?

**Yes. Fix it before merging P5-C2b.**

There are three reasons.

### A. The production governor stops useful work

The same governor and discovery execution path are used by the soak and ordinary discovery.

- `cli/src/bench/soak.rs:234-264`
- `cli/src/discover.rs:799-819`
- `swarm/src/runtime/memory.rs:8-16,61-74`
- `swarm/src/core/state.rs:601-610`
- `swarm/src/core/reducer.rs:1960-1980`

Emergency prevents grants. Sustained Emergency with no in-flight work eventually pauses the run under CP-112.

This is an availability failure in the intended 1,000-agent operating regime. The evidence establishes reproducibility on the tested macOS host. It does not establish that every macOS machine or dataset will encounter it.

### B. The benchmark correctly refuses to certify the stalled workload

`cli/src/bench/systems.rs:1051-1098` requires sufficient planned load before a successful overhead or slope result can count.

`cli/src/bench/mod.rs:413-429` permits dev void results but rejects void nightly soak gates.

The new diagnostics have exposed an existing runtime limitation. The void result is appropriate.

### C. Passing SYS-1 does not establish real-swarm viability

NFR-001 explicitly covers the fake-backend state-machine benchmark with no open data source and an empty memo cache.

See `docs/sdlc/01-PRD-FR-NFR.md:783-785` and `docs/sdlc/02-ARCHITECTURE.md:237`.

Your 27.39 MB SYS-1 result remains valid. The real-swarm workload separately requires sustained execution and meaningful measurements for NFR-003 and NFR-011.

Allowing this branch through would leave those properties unverified while a reproducible runtime failure is already known.

---

## 10. Recommended engineering fix

### Diagnosis

Your allocator measurements are consistent with the observed RSS plateau.

The current query implementation creates a fresh memory pool and runtime environment, reconstructs session state, installs a query-specific optimizer rule, plans the statement, executes it, and collects its results.

- `data-fabric/src/engine.rs:408-440`
- `data-fabric/src/engine.rs:444-470`

Four queries can execute concurrently through a blocking pool with up to sixteen workers.

- `data-fabric/src/source.rs:35,57,163,249`
- `cli/src/main.rs:221-229`

I also inspected the locally locked DataFusion 56 source. `SessionStateBuilder::new_from_existing` reconstructs function collections and other state from the existing session. That makes repeated construction a reasonable optimization target.

The observed operator-pool peak cannot account for every planner, optimizer, Parquet, Arrow and allocator allocation.

The measurements strongly support fragmentation and transient allocation pressure as contributors. They do not yet quantify exactly how much each source contributes.

### Preferred fix — Reduce allocation churn at its source

I recommend a **zero-unsafe, bounded DataFusion execution design**, implemented in this order.

#### Step 1 — Separate benchmark fixture generation

Move `trapbench::generate`, CSV materialization and ontology generation into the parent process.

The child currently performs those operations before discovery begins at `cli/src/bench/soak.rs:179-185`.

Have the child receive the prepared input and the small amount of metadata needed by `Paced`. Start measurement against a fresh discovery process.

This removes benchmark-specific allocator residue and improves attribution. It is insufficient by itself to resolve production discovery memory pressure.

#### Step 2 — Bound concurrent planning independently of execution

Introduce a small planning permit pool shared by the file-backed data plane.

Start by measuring one concurrent planner, then two. Retain the existing limit of four concurrent query executions.

The initial experiment should serialize the expensive session construction, logical planning and physical planning stages while releasing the planning permit before sustained result consumption wherever practical.

Keep:

- Four-query execution capacity.
- The independent 512 MiB query memory limit.
- Single-partition deterministic execution.
- Existing timeout and cancellation behavior.
- Disabled disk spill.
- SQL write restrictions and Vault isolation.

This is the smallest production change I would benchmark first. It requires no allocator replacement or new unsafe code.

#### Step 3 — Reuse bounded execution resources

If planning serialization alone is insufficient, use a fixed, bounded set of long-lived query execution workers with reusable per-engine resources.

The desired properties are:

- Stable worker reuse across successive queries.
- Bounded queues with backpressure and cancellation.
- Reuse of immutable session configuration, registries and catalog structures.
- Per-query cancellation tokens and isolated memory accounting.
- No shared mutable query state.
- Complete release of result buffers and query-specific references after completion.

Use the existing Tokio runtime for asynchronous coordination. Avoid creating another general-purpose runtime or permanently occupying all blocking capacity.

The current per-query `SessionStateBuilder` reconstruction should be reduced where the locked DataFusion API permits safe reuse. In particular, ensure a prior query's cancellation rule and memory pool cannot survive into another query.

`docs/sdlc/02-ARCHITECTURE.md:174-189,278` supplies the relevant concurrency and resource constraints.

#### Step 4 — Profile Arrow and Parquet working buffers

Once the scheduling changes are measured, evaluate smaller bounded execution batches and scan read-ahead for the actual workload.

Preserve deterministic query results, result-size enforcement and query throughput. Measure RSS alongside live heap and operator-pool reservations.

Reducing transient buffer overlap can have a larger resident-memory effect than reducing already-small steady-state caches.

### If fragmentation persists

A more invasive fallback is an isolated DataFusion execution process with a bounded lifetime and controlled recycling.

This would allow the operating system to reclaim its allocator regions when a worker terminates. It introduces IPC, lifecycle, cancellation and Vault-isolation complexity, and may increase aggregate physical memory.

I would consider it only after measuring the in-process changes. A process-based design must report aggregate process-tree memory so moving allocations into another PID cannot make the soak appear healthier.

### Changes I would reject

| Proposed shortcut | Reason |
|---|---|
| Raise Emergency from 48 MB | Changes the specified governor contract and obscures the failure. |
| Govern exclusively on `monty_alloc` live bytes | Loses visibility into native allocations and resident growth. |
| Restore historical peak credit | Reintroduces the Round 1 accounting defect. |
| Credit all fragmented allocator pages | Cannot reliably distinguish retained pages from subsequent native growth. |
| Disable the governor during SYS-7/SYS-8 | Invalidates the real-swarm measurement. |
| Globally replace the allocator without preserving Monty limits | Risks breaking sandbox memory enforcement and heap accounting. |
| Add macOS allocator FFI immediately | Requires an unsafe exception and offers no demonstrated solution for partially occupied regions. |

The workspace forbids unsafe code in `Cargo.toml:98-99`. The binary also installs `monty_alloc::LimitedAllocator` at `cli/src/main.rs:40-42` and uses its hard limit at `cli/src/main.rs:131`.

I see no justification yet for relaxing those protections.

---

## 11. Acceptance criteria before approval

I would require the following evidence from the next remediation round.

| Check | Required outcome |
|---|---|
| H-1 missing receipt | Changed ontology refused with exit 3, zero model calls |
| H-2 wide-table fixture | Prior M preserved and second charged look recorded |
| H-2 weak and displaced identifiers | No silent lineage reset when continuity is uncertain |
| H-4 priced capability requests | No unjournaled billable completions |
| H-4 delayed settlement | Cannot update a subsequent attempt |
| H-4 reaper and quarantine | All previous and outstanding charges retained |
| P2-H6 boundary coverage | Out-of-window observations cannot satisfy minimum coverage |
| Prompt lifetime | Retry-body retention respects ARC-20 across backoff |
| Physical memory | Demonstrable reduction in measured process RSS and allocator fragmentation |
| Dev real swarm | Repeated runs maintain at least 80% planned load, without sustained Emergency |
| G-B4-09 | Meaningful p99 below 5 ms |
| Nightly soak | Both G-B4-09 and G-B4-10 produce passing verdicts |
| Existing automation | All seven supplied gates remain green |

The full eight-hour gate remains necessary for release evidence under NFR-003.

I would also retain explicit negative tests injecting genuine native resident growth after allocator reclamation. Any proposed memory fix must continue detecting that growth.

## Final assessment

The remediation round made substantial improvements. In particular, prompt ownership, incremental findings access, ordinary attempt journaling and soak observability are materially stronger.

Nevertheless, independent verification demonstrated incorrect completed-run acceptance, reset Vault multiplicity, unaccounted priced model calls, and invalid sampling coverage. The release binary also independently reproduced the real-swarm Emergency stall.

The supplied full-workspace and release-build results remain valuable evidence. I did not rebuild the complete workspace, rerun the Python suite, perform a new allocator-region inspection, or run a nightly or eight-hour soak. The independent checks used the existing build artifacts, isolated temporary fixtures, the branch's actual SQL, and selected compiled Rust functions.

**P5-C2b should remain on its remediation branch until these blockers are resolved.**

VERDICT: BLOCKERS_REMAIN


---

# Round 3 pre-merge verification

**Merge recommendation — hold.** I independently reviewed all 21 remediation commits at `6e8b80c`, reran the workspace verification, exercised the existing release binary, and reproduced four remaining defects.


## 1. Remaining blockers

| Severity | Finding | Independent reproduction |
|---|---|---|
| **High** | H-2 population lineage | Three renamed 100,000-row datasets with an added constant column silently reset prior M and charged looks. |
| **High** | SQLite barrier durability | Cancelling an ordinary settlement left the next billable reservation at `synchronous=NORMAL` in three consecutive trials. |
| **Medium** | ARC-20 prompt retention | A delayed journal settlement retained the retry prompt beyond the one-second deadline. |
| **Medium** | Warm-cache accounting | Actual live allocations exceeded the 2 MiB contract by 43,644 bytes. |

### H-2 — population lineage still resets

The supplied 31→32 constant-column regression passes. The combined rename, sparse identifiers and constant-column case fails.

| Second discovery | Prior M | Look | Alpha |
|---|---:|---:|---:|
| Wide-table regression | 1 | 2 | 0.0125 |
| Sparse control, unchanged filename | 1 | 2 | 0.0125 |
| Identical sparse rows, renamed filename | **0** | **1** | **0.025** |

I verified all 100,000 original rows remained identical in each of three trials. The old charges remained in SQLite, but no population links connected them to the new discovery.

The table-name check returns `Other` before uncertainty can produce `NotExcluded`.

- `crates/localrsi-data-fabric/src/population.rs:392-396,416-425`
- `crates/localrsi-swarm/src/store/ledger.rs:223-232`
- `crates/localrsi-swarm/src/store/recipes.sql:214-238`

This violates MT-06 at `docs/sdlc/05-VERIFICATION-RLVR-SPEC.md:258`.


### SQLite — cancellation invalidates the cached durability mode

The connection lifetime fix works. A separate cancellation path leaves the writer's cached durability state inconsistent with SQLite.

I reserved an attempt under FULL, began an ordinary settlement, allowed SQLite to execute the downgrade, cancelled the pending future, then reserved another attempt.

All three trials returned durability levels **`[2, 1]`**, where `[2, 2]` was required.

- `crates/localrsi-swarm/src/store/access.rs:278-289`
- `crates/localrsi-swarm/src/store/control.rs:1026-1056`

The cached boolean updates after the asynchronous PRAGMA completes. Cancellation can interrupt that sequence. Invalidate the cached mode before transitioning and ensure FULL on the connection executing each barrier.

I confirmed the incorrect durability setting without simulating physical power loss.


### ARC-20 — settlement wait escapes the deadline

With a priced HTTP 503 and an intentionally delayed 1.8-second journal settlement, the prompt guard remained live at **1,252 ms** and was released at approximately **1,805 ms**.

The direct settlement await bypasses the existing deadline-aware helper.

- `crates/localrsi-inference/src/router.rs:550-563`
- `crates/localrsi-inference/src/router.rs:121-132`


### Warm cache — estimated overhead understates actual allocations

I replayed 6,252 synthetic nightly blob hashes and stored lengths through the actual cache implementation using Monty's live allocation counter.

| Measurement | Bytes |
|---|---:|
| Contract limit | 2,097,152 |
| Reported cache usage | 2,097,144 |
| Actual live allocation | **2,140,796** |
| Excess above limit | **43,644** |

The fixed tree-occupancy estimate undercounts allocated nodes. Clearing the cache returned memory to baseline. The replay establishes undercounting, without demonstrating a permanent leak or reproducing the precise live LRU access order.

- `crates/localrsi-swarm/src/runtime/prompt.rs:542-548,559-575`
- `crates/localrsi-swarm/src/runtime/coordinator.rs:775`
- `docs/sdlc/08-SWARM-CONTROL-PLANE-SPEC.md:241`


## 2. Round 2 acceptance matrix

| Acceptance criterion | Round 3 result |
|---|---|
| H-1 missing receipt | **PASS** — exit 3, zero model calls, original receipt recoverable byte-for-byte |
| H-2 wide-table fixture | **PASS** |
| H-2 weak and displaced identifiers | **FAIL** — combined rename regression |
| H-4a billable capability suppression | **PASS** |
| H-4b delayed settlement | **PASS** — old ID updated zero rows, subsequent reservation preserved |
| H-4c reaper and quarantine | **PASS** for reconciliation, separate durability blocker above |
| P2-H6 boundary coverage | **PASS** — all three insufficient-coverage cases rejected |
| ARC-20 prompt lifetime | **FAIL** — delayed settlement |
| P2-L2 durable crash history | **PASS** |
| P2-M2 effective pressure floor | **PASS** |
| Native-growth negative tests | **PASS** |
| DataFusion cancellation and pool isolation | **PASS** |
| SQLite POSIX lock preservation | **PASS** |
| SQLite connection lifetime | **PASS**, cancellation defect remains |
| Physical memory reduction | **Improved**, resident fragmentation attribution remains incomplete |
| Repeated real-swarm dev runs | **PASS** |
| G-B4-09 | **PASS** |
| Nightly G-B4-09 and G-B4-10 | **INCONCLUSIVE** — G-B4-10 void |
| Existing automation | **PASS** |

The independent SQL tests also preserved **5,000,000,620 µUSD** through quarantine with zero remaining reservation. Monotonic attempt allocation and delayed settlement behaved correctly.

## 3. Independent release-binary soak

I ran the existing `target/release/localrsi` with 1,000 agents and 128 lanes, verified all three receipts, and independently recomputed load, latency, coverage and slope from their raw observations.

| Metric | Dev 1 | Dev 2 | Nightly |
|---|---:|---:|---:|
| Peak RSS | 83.15 MB | 83.44 MB | 96.08 MB |
| Peak governed | 36.93 MB | 36.90 MB | 37.68 MB |
| Model calls | 6,782 | 6,821 | 79,996 |
| Planned load achieved | 98.17% | 98.49% | 99.70% |
| Emergency | 0 s | 0 s | 0 s |
| Paused | 0 s | 0 s | 0 s |
| **G-B4-09 p99** | **3.326 ms** | **3.041 ms** | **4.619 ms** |
| G-B4-01–07 | PASS | PASS | PASS |
| G-B4-10 | Void | Void | **Void** |

**The real-swarm Emergency stall is resolved in my measurements.** Every run sustained meaningful load and passed the 5 ms p99 requirement.

The nightly slope produced a different result from the supplied measurement.

- Observed slope was −5.408 MB/h.
- The 95% upper bound was +4.619 MB/h.
- All 360 required sampling slots were present.
- The benchmark correctly exited 8 with an inconclusive verdict.

The checked-in nightly profile runs for **45 minutes**, including 15 minutes of warm-up and 30 minutes of measurement, at `crates/localrsi-cli/src/bench/soak.rs:109-117`.

Workspace tests and diagnostic builds overlapped part of this measurement. I cannot independently confirm the reported one-hour result or conclude that a leak exists. A quiet-host repeat with a passing confidence bound remains necessary for this acceptance criterion.


## 4. DataFusion and physical memory

Four independent cancellation rounds each ran a timed-out join alongside three successful queries, followed by a successful subsequent query. Every round recovered the planner permit and returned metered query allocations to zero.

Two independent query pools each accepted 512 MiB accounting reservations. An additional byte was refused by the saturated pool.

Separate comparative release builds also showed measurable improvement.

| Diagnostic | Round 2 | Round 3 |
|---|---:|---:|
| Final sampled process RSS | 98.62 MB | 83.53 MB |
| Allocator zone space at 35 s | 83.89 MB | 75.50 MB |
| Unused allocator zone space | 69.43 MB | 56.16 MB |

Direct `vmmap` region inspection timed out. The allocator measurements support reduced unused space, although reserved space includes uncommitted pages and cannot establish the exact resident fragmentation reduction.

I confirmed no new unsafe code, dependency changes, changes to `host.rs`, or increases to the 48 MB Emergency threshold in the remediation diff.

## 5. Automation and binary verification

| Verification | Independent result |
|---|---|
| Cargo format | PASS |
| Locked offline workspace Clippy | PASS |
| Workspace invariants | PASS |
| Template validation | PASS |
| Rust workspace tests | **1,574 passed, 0 failed, 0 ignored, 63 suites** |
| Python worker tests | **174 passed, 7 skipped** |
| Release identity and spend regressions | **12 passed** |
| Release binary size | **39,475,136 bytes** |
| Embedded `/Users/` strings | **0** |

The working tree remains clean. All additional regression probes and diagnostic builds were kept outside the checkout. The eight-hour release gate was not run.

## Final assessment

The remediation substantially improves runtime behavior, model accounting, recovery, and sustained swarm performance. The original Emergency failure no longer reproduced.

Approval remains blocked by the population-lineage reset, cancellation-sensitive SQLite durability, prompt-retention violation, warm-cache accounting discrepancy, and outstanding nightly slope evidence.

VERDICT: BLOCKERS_REMAIN


---

# Round 4 pre-merge verification — P5-C2b

**Merge recommendation — hold.** All four supplied regressions pass, and the fresh nightly receipt is valid. Independent regression testing uncovered two remaining contract violations, including a reproducible High-severity population-lineage reset.

I reviewed the four commits in `6c4cc3c..c4c778a`, reran the workspace gates, and tested the existing release binary. The working tree remains clean.

## 1. Remediation assessment

| Commit | Finding | Round 4 result |
|---|---|---|
| `12791e6` | H-2 population lineage | **Partial — High blocker** |
| `b49e65d` | ARC-20 delayed settlement | **Partial — Medium blocker** |
| `16688a8` | SQLite barrier durability | **Closed** |
| `c4c778a` | Warm-cache allocation bound | **Closed** |
| Nightly receipt | G-B4-09 and G-B4-10 | **PASS** |

## 2. Remaining blockers

### High — H-2 still resets when a renamed entity key repeats

The supplied 100,000-row regression passes with `(M_prior = 1, look = 2, alpha = 0.0125)`.

I extended that fixture by retaining all 100,000 original rows, appending one duplicate of the final row, adding the constant column and renaming `order_id` to `purchase_id`.

The first discovery registered one hypothesis and charged one finalist. Both sketches contained the same 128 sampled keys.

| Second discovery | Prior M | Look | Alpha |
|---|---:|---:|---:|
| Renamed file, original key name | 1 | 2 | 0.0125 |
| Original file name, renamed key | 1 | 2 | 0.0125 |
| Renamed file and renamed key | **0** | **1** | **0.025** |

The failing case produced zero population links. I also reproduced the prior-M reset with identical 100,000-row populations containing one repeated identifier in both discoveries.

**Root cause**

- `crates/localrsi-data-fabric/src/population.rs:437-442` excludes repeated handles from the `renamed` evidence.
- `crates/localrsi-data-fabric/src/population.rs:448-455` consequently returns `Population::Other`.
- `crates/localrsi-swarm/src/store/ledger.rs:223-232` skips linking that population.
- `crates/localrsi-swarm/src/store/recipes.sql:214-238` consequently excludes its historical charges.

This violates MT-06 and the uncertainty-preservation requirement in `docs/sdlc/05-VERIFICATION-RLVR-SPEC.md:258` and `docs/sdlc/04-SECURITY-VAULT-SPEC.md:497-498`.

**Required fix:** Preserve credible shared-key evidence across renamed repeated handles. Retain the existing disjoint-population negative tests.


### Medium — ARC-20's one-second maximum remains configurable beyond its contract

The delayed-settlement fix works correctly with the default configuration. My instrumented replay measured prompt release while the journal was still pending.

| Configured `keep_body` | Observed release |
|---|---:|
| 600 ms | 606 ms |
| Default 1,000 ms | 1,003 ms |
| 1,500 ms | **1,507 ms** |

Setting the public retry policy to 1,500 ms also reproduced a failure of the existing guard assertion at 1,100 ms.

- `crates/localrsi-inference/src/config.rs:95-108`
- `crates/localrsi-inference/src/router.rs:333-335`
- `crates/localrsi-inference/tests/journal.rs:235-245`
- `docs/sdlc/02-ARCHITECTURE.md:275`

The production CLI inherits the compliant default at `crates/localrsi-cli/src/model.rs:412-419`. The remaining defect affects callers using the public library configuration.

**Required fix:** Clamp the effective retention deadline to one second or reject configurations exceeding it. Preserve shorter configured deadlines.


## 3. Verified closed

### SQLite cancellation and durability

**PASS.** I independently repeated the cancellation regression three times, covering 48 cancellation rounds.

Every subsequent barrier satisfied `[2, 2]`. Ordinary settlements returned to NORMAL.

The cached writer mode is gone. I also inspected the locked SQLx 0.9.1 worker implementation and confirmed that the combined PRAGMA and BEGIN execute through one worker command, including rollback handling for abandoned begin acknowledgements.

Relevant implementation is at `crates/localrsi-swarm/src/store/access.rs:29,313-324` and `crates/localrsi-swarm/src/store/project.rs:72`.

Physical power loss was not simulated.

### Warm-cache allocation

**PASS.** Independent instrumentation of the process-isolated allocator regression produced the following results.

| Replay | Peak live bytes |
|---|---:|
| 6,252 blobs, no reuse | 1,805,572 |
| 6,252 blobs, reuse factor 1 | 1,786,465 |
| 6,252 blobs, reuse factor 4 | 1,782,588 |
| Largest peak across all eight scenarios | 2,096,899 |
| Contract limit | 2,097,152 |
| Residual allocation after clear | **0** |

Every measured step satisfied `allocated <= cache.bytes() <= 2,097,152`.

I checked the accounting against the installed Rust 1.97.1 B-tree implementation. The conservative bound and eviction order are sound for this toolchain. The allocator regression should remain mandatory when upgrading Rust because the node layout is an implementation detail.

## 4. Independent nightly receipt verification

**PASS.** Verified `/tmp/fix3-nightly-receipt.json` without repeating the soak.

- Full Git SHA matches `c4c778a1b1dcf605836f248680adddec72b8910e`.
- `git_dirty = false`.
- Cargo.lock SHA-256 matches the checkout.
- All 53 raw trials have unique units and successful status.
- Release `bench verify` returned `verified`.
- Independent ECMAScript canonicalization and BLAKE3 hashing matched the recorded receipt ID.

```text
blake3:7f4b31dfd92045195ea6310a1c7bd7cb401b30672256953584e0aae22b78f879
```

I independently recalculated the gate values from the raw trial data, including nearest-rank latency and the corrected Newey–West slope interval.

| Gate | Independently calculated | Verdict |
|---|---:|---|
| G-B4-01 | 27.656 MB | PASS |
| G-B4-02 | 0.728 KB/agent | PASS |
| G-B4-03 | 5.512 ms | PASS |
| G-B4-04 | 38.875 / 170.666 µs | PASS |
| G-B4-05 | 2.438 / 0.454 GB/s | PASS |
| G-B4-06 | 2.103 ratio, 1.018 slope | PASS |
| G-B4-07 | 179.534× | PASS |
| G-B4-08 | Synthetic workload | VOID, expected |
| **G-B4-09** | **4.438533 ms** | **PASS** |
| **G-B4-10** | **0.277002 MB/h** | **PASS** |

### Soak integrity

| Measurement | Verified result |
|---|---:|
| Warm-up / measurement | 900 / 1,800 s |
| Agents / lanes | 1,000 / 128 |
| Model calls | 81,812 |
| Eligible steps | 37,687 |
| Planned load achieved | 99.7011% |
| RSS samples | 541 |
| Measurement slots | 360/360 |
| Maximum gap | 5.002041 s |
| Missing / unread samples | 0 / 0 |
| 95% slope interval | [0.181770, 0.372235] MB/h |
| Peak RSS | 87.392256 MB |
| Peak governed memory | 37.683283 MB |
| Emergency / paused | 0 / 0 s |

The Round 3 inconclusive nightly slope is resolved. The receipt supports nightly acceptance. The separate eight-hour release gate remains outstanding, as designed.

## 5. Workspace and binary verification

| Check | Independent result |
|---|---|
| Cargo format | PASS |
| Locked offline workspace Clippy, warnings denied | PASS |
| Workspace invariants | PASS |
| Template validation | PASS — 5/5 |
| Rust workspace | **1,579 passed, 0 failed, 0 ignored** |
| Python pretrain runner | **174 passed, 7 skipped** |
| Release identity and spend tests | **13/13 passed** |
| Existing release binary | **39,475,120 bytes** |
| Embedded `/Users/` strings | 0 |
| New unsafe code or crates | 0 |
| Changes to `host.rs`, `localrsi-types`, 48 MB threshold | None |
| Working tree | Clean |

The Rust test build emitted a non-fatal macOS linker warning about compact unwind information. The workspace completed successfully.


## Final assessment

The SQLite durability fix, warm-cache accounting and nightly performance evidence satisfy their Round 3 acceptance criteria. All reported automation results were independently confirmed.

The remaining population-lineage reset independently warrants holding the merge. The public retry-policy maximum should also be enforced before approval.

Both additional failing regression patches were tested outside the checkout and verified to apply cleanly. No repository files were modified.

VERDICT: BLOCKERS_REMAIN


---

# Round 5 — P5-C2b final pre-merge verification

**Merge recommendation — hold.** ARC-20 is closed. The supplied H-2 regressions pass, but an independent regression reproduces a population-lineage reset when a new surrogate column reuses the original key name.

Verified `HEAD = 3dce191` on `fix/p5-c2b-runtime-security-nfr`. The working tree remains clean.

## 1. Remediation assessment

| Commit | Finding | Round 5 result |
|---|---|---|
| `c34e9df` | H-2 population lineage | **Partial — High blocker** |
| `3dce191` | ARC-20 retention ceiling | **Closed** |

## 2. Remaining blocker

### High — H-2 resets when a new surrogate reuses the original key name

I extended the supplied 100,000-row regression at `crates/localrsi-cli/tests/identity_and_spend.rs:719-770`.

The second dataset retains every original row, repeats the final row, renames `orders` to `exports`, renames `order_id` to `purchase_id`, adds the constant column, and adds a unique surrogate containing values `700001..800001`.

Changing only the surrogate's column name produces different accounting.

| Surrogate name | Prior M | Look | Alpha | Population links |
|---|---:|---:|---:|---:|
| `batch_id` | 1 | 2 | 0.0125 | 2 |
| `order_id` | **0** | **1** | **0.025** | **0** |

I reproduced the failure with both debug and release binaries. Independent inspection of the SQLite ledger confirmed that both discoveries registered one hypothesis and charged one finalist, yet both recorded `(m_prior, uses_prior, m_run, finalists) = (0, 0, 1, 1)`.

All **128 original sampled keys** survived under `purchase_id`. The replacement `order_id` shared zero keys.

#### Root cause

- `crates/localrsi-data-fabric/src/population.rs:453-463` records the shared renamed repeating key as `renamed_rough` and the replacement same-name surrogate as `Finding::Disjoint`.
- `crates/localrsi-data-fabric/src/population.rs:468-479` uses `renamed_rough` to establish kinship, but does not preserve that evidence in the subsequent verdict.
- `crates/localrsi-data-fabric/src/population.rs:489-491` considers only same-name findings, concludes they are all disjoint, and returns `Population::Other`.
- `crates/localrsi-swarm/src/store/ledger.rs:223-232` consequently omits the historical lineage link.

This violates MT-06 at `docs/sdlc/05-VERIFICATION-RLVR-SPEC.md:258` and the uncertainty-preservation requirements at `docs/sdlc/04-SECURITY-VAULT-SPEC.md:497-498`.

**Required fix.** Preserve credible renamed-key evidence through the final disjointness decision. Retain the existing genuinely disjoint and refuted population controls.


## 3. ARC-20 — verified closed

**PASS.** The effective retention duration is correctly bounded.

- `crates/localrsi-inference/src/config.rs:85-86,105-110` defines the one-second maximum and applies `min`.
- `crates/localrsi-inference/src/router.rs:333-335` establishes the clamped deadline once, at first dispatch.
- `crates/localrsi-inference/src/router.rs:550-564` preserves deadline-aware settlement and retry eligibility.

| Configured retention | Verified behavior |
|---|---|
| 1,500 ms | Guard released by 1,100 ms during delayed settlement |
| 1,000 ms default | Existing delayed-settlement regression passes |
| 400 ms | Guard released by 550 ms |
| Shorter retry deadlines | Existing resilience regressions pass |

Both journal timing regressions also passed independently in isolation.

## 4. Focused verification

| Check | Independent result |
|---|---:|
| Data-fabric tests | 110 passed |
| Inference tests | 146 passed |
| CLI identity and spend | 14 passed |
| **Total checked-in tests** | **270 passed, 0 failed, 0 ignored** |
| Release CLI identity and spend | 14/14 passed |
| Additional H-2 regression | **FAILED — debug and release** |
| Release binary | 39,475,136 bytes |
| Embedded `/Users/` strings | 0 |
| Git diff whitespace | PASS |
| Working tree | Clean |

The diff contains exactly five code/test files and the Round 4 archive. None of the excluded crates, `host.rs` or `soak.rs` changed.

The existing non-fatal macOS compact-unwind linker warning remains. I did not repeat unchanged workspace suites or the nightly soak, as requested.

## Final assessment

The ARC-20 blocker is resolved. The original Round 4 H-2 reproduction and asymmetric truncation regression both pass. However, the independently reproduced surrogate-name collision still resets historical multiplicity and charged looks, which independently warrants holding the merge.

No repository files were modified.

VERDICT: BLOCKERS_REMAIN


---

# Round 6 — Final pre-merge verification

**H-2 is CLOSED. No remaining blockers identified.**

Verified branch `fix/p5-c2b-runtime-security-nfr` at `HEAD = c25e124`, against baseline `3dce191`.

## 1. Remediation assessment

The fix at `crates/localrsi-data-fabric/src/population.rs:489-498` correctly preserves unrefuted renamed-key evidence for both unique and repeating handles. Existing refutation and disjointness decisions remain intact.

The regression coverage is sufficient:

- `population.rs:1052-1064` verifies both unique and repeating renamed handles with a reused surrogate name, in both comparison directions.
- `identity_and_spend.rs:771-787` reproduces the exact Round 5 failure using both surrogate names.

## 2. Round 5 reproduction

Independently executed in both debug and release profiles.

| Surrogate | Prior M | Look | Alpha | Population links |
|---|---:|---:|---:|---:|
| `batch_id` | 1 | 2 | 0.0125 | 2 |
| `order_id` | 1 | 2 | 0.0125 | 2 |

Both cases preserve historical accounting and record `not_excluded` links at version 3.

**Result: PASS.**

## 3. Independent differential verification

I additionally ran 128 synthetic comparisons per revision using the extracted population comparison logic, varying repetition flags, sample ordering and comparison direction.

| Expected outcome | `3dce191` | `c25e124` |
|---|---:|---:|
| Retained renamed keys → `NotExcluded` | 4/32 | **32/32** |
| Disjoint or refuted → `Other` | 64/64 | **64/64** |
| Confirmed matches → `Same` | 32/32 | **32/32** |

The fix addresses the defect without changing the negative controls.

## 4. Independent test results

| Check | Result |
|---|---:|
| Data-fabric unit tests | 64/64 PASS |
| Files integration | 29/29 PASS |
| PostgreSQL integration | 6/6 PASS |
| Sidecar integration | 11/11 PASS |
| CLI identity and spend — debug | 14/14 PASS |
| CLI identity and spend — release | 14/14 PASS |
| Git diff whitespace | PASS |
| Working tree | Clean |

**138 test executions passed, zero failed, zero ignored.**

The existing non-fatal macOS compact-unwind linker warning remains. Verification was restricted to the requested H-2 scope. No repository files were modified.

## Final assessment

The sole Round 5 blocker is resolved. Population continuity, historical multiplicity and charged looks are preserved across the surrogate-name collision. No regression was identified in either requested suite.

VERDICT: APPROVED_FOR_MERGE
