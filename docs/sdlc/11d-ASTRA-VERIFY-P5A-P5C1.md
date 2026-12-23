VERDICT: FIXES_NEEDED

Audited both commit diffs and merged source at `a162c09`. **125 Python tests passed, 2 accelerator tests skipped.** Independent in-memory probes exposed additional failures despite the passing tests.

**Release blockers:** incompatible pretrain protocols, bypassable sealed eligibility checks, incorrect joined outcomes, and benchmark scoring that cannot substantiate the reported recall.

Paths below use `P/` = `workers/pretrain-runner/localrsi_pretrain_runner/`, `V/` = `crates/localrsi-verifier/src/falsify/`, `C/` = `crates/localrsi-cli/src/`, `S/` = `crates/localrsi-swarm/src/`, `R/` = both RLVR worker packages.

### P5-C1 — Pretrain verification

| Severity | Location | Finding / reproduction | Exact fix |
|---|---|---|---|
| **Critical** | `C/template.rs:176-195,854-860,895-910` | Rust still sends v1 locks, freeze and sealed request without Inner. Reproduced `pretrain.lock_invalid`. The unconditional E2E test at `tests/e2e.rs:487` blocks CI. | Implement v2 locks, canonical manifest, ordered frozen entries and all three partitions in Rust. |
| **High** | `P/eval_gate.py:103,210,654`, `P/frames.py:225` | Group identity changes independence without changing the freeze. Same manifest produced **47 clusters, p=.001** versus **1 cluster, p=1**. Twelve identical documents with different groups produced p=.000244. Wire encoding discards groups. | Bind source groups into locks and wire records. Cluster connected components of shared content or source group. |
| **High** | `P/engine.py:585-599`, `P/runner.py:409-420` | Final-step completion precedes wall enforcement. Fake clock, one step, 1s ceiling produced `ok`, 2s elapsed and `certifiable=true`. | Check elapsed time after every step and before successful return. Enforce an independent operation deadline. |
| **High** | `P/runner.py:403-444`, `P/engine.py:624` | Sealed replay bypasses `assess()` and disables step ceilings. Injected losses `[1,2,2,2,2]` failed ordinary assessment but remained sealed-certifiable. | Freeze step ceilings and apply all PE-01–08 gates to baseline and finalists before comparison. |
| **High** | `P/runner.py:278-303` | `train_rung` accepts relaxed PE-02 settings. A 100-byte shared span with `ngram_bytes=4096` produced `accepted`, reward 1.0. Sealed re-audit does catch it. | Require n=50 and zero tolerance for promotion-eligible trials. |
| **High** | `P/server.py:231-245`, `P/frames.py:202-225` | Byte budget excludes IDs and domains. A 1,523-byte record counted as one byte against a 1,024-byte budget. Entire frame is decoded before budget checks. | Charge encoded bytes, bound metadata lengths and decode records incrementally. |
| **High** | `P/engine.py:492-502,552-566`, `P/server.py:157-169` | Model allocation precedes memory accounting. Evaluation materializes all windows and scores. Heartbeat cancellation cannot guarantee a hard memory ceiling. | Start accounting before construction, stream evaluation aggregates, enforce OS-level limits independently. |
| **High** | `P/corpus.py:149-159,169-188` | Root path components can traverse symlinks. Directory entries are sorted without bounds and sibling directory descriptors accumulate. | Open each root component relative to a trusted descriptor, enforce entry budgets and use depth-first bounded descriptors. |
| **High** | `C/template.rs:282-297,386-395,446-484,513-515,778` | Production ingestion still follows links and reads before sizing. Child inherits environment, payload reads and writes lack deadlines, heartbeats permit indefinite operations, rung wall budgets omitted. | Mirror bounded ingestion, isolate interpreter/environment, enforce absolute RPC deadlines and forward rung ceilings. |
| **High** | `C/template.rs:713-739,912-937` | Training seed still changes Vault membership. Receipt handling accepts missing baseline as infinity and clamps invalid p-values. | Persist independent split identity. Require typed, reconciled, successful receipts and `0<p≤1` before BH. |
| Medium | `P/engine.py:500-513`, `P/runner.py:419` | Misalignment uses `expected+1` as a sentinel. A backend returning four scores for three bytes passed BPB validation. | Reject alignment failures explicitly before BPB calculation. |
| Medium | `P/eval_gate.py:515-527,584-615` | Direct `assess(initial_loss=NaN)` still returns `accepted`. Invalid baseline BPB silently becomes zero gain. | Validate initial/final losses and supplied reference scalars independently. |
| Medium | `P/__main__.py:104-105`, `P/runner.py:240-243` | Standalone audit supplies `fit_lock/inner_lock`, but audit reads `train_lock/eval_lock`. Wrong Inner lock returned `passed=true`. | Unify lock key names and reject unexpected keys. |
| Medium | `P/genome.py:141` | Two finite weights of `1e308` raise uncaught `OverflowError` before rational quantization. | Replace floating sum positivity check with `any(w > 0 ...)`. |
| Medium | `P/frames.py:112-129`, `P/server.py:255-260` | Per-frame read deadline works. Send-lock acquisition and the entire request lifecycle remain unbounded. | Propagate one absolute deadline through lock acquisition, frame transport and job completion. |

### P5-A — Joined falsifiers and benchmark integrity

| Severity | Location | Finding / reproduction | Exact fix |
|---|---|---|---|
| **Critical** | `C/bench/b1.rs:217-223,465-468,546-555,683-707` | Scripted Scouts receive the planted signal directly. Grading trusts statement prefixes instead of actual SQL. Untagged live claims default to `FALSE`. Reported 96% recall measures supplied-answer survival. | Separate verifier-only fixtures from discovery metrics. Grade independently reconstructed predicates and bind injection provenance outside model-visible text. |
| **High** | `C/bench/b1.rs:448-465,677-678,747` | Live mode has no injected-candidate delivery path. The naive arm still receives scripted oracle claims. | Inject the same blinded candidate through the registration pipeline and run both arms with equivalent model budgets. |
| **High** | `V/plan.rs:154-194`, `crates/localrsi-data-fabric/src/survey.rs:175-187` | Parent joins trust declared cardinality without target uniqueness validation. Two matching parent records multiply a fact twice. | Require verified unique target keys or return `Unresolved` before planning. |
| **High** | `V/plan.rs:317-323,446-465,522-528` | Binary child outcomes use categorical bitsets. `{0}`, `{1}`, `{0,1}` become `1,2,3` instead of `0,1,1`. Boolean outcomes receive numeric masks. | Give outcomes a dedicated `MAX(CASE …)` binary aggregation and validate the actual domain. |
| **High** | `V/plan.rs:425-465`, `V/evidence.rs:267-277` | Two predicates on one child table are folded independently. Different child rows can satisfy each half of a conjunction that no single child satisfies. | Fold the complete predicate jointly per child key, preserving same-row semantics. |
| **High** | `V/plan.rs:297-306`, `S/runtime/action.rs:317-318,360-365` | Duplicate column names resolve to the first reachable table. The action parser rejects qualified names that the planner understands. | Carry qualified table/column identities from validated SQL and refuse ambiguous bare names. |
| **High** | `V/plan.rs:854-889`, `V/etl.rs:487-497,560-569` | **E5 false positive.** Ten genuine 100× premium purchases on one of 100 equal-volume days meet the unit heuristic. Numerical reproduction gave t=3.165 before removal and .007 afterward. Repair deletes both tails across all dates. | Require corroborating unit metadata or mark unresolved. Restrict repairs to the detected direction and incident dates. |
| **High** | `V/plan.rs:592-605`, `V/mod.rs:143-144,196-202`, `V/etl.rs:487-497` | Schema-qualified tables receive no CTE repair. Missing `scaled` evidence can leave a detected unit break with a passing verdict. | Rewrite resolved table references through the SQL AST. Require applicable repairs or return `Unresolved`. |
| **High** | `V/plan.rs:1355-1373`, `V/leakage.rs:171-188` | Latest parent timestamp masks leakage for earlier facts sharing a key. `Answer::Weak` also escapes late-child rejection. | Evaluate availability per fact identity/time and treat inconclusive repeats as unresolved. |
| Medium | `V/plan.rs:1132,1642-1647` | Delimiter-joined composite keys collide, e.g. `(a\|b,c)` and `(a,b\|c)`. | Group by typed columns or use injective length-prefixed encoding. |
| Medium | `S/report.rs:488-492,533-536`, `crates/localrsi-verifier/src/grounding/lexer.rs:92-113,309-313` | Grounding export works, but “fifty percent” and arbitrary backtick numbers escape counting. Grounding errors silently omit receipts. | Extend numeric parsing, restrict exemptions and require one successful grounding receipt per certified finding. |

### Other workers and CI

| Severity | Location | Finding / reproduction | Exact fix |
|---|---|---|---|
| **High** | `R/trainer.py:251-269`, MLX `engine.py:57`, CUDA `engine.py:94`, `workers/ml-zoo/localrsi_ml_zoo/models.py:103-112` | P2-L11 hashes can disagree with loaded weights. Engine caches ignore content changes. Size/mtime caches can reuse stale verification, including TabPFN. | Key model reuse by verified digest, compare expected hashes, and load immutable verified files. |
| Medium | `R/trainer.py:497-522` | P2-L12 drops rows before loss, but an entirely dropped batch still calls Adam. Existing momentum can move parameters. | Discard gradients and skip optimizer advancement when `trained == 0`. |
| Medium | `R/trainer.py:534`, `crates/localrsi-types/src/specialize.rs:262-278` | P2-L9 Python emits `off_policy`, Rust `TrainMetrics` discards it. | Add typed count and accumulate into the persisted dropped-row receipt. |
| Medium | `crates/localrsi-specialize/src/audit.rs:1123-1124`, `predict.rs:480` | P2-M7 fallback metadata exists, but grouped forecasts still split by entity and lack the 20% refusal. | Implement per-group rolling origin with purge gap and enforce fallback threshold. |
| Medium | `.github/workflows/ci.yml:347-352`, `C/bench/systems.rs:57` | P2-M18 nightly soak lasts **10 seconds**, versus required 30 minutes. | Implement and run the actual 1,800-second memory-growth gate. |
| Medium | `.github/workflows/ci.yml:301-306` | `strings … \| grep … \|\| true` masks scanner failures, potentially passing without scanning. | Scan binary bytes directly with Python and propagate read errors. |
| Medium | `scripts/rustc-wrapper.sh:12-26` | Wrapper matches arbitrary argument suffixes, misses release build-script outputs and custom Rustup roots, and automatically invokes ambient `sccache`. | Parse `--out-dir` explicitly, cover release build outputs and configured roots, make caching opt-in. |
| **High** | `templates/validate.py:490-500` | Existing 11c duplicate partition bug survives. Reproduced 45% effective Vault share passing validation. | Reject duplicate partition names before constructing the share map. |

### Verified closed or substantially improved

| Finding | Evidence |
|---|---|
| Paired sign-flip mathematics and minimum cluster floor | `P/eval_gate.py:777-807,864-876` — exact and Monte Carlo branches correct under independent symmetric differences. Null calibration **4.80% across 4,600 tests**. |
| Three-pair overlap and document isolation | `P/eval_gate.py:40,313-339`, `P/engine.py:179-183` — all pairs audited, posting lists consumed once, no cross-document training rows. |
| Domain/partition locks and principal freeze fields | `P/eval_gate.py:198-236,958-1036` — domain, partition, baseline steps, schedule, backend and test settings bound, subject to grouping defect above. |
| Full alphabet, LR replay, normalization, gradients | `P/python_backend.py:92`, `P/engine.py:602,621`, `P/genome.py:157-168` — regression tests passed. |
| Bounded standalone inputs and atomic output | `P/corpus.py:81-86,107-131`, `P/__main__.py:112-140` — file-size checks, synthetic limits and atomic replacement implemented. |
| P2-L12 token bounds and P2-L13 cancellation | `R/trainer.py:95-100`, `R/protocol.py:436-464` — vocabulary checks, per-request events and reader failure propagation present. |
| Child fanout and SQL quoting | `V/plan.rs:82-90,453-465,984-987` — ordinary child joins aggregate before joining. No direct identifier-injection defect found. |
| Subscriptions and grounding plumbing | `C/bench/b1.rs:336-373`, `S/store/export.rs:334-347` — explicit outcome clearance and receipt aggregation implemented. No scenario-ID branches found in production falsifiers. |
| CI structure | `.github/workflows/ci.yml:82-127,129-198,200-242,288-298` — invariant, PostgreSQL, worker and decimal 40 MB size checks wired. |

**Verification limits:** Rust, GPU, hosted CI and filesystem-writing integration tests were not executed. Rust findings are source-level, supplemented by independent numerical and SQL reproductions. Both validator self-tests passed. No files were modified.