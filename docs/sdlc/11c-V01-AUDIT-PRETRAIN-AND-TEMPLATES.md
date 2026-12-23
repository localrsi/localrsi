# Audit Part 3 — Pretrain runner and research templates

**Verdict — Block statistical certification until the High-severity findings are resolved.**

Reviewed all 21 Python files, five YAML manifests, JSON schema, validator and `template.rs`. Read-only throughout.  
**Verification:** 76 tests passed, 2 skipped (MLX and Torch). All five manifests and validator self-tests passed. Additional in-memory checks exposed the following gaps.

Paths below use `P/` = `workers/pretrain-runner/localrsi_pretrain_runner/`, `T/` = `templates/`, `R` = `crates/localrsi-cli/src/template.rs`.

## 1. Statistical integrity and anti-cheating

| Severity | Location | Finding and reproduction | Exact fix |
|---|---|---|---|
| **High** | `P/eval_gate.py:452-469`, `R:906,937` | **Single-cluster false significance.** Confirmed one 320-byte sealed document produces `p=0.00009999`, with identical CI endpoints, for any positive improvement. This passes first-look BH at denominator 64 and α=0.05. | Refuse certification with insufficient independent clusters. Return `p=1` and an explicit insufficient-evidence status. |
| **High** | `P/eval_gate.py:432-469` | **Uncalibrated bootstrap test.** Four equal-sized positive differences also produce `p=1/10001`. Under independent symmetric binary differences, all four are positive with probability 6.25%. | Implement a justified null-based paired test, such as exact sign permutation under exchangeability. Validate empirical type-I error across sample sizes. |
| **High** | `P/eval_gate.py:202-211,432-438` | **Pseudoreplication.** Consecutive chunks discard document boundaries. One long document contributes multiple correlated observations, while short documents share chunks. | Preserve document or source-group IDs, aggregate paired bit totals and byte counts per independent group, and resample groups. |
| **High** | `P/runner.py:220-222,287-301` | **Inner-to-Sealed leakage.** Confirmed an exact inner-holdout copy under a different sealed document ID passes both audits. Only Fit–Inner and Fit–Sealed are compared. | Audit all three partition pairs inside the trusted gate before certification. Group duplicate content before splitting. |
| **High** | `P/engine.py:159-162,194-197`, `P/eval_gate.py:175-191` | **Training stream differs from audited corpus.** Confirmed two 32-byte Fit documents concatenate into a complete 64-byte evaluation document, while the audit reports zero contaminated bytes. | Sample within individual documents or insert explicit boundaries that cannot reproduce evaluation bytes. Audit the actual training representation. |
| **High** | `R:713,720-731,784` | **Split changes with experimental seed.** Document ID `4` is Sealed with seed 1 and Fit with seed 2. Dataset identity also depends on the resulting partitions. | Establish an immutable dataset fingerprint before splitting. Persist a separate split seed and fixed Vault membership across training-seed experiments. |
| **High** | `P/runner.py:283-305`, `P/eval_gate.py:472-474` | **Incomplete freeze.** Confirmed changing baseline steps from 15 to 1 changes baseline BPB while retaining the same freeze hash. Fit lock, backend and comparison settings are also omitted. | Freeze and verify a versioned experiment manifest containing both recipes, steps, locks, seeds, resolved backend, evaluation protocol and test settings. |
| **High** | `R:606-610,794-795,818-839`, `P/eval_gate.py:391-395` | **Failed trials can advance.** `assess()` retains valid BPB for failed runs. Rust ranks by finite BPB alone and accepts the same condition for the baseline. | Require `assessment.verdict == accepted` before baseline selection, promotion and best-trial reporting. |
| **High** | `R:912-940` | **Certification lacks complete receipt validation.** Missing baseline BPB becomes infinity. Out-of-range p-values are clamped. Returned rows are not reconciled against frozen identities and counts. | Deserialize typed receipts, require finite valid scores and `0 < p ≤ 1`, verify exact ordered finalist correspondence, locks, successful status and comparison metadata. Reject malformed receipts. |
| **Medium** | `P/runner.py:233,319`, `P/engine.py:450` | **Genome controls evaluation context resets.** With the same Python proxy and one warmup step, changing sequence length 32→64 changed BPB from 5.404327 to 5.407006. | Pin an evaluation window independently of the genome and record it in the freeze and receipts. |
| **Medium** | `P/eval_gate.py:108-115,120`, `P/runner.py:125-132,292` | **Incomplete corpus binding.** Domain changes leave locks unchanged despite affecting curriculum sampling. An Inner lock supplied as a Sealed lock verifies successfully against identical bytes. | Include domain in a versioned lock format in both languages. Require the expected partition explicitly and reject duplicate IDs. |
| **Medium** | `P/runner.py:178-185,220-222,297-301`, `T/pretrain-research.yaml:84` | **PE-02 policy drift.** The manifest requires `n=50`, tolerance zero. Worker permits configurable values. An empty corpus audit also returns `passed=true`. | Enforce the manifest's fixed audit policy for certified operations. Require nonempty Fit and evaluation bytes. |
| **Medium** | `P/python_backend.py:86-90,173-187,301-314` | **Full-alphabet probability deficit.** With all 256 training bytes, the unused escape class retains probability mass. Confirmed total byte probability **0.99477255** at BOS. | Allocate an escape output only when unseen bytes exist. Test normalization for alphabet sizes 1, 255 and 256. |
| **Medium** | `P/eval_gate.py:223-224,242-254,353-369`, `T/pretrain-research.yaml:85` | **PE-03 inconsistency.** `bits_per_byte([5e-10],1)` accepts negative BPB. NaN log-probabilities receive failure −0.1 instead of integrity −0.2. | Reject positive log-probabilities or clamp numerical noise to zero before summation. Classify nonfinite evaluation probabilities as integrity failures. |
| **Medium** | `P/eval_gate.py:364-383,391-406`, `P/engine.py:431-435` | **Incomplete finite checks.** Direct `assess()` with NaN wall time returned `accepted` and reward 0.58333. Gradient norms are recorded without a finite check. Ordinary NaN log-probabilities are already rejected. | Validate every measured scalar and gradient norm before comparison. Require finite, nonnegative BPB and valid timing measurements independently of `problems`. |
| **Medium** | `P/engine.py:413-420`, `P/runner.py:251-252` | **Pinned steps cannot reproduce time-based schedules.** Fake-clock run and nine-step replay produced different second losses, 3.774537 versus 3.777442. | Persist and replay per-step LR values or use the same deterministic step-based schedule for ranking and reproduction. |
| **Medium** | `P/genome.py:138-144` | **Non-idempotent canonical genome.** Weights `1,1,4` normalize to `.166667,.166667,.666667`, then `.166667,.166667,.666666` on revalidation. Fingerprints change. | Quantize normalized weights into exactly 1,000,000 integer units using deterministic largest-remainder allocation. |
| **Medium** | `R:590-593`, `P/engine.py:159-177` | **Ordinary directory corpora fail.** Root-level documents have domain `default`. Every generated candidate specifies only `prose` and `records`, producing `curriculum_empty`. | Generate curricula from actual Fit domains and always include an eligible fallback pool. |

## 2. Security and resource-control review

These are defensive control observations and remediation recommendations. I have omitted operational exploit procedures.

| Priority | Location | Required control or correction |
|---|---|---|
| **High** | `R:282-307`, `P/corpus.py:54-64` | Enforce consistent root confinement and regular-file-only ingestion. Use descriptor-relative, no-follow traversal, reject symlink roots and descendants, and apply bounded reads before allocation. |
| **High** | `R:38-43,386-395` | Isolate validator and worker subprocesses. Clear inherited environment variables, explicitly allowlist required values, use a trusted interpreter and controlled working directory, and install the worker for isolated Python execution. |
| **High** | `R:446-484,489-515`, `P/frames.py:99-129` | Enforce absolute deadlines across complete reads, writes and operations. Heartbeat liveness must remain separate from request completion. Cancel and terminate overdue children. |
| **High** | `P/runner.py:88-109,309`, `R:772-778`, `T/pretrain-research.yaml:56-58` | Preserve wall ceilings in step mode. Confirmed a three-step, one-second fake-clock budget ran for five seconds before retrospective rejection. Rust omits the declared rung wall budgets entirely. Enforce both limits during execution. |
| **High** | `P/server.py:179-184`, `P/engine.py:381-393`, `R:513-515` | Enforce aggregate document, byte and memory budgets across ingestion, model construction, training and evaluation. Process heartbeat memory measurements in the supervisor and enforce an independent process-level ceiling. |
| **Medium** | `P/eval_gate.py:176-192,462-464`, `P/engine.py:247-250,396-407` | Bound overlap processing, bootstrap work and retained training histories. Process each matched window posting list once, stream summary statistics and check cancellation throughout expensive loops. |
| **Medium** | `P/__main__.py:124-125,142-144`, `P/corpus.py:26,36,42-49` | Bound standalone configuration and synthetic corpus sizes. Maintain incremental generation lengths, validate input types and use safe atomic receipt writes. |
| **Medium** | `R:367-375,407-408` | The socket parent is explicitly `0700`. The socket itself has no explicit `0600` assignment. Create the private directory atomically with restrictive permissions, set socket mode `0600` immediately after binding and verify both modes in tests. |
| **Low** | `P/server.py:167-170,231` | Bound token input length, require the expected token format and associate cancellation with the active request ID. |

**Existing protections:** The worker uses an explicit operation registry, declarative genomes, JSON decoding, frame-size checks and stdin-delivered authentication tokens. File handoff is refused. No direct genome-driven `eval`, `exec`, pickle deserialization or worker environment-secret serialization was identified in scope.

## 3. Template schema and validator correctness

| Severity | Location | Finding and reproduction | Exact fix |
|---|---|---|---|
| **High** | `T/validate.py:490-505` | **Duplicate partition names accepted.** Confirmed shares `[sealed=5, fit=40, inner=15, sealed=40]` validate successfully despite 45% effective Vault share. | Reject duplicate partition names before constructing the share map. Require exactly one Vault entry. |
| **Medium** | `T/validate.py:375-426`, `T/template.schema.json:34-46` | Numeric defaults may be absent or null. An enum-list without allowed values and with `default=[]` also passes. | Require explicit defaults and type-specific mandatory properties. Validate enum-list values, uniqueness and cardinality. |
| **Medium** | `T/validate.py:91-94,329-330,415-422` | A nested curriculum weight `1e999` parses as infinity and passes validation. The runner rejects it. | Reject nonfinite floats during scalar parsing and recursively validate numeric defaults and their sums. |
| **Medium** | `T/validate.py:320-323`, `T/template.schema.json:10` | `schema_version: true` passes because Python considers `True == 1`. | Implement JSON-type-aware `const` and `enum` comparisons. Require integer schema versions explicitly. |
| **Medium** | `T/validate.py:461-469` | Cloud rung budgets `[400,300,1200]` pass despite decreasing. | Validate monotonicity of effective cloud budgets, including local fallback values. |
| **Medium** | `T/validate.py:506-518`, `T/template.schema.json:183-191` | Undeclared reward partitions and inverted component ranges `[1,0]` pass. | Require a declared or explicitly derived reward partition and ordered, finite component bounds. |
| **Medium** | `T/db-discovery.yaml:61-63,69-76` | Reward references `inner_holdout`, while only Discovery and Sealed are declared. Its additive formula also conflicts with the declared multiplicative form. | Model the derived holdout explicitly and represent the actual composite reward structure in the schema. |
| **Medium** | `T/validate.py:477-478` | TPL-13 checks a string prefix without validating path components or resolved containment. | Require normalized relative components and verify containment under the trusted workers root. Prefer an executor-to-package allowlist. |
| **Medium** | `T/validate.py:40-67,79,115-124,558`, `R:38-55` | Parser inconsistencies. `[a,b,]` becomes `[a,b,null]`, escaped quotes disrupt comment handling, and malformed JSON escapes raise uncaught `JSONDecodeError`. Rust separately parses YAML. | Use one authoritative parser and pass its validated canonical representation to Rust. Convert parsing errors to structured validation errors. |
| **Low** | `T/validate.py:533-534` | Contract version `0.0.1` passes while `0.10.0` fails. | Compare parsed numeric version tuples against `(0,2,0)`. |
| **Low** | `T/validate.py:485-487`, `T/template.schema.json:117-123` | Integer-bucket axes without `buckets` pass. | Require kind-specific descriptor properties and validate enum values for uniqueness. |
| **Medium** | `R:733-739,946-989`, `T/pretrain-research.yaml:109-111` | Run identity omits backend, code version and step configuration. Final receipts omit declared measurements, including peak memory, token counts and maximum step duration. | Bind execution-affecting settings into run identity and validate emitted receipts against a machine-readable receipt schema. |

## 4. Recommended release gates

1. **Block certification** until null calibration, independent clustering, cross-partition overlap and complete experiment freezing are fixed.
2. **Enforce execution limits** independently of worker-reported measurements and heartbeat activity.
3. **Add regression tests** for every confirmed counterexample above, including schema/runner parity and actual receipt completeness.

**Limitations:** Rust findings are static source-review findings. The Rust binary, filesystem-writing integration tests, socket subprocess tests and unavailable accelerator backends were not executed. No repository files were modified.