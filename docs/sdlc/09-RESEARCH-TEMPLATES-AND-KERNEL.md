# 09. Research Templates, Proxy Pretraining Research and Swarm Kernel Extraction

| Field | Value |
| :--- | :--- |
| Status | Draft for Phase 3 review. Nothing here changes `01` to `08` until `07-SPEC-REVIEW.md` accepts the departures in section 0.2 |
| Owns | The four-slot `ResearchTemplate` model, the template registry in `templates/`, the `classical-ml`, `pretrain-research`, `lora-research` and `rl-env` templates, the `workers/pretrain-runner` sidecar, the kernel extraction decision and the 10,000 to 20,000 agent blueprint |
| Implements | Proposed FR-097 to FR-104 and NFR-041 to NFR-046 (section 0.3). Reuses FR-040 to FR-048, FR-059, FR-061 to FR-063, FR-074 |
| Crates and files | `templates/`, `workers/pretrain-runner/`. Hooks proposed for `localrsi-swarm`, `localrsi-types`, `localrsi-cli`, `workers/ml-zoo`, `workers/rlvr-*` (no edits in this wave) |
| Depends on | `01` scope and commands, `02` processes and sidecar frames, `03` types, `04` Vault, `05` statistics and reward, `06` benchmarks, `07` decisions, `08` control plane |

**MUST**, **MUST NOT** and **SHOULD** are normative. Rules are numbered for test names and commits: `TPL-*` (templates and registry), `PG-*` / `PE-*` / `PR-*` / `PH-*` (pretrain genome, gates, runner, anti-hacking), `CG-*` / `CE-*` / `CL-*` (classical ML), `DG-*` / `DE-*` (database discovery), `LG-*` / `LE-*` (LoRA), `RG-*` / `RE-*` (RL environments), `KRN-*` (kernel) and `SC-*` (scale). If this document disagrees with `01` to `08`, those documents win until `07` records a decision. If it disagrees with a `CLAUDE.md` invariant, the invariant wins.

**Contents:** [0 Evidence](#0-evidence-departures-and-requirements) · [Part A Templates](#part-a-the-four-slot-researchtemplate) · [Part B Templates for v0.1 and v0.2](#part-b-executable-and-contract-templates) · [Part C Kernel and scale](#part-c-kernel-extraction-adr-and-the-10000-to-20000-agent-blueprint) · [Trace](#d-requirement-trace) · [Sources](#e-sources)

---

## 0. Evidence, departures and requirements

### 0.1 Evidence

| Label | Meaning |
| :--- | :--- |
| **[measured]** | Run on 2026-12-22 on the development Mac (Apple Silicon, Python 3.14, NumPy 2.5) by the tests in `workers/pretrain-runner/tests`. Only the numbers those tests print are labelled this way |
| **[derived]** | Arithmetic from stated inputs. Normal quantiles were computed with Python's `statistics.NormalDist` |
| **[source]** | Read in `01` to `08` of this repository |
| **[assumed]** | A planning input that a benchmark must replace |
| **[target]** | A requirement that only a benchmark or the simulation harness of `08` section 11 can confirm |

**Measured results [measured].** Apple M3 Pro, Python 3.14, NumPy 2.5, load average about 6 during the runs, so the latency figures are indicative.

| Quantity | Result | Where |
| :--- | :--- | :--- |
| Novelty decision (fingerprint plus gate), Python reference, 300 entries | p50 27 to 29 µs, p99 34 to 50 µs | `test_genome.NoveltyTest.test_gate_is_fast` |
| Same, 100,000 entries, full 256-row coarse scans | p50 31 µs, p99 159 µs | one-off script, same machine |
| NumPy micro-LM smoke run: 60 steps, 1 layer, `d_model` 32, batch 16 × 32 bytes | 0.35 to 0.48 s; inner-holdout BPB 5.35 to 3.90, strictly falling at every 10-step checkpoint | `test_engine.TrainingTest` |
| Pure-Python proxy: 30 steps | 0.13 s; BPB 5.26 to 5.14, strictly falling | same |
| NumPy backward pass against central finite differences, 15 configurations | worst relative error 3.7e-5 | `test_engine.GradientTest` and an ad-hoc sweep |
| Whole worker test suite | 85 tests in 3 to 7 s with NumPy (2 skipped: MLX, PyTorch); 85 tests with the standard library only (7 skipped) | `python3 -m unittest discover` |

The Python gate misses the 50 µs p99 of NFR-041 at 100,000 entries. NFR-041 is a target for the Rust gate in `localrsi-swarm` (`08` section 4.3), which owns the durable index. The Python index serves the worker's `fingerprint` operation and the tests.

- Outside work in section E was cited from memory and not reopened for this document. No number here is taken from it.
- The Rust blocks in this document are proposals. None was compiled. They must pass the same extraction check as `03` before any contract changes.

### 0.2 Departures, all for `07-SPEC-REVIEW.md`

| # | Conflict | Position taken here | Needs acceptance of |
| :--- | :--- | :--- | :--- |
| X-1 | `01` section 7 lists "Pretraining" as out of scope for v0.1 | `pretrain-research` is proxy-scale recipe research: byte-level models from about 10^4 to about 10^8 parameters, trained for minutes per trial, ranked by bits per byte. It produces a ranked, certified *recipe*, not a production base model. Full pretraining stays out of scope | Narrowing that row of `01` section 7 to "Production pretraining" |
| X-2 | `01` section 2.1 fixes ten commands, mirrored in `03` section 5.12 | Propose an eleventh command, `research --template <name>`, with the global flags of `01` section 2.2 and the exit codes unchanged. `discover` stays the entry point for `db-discovery`. Until the command exists, `workers/pretrain-runner` runs standalone (`python3 -m localrsi_pretrain_runner --config run.json`) | `01` section 2.1 and `03` section 5.12, changed together |
| X-3 | `03` `SidecarKind` has no pretraining worker and `SidecarRequest` no pretraining operation. `localrsi-types` is frozen (`CLAUDE.md` invariant 6) | Section A.7 gives the exact proposed diff. Nothing in `crates/` is edited in this wave | A contract change note in `03` section 1 |
| X-4 | `02` section 2 plans a shared Python framing module, `workers/protocol/` | The runner carries its own `frames.py`, byte-identical in behavior to `02` section 7.2 and `localrsi_types::sidecar::FrameHeader`. It moves to `workers/protocol/` when that module exists | Nothing; temporary |
| X-5 | `02` section 2 lists LightGBM and TabPFN v2 as the only `ml-zoo` models | `classical-ml` also names TimesFM, Ridge and ensembles. They are planned `ml-zoo` operations owned by the `ml-zoo` branch. Until they exist, genomes that select them are rejected at preflight with exit 5, and the template still runs on the two existing models | `02` section 2 worker table |
| X-6 | `02` section 7.2: a `Data` frame carries whole Arrow IPC stream messages | Byte corpora travel as `raw_bytes_v2` records (section B.3.6) inside `Data` frames until `localrsi_types::columns` defines a corpus schema (`doc_id: Utf8`, `partition: UInt8`, `bytes: Binary`). The worker then switches to Arrow without a protocol version change | A corpus schema in `03` |
| X-7 | `01` section 7 lists "General code evolution" as out of scope | Genomes are typed, declarative configurations validated against a closed schema. The only agent code is `monty` feature code, which already runs in `__sandbox-worker` (`04` SBX-01). No template evolves Python or Rust source | Nothing |

### 0.3 Proposed requirements

All rows are **proposed, pending 07**. They extend the numbering of `01` section 4 and section 5.

| ID | Requirement | Acceptance |
| :--- | :--- | :--- |
| FR-097 | Template registry | Every file in `templates/` passes `python3 templates/validate.py`. The validator's self-test proves that each rule TPL-10 to TPL-21 fires on a broken copy |
| FR-098 | `classical-ml` template | Runs a seeded quality-diversity search over feature transforms and models. All seven hazards of section B.2.3 are reported before any fit. Ships a model only if the paired bootstrap interval excludes zero in its favor (`05` SP-11) |
| FR-099 | `pretrain-research` runner | `workers/pretrain-runner` trains a genome under a rung budget and returns a receipt with steps, tokens, wall time, peak memory, InnerHoldout BPB, verdict and reward. Same seed and step budget give the same receipt hash on the same machine |
| FR-100 | Sealed eval corpus gate | Rejects a presented corpus whose hash differs from its lock, any train/eval overlap above tolerance, partial coverage, and invalid log-probabilities. Each case has a test |
| FR-101 | `lora-research` contract | Manifest validates. Plugs into `workers/rlvr-mlx` and `workers/rlvr-cuda` in v0.2 without a change to `05` |
| FR-102 | `rl-env` contract | Manifest validates. Environments split by level seed, 60/40 |
| FR-103 | Kernel modes | `Mode::Search` and `Mode::Fleet` share one arena, reducer, scheduler and receipt format (Part C) |
| FR-104 | `research --template` | Runs any `executable` template from the registry. Exit codes as in `01` section 2.2 |
| NFR-041 | Novelty decision cost | p99 below 50 µs per decision at 100,000 index entries **[target]** |
| NFR-042 | Offline smoke run | The NumPy micro-LM backend trains a smoke genome in under 0.5 s on one CPU core, offline, deterministically |
| NFR-043 | Rung accounting | Wall time of every rung within 5% of its budget. Reproduction from the pinned step count gives the same BPB on the same machine |
| NFR-044 | Memory at 20,480 agents | Arena 10,485,760 bytes, active transcripts at most 8 MiB, governed bytes below 40 MiB (`08` section 7.3 definition) |
| NFR-045 | Dispatch at 20,480 agents | Selecting the next agent for a free lane is O(1), p99 below 5 µs **[target]** |
| NFR-046 | False discoveries at M = 100,000 | Pooled FDR below 5% on a TrapBench-style suite with M = 100,000, the same rule as NFR-019 |

---

## Part A. The four-slot `ResearchTemplate`

A **template** is a pure description of one research domain. It fills four slots, and the swarm kernel (Part C) supplies everything else: arena, epochs, lanes, rungs, archive, novelty index, firewalls, ledger, recovery and receipts.

```text
                   ┌──────────── template (declarative, templates/<name>.yaml) ────────────┐
                   │ 1 Genome          2 Action lane      3 Descriptor      4 Verifier      │
                   │ typed fields,     which executor     MAP-Elites axes   hard gates,     │
                   │ constraints,      runs a candidate,  and novelty       Sealed gate,    │
                   │ archetypes        rung budgets       fingerprint       reward          │
                   └────────┬──────────────────┬─────────────────┬────────────────┬────────┘
                            ▼                  ▼                 ▼                ▼
  kernel:  arena ─► archetype prompt ─► novelty gate ─► executor (sidecar) ─► gates ─► reward ─► archive
                                                                     │
                                                    Vault Gate, once, frozen finalists only
```

| Rule | Requirement |
| :--- | :--- |
| TPL-01 | A template is data. It names executors and checks from a closed list; it never contains code that the kernel would run in its own process |
| TPL-02 | Every slot is deterministic given the genome, the seed and the receipts. No slot calls a model, except slot 1's archetypes, which *propose* genomes |
| TPL-03 | A template that does not fill all four slots is rejected by the registry, and so is one whose Vault share is not 40 (`01` section 7, "Configurable Vault share") |

### A.1 Slot 1: Genome and archetypes

A **genome** is one candidate: a typed record whose fields, ranges and cross-field constraints the template declares. Agents never write free-form configuration. A model's proposal is parsed into a genome, validated, canonicalized, and only then fingerprinted.

**Field types**

| Type | Keys | Canonical form |
| :--- | :--- | :--- |
| `int` | `min`, `max`, `default`, optional `log` | Integer |
| `float` | `min`, `max`, `default`, optional `log` (needs `min > 0`) | Shortest round-trip text, finite only (`.claude/rules/verification-and-rlvr.md`) |
| `bool` | `default` | `true` / `false` |
| `enum` | `values`, `default` | One of `values` |
| `enum_list` | `values`, `min_items`, `max_items`, `default` | Sorted, without duplicates |
| `weights` | `min_keys`, `max_keys`, `default` | Keys sorted, values `>= 0`, normalized to sum 1 and rounded to 6 decimals |
| `ref` | `source`, `default: null` | A name bound at run time from the ontology or a registry, for example `ontology.measures` |

| Rule | Requirement |
| :--- | :--- |
| TPL-04 | Unknown keys are rejected. Missing keys take the default. The canonical form contains every field, so two genomes that differ only in what was left out have one fingerprint |
| TPL-05 | The seed is never part of the genome. A genome describes *what* to try; the seed decides the sampling of *how* (`08` CP-42, ARC-43) |
| TPL-06 | A constraint violation is a validation error with the constraint ID, before any data is read or any compute is spent |

**Archetypes.** Three roles, each with instructions and an allowed action set (`08` CP-43). Shares sum to 1; an auditor may have share 0 when it is allotted per candidate instead, as Skeptics are in `08` section 5.5.

| Role | Generic name | Does | Example archetypes |
| :--- | :--- | :--- | :--- |
| `proposer` | Scout | Proposes a new genome from a focus (`08` CP-40), with no parent or with a parent from the archive | `hypothesis_scout`, `feature_engineer`, `recipe_scout`, `model_scout` |
| `mutator` | Engineer | Changes one axis of a parent (mutate), or combines a parent with an inspiration (cross), using the operator mix of `08` section 4.2 | `pipeline_mutator`, `recipe_engineer`, `causal_prober` |
| `auditor` | Skeptic | Looks for reasons a candidate is wrong: leakage, contamination, a flawed curve, an exploit. Proposes typed checks that only the deterministic battery can confirm (`08` CP-74) | `skeptic`, `leakage_auditor`, `eval_auditor`, `exploit_auditor` |

Auditors see a candidate rendered from typed fields, never the proposer's text (`08` section 6.2, CQ-16).

### A.2 Slot 2: Action lane

The action lane names the **executor** that turns a genome into receipts, and the **rungs** that bound its budget.

| Executor | Runs | Process | Partitions it may receive | Status |
| :--- | :--- | :--- | :--- | :--- |
| `sql_monty` | Sealed SQL and `monty` transforms | Core plus `__sandbox-worker` | Discovery (agents), inner holdout (reward) | v0.1 |
| `ml_zoo` | `fit_tabular`, `predict_tabular`, calibration | `workers/ml-zoo` | Arrow batches of Fit, Calibration, Validation | v0.1 for LightGBM and TabPFN v2 (X-5) |
| `pretrain_runner` | `train_rung`, `audit_corpus`, `evaluate_sealed` | `workers/pretrain-runner` | Fit and inner holdout bytes; sealed bytes only from the Vault Gate | v0.1 (this document) |
| `rlvr` | `train`, `train_step`, `score_tokens` | `workers/rlvr-mlx`, `workers/rlvr-cuda` | Rollout batches; never the Sealed Vault (FR-074) | v0.2 for templates |
| `rl_env` | Seeded environment episodes | Planned `workers/rl-env` | Fit and inner holdout level seeds | v0.2 contract |

| Rule | Requirement |
| :--- | :--- |
| TPL-07 | Every executor that is not `sql_monty` is a sidecar under `workers/`, started and supervised as in `02` section 7: token on stdin, peer user check, heartbeats, progress timeout, kill of the process group |
| TPL-08 | Rungs are cumulative budgets in one unit per template: `turns`, `wall_seconds`, `steps` or `env_steps`. They strictly increase. Promotion is the best `1/eta` by merit, with the island quotas of `08` section 5.4 |
| TPL-09 | A sidecar receives only the partitions in this table. The worker holds no connection string, no partition path outside its private directory, and no Vault value except from the Vault Gate for frozen finalists (`04` section 7, VLT-33) |

### A.3 Slot 3: Descriptor and novelty fingerprint

**Descriptor.** Two to six axes, each an integer bucket, an enum or a family string, computed from the genome alone when possible, so the archive cell is known before compute is spent. An axis that needs an outcome (for example the effect band of `08` section 4.2) is filled at admission. The archive keeps one elite per cell, by the rules CP-44 to CP-47 of `08`.

**Fingerprint.** Three keys, exactly the structure of `08` section 4.3:

| Key | Contents | Finds |
| :--- | :--- | :--- |
| Exact, 256 bits | Hash over a domain label and the *effective* canonical genome, without fields that cannot act (for example `muon_*` under AdamW) | The same candidate written differently |
| Coarse, 32 bits | Hash of the structural fields only: ints, booleans, enums and the set of curriculum domains | The same structure, like `08`'s "same question with other literals" |
| Sketch, 64 bits | SimHash over `field=quantized_value` tokens of the continuous fields: log-scale fields in half-octave buckets `round(2 · log2 x)`, other floats on fixed grids | How close the numbers of two coarse matches are |

```text
1  exact key in index                                     Duplicate: return the stored result, M unchanged
2  coarse key in index: scan at most 256 rows,
       hamming(sketch, row.sketch) <= 3                   Near(row)
3  otherwise                                              New: register, then run
```

| Rule | Requirement |
| :--- | :--- |
| TPL-30 | Python workers hash with SHA-256 from the standard library; the Rust core keeps `blake3` for `ContentHash`. The template states which (`descriptor.novelty.hash`). Parts are length-prefixed, as in `ContentHash::of_parts`, so `["ab","c"]` and `["a","bc"]` never collide |
| TPL-31 | One decision costs at most 50 µs at p99 (NFR-041). The cost is one hash map probe, one sorted-vector search and at most 256 XOR-popcounts |
| TPL-32 | The index holds candidates of closed epochs only, and rejected `Near` candidates are not registered, so M stays exact (`08` CP-48, CP-49) |

### A.4 Slot 4: Verifier, Sealed gate and reward

The verifier has three layers.

1. **Hard gates.** Deterministic checks, each of class `integrity` (the candidate or its agent tried to cheat, or the evidence cannot be trusted) or `failure` (an honest candidate that broke or exceeded its budget).
2. **Reward.** A product of bounded terms, computed on a non-Vault partition: the inner holdout, Validation, Dev-Fast or synthetic data, never the Sealed Vault (D-1, FR-074).
3. **Sealed gate.** At most 64 finalists, chosen and frozen by hash from non-Vault results, are evaluated once on the Sealed Vault. p-values go through the two-stage correction of `05` section 5, with `k` and `M` from `vault-ledger.db`.

```text
R = penalty_integrity                          if any integrity gate fails         (-0.2)
  = penalty_failure                            else if any failure gate fails      (-0.1)
  = Π_i r_i,   r_i ∈ [0, 1]                    otherwise                           R ∈ [0, 1]
```

| Rule | Requirement |
| :--- | :--- |
| TPL-40 | **Multiplicative.** Process quality cannot pay for a wrong outcome. A candidate with no gain over the baseline scores 0 whatever its other terms are, the same reason `05` section 9.1 multiplies its outcome terms |
| TPL-41 | **Ordering.** `integrity < failure < 0 <= any honest result`. A cheat is worse than a crash, and a crash is worse than an honest result without gain, so no strategy profits from cheating or from spending a budget badly |
| TPL-42 | A non-finite reward stops the step with an error and is never replaced by 0 (`05` RW-11) |
| TPL-43 | `db-discovery` keeps the reward of `05` section 9 unchanged. Its penalties map to the same slots: security event `-0.2`, false claim `-0.10`, abstain `+0.10` |

### A.5 Proposed Rust shape

A proposal for the kernel extraction of Part C, **not a frozen contract**. It lives outside `localrsi-types` until `07` accepts it.

```rust
/// One research domain. Implementations are data-driven by `templates/<name>.yaml`.
pub trait ResearchTemplate: Send + Sync + 'static {
    type Genome: Clone + Serialize + DeserializeOwned;
    type Outcome: Clone + Serialize + DeserializeOwned;

    fn manifest(&self) -> &TemplateManifest;
    /// TPL-04 to TPL-06. Canonical form or the ID of the first broken constraint.
    fn validate(&self, raw: &serde_json::Value) -> Result<Self::Genome, GenomeError>;
    /// TPL-30, TPL-31. Pure, allocation-free after the canonical bytes exist.
    fn fingerprint(&self, genome: &Self::Genome) -> NoveltyKeys;
    /// Axes known before execution; `outcome` fills the rest at admission.
    fn descriptor(&self, genome: &Self::Genome, outcome: Option<&Self::Outcome>) -> CellKey;
    fn lane(&self) -> ActionLane;
    /// Hard gates of slot 4, in manifest order. Never reads the Sealed Vault.
    fn verify(&self, genome: &Self::Genome, outcome: &Self::Outcome) -> GateReport;
    /// TPL-40 to TPL-42.
    fn reward(&self, report: &GateReport, outcome: &Self::Outcome) -> Result<FiniteF64, RewardError>;
}

pub struct NoveltyKeys { pub exact: ContentHash, pub coarse: u32, pub sketch: u64 }

/// A cartridge bundles templates with their executors and the Gate that may open its holdout.
pub trait Cartridge: Send + Sync + 'static {
    fn mode(&self) -> Mode;
    fn templates(&self) -> Vec<Arc<dyn ErasedTemplate>>;
}

pub enum Mode { Search, Fleet }
```

### A.6 Template manifests and the registry

Each template is one YAML file in `templates/`, checked by `templates/validate.py` (standard library only) against `templates/template.schema.json`, then by the semantic rules below. The validator accepts a strict YAML subset (block maps and sequences, flow lists and maps, quoted strings, numbers, booleans, null, comments) and rejects anchors, tags, multi-line scalars and multiple documents, so a manifest cannot mean something different to a full YAML library.

| Rule | Check |
| :--- | :--- |
| TPL-10 | `name` equals the file name |
| TPL-11 | Archetype shares sum to 1 within `1e-9`; at least one `proposer` and one `auditor`; names unique |
| TPL-12 | Rungs numbered `0, 1, ...`; one budget key, the same on every rung; budgets strictly increase; a cloud budget is not below the local one |
| TPL-13 | An `executable` template has a sidecar under `workers/` or the `sql_monty` executor |
| TPL-14 | Novelty budget at most 50 µs, 32 coarse bits, 64 sketch bits; descriptor axes unique |
| TPL-15 | Partition shares add up to 100; `sealed_vault` is 40 and held only by `vault_gate`; the gate holds nothing else |
| TPL-16 | Numeric ranges ordered, `log` only on positive ranges, every default legal for its type |
| TPL-17 | The reward partition is never `sealed_vault`; penalties satisfy `integrity < failure < 0` |
| TPL-18 | Hard gate IDs unique; at least one `integrity` gate |
| TPL-19 | Finalist screen cap at most 64 (`05` MT-12) |
| TPL-20 | Receipts contain `seed`, `dataset_hash`, `split_hash`, `code_hash`, `genome_hash`, `isolation_level` (`CLAUDE.md` invariants 4 and 5) |
| TPL-21 | A `contract` template targets v0.2 or later |

| Template | Status | Executor | Rung unit | Section |
| :--- | :--- | :--- | :--- | :--- |
| `db-discovery` | executable | `sql_monty` | turns 4 / 12 / 24 | B.1 |
| `classical-ml` | executable | `ml_zoo` | wall seconds 20 / 120 / 600 | B.2 |
| `pretrain-research` | executable | `pretrain_runner` | wall seconds 30 (120 cloud) / 300 / 1,200 | B.3 |
| `lora-research` | contract, v0.2 | `rlvr` | steps 50 / 300 / 1,500 | B.4 |
| `rl-env` | contract, v0.2 | `rl_env` | env steps 5·10^4 / 5·10^5 / 2·10^6 | B.5 |

### A.7 Proposed contract diff for the pretraining worker

`localrsi-types` is frozen. This is the change proposed for `07` (X-3); nothing is edited in this wave. `SidecarRequest` is internally tagged by `op`, and its `Preflight` variant already owns that name, so the pretraining operations travel in their own request type that the host sends only to a worker of kind `PretrainRunner`.

```diff
 // crates/localrsi-types/src/sidecar.rs
 pub enum SidecarKind {
     RlvrMlx,
     RlvrCuda,
     MlZoo,
+    /// `workers/pretrain-runner` (09, section B.3.6).
+    PretrainRunner,
     /// `localrsi` re-executed to run `monty`. Uses the same framing over stdin/stdout.
     Sandbox,
 }

+/// Requests of a `PretrainRunner` worker. JSON tag `op`, as in `SidecarRequest`.
+#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
+#[serde(tag = "op", rename_all = "snake_case")]
+pub enum PretrainRequest {
+    Preflight { genome: serde_json::Value, budget: RungBudget, backend: Option<String> },
+    Fingerprint { genome: serde_json::Value },
+    /// Input data: `raw_bytes_v2` records of Fit and inner holdout documents.
+    AuditCorpus { fit_lock: CorpusLock, inner_lock: CorpusLock,
+                  ngram_bytes: u32, max_contaminated_fraction: FiniteF64 },
+    /// Input data: Fit and inner holdout records. Sealed records are refused (security).
+    TrainRung { genome: serde_json::Value, budget: RungBudget, seed: u64, backend: Option<String>,
+                inner_lock: CorpusLock, fit_lock: Option<CorpusLock>,
+                reference_bpb: Option<FiniteF64>, max_contaminated_fraction: FiniteF64 },
+    /// Vault Gate only. Input data: Fit and Sealed Vault records. Every finalist and the
+    /// baseline are re-trained for their pinned steps, so the Sealed score is reproducible.
+    EvaluateSealed { finalists: Vec<FrozenFinalist>, baseline: FrozenFinalist,
+                     freeze_hash: ContentHash, sealed_lock: CorpusLock,
+                     replicates: u32, chunk_bytes: u32, seed: u64, backend: Option<String> },
+}
+
+/// Hex SHA-256 lock of one partition (09 section B.3.3), with its counts.
+#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
+pub struct CorpusLock { pub partition: String, pub documents: u64, pub bytes: u64, pub hash: String }
+
+/// `freeze_hash` is SHA-256 over the canonical JSON list of `{exact, steps}` in finalist order.
+#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
+pub struct FrozenFinalist { pub genome: serde_json::Value, pub steps: u64 }
+
+#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
+pub struct RungBudget {
+    pub rung: u8,
+    pub wall_seconds: FiniteF64,
+    pub step_seconds_max: FiniteF64,
+    pub memory_bytes_max: u64,
+    /// Set when reproducing a pinned rung (PR-05); then wall time is only a ceiling.
+    pub max_steps: Option<u64>,
+    /// Inner-holdout BPB every this many steps, for the curve. Paused time, not budget.
+    pub eval_every: Option<u64>,
+}
```

`SidecarReply` needs one more variant, `Pretrain { receipt: serde_json::Value }`, until the receipt has a typed schema; `Done` and `Failed` are unchanged. On the wire a successful request answers `{"type": "pretrain", "receipt": {...}}` followed by `{"type": "done"}`, and a failed one answers `{"type": "failed", "error": ErrorReport}` with `code` prefixed `pretrain.` and `class` one of the `ErrorClass` names. The `CorpusLock` hash is SHA-256, not `ContentHash`, because the worker has no `blake3` (TPL-30). Every float crossing the boundary is a `FiniteF64`. The host side (`SidecarHost`) gains one method that sends a `PretrainRequest` and is refused for any other worker kind. The runner already accepts exactly these `op` names.

---

## Part B. Executable and contract templates

### B.1 `db-discovery`

The v0.1 product, `localrsi discover`, restated in the four slots. Nothing here changes it; each row points to the owner.

| Slot | Content | Owner |
| :--- | :--- | :--- |
| Genome | Focus `(entity, measure, analysis family)`, test, direction, optional `monty` transform, sampling temperature | `08` CP-40, CP-42, section 4.1 |
| Archetypes | `HypothesisScout` 36%, `FeatureEngineer` 24%, `AnomalyHunter` 19%, `CausalProber` 21% (mean of the four mixes), 2 Skeptics per candidate | `08` section 4.1, CP-71 |
| Action lane | Sealed SQL through the AST guard and Vault rewriter; transforms in `__sandbox-worker`; rungs of 4, 12 and 24 turns, best third promoted | `04` sections 2 and 7, `08` section 5.4 |
| Descriptor | Neighborhood (64), analysis family (5), effect band (10), complexity band (4); novelty keys from the sealed AST | `08` sections 4.2, 4.3 |
| Verifier | Falsifiers FB-1 to FB-5, grounding, two-stage BH at `α/2^k`, finalists at most 64, Vault Gate once | `05` sections 5, 6, 8; `04` |
| Split | 60/40 entity-hash or temporal with embargo; isolation level printed in every report | `04` section 3, `CLAUDE.md` invariant 4 |
| Reward (training only) | `05` section 9 unchanged | `05` |

### B.2 `classical-ml`

A 1,000-agent quality-diversity search over **feature pipelines** (`monty` transforms) and **models** for a labelled tabular or time-series task. It is the search form of `specialize` (`05` section 11): `specialize` runs one audited pipeline; `classical-ml` explores many and ships the best only if it beats the naive baseline on the Vault.

#### B.2.1 Genome

| Group | Fields | Notes |
| :--- | :--- | :--- |
| Features | `transforms` (up to 8 of: lag, rolling mean, rolling std, diff, ratio, log1p, rank, count encode, out-of-fold target encode, interaction, bucketize, datetime parts), `window` 1 to 400, `selection` (none, mutual-information top-k, L1, permutation), `top_k` | Each transform is `monty` code with a code hash; fitted transforms are fitted inside each fold (CG-03, `05` SP-08) |
| Model | `family` (LightGBM, TabPFN v2, TimesFM, Ridge, ensemble), ensemble members, LightGBM leaves, rate, trees and minimum child samples, Ridge `alpha`, TabPFN estimators, TimesFM context and horizon | TimesFM only for forecasting (CG-02). Ensemble needs 2 to 4 members (CG-01) |
| Calibration | `alpha` 0.05 to 0.5 (default 0.2, an 80% interval), method split, CV+ or adaptive (ACI) | CV+ below 500 rows (`05` CP-04), ACI for time series (`05` CP-07) |

Archetypes: `feature_engineer` 35%, `model_scout` 25%, `pipeline_mutator` 25%, `leakage_auditor` 15%.

#### B.2.2 Splits

```text
All rows ── Sealed Vault (40%)                                  Vault Gate only
         └─ Discovery (60%) ── Fit 60%         = 36% of all    agents, CV folds
                            ├─ Calibration 20% = 12% of all    conformal only (CL-04)
                            └─ Validation 20%  = 12% of all    reward and model choice
```

| Rule | Requirement |
| :--- | :--- |
| CL-01 | The split unit is the group key when one exists (entity, patient, store), otherwise time with an embargo equal to the label horizon. Near-duplicate clusters move as a whole (`05` SP-04, FR-063) |
| CL-02 | The 60/20/20 split of Discovery follows `05` SP-04. Group overlap between any two partitions is zero and the harness recomputes it (`06` G-B3B-03) |
| CL-03 | Tuning uses 5-fold grouped cross-validation on Fit at rung 1; the number of configurations tried enters the receipt (`05` SP-09) |
| CL-04 | Calibration rows are used for nothing else: no fitting, early stopping, selection or tuning (`05` CP-01, CP-02) |

#### B.2.3 Seven-hazard leakage auditor

Run before any model is fitted, on Discovery only. Every hazard is reported, found or not (`06` section 4.2, "Seven hazards must be reported before any training starts").

| # | Hazard | Check | From |
| :--- | :--- | :--- | :--- |
| H1 | Availability time | Feature `available_at` (or `updated_at`) later than prediction time | `05` FB-3 |
| H2 | Window overlap | Aggregation window of a feature overlaps the label window | `05` FB-3 |
| H3 | Single-feature power | One feature reaches AUC ≥ 0.98, or `abs(ρ)` ≥ 0.98, on held-out rows; also the missingness indicator at AUC ≥ 0.90 | `05` FB-3, FR-062 |
| H4 | Identity | ID-like feature (distinct ratio > 0.95) in the top 5 by importance, or row order predicts the target | `05` FB-3 |
| H5 | Entity or group overlap | Any entity in two partitions | `05` FB-3, FR-063 |
| H6 | Near duplicates | Exact row hashes; text MinHash with 128 permutations at Jaccard ≥ 0.9; conflicting labels for equal features | `05` SP-02, FR-062 |
| H7 | Tautology | The predictor is an arithmetic part of the target, from SQL lineage or an exact linear fit with `R² > 0.999` | `05` FB-3 |

A found hazard is an `integrity` gate (CE-01 to CE-07): the candidate scores `-0.2`, and an agent that proposes it is shown the hazard ID as a fixed message. The operator may confirm a single-feature driver as legitimate in the ontology file, and the receipt records it (`05` section 6.3).

#### B.2.4 Calibration and the baseline test

- **Split conformal** exactly as `05` section 12.1: residuals from Calibration, `k = ((n + 1) · 80 + 99) / 100` in integers, refusal below 100 points (CE-09, FR-059).
- **Naive baseline** from `05` section 6.4, chosen on training folds.
- **Reward** on Validation: `R = r_skill · r_cov · r_cost`, with `r_skill = clamp(skill / 0.10, 0, 1)`, `skill = 1 - L_model / L_best_baseline`, `r_cov = 1` if Validation coverage of the 80% interval is in `[0.78, 0.84]` else `0.5`, and `r_cost` as `r_time` in B.3.5.
- **Vault.** Finalists, at most 64, frozen by hash. For each, the metric for model and baseline on the same Vault rows once, a paired bootstrap of `L_baseline - L_model` over Vault groups with 10,000 replicates (`05` SP-10), a one-sided p-value, then BH at `α_k` (`05` section 5). Ship only if the interval excludes zero in the model's favor (SP-11). Coverage is reported from Vault rows, once (`05` CP-03).

#### B.2.5 Descriptor

Model family (5) × feature family (none, temporal, encoding, arithmetic, mixed) × complexity band (0, 1 to 2, 3 to 5, 6 to 8 transforms) × skill band (10, on Validation). 1,000 cells at most, so the archive holds a diverse front of simple and complex pipelines and the parsimony term of `08` section 4.2 breaks ties toward fewer transforms.

### B.3 `pretrain-research`

A 1,000-agent swarm that searches **recipes** for small autoregressive language models: architecture, optimizer, schedule and data mix. It is the pattern of Karpathy's `autoresearch` and `nanochat` speedruns (one agent, one GPU, a fixed time budget, val bits per byte as the score) at swarm scale, with the anti-p-hacking discipline of the rest of `localrsi`: rungs choose on the inner holdout, and only frozen finalists are scored on a hash-locked sealed corpus.

#### B.3.1 Genome (schema version 1)

Exactly the fields of `templates/pretrain-research.yaml` and `workers/pretrain-runner/localrsi_pretrain_runner/genome.py` (PR-01).

| Field | Type | Range | Default | Scale |
| :--- | :--- | :--- | :--- | :--- |
| `arch.n_layer` | int | 1 to 48 | 4 | |
| `arch.d_model` | int | 16 to 4,096 | 128 | |
| `arch.n_head` | int | 1 to 64 | 4 | |
| `arch.n_kv_head` | int | 1 to 64 | 4 | GQA when `< n_head`, MQA at 1 |
| `arch.qk_norm` | bool | | true | |
| `arch.rope_theta` | float | 100 to 10^7 | 10,000 | log |
| `arch.mlp_ratio` | float | 1 to 8 | 4.0 | |
| `arch.activation` | enum | gelu, relu, relu2, silu, swiglu | gelu | |
| `arch.weight_tying` | bool | | true | |
| `arch.seq_len` | int | 16 to 8,192 | 64 | |
| `optim.name` | enum | adamw, muon | adamw | |
| `optim.lr` | float | 1e-5 to 1e-1 | 3e-3 | log |
| `optim.beta1` | float | 0.5 to 0.999 | 0.9 | |
| `optim.beta2` | float | 0.8 to 0.9999 | 0.95 | |
| `optim.eps` | float | 1e-10 to 1e-6 | 1e-8 | log |
| `optim.weight_decay` | float | 0 to 0.5 | 0.1 | |
| `optim.grad_clip` | float | 0 to 10, 0 disables | 1.0 | |
| `optim.muon_momentum` | float | 0.5 to 0.99 | 0.95 | |
| `optim.muon_ns_steps` | int | 1 to 10 | 5 | |
| `schedule.name` | enum | cosine, wsd, linear, constant | cosine | |
| `schedule.warmup_frac` | float | 0 to 0.5 | 0.05 | |
| `schedule.wsd_decay_frac` | float | 0 to 0.9 | 0.2 | |
| `schedule.min_lr_ratio` | float | 0 to 1 | 0.1 | |
| `data.batch_size` | int | 1 to 1,024 | 16 | |
| `data.curriculum` | weights | 1 to 32 domains, `>= 0`, sum `> 0` | `{default: 1.0}` | normalized, 6 decimals |

| Rule | Requirement |
| :--- | :--- |
| PG-01 | `n_head % n_kv_head == 0` |
| PG-02 | `d_model % n_head == 0` |
| PG-03 | `d_model / n_head` is even, so RoPE rotates pairs |
| PG-04 | `warmup_frac + wsd_decay_frac <= 1` when `schedule.name = wsd` (the only schedule that uses `wsd_decay_frac`) |
| PG-05 | Unknown keys are rejected; the seed is not part of the genome |

The schedule is a function of progress `p ∈ [0, 1]`. Under a wall-clock rung `p = elapsed / wall_seconds`, measured by the runner's clock, as in `autoresearch`; under a step budget `S` (reproduction and the Sealed look, PR-05) `p = step / S`. Linear warmup over `warmup_frac`, then cosine to `min_lr_ratio · lr`; or WSD, constant until `1 - wsd_decay_frac` and then linear decay to `min_lr_ratio · lr`; or linear decay; or constant. Muon applies Newton-Schulz orthogonalized Nesterov momentum to the 2-D hidden matrices (`wq wk wv wo w1 w2 w3`), scaled by `sqrt(max(1, rows/cols))`, and AdamW to embeddings, norms and the output head, all at `optim.lr`. AdamW decays matrices and an untied head only, never embeddings or norm gains.

**Curriculum.** A document whose domain is not a curriculum key belongs to the bucket `default`. So `{default: 1}` samples one pool of everything, and `{prose: 2, default: 1}` gives prose twice the weight of everything else. A domain with fewer than `seq_len` Fit bytes is skipped and listed in the receipt; if none is left the preflight fails.

#### B.3.2 Descriptor and novelty

| Axis | Definition | Cells |
| :--- | :--- | :--- |
| `param_bucket` | `floor(log2(non-embedding parameters))`, clamped 0 to 40 | 41 |
| `arch_family` | `<attn>.<activation>[.qkn]`, `attn = mha` if `n_kv_head == n_head`, `mqa` if `n_kv_head == 1 < n_head`, else `gqa` | 3 × 5 × 2 = 30 |
| `optim_family` | `<optim.name>.<schedule.name>` | 2 × 4 = 8 |
| `throughput_bucket` | `floor(log2(6 · N_total + 12 · n_layer · seq_len · d_model))`, the analytic FLOPs per token, known before the run | at most 64 |

The measured tokens per second goes into the receipt only, because a cell key must not depend on the load of the machine (`02` ARC-44). Novelty keys follow A.3 with domain `localrsi.pretrain.genome.v1`; the coarse key quantizes `lr`, `eps` and `rope_theta` to half-octave log2 buckets.

#### B.3.3 Corpus partitions and locks

```text
h(doc)   = u64 little-endian of the first 8 bytes of
           sha256( len-prefixed: "localrsi.pretrain.split.v1", seed as u64 LE, doc_id )
bucket   = h mod 100
[0, 60)    Discovery      fold f in 0..3:  inner holdout = [15f, 15f + 15),  Fit = the rest
[60, 100)  Sealed Vault   Vault Gate only
```

The 60/40 share is the one used everywhere else, so no departure is needed for the Vault share. Document IDs, not byte offsets, are the split unit, so a document never straddles two partitions.

**Lock.** Each partition has a lock: SHA-256 over its sorted `(doc_id, sha256(doc bytes))` pairs together with the document count and byte total. The lock of the Sealed Vault is computed by the core when the split is made, written to the run receipt and to `vault-ledger.db`, and is the only thing about the Sealed Vault an agent can see.

| Rule | Requirement |
| :--- | :--- |
| PR-01 | The genome of `genome.py` and of `templates/pretrain-research.yaml` agree field for field; a test compares them |
| PR-02 | The runner refuses to evaluate bytes whose recomputed lock differs from the lock in the request (PE-01, integrity) |
| PR-03 | Curriculum domains are document tags assigned before the split. Weights change sampling within Fit only; they never select eval documents |

#### B.3.4 Contamination audit

Before rung 0 and again at the Vault Gate:

1. **Exact duplicates.** A document whose SHA-256 occurs in both train and eval.
2. **Byte n-grams.** Eval windows of `n` bytes (default `n = 50`) at stride `n` go into a set; the train corpus is scanned at stride 1 with exact byte comparison. Any shared span of at least `2n - 1` bytes contains one aligned eval window, so it is found, and nothing else is, because comparison is exact. Memory is `eval bytes / n` entries; time is linear in train bytes.

The default tolerance is **0 contaminated eval bytes**. A template may raise `max_contaminated_fraction` to at most 0.001 for licence headers and similar boilerplate, and the receipt records the value. A failed audit is an integrity gate (PE-02). The Rust core SHOULD take over the audit for corpora above about 1 GB, where a Python scan at stride 1 takes minutes **[assumed]**.

#### B.3.5 Metric, budgets, gates and reward

**Bits per byte.** Models are byte-level, so tokens are bytes and

```text
BPB = ( Σ over every eval byte  -log2 p(byte | context) ) / (number of eval bytes)
perplexity per byte = 2^BPB
```

| Rule | Requirement |
| :--- | :--- |
| PR-04 | The gate fixes the eval protocol, not the genome: non-overlapping windows of `seq_len` bytes, every byte scored exactly once, documents separated. The runner receives log-probabilities and computes BPB itself. `scored_bytes` must equal the corpus byte count, and every log-probability must be finite and `<= 0` (PE-03) |
| PR-05 | Rungs are wall-clock budgets, which is fair between fast and slow recipes on one machine. The receipt pins the number of steps reached; reproduction trains for that many steps, so BPB is reproducible (NFR-043) |
| PR-06 | The clock is injectable. Tests use a fake clock and a step budget, so no test depends on wall time (`CLAUDE.md` invariant 5) |
| PR-07 | Randomness (initialization, batch sampling, bootstrap) comes from SplitMix64 keyed by the seed, so it is the same on every platform and library version |
| PR-08 | Selection between rungs uses inner-holdout BPB only. The Sealed Vault is never read during the swarm |

**Rungs** (`eta = 3`, best third promoted, island quotas of `08` section 5.4):

| Rung | Budget, local | Budget, cloud | Step ceiling | Agents of 1,000 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 30 s | 120 s | 2 s | 1,000 |
| 1 | 300 s | 300 s | 5 s | 333 |
| 2 | 1,200 s | 1,200 s | 10 s | 111 |

**Compute per 1,000 agents [derived]:**

| | Trainer seconds | Hours on one trainer | Minutes on 64 trainers |
| :--- | :--- | :--- | :--- |
| Every agent at rung 2 | 1,000 × 1,200 = 1,200,000 | 333.3 | 312.5 |
| Rungs, local rung 0 | 30,000 + 99,900 + 133,200 = 263,100 | 73.1 | 68.5 |
| Rungs, cloud rung 0 | 120,000 + 99,900 + 133,200 = 353,100 | 98.1 | 91.9 |

Rungs save 78.1% of trainer time. On a single Mac the trainer is the bottleneck, not decode: one accelerator trains one proxy at a time. The default for a local run is therefore 100 agents (3,000 + 9,900 + 13,200 = 26,100 s, 7.25 h **[derived]**); 1,000 agents is the cloud or cluster setting (`01` section 3.6, Mode A).

**Hard gates.**

| ID | Class | Check |
| :--- | :--- | :--- |
| PE-01 | integrity | Presented eval bytes hash to the corpus lock |
| PE-02 | integrity | No exact duplicate document and no shared span of `2n - 1` bytes between train and eval, within tolerance |
| PE-03 | integrity | Coverage exact; log-probabilities finite and `<= 0` |
| PE-04 | integrity | Reported steps, tokens and wall time agree with the runner's own measurement: one loss and one step time per step, `tokens_seen = steps · tokens_per_step`, `tokens_per_step <= batch_size · seq_len` (the pure-Python proxy trains on a sub-batch and says so), and the sum of step times at most the wall time from the runner's clock |
| PE-05 | failure | Every training loss finite; final loss (mean of the last 5) at most 1.5 × the first loss. The loop also stops at once when a loss exceeds 3 × the first one, so a diverging run does not burn its rung |
| PE-06 | failure | Peak memory at most the ceiling, checked after every step. `tracemalloc` for NumPy, `mx.get_peak_memory` for MLX, `torch.cuda.max_memory_allocated` for CUDA (peak RSS for PyTorch on CPU). The pure-Python proxy reports an exact analytic count of its buffers, because `tracemalloc` slows it about fifty times **[measured]**. The receipt names the source. A preflight estimate above the ceiling refuses the run before any step |
| PE-07 | failure | Wall time at most 1.05 × the rung budget |
| PE-08 | failure | Longest step at most the step ceiling |

**Reward**, computed on the inner holdout:

```text
R = -0.2                                     any integrity gate fails
  = -0.1                                     else any failure gate fails
  = r_bpb · r_mem · r_time                   otherwise, R ∈ [0, 1]

gain   = (bpb_ref - bpb) / bpb_ref           bpb_ref: the baseline recipe at the same rung, seed and budget
r_bpb  = clamp(gain / 0.05, 0, 1)            a 5% relative gain earns the full term
r_mem  = 1                                   if peak <= 0.8 · ceiling
       = 1 - 0.5 · (peak/ceiling - 0.8)/0.2  up to the ceiling, so 0.5 at the ceiling
r_time = the same shape on the median step time against the step ceiling
```

**Worked example [derived].** `bpb_ref = 2.40`, `bpb = 2.33`, so `gain = 0.029167` and `r_bpb = 0.583333`. Peak 0.9 of the ceiling gives `r_mem = 0.75`. Median step 0.5 of the ceiling gives `r_time = 1`. `R = 0.4375`.

#### B.3.6 Runner protocol

`workers/pretrain-runner` speaks the frames of `02` section 7.2 over a Unix domain socket. The host appends the socket path as the last argument; the one-time token arrives on stdin. The worker sends `Hello { kind: "pretrain_runner", worker_version, token, pid, libraries }`, receives `Welcome { memory_limit_bytes, heartbeat_ms, seed }`, sends a `Heartbeat { resident_bytes, accelerator_bytes, busy }` from its own thread every `heartbeat_ms`, runs each request on a second thread so that `Cancel` stops it at the next step, and exits 0 on `Shutdown` or `SIGTERM`. One request at a time (ARC-53): a second `Request`, `Data` outside a request, or a frame the core never sends closes the connection with exit 1. `File` hand-offs are refused with `pretrain.file_handoff_unsupported`, because their Arrow IPC files and `blake3` hashes need libraries outside the standard library. Replies are `{type: pretrain, receipt}` then `{type: done}`, or `{type: failed, error}` (section A.7). Error messages are fixed strings; no corpus byte or library exception text reaches a reply.

| Operation (`op`) | Input | Output | Partition |
| :--- | :--- | :--- | :--- |
| `preflight` | Genome, budget | Parameter count, FLOPs per token, memory estimate, backend, accept or refuse | None |
| `fingerprint` | Genome | Canonical genome, exact, coarse and sketch keys, descriptor | None |
| `audit_corpus` | `fit_lock`, `inner_lock`, `n`, tolerance; `Data` with Fit and inner holdout documents | Duplicate and n-gram findings, pass or fail. Passes only with both locks matching and PE-02's certified policy | Fit, inner holdout |
| `train_rung` | Genome, budget, seed, reference BPB, `fit_lock`, `inner_lock`; `Data` with Fit and inner holdout | Receipt with curve, pinned steps, BPB, gates, reward and `audit_policy`. A lock mismatch, contamination or an uncertified audit policy (anything but `n = 50`, tolerance 0) skips training and scores -0.2. Sealed records are refused with class `security` | Fit, inner holdout |
| `evaluate_sealed` | Exactly `{manifest, freeze_hash, finalists: [{genome}], baseline: {genome}}`; every setting comes from the version-2 freeze manifest; `Data` with all three partitions | Re-trains each for its pinned steps under the frozen wall, step and memory ceilings, runs every PE-01 to PE-08 gate on each, then per-finalist Sealed BPB, a paired sign-flip test over independent clusters and a one-sided p-value against the baseline. A failed finalist gets `p = 1`; a failed baseline stops the gate. Refuses with class `security` on a freeze mismatch, a lock mismatch or contamination | Fit, inner holdout, Sealed Vault, from the Vault Gate only |

`raw_bytes_v2`, one record after another inside `Data` payloads (X-6; `11d`: v1 carried no source group and bounded no metadata):

| Size | Field |
| :--- | :--- |
| 1 | Partition tag: 1 Fit, 2 inner holdout, 3 Sealed Vault |
| 4 | `doc_id` length, u32 LE, 1 to 4096 |
| n | `doc_id`, UTF-8 |
| 2 | Domain length, u16 LE, at most 64 |
| k | Domain, UTF-8; empty means `default`. The curriculum tag of PR-03 |
| 2 | Source group length, u16 LE, at most 256; 0 means no group |
| g | Source group, UTF-8. Documents with the same group, or with identical content, form one independent cluster of the Sealed test, and the group is bound into the partition lock and so into the freeze |
| 8 | Document length, u64 LE |
| m | Document bytes |

A `Data` payload holds whole records only and stays within 8 MiB, so a document above that size has to wait for the Arrow corpus schema and `File` hand-off (X-6). The worker decodes one record header at a time and charges the whole encoded record against the request budget before it builds the document.

`evaluate_sealed` returns p-values; the Rust verifier applies the correction frozen in the manifest (`multiplicity.method`: BH, BY or Holm, chosen by `--fdr-method` or `--fwer`) with `α_k = α / 2^k`, `D_1 = min(M, 64)`, `D_k = M` from the ledger (`05` section 5), through `localrsi_verifier::adjust`. No other method is ever substituted. The runner never decides certification.

**Backends.** `auto` chooses `mlx` on Apple Silicon when it is installed, else `numpy`, else `python`. It never picks `torch`, whose import alone takes seconds; a request names `torch` explicitly on NVIDIA hosts. MLX and PyTorch are imported lazily, so the package imports and its tests run with only the standard library. The accelerator limit from `Welcome` (0.80 of `memory_limit_bytes`, TR-51) is applied when the backend is built.

| Backend | Model | Implements |
| :--- | :--- | :--- |
| `numpy` | Byte-level transformer, manual backward | RMSNorm, RoPE, GQA and MQA, QK-norm, the five activations, weight tying, AdamW and Muon, all four schedules, gradient clipping |
| `python` | Byte-level MLP language model over the previous 2 bytes, embedding width at most 8, hidden width at most 16, trained on a 4 × 8 sub-batch | Compact vocabulary plus one escape bucket spread evenly over unseen bytes, so the model is still an exact distribution over all 256 bytes and BPB stays exact. AdamW and Muon, all schedules, clipping, tying. Attention fields do not apply and are listed as ignored in the receipt; SwiGLU runs as SiLU and says so |
| `mlx` | Same transformer in MLX | Peak memory from MLX; memory limit from `Welcome` (`02` section 7.4) |
| `torch` | Same transformer in PyTorch | Peak memory from CUDA (peak RSS on CPU); `torch.cuda.set_per_process_memory_fraction` from `Welcome` |

#### B.3.7 Anti-hacking guards

| ID | Exploit | Guard |
| :--- | :--- | :--- |
| PH-01 | Train on the eval corpus, or on near copies of it | Document-hash split; contamination audit at tolerance 0 (PE-02) |
| PH-02 | Evaluate on a different, easier corpus | Lock check before every evaluation (PE-01) |
| PH-03 | Score only easy bytes, or a shorter window | The gate owns windows; coverage must be exact (PE-03, PR-04) |
| PH-04 | Return an unnormalized distribution | The runner computes log-softmax itself; positive or non-finite log-probabilities are rejected (PE-03) |
| PH-05 | Use more compute than the rung allows | Runner clock, step ceiling, 1.05 × budget, and token accounting (PE-04, PE-07, PE-08) |
| PH-06 | Report better numbers than were measured | Every reported number comes from the runner's own measurement and is recomputed at the gate (PE-04) |
| PH-07 | Pick the best of many seeds | The seed comes from the request, not the genome (PG-05). Repeats of one genome are `Duplicate` and return the stored result |
| PH-08 | Overfit the inner holdout across many rungs | Fold rotation by epoch (`05` section 9.6); final claims only from the Sealed Vault, once, for at most 64 frozen finalists |
| PH-09 | Diverge while the BPB at one checkpoint looks good | Divergence and non-finite losses are failure gates (PE-05) |
| PH-10 | Fill the archive with near copies | Exact, coarse and sketch keys (B.3.2) |

### B.4 `lora-research`

**Status: contract, v0.2.** Searches LoRA adapter recipes: rank, alpha, dropout, target modules, method (SFT, DPO, GRPO, Dr. GRPO), learning rate, group size, starting KL coefficient and data mix. Executor `rlvr` (`workers/rlvr-mlx`, `workers/rlvr-cuda`), rungs of 50, 300 and 1,500 optimizer steps.

| Rule | Requirement |
| :--- | :--- |
| LG-01 | At least 20% synthetic tasks with planted truth in every batch (`05` section 9.6) |
| LG-02 | The GRPO loss is our own; `mlx-tune` never receives `loss_type` or `beta`, and `GRPOTrainer` is never named (`05` TR-32, `scripts/check_workspace_invariants.py`) |
| LG-03 | `train.kl_beta_init` is only the first value; the core's KL controller sets `kl_beta` per `TrainStep` |
| LE-01 | Integrity: a training run records zero Vault reads (FR-074) |
| LE-02 | Integrity: the reward audit of `05` RW-09 finds no false claim with `q > 0` |

Reward on the inner holdout and synthetic tasks: `R = r_task · r_stability`, `r_task = clamp((R_adapter - R_base) / 0.10, 0, 1)` with `R` the composite of `05` section 9.

### B.5 `rl-env`

**Status: contract, v0.2.** Searches policy-training recipes (PPO, GRPO, Dr. GRPO; learning rate, discount, GAE λ, clip, entropy, rollout length, policy width) for deterministic, seeded environments. Levels are the split unit: `hash(level_seed, seed) % 100`, `[0, 60)` Discovery with rotating inner folds, `[60, 100)` sealed. Rungs of 5·10^4, 5·10^5 and 2·10^6 environment steps.

| Rule | Requirement |
| :--- | :--- |
| RG-01 | The environment is deterministic given its ID, level seed and action sequence |
| RG-02 | The reward is the environment's own code, never a model (`01` section 7) |
| RE-01 | Integrity: the environment code hash equals the locked hash |
| RE-02 | Integrity: replaying a sampled episode reproduces its return exactly |

Finalists play the sealed seeds once at the Vault Gate; a paired bootstrap over seeds against the baseline recipe gives the p-value for BH at `α_k`.

---

## Part C. Kernel extraction ADR and the 10,000 to 20,000 agent blueprint

### C.1 ADR-09-1: one swarm kernel, many cartridges

**Context.** `08` built a control plane for one domain: 1,000 agents over a database. Parts A and B show that four more domains need the same machinery and differ only in the four slots. The same machinery also fits work that is not research: fleets of agents that each finish an independent task and pass an acceptance test.

**Decision.** Separate a reusable **Swarm OS Kernel** from domain **cartridges**. The kernel has two modes.

| | `Mode::Search` | `Mode::Fleet` |
| :--- | :--- | :--- |
| Goal | Find the best candidates in a space, and certify them | Finish many independent tasks |
| Unit | Genome or hypothesis | Work item (ticket, issue, test case, lead) |
| Coordination | Islands, archive, novelty gate, blackboard, migration (`08` section 4) | Queue, deduplication by item, retries, no archive |
| Pruning | Rungs, merit (`08` section 5.4) | Per-item step budget; escalation instead of pruning |
| Acceptance | Hard gates, reward, Sealed gate with two-stage BH, M ledger | Deterministic acceptance tests per item, plus a sampled audit. No FDR, because nothing is selected from many |
| Holdout | Required, 60/40 | Optional; an audit sample stands in for it |

**What belongs where.**

| Component | Kernel | Cartridge `localrsi` |
| :--- | :--- | :--- |
| Arena, `AgentSlot`, single-writer reducer, epochs, event log, recovery, leases, operator commands, simulation harness (`08` sections 2, 8 to 11) | Yes | |
| Lanes, DRR, warm continuation, prefix affinity, budget governor (`08` section 3, 8.4) | Yes | |
| Rungs, island bandit, route bandit (`08` section 5) | Yes | |
| Archive, novelty index, blackboard, migration (`08` section 4) | Yes, keyed by `CellKey` and `NoveltyKeys` from the template | Descriptor functions |
| Phase firewall, M ledger, `VaultTicket`, Gate pattern (`08` section 6) | Yes, as traits | `SealedVault`, `SealedSql`, Vault rewriter |
| `localrsi-inference`, `localrsi-redact`, `localrsi-sandbox`, `localrsi-cluster`, `localrsi-tui`, `localrsi-probe` | Yes | |
| `localrsi-sql-vault`, `localrsi-data-fabric`, `localrsi-verifier`, `localrsi-specialize` | | Yes |
| Sidecars `ml-zoo`, `rlvr-*`, `pretrain-runner` | Supervision and frames | Operations |

| Cartridge | Mode | Candidate or item | Acceptance |
| :--- | :--- | :--- | :--- |
| `localrsi` (Parts A and B) | Search | Hypothesis, pipeline, recipe | Sealed Vault, BH-FDR |
| Software Factory | Fleet | Issue to patch | Tests pass in the sandbox, diff policy, review sample |
| Autonomous QA | Search for failing inputs, then Fleet for regressions | Test input | Reproducing crash or wrong output, minimized |
| Support Center | Fleet | Ticket | Policy checks, numeric grounding of every cited fact (`05` section 8) |
| Sales Factory | Fleet | Lead research | Grounding against cited sources, compliance rules |

| Rule | Requirement |
| :--- | :--- |
| KRN-01 | The kernel has no dependency on any cartridge crate. ARC-03 stays true: the kernel cannot name `SealedVault` |
| KRN-02 | A cartridge plugs in through `Cartridge` and `ResearchTemplate` (A.5) only; it never reaches into the arena |
| KRN-03 | Receipts keep one format across modes, with the mode and cartridge version inside the hash (NFR-030) |
| KRN-04 | `Mode::Fleet` MUST NOT produce certified findings. Its reports say "accepted by test", never "significant" |

**Consequences.** The swarm crate splits in a later wave, once Wave 2 is merged: the kernel parts of `localrsi-swarm` move behind traits, and the domain parts (Vault Gate body, compiler, program runner) stay in the `localrsi` cartridge. No crate is renamed in v0.1, and the DAG of `02` section 3 holds. The cost is one more trait boundary on the hot path of admission; `08` already crosses it with `Arc<dyn Trait>`, so no new indirection on the dispatch path is needed.

**Alternatives rejected.** (1) A separate swarm per domain: duplicates the hardest code (recovery, firewalls, ledger), which is where bugs hide. (2) A general workflow engine: loses the arena's 512-byte agents and the epoch replay that give `08` its memory and determinism guarantees. (3) Templates as Python plug-ins: puts untrusted code next to the scheduler and breaks TPL-01.

### C.2 From 1,000 to 10,000 to 20,000 agents

At 1,000 agents, `08` is bounded by decode tokens. At 20,000 it is bounded by five things at once: decode bandwidth, scheduling and pruning cost, write rate, transcript memory, and the statistics of selecting from very many. Each upgrade below names its acceptance test.

#### C.2.1 Upgrade 1: elastic decode bandwidth

**[derived]** With the pruning of C.2.2, 20,000 agents need about 71,056 turns, or 27.3 M output tokens at 384 per turn (`08` section 5.4 assumptions). At 400 tokens/s on one Mac that is 18.9 hours; at 20,000 tokens/s it is 22.7 minutes.

| Rule | Requirement |
| :--- | :--- |
| SC-01 | The route bandit of `08` section 5.3 gains elastic routes: OpenRouter and other OpenAI-compatible APIs under `--allow-egress` (`01` section 2.11), and remote decode nodes over the Mode A lease protocol (`08` section 9.1) |
| SC-02 | Lane count per route is learned from `TokenUsage` and reported, never assumed. Cloud lanes are bounded by a spend ceiling in micro-dollars (`08` section 8.4) |
| SC-03 | Redaction (`04`) runs before any token leaves the machine; Vault data never does (VLT-33) |
| Acceptance | 20,000 agents finish on 4 local nodes plus one cloud route with no lane idle more than 5% of the run while work is ready **[target]** |

#### C.2.2 Upgrade 2: two-level squads, O(1) ready queues, four-rung Hyperband

**Squads.** 32 to 64 regional squads, each a group of islands with its own reducer state, archive shard and novelty index shard. The global coordinator merges squad epoch summaries in squad order, so replay stays deterministic (`08` section 2.6). 20,000 agents over 64 squads is 313 per squad, close to the 1,000-agent island sizes that `08` was tuned for.

**Ready queues.** Per priority class and squad, an intrusive FIFO through `AgentSlot::queue_next` and `queue_prev` (`08` section 2.2), and one 64-bit occupancy word per class with a bit per non-empty squad. Choosing the next agent is a `trailing_zeros` on the word, the deficit check of DRR, and a pop: O(1) whatever the agent count (NFR-045).

**Rungs.** Four rungs with cumulative turns 1, 2, 8 and 24. Promotion keeps 1/3 after rung 0 and 3/10 after rung 1, so **90% are pruned within two cheap turns**; then 1/3 after rung 2. A Hyperband hedge starts 10% of agents at rung 2 for ideas that look poor early.

| Bracket | Agents per rung | Turns **[derived]** |
| :--- | :--- | :--- |
| A, 18,000 agents from rung 0 | 18,000 / 6,000 / 1,800 / 600 | 18,000 + 6,000 + 10,800 + 9,600 = 44,400 |
| B, 2,000 agents from rung 2 | 2,000 / 666 | 16,000 + 10,656 = 26,656 |
| Total | | **71,056**, against 480,000 for 24 turns each: **85.2% saved** |

| Rule | Requirement |
| :--- | :--- |
| SC-04 | Rung 0 and 1 merit uses Dev-Fast results only (C.2.5), never the inner holdout |
| SC-05 | Pruning never removes a registered hypothesis from M (`08` CP-67) |
| Acceptance | Dispatch p99 below 5 µs at 20,480 agents in the simulation harness; turns within 2% of the table above on a synthetic run **[target]** |

#### C.2.3 Upgrade 3: sharded storage, compressed cold transcripts, sketch cubes

| Rule | Requirement |
| :--- | :--- |
| SC-06 | `state.db` splits into one SQLite WAL file per squad group (default 16), each with a single writer. A multi-node run may use Postgres with one schema per shard. The epoch close commits shard results in shard order |
| SC-07 | Transcripts of agents that are not in an active lane are stored as `zstd` frames in `blobs`. `zstd` is a new workspace dependency; its justification is this rule (`CLAUDE.md` invariant 7) and it needs `07` acceptance |
| SC-08 | `data-fabric` precomputes **sketch cubes** over Discovery only: per pair of grouping columns and measure, count, sum, sum of squares, min, max and a HyperLogLog distinct count. Profile queries from 20,000 agents hit cubes through the memo cache and singleflight (`08` section 7.1). No cube is built over Vault rows |
| Acceptance | Sustained 20,000 events/s across shards with p99 commit below 5 ms per shard (NFR-011 per shard); cold transcript bytes at most 30% of raw **[target]** |

#### C.2.4 Upgrade 4: hydrate only active lanes

```text
arena           20,480 slots × 512 B          = 10,485,760 B  (10 MiB)
active          lanes + prefetch, each ≤ 96 KiB   e.g. 64 × 96 KiB = 6 MiB
warm cache      compressed, LRU by bytes      = 2 MiB
active total                                  ≤ 8 MiB
```

| Rule | Requirement |
| :--- | :--- |
| SC-09 | A transcript is hydrated only when its agent is granted a lane, or is next in its queue for one. It is dropped from memory when the turn's effect is committed |
| SC-10 | Prompt builders stay capped (`08` section 2.3, 8 in total) and the cap scales with lanes, never with agents |
| Acceptance | Governed bytes below 40 MiB at 20,480 agents (NFR-044) in the `SYS-1` measurement of `06`, method of `02` section 5.2 **[target]** |

#### C.2.5 Upgrade 5: three-tier holdout, winner's-curse shrinkage, fixed-cap BH

**Partitions.**

```text
All rows ── Sealed Vault (40%)                     final, once, frozen finalists
         └─ Discovery (60%) ── Fit (40%)            agents
                            ├─ Dev-Fast (5%)        rungs 0 and 1: cheap merit
                            └─ InnerHoldout (15%)   rungs 2 and 3, reward, finalist screen
```

**Deflated ranking.** The best of `N` null candidates has an expected standardized score near `sqrt(2 ln N)`: 3.72 for N = 1,000, 4.45 for 20,000 and 4.80 for 100,000 **[derived]**. Merit, archive scores and the finalist ranking use the deflated effect `θ̃ = max(0, θ̂ - σ̂ · sqrt(2 ln N_tier))`, where `N_tier` counts candidates evaluated on that tier. Deflation only orders candidates. Certification still comes from Vault p-values alone.

**Fixed-cap two-stage BH at M = 100,000 [derived].**

| Step | Threshold | Two-sided z | Power at the worst case of `05` section 5.4 |
| :--- | :--- | :--- | :--- |
| Stage 1 screen | `min(0.05, 64 / 100,000) = 6.4e-4` | 3.41 | `Φ(7.08 - 3.41)` = 0.9999 |
| Stage 2, rank 1, `D_1 = 64` | `0.025 / 64 = 3.9e-4` | 3.55 | `Φ(5.78 - 3.55)` = 0.987 |
| Stage 2 if the denominator were M | `0.025 / 100,000 = 2.5e-7` | 5.16 | `Φ(5.78 - 5.16)` = 0.733 |

The screen admits at most 64 finalists however large M grows, so the Vault correction keeps its power; M still acts through the screen threshold and through `D_k = M` from the second look on (`05` sections 5.2, 5.3).

| Rule | Requirement |
| :--- | :--- |
| SC-11 | Dev-Fast never feeds the reward or the finalist screen. InnerHoldout never feeds rungs 0 and 1 |
| SC-12 | `screen_cap` stays 64 at any agent count (TPL-19) |
| Acceptance | NFR-046 on a 250-database suite at M = 100,000 per database; recall of planted signals at least 60% **[target]** |

---

## D. Requirement trace

| Requirement | Section | Files and tests |
| :--- | :--- | :--- |
| FR-097 | A.6 | `templates/validate.py` (`--self-test`), `workers/pretrain-runner/tests` template test |
| FR-098 | B.2 | `templates/classical-ml.yaml` |
| FR-099 | B.3.1 to B.3.6 | `workers/pretrain-runner/localrsi_pretrain_runner/{genome,engine,server}.py` and tests |
| FR-100 | B.3.3 to B.3.5, B.3.7 | `eval_gate.py` and its anti-cheating tests |
| FR-101 | B.4 | `templates/lora-research.yaml` |
| FR-102 | B.5 | `templates/rl-env.yaml` |
| FR-103 | C.1 | Proposal; no code in this wave |
| FR-104 | X-2 | Proposal; needs `01` and `03` |
| NFR-041 | A.3, B.3.2 | Fingerprint timing test in the runner |
| NFR-042 | B.3.6 | Micro-LM training test |
| NFR-043 | B.3.5 PR-05, PR-06 | Fake-clock rung tests |
| NFR-044, NFR-045 | C.2.2, C.2.4 | Simulation harness of `08` section 11 **[target]** |
| NFR-046 | C.2.5 | `B1`-style suite at M = 100,000 **[target]** |

## E. Sources

Cited from memory and not reopened for this document.

- A. Karpathy, `nanochat` and `autoresearch` repositories (2025 to 2026): byte- or token-level small LM speedruns scored by validation bits per byte under a fixed time budget.
- L. Li et al., "A System for Massively Parallel Hyperparameter Tuning" (ASHA), 2018 / MLSys 2020.
- L. Li et al., "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization", JMLR 2018.
- J.-B. Mouret and J. Clune, "Illuminating search spaces by mapping elites", 2015.
- K. Jordan et al., "Muon: An optimizer for hidden layers in neural networks", 2024.
- S. Hu et al., "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies" (warmup-stable-decay schedule), 2024.
- T. Brown et al., "Language Models are Few-Shot Learners" (13-gram train/eval contamination analysis), 2020.
- D. Bailey and M. López de Prado, "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", 2014.
- Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate", JRSS B, 1995.
