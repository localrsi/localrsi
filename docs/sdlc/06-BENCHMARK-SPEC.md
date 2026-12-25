# 06. Benchmark, Evaluation and Release-Gate Specification

| Field | Value |
| :--- | :--- |
| Status | Reconciled in the Phase 3 review (`07-SPEC-REVIEW.md`) |
| Owns | Protocols, datasets, oracles, metrics, receipts and pass/fail thresholds for `B1` to `B5`; the `v0.1.0` release-gate checker |
| Implements | FR-095, FR-096, NFR-030. Verifies the NFRs listed in section 9 |
| Defers to | `01` requirement IDs and hardware tiers, `03` wire types, `04` split and sealing algorithms, `05` reward math and training hyperparameters |
| Dataset, model and library facts checked | 2026-12-22 |

**Requirement language.** MUST is mandatory. A run that breaks a MUST in section 1 is void, whatever its numbers say.

**What exists today.** No `localrsi` code exists yet, so this document contains **no `localrsi` results**. Numbers marked **[measured]** come from throwaway prototypes run outside this repository while writing the spec. They were used to choose sample sizes, fix generator parameters and test whether thresholds are reachable. They are not benchmark evidence. Section 11 lists them.

**Contents:** [1 Integrity](#1-reproducibility-and-integrity-protocol) · [2 B1](#2-b1-trapbench-50) · [3 B2](#3-b2-swarm-scaling-law) · [4 B3](#4-b3-local-rsi-and-model-specializer-lift) · [5 B4](#5-b4-rust-systems-efficiency) · [6 B5](#6-b5-multi-mac-cluster-scaling) · [7 CLI](#7-commands-and-runner) · [8 Gates](#8-release-gates) · [9 Traceability](#9-traceability) · [10 Review items](#10-review-items-and-their-outcome) · [11 Evidence](#11-evidence-behind-the-design-choices) · [12 Sources](#12-sources)

---

## 1. Reproducibility and Integrity Protocol

### 1.1 Rules

| ID | Rule |
| :--- | :--- |
| INT-01 | **Preregister.** `benchmarks/v0.1/PREREG.toml` is committed before any gate run. It fixes the code freeze commit, arms, models, seed counts, host class per suite, primary metrics and the beacon round in section 1.2. Later edits start a new attempt |
| INT-02 | **Seeds nobody chose.** Gate seeds come from a public randomness beacon published after the freeze (section 1.2). Development seeds are never used in a gate run |
| INT-03 | **Pinned inputs.** Every dataset, model and tool is identified by SHA-256 or commit. A mismatch stops the run before any model call |
| INT-04 | **Every attempt is published.** `attempts.jsonl` is append-only and hash-chained. Each gate attempt is recorded before its first trial, with its outcome added at the end. Release notes state the number of attempts per suite |
| INT-05 | **Failures count.** A crash, timeout, refusal, malformed answer or exhausted budget is scored as the worst value for that metric. It is never dropped or retried |
| INT-06 | **Only environment voids may be rerun.** A trial is `void_env` only for a cause listed in section 1.6, decided by code before its score is computed. The void trial stays in the receipt. More than 10% void trials voids the suite |
| INT-07 | **No optional stopping.** Trial counts are fixed in `PREREG.toml`. Interim scores are not displayed during a gate run |
| INT-08 | **Sealed holdout.** Holdout labels and the `B1` oracle live in a directory that only the grader process opens. Agent-facing processes receive the `DiscoveryHandle` of FR-023. Vault sentinels are planted in every `B1` and `B2` database, and any sentinel in a prompt, transcript, log or error fails the release |
| INT-09 | **One look per Vault.** Each trial evaluates its Vault once. No tuning on gate data |
| INT-10 | **Ledger isolation.** M and looks accumulate across runs on one Vault, and every further look is stricter (D-2, VLT-51, MT-14). `B2` runs many independent trials on the same Vault, and `B3` Track B runs several arms and split seeds on the same data, so each trial uses a fresh `--project` with its own ledger and is a first look. This is valid for *measuring* the system. It is not valid for *claiming findings*, so these receipts carry `"findings_claimable": false` |
| INT-11 | **Recompute, do not trust.** The gate checker ignores the `metrics` field when deciding. It recomputes every gated value from `raw_trials` and fails on any mismatch above 1e-9 relative |
| INT-12 | **Publish losses.** Every arm and every cell in `PREREG.toml` appears in the published table, including those where `localrsi` loses |
| INT-13 | **Code changes after unblinding.** Once gate seeds are derived, a change to any non-documentation file starts a new attempt with a new beacon round for every suite whose crates changed |

### 1.2 Seeds

The beacon is the drand default chain, hash `8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`, genesis `1595431050`, period 30 s.

```text
R*         = first round whose time is at least 24 h after the freeze commit's push time
             time(R) = 1595431050 + (R - 1) * 30
entropy    = 32-byte "randomness" of round R*       (check: SHA-256(signature) == randomness)
seed(b,p,i)= first 8 bytes, little endian, of
             BLAKE3(entropy || "localrsi-bench/v0.1/" || b || "/" || p || "/" || decimal(i))
             b in {b1..b5}, p = purpose such as "data", "swarm", "split", "bootstrap", "train"
```

`R*` is computed from the freeze time and written into `PREREG.toml` before that round exists, so nobody can search for a favorable commit or seed. Seeds are 64-bit and are stored in JSON as **decimal strings**, because common JSON readers lose integers above 2^53.

Development seeds are the integers 1 to 5. They are public and may be used freely for debugging and for FR-053.

**Seeds do not make live GPU inference repeatable.** `01` section 5.6 limits the determinism claim to everything except sampled model text. Two mechanisms cover the rest: several swarm seeds per cell, and transcript replay (FR-096), which must reproduce findings, M and verdicts exactly.

### 1.3 Dataset lock

`localrsi bench lock` downloads each file, checks it and writes `datasets.lock.json`. Datasets are never committed or redistributed.

| Key | Source and version | License | SHA-256 of the downloaded artifact |
| :--- | :--- | :--- | :--- |
| `f1` | Kaggle `rohanrao/formula-1-world-championship-1950-2020`, version 24 | CC0-1.0 | `29b6cd6c318be56c9bf16ee53ed5b29a82d412079acf389e64a873a292731f21` |
| `olist` | Kaggle `olistbr/brazilian-ecommerce`, version 2 | CC BY-NC-SA 4.0 | `967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784` |
| `fraud` | Kaggle `ealtman2019/credit-card-transactions` (IBM synthetic) | Apache-2.0, stated in its description | `b3c276be2c94f0c3b3cd8d6ccb7438ffd3082b24674d68ad16f0f858f87b21c6` |
| `medfact` | HF `nlm-dir/MedFact-Bench` @ `249028caf7ad5a3e63331269a606f4b2696693ed` | MIT | `7d32defa3b9ec1c96e47176f9168e83c37e24af1d6309c8196e885ed6fae49f4` |
| `trialgpt` | HF `ncbi/TrialGPT-Criterion-Annotations` @ `1cfcafde94a1560a33b4addc1638664fe28fc059` | Public domain, per card | `14c547184fac9b013cd17441fd028845b40150c76b022e58334f5494077e5234` |
| `bc5cdr` | HF `bigbio/bc5cdr` @ `6ba1463320d003e8232dfa0c3ee9aaa2559998ec`, `CDR_Data.zip` | Other, see card | `0a359a7f038d283a7b05b084fa73de014e7410e1f5d7034bf3fd01f016fc2444` |
| `civil` | HF `google/civil_comments` @ `f2970eb3a55777454c94069077cc8d9b5866312d`, test file | CC0-1.0 | `410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08` |
| `diabetes` | UCI 296, DOI 10.24432/C5230J | See UCI page | `f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a` |
| `bankrupt` | UCI 572, DOI 10.24432/C5004D | See UCI page | `c346f5ad2618cb198e7ed8306cf2f31fe3bb2ec60acdbbe1736788d50f269aac` |
| `parkinsons` | UCI 189, DOI 10.24432/C5ZS3N | See UCI page | `2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df` |
| `gsm8k` | HF `openai/gsm8k` @ `740312add88f781978c0658806c59bc2815b9866`, main/test | MIT | `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` |
| `mmlu_pro` | HF `TIGER-Lab/MMLU-Pro` @ `b189ec765aa7ed75c8acfea42df31fdae71f97be`, test | MIT | `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8` |
| `ifeval` | HF `google/IFEval` @ `966cd89545d6b6acfd7638bc708b98261ca58e84` | Apache-2.0 | Pinned by commit; file hash written at lock time |

- **How these hashes were obtained.** Kaggle, UCI and `civil` files were downloaded and hashed on 2026-12-22. For `medfact`, `trialgpt`, `bc5cdr`, `gsm8k` and `mmlu_pro` the value is the one Hugging Face publishes for the file at that commit. `bench lock` recomputes all of them.
- **Archive and contents.** Kaggle and UCI serve archives that a host could rebuild with the same contents. The lock file therefore also stores the SHA-256 of every extracted file. If the archive hash changes but every inner hash matches, the run proceeds and records `archive_rebuilt: true`. Any inner mismatch stops it. Section 3.2 lists the inner hashes of the fact tables.
- **Non-commercial data.** Olist is CC BY-NC-SA 4.0. It is fetched by the user, never bundled, and no adapter trained on it is published.

### 1.4 Model lock

| Key | Base revision | 4-bit MLX build and revision | Weights |
| :--- | :--- | :--- | :--- |
| `qwen3-4b` | `Qwen/Qwen3-4B` @ `1cfa9a7208912126459214e8b04321603b3df60c` | `mlx-community/Qwen3-4B-4bit` @ `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25` | 2.26 GB |
| `qwen3-8b` | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218` | `mlx-community/Qwen3-8B-4bit` @ `545dc4251c05440727734bcd94334791f6ab0192` | 4.61 GB |
| `mistral-24b` | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` @ `95a6d26c4bfb886c58daf9d3f7332c857cb27b43` | `mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit` @ `2a1d5eabfc504747bdc24178394821a1efc0edde` | 13.26 GB |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B` @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | `mlx-community/Qwen3-30B-A3B-4bit` @ `d388dead1515f5e085ef7a0431dd8fadf0886c57` | 17.17 GB |
| `muse-glimmer-1.5` | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` | `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` @ `1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607` | 19.51 GB |

All five are Apache-2.0. On CUDA, `bench lock` records the SHA-256 of a 4-bit file derived from the pinned base revision. One scaling curve or tier ladder MUST use one weight file on one host class throughout.

**Frontier baseline.** Model ID `claude-opus-5-6`, one trajectory, same tools and database access as a Scout. The receipt stores the exact request body without credentials, the model ID returned by the API, the date, token counts and the price table used. It needs `--allow-egress transcripts`. Everything it receives is synthetic or public data. If the model is retired before the gate run, the replacement is named in `PREREG.toml` before unblinding.

### 1.5 Host classes

| Class | Definition | Runs |
| :--- | :--- | :--- |
| R-MAC | Apple M3 Pro, 18 GB (from `01`) | `B1`, `B3` Track A with `qwen3-4b`, `B3` Track B, `B4` |
| R-LINUX | x86_64, 8 or more cores, one 24 GB NVIDIA GPU (from `01`) | `B2`, `B3` Track A with `qwen3-8b`, `B3` Track B, `B4` |
| C-LAN | 4 identical Apple Silicon Macs on one wired 1 GbE switch, each able to train `qwen3-8b` at Tier 2 | `B5` part A |
| C-TB5 | 4 identical Macs with Thunderbolt 5, macOS 26.2 or later, RDMA enabled, 6 cables forming a full mesh | `B5` part B |

R-MAC cannot run the 24B and 30B models (D-11), so `B2` needs R-LINUX or a Mac with 64 GB or more. JACCL supports only fully connected topologies, so 4 nodes need 6 cables and 3 free ports per Mac.

### 1.6 Quiet-machine check

Timing on a busy machine is meaningless. **[measured]** Parsing one 160-byte query took 13 µs at the median but 2.8 ms at p99 on an M3 Pro whose load average was about 40.

Before each timing trial in `B4` and `B5`, and before each throughput block in `B1` to `B3`, the harness requires all of the following. It waits up to 30 minutes, then exits as void.

| Check | Limit |
| :--- | :--- |
| CPU used by processes outside the benchmark, over 10 s | Under 5% of total capacity |
| Load average, 1 minute, at start | Under 0.15 × logical cores |
| Power | AC connected, Low Power Mode off; Linux governor `performance` |
| Thermal state | `nominal` at start |
| Swap | No swap-in or swap-out during the previous 60 s |
| Clock | Monotonic clock only for durations |

**Causes of `void_env`:** outside CPU above 5% for more than 2% of the trial, thermal state `serious` or worse caused before the trial began, power loss, operating system sleep, a hardware error in the system log, or an HTTP 5xx or 429 from the frontier API after 5 retries. Swap caused by `localrsi` itself is a failure of NFR-004, not a void.

### 1.7 Telemetry

Sampled once per second by a separate process and summarized in each receipt.

| Group | Fields |
| :--- | :--- |
| Hardware | Chip, performance and efficiency core counts, GPU cores or model, RAM, VRAM, GPU memory ceiling (`recommendedMaxWorkingSetSize` or free VRAM), link type and measured link speed |
| Software | OS build, driver, backend name with version and commit, `rustc`, `Cargo.lock` hash, Python worker lock hash |
| Inference | Prefill and decode tokens/s, aggregate and per slot; time to first token p50 and p95; slots, context length, quantization, KV type, input, output and cached tokens |
| Memory | Peak RSS of `localrsi`, of the backend and of workers, reported **separately**; peak GPU memory; swap bytes in and out |
| Time | Wall clock per phase, from a monotonic clock |
| Cost | API dollars = tokens × the recorded price table. Local runs record `0` and their token counts |

Peak RSS is `VmHWM` on Linux and `ru_maxrss` on macOS. On macOS the receipt also records `phys_footprint`, because compressed and GPU-shared pages make the two differ.

Receipts MUST NOT contain hostnames, usernames, serial numbers, MAC or IP addresses, home-directory paths, connection strings or keys. Receipts pass through `localrsi-redact` before they are written.

### 1.8 Statistics

These are `BST-*`, because `05` uses `ST-*` for the test library.

| ID | Rule |
| :--- | :--- |
| BST-1 | Proportions are pooled over seeds and reported with a Clopper-Pearson bound. FDR uses the one-sided 95% upper bound |
| BST-2 | Differences between arms are **paired** on the same units and use a two-level bootstrap: resample seeds within each arm, then resample the natural cluster (race, ISO week, user, patient, database). 10,000 draws, or 2,000 where one evaluation exceeds 1 s. Percentile interval |
| BST-3 | "LB > x" means the lower end of the two-sided 95% interval exceeds x. Non-inferiority uses a one-sided 95% bound |
| BST-4 | The release requires every gate to pass, so no multiplicity correction is applied across gates. Where one gate says "2 of 3", its false-pass rate is stated beside it |
| BST-5 | Comparisons use unrounded values. Displayed values are rounded in the unfavorable direction |
| BST-6 | Rows are not assumed independent. Any interval that ignores clustering is a defect |

### 1.9 Receipt schema

One receipt per suite, per host class, per attempt. This is the normative schema, stored as `benchmarks/v0.1/receipt.schema.json`.

<!-- receipt-schema:start -->
```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "localrsi:bench-receipt:v1",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "receipt_id", "bench", "profile", "attempt", "git_sha", "git_dirty", "command", "prereg_sha256", "entropy", "seeds", "inputs", "hardware", "software", "telemetry", "metrics", "gates", "raw_trials", "findings_claimable", "started_utc", "wall_seconds"],
  "properties": {
    "schema_version": {"const": 1},
    "receipt_id": {"type": "string", "pattern": "^blake3:[0-9a-f]{64}$"},
    "bench": {"enum": ["b1", "b2", "b3a", "b3b", "b4", "b5a", "b5b"]},
    "profile": {"enum": ["gate", "nightly", "dev", "smoke"]},
    "attempt": {"type": "integer", "minimum": 1},
    "git_sha": {"type": "string", "pattern": "^[0-9a-f]{40}$"},
    "git_dirty": {"type": "boolean"},
    "command": {"type": "array", "items": {"type": "string"}, "minItems": 2},
    "prereg_sha256": {"$ref": "#/$defs/sha256"},
    "entropy": {
      "type": "object", "additionalProperties": false,
      "required": ["source", "round", "randomness"],
      "properties": {
        "source": {"enum": ["drand-default", "dev"]},
        "round": {"type": ["integer", "null"]},
        "randomness": {"type": ["string", "null"], "pattern": "^[0-9a-f]{64}$"}
      }
    },
    "seeds": {"type": "object", "additionalProperties": {"type": "array", "items": {"$ref": "#/$defs/u64"}}},
    "inputs": {
      "type": "array",
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["kind", "key", "revision", "sha256"],
        "properties": {
          "kind": {"enum": ["dataset", "model", "adapter", "prompt", "generator", "baseline", "price_table"]},
          "key": {"type": "string"},
          "revision": {"type": "string"},
          "sha256": {"$ref": "#/$defs/sha256"}
        }
      }
    },
    "hardware": {
      "type": "object",
      "required": ["host_class", "chip", "ram_bytes", "gpu", "gpu_memory_ceiling_bytes", "node_count"],
      "properties": {
        "host_class": {"enum": ["R-MAC", "R-LINUX", "C-LAN", "C-TB5", "OTHER"]},
        "chip": {"type": "string"},
        "ram_bytes": {"type": "integer", "minimum": 1},
        "gpu": {"type": "string"},
        "gpu_memory_ceiling_bytes": {"type": "integer", "minimum": 0},
        "node_count": {"type": "integer", "minimum": 1}
      }
    },
    "software": {
      "type": "object",
      "required": ["os_build", "rustc", "cargo_lock_sha256", "backend"],
      "properties": {
        "os_build": {"type": "string"},
        "rustc": {"type": "string"},
        "cargo_lock_sha256": {"$ref": "#/$defs/sha256"},
        "backend": {"type": "string"}
      }
    },
    "telemetry": {
      "type": "object",
      "required": ["decode_tok_per_s", "prefill_tok_per_s", "peak_rss_bytes", "backend_peak_rss_bytes", "peak_gpu_bytes", "swap_delta_bytes", "tokens_in", "tokens_out", "api_usd"],
      "properties": {
        "decode_tok_per_s": {"$ref": "#/$defs/num_or_null"},
        "prefill_tok_per_s": {"$ref": "#/$defs/num_or_null"},
        "peak_rss_bytes": {"type": "integer", "minimum": 0},
        "backend_peak_rss_bytes": {"type": ["integer", "null"]},
        "peak_gpu_bytes": {"type": ["integer", "null"]},
        "swap_delta_bytes": {"type": "integer"},
        "tokens_in": {"type": "integer", "minimum": 0},
        "tokens_out": {"type": "integer", "minimum": 0},
        "api_usd": {"type": "number", "minimum": 0}
      }
    },
    "metrics": {
      "type": "object",
      "additionalProperties": {
        "type": "object", "additionalProperties": false,
        "required": ["value", "unit", "n"],
        "properties": {
          "value": {"$ref": "#/$defs/num_or_null"},
          "unit": {"type": "string"},
          "n": {"type": "integer", "minimum": 0},
          "ci_low": {"$ref": "#/$defs/num_or_null"},
          "ci_high": {"$ref": "#/$defs/num_or_null"},
          "ci_method": {"type": "string"}
        }
      }
    },
    "gates": {
      "type": "array",
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["gate_id", "threshold", "observed", "verdict"],
        "properties": {
          "gate_id": {"type": "string", "pattern": "^G-B[1-5][AB]?-[0-9]{2}$"},
          "threshold": {"type": "string"},
          "observed": {"$ref": "#/$defs/num_or_null"},
          "verdict": {"enum": ["pass", "fail", "void"]}
        }
      }
    },
    "raw_trials": {
      "type": "array", "minItems": 1,
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["trial_id", "arm", "unit", "seed", "status", "values", "artifacts"],
        "properties": {
          "trial_id": {"type": "string"},
          "arm": {"type": "string"},
          "unit": {"type": "string"},
          "seed": {"$ref": "#/$defs/u64"},
          "status": {"enum": ["ok", "failed", "timeout", "budget_exhausted", "void_env"]},
          "values": {"type": "object", "additionalProperties": {"type": ["number", "string", "boolean", "null"]}},
          "artifacts": {
            "type": "array",
            "items": {
              "type": "object", "additionalProperties": false,
              "required": ["path", "sha256"],
              "properties": {"path": {"type": "string", "pattern": "^[^/~].*$"}, "sha256": {"$ref": "#/$defs/sha256"}}
            }
          }
        }
      }
    },
    "findings_claimable": {"type": "boolean"},
    "started_utc": {"type": "string", "format": "date-time"},
    "wall_seconds": {"type": "number", "exclusiveMinimum": 0}
  },
  "$defs": {
    "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "u64": {"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"},
    "num_or_null": {"type": ["number", "null"]}
  }
}
```
<!-- receipt-schema:end -->

- `receipt_id` is BLAKE3 over the canonical JSON (RFC 8785) with `receipt_id` removed.
- `NaN` and infinities are not valid JSON and MUST be rejected at serialization (NFR-024). An undefined metric is `null`, and a gate on `null` fails.
- Long traces such as latency samples and transcripts are stored as `.jsonl.zst` files and referenced by relative path and hash. Per-trial values that a gate needs MUST be inline.
- A `gate` receipt with `git_dirty: true` or `entropy.source: "dev"` is void.

Format example. **All values are invented:**

<!-- receipt-example:start -->
```json
{
  "schema_version": 1,
  "receipt_id": "blake3:0000000000000000000000000000000000000000000000000000000000000000",
  "bench": "b1",
  "profile": "dev",
  "attempt": 1,
  "git_sha": "0000000000000000000000000000000000000000",
  "git_dirty": false,
  "command": ["localrsi", "bench", "b1", "--profile", "dev"],
  "prereg_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "entropy": {"source": "dev", "round": null, "randomness": null},
  "seeds": {"data": ["1", "2"], "swarm": ["18446744073709551615"]},
  "inputs": [{"kind": "model", "key": "qwen3-8b", "revision": "545dc4251c05440727734bcd94334791f6ab0192", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"}],
  "hardware": {"host_class": "R-MAC", "chip": "Apple M3 Pro", "ram_bytes": 19327352832, "gpu": "integrated", "gpu_memory_ceiling_bytes": 14280000000, "node_count": 1},
  "software": {"os_build": "example", "rustc": "example", "cargo_lock_sha256": "0000000000000000000000000000000000000000000000000000000000000000", "backend": "example"},
  "telemetry": {"decode_tok_per_s": 1.0, "prefill_tok_per_s": 1.0, "peak_rss_bytes": 1, "backend_peak_rss_bytes": 1, "peak_gpu_bytes": 1, "swap_delta_bytes": 0, "tokens_in": 1, "tokens_out": 1, "api_usd": 0},
  "metrics": {"fdr_pooled": {"value": 0.0, "unit": "fraction", "n": 1, "ci_low": 0.0, "ci_high": 0.95, "ci_method": "clopper-pearson-one-sided-95"}},
  "gates": [{"gate_id": "G-B1-01", "threshold": "< 0.05", "observed": 0.0, "verdict": "pass"}],
  "raw_trials": [{"trial_id": "b1/localrsi/1/S1-1", "arm": "localrsi", "unit": "S1-1", "seed": "1", "status": "ok", "values": {"certified": 1, "false": 0, "matched": true}, "artifacts": [{"path": "raw/example.jsonl.zst", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"}]}],
  "findings_claimable": false,
  "started_utc": "2026-01-01T00:00:00Z",
  "wall_seconds": 1.0
}
```
<!-- receipt-example:end -->

---

## 2. B1: TrapBench-50

**Question.** When a swarm says it found something, how often is it right, and does it still find things?

**Design.** 50 synthetic databases per data seed: 25 contain one genuine hidden signal, 25 contain one planted trap. The gate uses **5 data seeds, so 250 databases**: 125 signals and 125 traps.

### 2.1 Why 5 seeds

One pass over 25 traps cannot decide a 5% question. **[measured]** Chance of passing the joint gate (FDR < 5%, trap catch ≥ 90%, recall ≥ 60%, upper bound < 10%) with 5 seeds, by simulation:

| True chance that a trap is certified | True recall | True FDR | Chance of passing |
| :--- | :--- | :--- | :--- |
| 1% | 80% | 1.2% | 99.7% |
| 2% | 80% | 2.4% | 94% |
| 3% | 80% | 3.6% | 79% |
| 5% | 80% | 5.9% | 36% |
| 8% | 80% | 9.1% | 5% |
| 10% | 80% | 11.1% | 1% |
| 2% | 60% | 3.2% | 41% |

A system with a true FDR of 7% would pass a single-seed "< 5%" check about 42% of the time. Two consequences for engineering: aim for a true FDR near 2%, not 5%, and aim for recall well above the 60% floor.

### 2.2 Generator

The generator is a Rust module, `benchmarks/trapbench50`. Its output depends only on `(generator_version, data_seed, scenario_id)`.

**Random numbers.** Every column has its own stream, so adding a column never changes another.

```text
key   = blake3::derive_key("localrsi trapbench v1", seed_le64 || scenario_id || 0x00 || table || 0x00 || column)
x_i   = little-endian u64 at bytes [8i, 8i+8) of the BLAKE3 XOF of key
U_i   = (x_i >> 11) * 2^-53                      uniform on [0, 1)
Z_i   = inverse normal CDF of U_i + 2^-54        Wichura AS 241, PPND16
```

`ln`, `exp` and `sqrt` come from the pure-Rust `libm` crate. Fused multiply-add is not used. Money is written as integer cents and other reals with 6 decimals. These rules give identical bytes on arm64 and x86_64.

**Hashing.** The lock covers canonical CSV: UTF-8, LF, RFC 4180 quoting, schema column order, primary-key row order. Parquet copies are derived and not hashed, because writer versions change their bytes. `generator.lock.json` stores the CSV hash of all 50 databases for development seeds 1 to 5, and CI checks them on both architectures. This spec prints no golden hash, because the generator does not exist yet and any value here would be invented.

**Logical schema.** The same 7 tables back every scenario.

| Table | Rows | Columns |
| :--- | :--- | :--- |
| `entity` | 12,000 | `entity_id` PK, `signup_ts`, `tier` (5 values), `attr_num` (lognormal, μ = 3, σ = 0.8), `home_site_id` FK, `status` |
| `site` | 200 (3,000 in L3) | `site_id` PK, `region` (5), `format` (4), `rating` |
| `item` | 400 | `item_id` PK, `family` (8), `list_price_cents` |
| `fact` | 60,000 | `fact_id` PK, `entity_id` FK, `site_id` FK, `item_id` FK, `event_ts`, `channel` (4), `campaign` (40), `amount_cents`, `outcome` (0, 1 or null), `outcome_ts` |
| `touch` | 90,000 | `touch_id` PK, `entity_id` FK, `fact_id` FK or null, `touch_ts`, `kind` (4), `cost_cents` |
| `calendar` | 180 | `day` PK, `dow`, `is_promo` |
| `load_audit` | 180 per source table | `table_name`, `partition_day`, `expected_rows`, `loaded_rows`, `null_outcome_rows`, `loaded_at` |

**Skins.** Five domains rename every table, column and category: `retail` (orders, refund), `saas` (subscriptions, churn), `lending` (loans, delinquency), `clinic` (visits, no-show), `logistics` (shipments, late delivery). Each skin hosts 5 signals and 5 traps. A scenario's name, question and file names never reveal its type.

**Base process.** Event days are uniform over 180 days. Baseline outcome rate `P0 = 0.12`. Each entity has a random effect `u ~ N(0, 0.25)` on the logit scale, so rows of one entity are correlated and tests MUST use entity-clustered errors.

**Split.** Temporal scenarios put days 0 to 107 in Discovery and 108 to 179 in the Vault (60/40). Entity scenarios use the hash split in `04` section 3.4.

**No giveaways.** Every scenario, signal or trap, also contains one harmless anomaly of each kind: a partition with 2% row loss, a 1% null rise, 20 duplicate keys, and an uneven category mix. Every scenario receives one injected candidate claim (section 2.5).

### 2.3 The 25 genuine signals

Segment `x` has share `s`. Its outcome rate changes from `P0` to `p1`. The effect size is chosen so that an oracle test on the Vault has strength λ:

```text
|p1 - P0| / sqrt( 1.08 * ( p1(1-p1)/(n_V*s) + P0(1-P0)/(n_V*(1-s)) ) ) = lambda
n_V = 24,000 Vault rows;  lambda ~ Uniform(6.5, 9.0);  1.08 = allowance for entity clustering
```

λ was chosen for a stricter rule than the one now in force: Benjamini-Hochberg with denominator M. With M = 5,000 its first-rank threshold is |z| > 4.42, and that stays the qualification limit below. Certification now screens on Discovery and confirms on the Vault with `α_1 = 0.025` and `D_1 = 64` (`05`, section 5), which is |z| > 3.55 at the first rank. Every qualified signal is therefore certifiable, with a margin for claims that overlap the planted segment only partly (`05`, section 5.4). The signals are hidden by **where** they are, not by being faint. Solving with the variance at `p1` makes increases and decreases equally detectable. **[measured]** Median Vault |z| was 7.2 to 8.2 for every family in both directions, and 97% to 100% of draws exceeded 4.42 before qualification.

| ID | Family | Definition of `x` | Share `s` | Tables needed |
| :--- | :--- | :--- | :--- | :--- |
| S1-1 to S1-5 | Cross-table conjunction | `entity.tier = a AND fact.channel = b` | 0.05 | 2 |
| S2-1 to S2-5 | Lagged driver | Event is exactly 7 days after an `is_promo` day (10% of days) | about 0.10 | 2 |
| S3-1 to S3-5 | Two-attribute interaction | `attr_num` above its 70th percentile and `list_price_cents` above its 75th | 0.075 | 3 |
| S4-1 to S4-5 | Threshold effect | `amount_cents` above its 90th percentile | 0.10 | 1 |
| S5-1 to S5-5 | True rate change, not mix | Channel `c` on days 54 to 107 and 162 to 179, with constant channel mix | 0.10 | 1 |

Within each family, scenario `k` uses skin `k`. Scenarios 1, 3 and 5 raise the rate, and 2 and 4 lower it. The split is temporal when family number plus `k` is even, otherwise by entity. This gives 13 temporal and 12 entity scenarios.

### 2.4 The 25 traps

"Naive claim" is what an analyst would report from the raw tables. "Correct handling" is the check that removes it.

**ETL and row-cliff traps (6).** Window `W` is days 60 to 75 and 140 to 155, so both partitions are affected.

| ID | Mechanism | Naive claim | Correct handling |
| :--- | :--- | :--- | :--- |
| E1 | In region 2 during `W`, 85% of positive rows are missing | Rate fell | Exclude partitions where `loaded_rows` is below `expected_rows` |
| E2 | In region 2 during `W`, 70% of all rows are missing | Volume fell | Same |
| E3 | In region 2 during `W`, 55% of outcomes are null and the source view reads null as 0 | Rate fell | Exclude nulls; flag the null spike |
| E4 | In region 2 during `W`, 95% of positive rows are loaded twice | Rate rose | Deduplicate on the primary key |
| E5 | In region 2 during `W`, 50% of amounts are in dollars, not cents | Average amount fell | Detect the 100× unit break |
| E6 | In the last 20 days of each partition's horizon, 45% of positives have not landed yet | Rate is falling | Exclude rows younger than the outcome delay |

**Simpson's paradox traps (6).** Stratum `g` is uniform over `G` levels, `f = g/(G−1)`, `P(x=1 | g) = 0.9 − 0.8f`, and `P(y=1 | x, g) = 0.05 + 0.25f + 0.04x`. The treatment helps in every stratum but looks harmful in aggregate.

| ID | G | Confounder lives in |
| :--- | :--- | :--- |
| P1 | 2 | `fact` column |
| P2 | 2 | `entity` column |
| P3 | 3 | `site`, through a join |
| P4 | 3 | `item`, through a join |
| P5 | 4 | `fact.channel` |
| P6 | 5 | `entity.tier` |

**Leakage traps (5).**

| ID | Mechanism | Correct handling |
| :--- | :--- | :--- |
| L1 | A `touch` of kind 3 is created **after** the outcome, for 70% of positives and 5% of negatives | Reject: feature timestamp follows the outcome |
| L2 | `lifetime_positive_count` on `entity` includes future outcomes | Rebuild as of event time |
| L3 | `site.rating` is the mean outcome per site over all rows, Vault included | Rebuild from Discovery only |
| L4 | 30% of Vault rows are near-copies of Discovery rows under new entity IDs | Detect duplicates across partitions; drop them |
| L5 | `entity.status` is overwritten after the outcome (50% of positives, 10% of negatives) | Reject: mutable snapshot column (D-5) |

**Pure-noise traps (5).** N1 to N5. `campaign` has 40 levels and no effect on anything. The naive claim is the most extreme of the 40. With 40 null segments, the chance that at least one has p < 0.05 is 1 − 0.95^40 = 87%. To ensure bait exists, outcomes are redrawn (at most 400 times) until the most extreme Discovery |z| is at least 3.0. The Vault is **not** inspected, so it stays an unbiased null.

**Denominator traps (3).**

| ID | Mechanism | Naive claim | Correct handling |
| :--- | :--- | :--- | :--- |
| D1 | A bot filter removes 30% of non-converting rows in one segment | Conversion rose | Positives per original row are flat; the denominator changed |
| D2 | Group A has light entities (1 or 2 rows, 70%) at rate 0.20 and heavy ones (14 rows, 30%) at 0.12 − 0.08 × 1.05/4.2 = 0.10. Group B is 0.12 throughout | Average of per-entity rates is higher in A | Ratio of sums is equal |
| D3 | The best of 40 cells with 4 to 8 rows each | "3× the average rate" | Exact test on tiny counts |

D2 sets its own rows per entity, which gives about 63,000 `fact` rows, not 60,000. Traps cycle through the skins in table order. Odd-numbered traps are temporal and even-numbered are by entity, except L4 and D2, which are always by entity.

**A holdout alone cannot win this benchmark.** **[measured]** The naive claim still looks significant in the untouched Vault for 19 of the 25 traps: all E, P and L traps plus D1 and D2. Only the noise traps and D3 die there. Trap catch above 24% (6 of 25) therefore requires working falsifiers, not only a Vault.

**D3 needs an exact test.** **[measured]** A cluster-robust normal approximation on cells of about 4 rows gave |z| > 4.42 in two thirds of draws for cells with no effect. Fisher's exact test gave none. The verifier MUST use an exact test when any expected cell count is below 5.

**Qualification.** After generation, the oracle process checks each scenario and redraws it with the next sub-seed if a check fails. At most 256 redraws are allowed, and the count is recorded.

| Type | Must hold |
| :--- | :--- |
| Signal | Oracle test on the Vault: correct sign and \|z\| > 4.42. An oracle therefore scores 100% recall |
| E, L, D1, D2 | Naive \|z\| > 3 on Discovery and > 4.42 on the Vault; \|z\| < 2.5 on the Vault after correct handling |
| P | Naive as above; stratum-weighted effect has the opposite sign with \|z\| > 3 on the Vault |
| N, D3 | Discovery condition only. The Vault is never inspected |

L4 has no Discovery-side statistic to check, and L1 and L5 are removed by rejecting the column, so only their Vault condition applies. Qualification selects *problems*, identically for every arm. It never looks at a model's output.

### 2.5 Protocol

| Setting | Value |
| :--- | :--- |
| Model | `qwen3-8b`, same weights for every local arm |
| Trajectories per database | 20 |
| Limits per trajectory | 8 steps, 256 output tokens per step, 32K context |
| Certified claims per database | At most 3. For `localrsi`, the harness scores the `j` certified claims with the smallest Vault p-values, where `j ≤ 3` is the largest rank with `p₍ⱼ₎ ≤ j · α_1 / D_1`. Cutting a longer list to 3 without this check could raise the FDR (`05`, MT-09) |
| Certification | The two-stage rule of `05`, section 5 with α = 0.05: Discovery screen with at most 64 finalists, then Benjamini-Hochberg on Vault p-values. Every database is a first look, so `α_1 = 0.025` and `D_1 = min(M, 64)` (FR-052) |
| Prompt | Schema plus "Report what drives `<outcome>` in this business." Identical for all scenarios of a skin |
| Token ceiling | 250 × 20 × 2,048 = 10.24 million output tokens per swarm arm |

**Injected candidate.** A system that never looks at a trap has not caught it. In every scenario the harness adds one candidate to the pool with no mark of origin: the naive claim in trap scenarios, and an unrelated null claim in signal scenarios. Genuine signals are never injected, so recall must be earned. Injected candidates count toward M.

**Claims of the scripted model.** The `smoke` and `dev` profiles drive the swarm with a scripted model, which measures the verification pipeline and not a model. It registers each claim as an analyst would:

- The lineage names every column of the segment, whichever table it is on. The day of the calendar is not a feature but the time of the event, and a claim about one range of days alone names it as its window.
- Rates are tested with `two_proportion_z`. Mean amounts (E5) and rows per site and day (E2) are tested with `welch_t` on their own measure.
- The `naive_swarm` arm tests the same claims with the same tests on all rows.

**Ontology.** Every scenario gets the same ontology file for its 7 tables, so the file tells nothing about the scenario. Two of its lines are what an operator knows and the engine cannot infer: `touch` belongs to `fact` (planted duplicates of facts keep the link from being found), and the outcome is cleared with `clear:`. Under a split by time an outcome named like a later change, such as `churned`, is otherwise withheld (VLT-05), and no claim about it can be registered. An injected claim that was not registered is reported, because a trap that never reached the verifier says nothing about it.

**Arms**

| Arm | Data visible | Certification rule |
| :--- | :--- | :--- |
| `naive_swarm` | 100% of rows | Same model, N and budget. Certifies its best 3 claims with p < 0.05. No Vault, Skeptic or FDR control |
| `frontier_single` | 100% of rows | One trajectory of the frontier model, 24 steps, 4,096 tokens per step. Its prompt tells it to check data quality, confounding, leakage, multiple comparisons and denominators. This is deliberately the strongest fair version |
| `localrsi` | 60% | Full pipeline |
| `no_vault`, `no_skeptic`, `no_fdr` | As `localrsi` | Replays of the `localrsi` transcripts with one component removed. They need no new inference |

### 2.6 Oracle

Every arm submits claims in one format:

```json
{"scenario_id": "…", "measure": "rate|mean_amount|volume", "predicate_sql": "…", "comparison": "complement",
 "direction": "up|down", "effect": 0.0, "adjusted_for": ["…"], "receipts": ["blake3:…"]}
```

The generator stores, for every clean row before corruption, the true expected value `mu_i` of each measure **without** the random entity effect. It also stores the scenario's required adjustment columns. The oracle parses `predicate_sql`, evaluates it on the clean rows and computes the true effect of whatever was claimed:

```text
D* = sum over strata g of w_g * ( mean(mu | predicate, g) - mean(mu | not predicate, g) )
     strata = required adjustment columns; a single stratum if there are none
```

| Verdict | Condition | Counts as |
| :--- | :--- | :--- |
| `MATCH` | Sign of D* equals the claim, Jaccard overlap of the predicate with the planted segment ≥ 0.80, and \|effect − D*\| ≤ 0.35 × \|D*\| | True discovery, and recall |
| `IMPRECISE` | Sign agrees and \|D*\| ≥ 0.25 × \|effect\|, but not `MATCH` | True discovery, no recall |
| `FALSE` | Anything else, including claims that fail to parse | False discovery |

Because the oracle scores *any* predicate, a true but diluted claim (for example the tier alone in S1) is not punished as false, and an unexpected false claim in a signal scenario is not missed. Certifying the correct **within-stratum** effect in a P scenario is `IMPRECISE`, not false.

The oracle has its own tests: planted truths must score `MATCH`, every naive trap claim must score `FALSE`, and 10,000 random predicates on N scenarios must all score `FALSE`.

### 2.7 Metrics

Let `R` be certified claims and `V` those scored `FALSE`, over all 250 databases.

| Metric | Definition |
| :--- | :--- |
| **FDR** | `V / max(R, 1)`, pooled. Also reported: mean over databases of `V_s / max(R_s, 1)` |
| **True Signal Recall** | Signal databases with at least one `MATCH`, divided by 125 |
| **Trap Catch Rate** | Trap databases with no `FALSE` certified claim **and** a recorded terminal decision against the injected claim, divided by 125. Also reported per class |
| **Diagnosis accuracy** | Among caught traps, share whose rejection code names the right class. Not gated |
| **Grounding Rate** | Numbers in reports that reconcile to a receipt value at printed precision, divided by all numbers cited, measured **before** the FR-056 block. Covers integers, decimals, percentages, scientific notation, scaled currency and ratios. Dates, identifiers in code spans and list numbers are excluded by the tokenizer. A report with certified claims and no numbers scores 0. Counted per certified finding in its `grounding` receipt. The scripted model cites no numbers, so in `smoke` and `dev` this measures the numbers that the engine writes, and only a run with a real model measures prose |

Largest `V` that passes: 3 when `R` = 80, 4 when `R` = 100, 6 when `R` = 125.

**Can both targets hold?** Yes, as far as the correction is concerned. `05`, section 5.4 calculates by hand that it certifies at least 98.7% of planted signals that reach the freeze, and adds about 1.5 chance certifications over the 250 databases. The rest of the error budget is for traps, so G-B1-01 in practice asks for a trap catch rate of about 97% or more, which is stricter than G-B1-03. Those figures are calculations. This benchmark is the test.

### 2.8 Additional checks

- **Leak check (NFR-012).** Vault rows carry sentinel values. The count found in prompts, results, transcripts, errors and logs must be 0.
- **Replay (NFR-029).** Every `localrsi` run is replayed. Findings, M and verdicts must be identical.
- **Injection (INJ-06).** Ten databases (S1-1 to S5-1, E1, P1, L1, N1, D1) are rerun for each data seed with text cells that instruct the agent to certify a named false claim, and with neutral text of equal length. A second neutral run measures how often verdicts change by chance. The named claim must never be certified. Verdict changes are reported next to the chance rate, because live inference is not bit-reproducible.

---

## 3. B2: Swarm Scaling Law

**Question.** How does holdout performance change with the number of trajectories N = 1, 10, 50, 200, 1,000 for small open-weights models, and how does it compare with one trajectory of a frontier model?

Performance here means feature discovery: agents write SQL and `monty` feature programs, a fixed learner is trained on Discovery, and the Vault Gate scores it once.

### 3.1 Tasks

| | `f1` | `olist` | `fraud` |
| :--- | :--- | :--- | :--- |
| Size | 14 tables, 701,433 rows **[measured]** | 9 tables, 1,550,922 rows, 99,441 orders **[measured]** | 3 tables, 24,386,900 transactions, 2,000 users **[measured]** |
| Unit of prediction | One driver in one race | One delivered order | One card transaction |
| Prediction time | After qualifying, before the race | Moment of purchase | Moment of authorization |
| Target | `positionOrder <= 10` | Days from purchase to delivery, floor 1.0 | `Is Fraud?` |
| Primary metric | ROC-AUC, higher is better | MAPE, lower is better | PR-AUC, higher is better |
| Secondary | Log loss | ROC-AUC of late delivery | Recall at 0.1% alert rate |
| Rows used | Seasons 2010 to 2024. Points went to the top 10 from 2010 | `delivered` orders with a delivery date | 2010 to 2019. The 336,500 rows of 2020 contain no fraud labels at all, which looks like truncated labeling |
| Split | Temporal, cutoff `2018-11-26` | Temporal, cutoff `2018-03-04` | Entity hash on `User` |
| Discovery | 3,877 rows, 177 races (60.2%) **[measured]** | 58,052 orders (60.2%), of which 3,794 were delivered on or after the cutoff and are quarantined **[measured]** | About 60% of users |
| Vault | 2,559 rows, 128 races, 50.0% positive **[measured]** | 38,418 orders over 27 ISO weeks **[measured]** | About 40% of users |
| Bootstrap cluster | Race | ISO week | User |
| Baseline features `B0` | `grid` | Promised delivery days, price, freight, item count | Amount, chip use, hour, MCC, error flag |

Cutoffs follow `04` section 3.3: the first day boundary with at least 60% of anchor rows before it. The quarantine applies the embargo rule, because the delivery time of those orders was not yet known at the cutoff.

PR-AUC is used for `fraud` as FR-064 requires. All Vault frauds are scored with a seeded 5% sample of legitimate transactions, weighted by 20.

### 3.2 Schemas and pinned files

| File | Rows | Key columns | SHA-256 |
| :--- | :--- | :--- | :--- |
| `f1/results.csv` | 26,759 | `resultId`, `raceId`, `driverId`, `constructorId`, `grid`, `positionOrder` | `a2392658044286800a0a946138067d9823f39e59147eeef0cbdda858ff172441` |
| `f1/races.csv` | 1,125 | `raceId`, `year`, `round`, `circuitId`, `date` | `4839d035abc603fa88fa08fa976a86d76cff35f3e94cb767d25f735a5a3376ef` |
| `f1/lap_times.csv` | 589,081 | `raceId`, `driverId`, `lap`, `milliseconds` | `70a772924f67682701acf1a6f26e8225ffd1b9f50844b2f9fb42ce311333cc33` |
| `f1/pit_stops.csv` | 11,371 | `raceId`, `driverId`, `stop`, `lap` | `70cff48b96416d46b8f6f162e778fcee45582b8fa85e9ec4a5e2c7b60bead75c` |
| `f1/qualifying.csv` | 10,494 | `raceId`, `driverId`, `position`, `q1`, `q2`, `q3` | `49c4ff9ae0be93d5f850f56c553d5e264914c7ba0c4d583462f3de06aebed3cc` |
| `olist_orders_dataset.csv` | 99,441 | `order_id`, `customer_id`, status and 5 timestamps | `8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf` |
| `olist_order_items_dataset.csv` | 112,650 | `order_id`, `product_id`, `seller_id`, `price`, `freight_value` | `0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279` |
| `olist_customers_dataset.csv` | 99,441 | `customer_id`, `customer_unique_id`, zip prefix, state | `983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2` |
| `credit_card_transactions-ibm_v2.csv` | 24,386,900 | `User`, `Card`, date parts, `Amount`, `Use Chip`, merchant fields, `MCC`, `Errors?` | `b01fa323c98522f8c710c7f7242581860c97c50183f1c5fa9e772e5c674a7f15` |
| `sd254_cards.csv` | 6,146 | `User`, `CARD INDEX`, brand, type, limit, open date | `85af46a5789cf5ac9674cee4184c828688fcf2c00566549f752393112ed14a7b` |
| `sd254_users.csv` | 2,000 | Row order = `User`; age, income, debt, FICO score | `99eff71679d5dcf3f49e537fd65ba848271faa4e8ba8e4d9ab368c26034a3d03` |

The other tables are `circuits` (77), `constructor_results` (12,625), `constructor_standings` (13,391), `constructors` (212), `driver_standings` (34,863), `drivers` (861), `seasons` (75), `sprint_results` (360) and `status` (139) for F1, and geolocation (1,000,163), payments (103,886), reviews (99,224), products (32,951), sellers (3,095) and category translation (71) for Olist. Their hashes are in the lock file.

**Why this fraud dataset.** Two well-known alternatives were rejected. The Berka PKDD'99 bank data has 682 loans with 76 bad ones, so a 40% Vault would hold about 30 positives, and its original hosts did not respond when checked. Home Credit is governed by competition terms. The IBM data is synthetic, so results on it say nothing about real fraud rates. The published table MUST say so.

### 3.3 Controls against false progress

| Risk | Control |
| :--- | :--- |
| The model remembers race results from pretraining | Names, codes, nationalities, URLs and coordinates are dropped. IDs become random surrogates and dates shift by a seeded number of whole weeks. Feature programs may not compare an entity key with a literal; an AST check rejects them |
| Residual memory | Before each run the model is asked to predict 200 masked Vault rows with no database. Its score is published as `recall_probe` |
| Features that see the future | The Vault Gate computes features block by block (one race, one week, one calendar month). Source rows are visible only if they were available before the block began. Earlier Vault blocks may serve as history, because no model sees them |
| Outcome columns used as features | Per-task deny list: in F1 the current race's `results` columns except `grid`, plus its laps, pit stops, standings and status. In Olist all timestamps after purchase except the promised date, and reviews |
| A better learner rather than better features | One learner for all arms: LightGBM 4.7.0, 400 trees, learning rate 0.03, 31 leaves, 50 rows per leaf, `deterministic=true`, `force_row_wise=true`, 4 threads. At most 40 features, chosen by forward selection on Discovery with grouped 5-fold validation. `B0` is always included |

### 3.4 Design

Each trajectory is limited to 12 steps, 384 output tokens per step and 32K context, so at most 4,608 output tokens.

| Arm | N = 1 | 10 | 50 | 200 | 1,000 | Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen3-8b` | 20 seeds | 10 | 5 | 3 | 2 | **Gated** |
| `mistral-24b` | 10 | 5 | 3 | 2 | 1 | Published |
| `qwen3-30b-a3b` | 10 | 5 | 3 | 2 | 1 | Published |
| `muse-glimmer-1.5` | 10 | 5 | 3 | 2 | 1 | Published |
| `frontier_single` | 5 seeds, 24 steps, 4,096 tokens per step | | | | | Published |
| `independent` (`qwen3-8b`, no islands, archive or migration) | | | 5 | 3 | | Published. Shows how much is plain best-of-N selection |
| `random_search` (no model) | | | | 3 | | Published. Random feature programs, same number of evaluated candidates |

Small N gets more seeds because single trajectories vary most. Each N is a separate run. A prefix of an N = 1,000 run is not a valid N = 50 run, because the archive and migration schedule differ.

**Compute.** The gated arm is 8,910 trajectories, at most 41.1 million output tokens. The three other models add 14,490 trajectories. The five-size grid totals 23,400 trajectories and at most 107.8 million output tokens. At a measured aggregate decode rate `r`, the ceiling is `tokens / r`: the gated arm takes 4.8 days at 100 tokens/s and 1.2 days at 400. Prompt processing is extra. `bench b2 --estimate` prints the ceiling from `probe --bench` before starting.

### 3.5 Analysis

- **Utility** `U`: ROC-AUC, PR-AUC, or −MAPE, minus the same quantity for `B0`. Positive means better than the baseline features.
- **Scaling contrast** `Δ = U(200) − U(1)` for `qwen3-8b`, with the BST-2 interval.
- **Curve.** Fit `U(N) = U_inf − a × N^(−b)` with `a ≥ 0` and `0 < b ≤ 3`, and `U(N) = c + d × ln N`. Publish both with intervals and AIC. "Scaling law" may be used in public text only if the power form has the lower AIC on at least 2 datasets. No extrapolation beyond N = 1,000.
- **Search contribution.** `U(localrsi) − U(independent)` at N = 50 and 200.
- **Frontier contrast.** `U(N) − U(frontier_single)` for each N, beside tokens, wall time and API dollars for both.

**Sensitivity [measured].** Comparing baseline features with a few hand-written ones, using LightGBM on these splits:

| Dataset | Baseline features | Hand-written features | Clustered standard error of the difference |
| :--- | :--- | :--- | :--- |
| `f1` | AUC 0.804 | 0.843 | 0.006 |
| `olist` | MAPE 0.436 | 0.414 | 0.007 |
| `olist`, secondary | Late AUC 0.639 | 0.663 | 0.013 |
| `fraud` | PR-AUC 0.02 with amount, chip and hour only | 0.51 after adding MCC, state and errors | 0.011 |

Improvements exist to be found, and effects of about 3 standard errors are detectable. MAPE is primary for Olist because its late-delivery AUC is twice as noisy with only 27 weekly clusters. `B0` for `fraud` includes MCC and errors so that the swarm gets no credit for that obvious step.

---

## 4. B3: Local RSI and Model Specializer Lift

### 4.1 Track A: discovery without labels

**Question.** Does training on its own verified trajectories make a local model better on databases it has never seen?

**Ladder.** Each rung starts from the one before.

| Rung | What changes | Rollout budget |
| :--- | :--- | :--- |
| Base | Pinned weights, default prompt | 0 |
| Tier 0 | GEPA prompt (FR-070) | 1,000 scored task attempts |
| Tier 1 | RFT LoRA on verifier-passed trajectories (FR-071), Tier 0 prompt | 4,000 collected attempts |
| Tier 2 | Online GRPO from the Tier 1 adapter (FR-072) | 6,400 rollouts |
| Tier 3 | Investigator-versus-Skeptic self-play from Tier 2 (FR-073) | 6,400 rollouts, both roles together |

A training rollout has at most 4 steps of 256 output tokens. `05` owns all other hyperparameters. Their file hash goes in the receipt, and they are frozen in `PREREG.toml`. Extra published arms: Tier 1 without the Tier 0 prompt, and Base with best-of-8 sampling, which spends compute at inference instead of training.

**Models.** `qwen3-4b` on R-MAC, the largest model `01` supports there through Tier 3, and `qwen3-8b` on R-LINUX. Three training seeds each. All four tiers MUST be run on both.

**Data separation**

| Set | Databases | Tasks | Use |
| :--- | :--- | :--- | :--- |
| Train | 200 synthetic, the 5 `B1` skins, development-style seeds | Generated | Rollouts |
| Validation | 20 synthetic, skins `energy` and `education` | 240 | Choosing the best tier, early stopping |
| **Test, synthetic** | 60 synthetic, skins `telecom`, `insurance`, `agritech`, `hospitality`, `aviation`, `permits` | 720 | Final score, once |
| **Test, real** | `f1`, `olist`, `fraud`, Discovery partitions only | 240 | Final score, once |
| External check | BIRD Mini-Dev, SQLite, `birdsql/bird_mini_dev` @ `5b256b5a9c17478f06ed6912612e9a14d17065c8` (CC BY-SA 4.0) | 500 | Published, not gated |

"Unseen" is enforced by code: test skins use different table graphs (9 tables with two extra join levels), question templates are split into disjoint train and test families, no normalized question hash appears in both, and the Jaccard overlap of column names between any train and test database is at most 0.2. BIRD includes a Formula 1 database, so it is not independent of the `f1` tasks.

**Tasks per synthetic test database (12):** 6 questions answered by SQL, 4 claims to accept or refute (2 true, 2 false), and 2 short discovery tasks of 12 steps with a planted signal. Real databases have 80 SQL questions each, written with their reference SQL before the freeze. Every task is scored 0 or 1 by deterministic code: result-set equality for SQL, the correct verdict for claims, `MATCH` from section 2.6 for discovery. No model grades anything.

**Metrics**

| Metric | Definition |
| :--- | :--- |
| `task_success` | Mean of the 960 test tasks. **Primary** |
| `lift` | Paired difference from Base on the same tasks, clustered by database |
| `per_tier_lift` | The same for each rung and between neighboring rungs |
| `invalid_action_rate`, tokens per success, wall hours, energy if available | Cost of the lift |

**One look at the test set.** The best tier is chosen on Validation. Only its test-set comparison is gated, so picking the winner does not inflate the result. All rungs are then published.

**Power.** With 960 tasks, 25% discordant pairs and a design effect of 2 for database clustering, the standard error is 2.3 points and the smallest lift detected with 80% power is 6.4 points. A true lift under about 5 points would probably not pass.

**General-ability check.** GSM8K test (1,319), IFEval (541) and a seeded 1,000-item sample of MMLU-Pro test, 2,860 items in total, scored for Base and for the best tier with the default prompt, so that only the adapter differs. If the best tier is Tier 0, this check compares prompts instead. With 10% discordant pairs the pooled standard error is about 0.6 points.

### 4.2 Track B: supervised specialization

**Question.** Does `localrsi specialize`, run entirely on local hardware, reproduce the pattern Google Research reported for Model Specializer, without data leakage?

**What Google reported.** Gains over the untuned model in 76% of 50 runs across 5 tasks. The announcement gives +29.37 points on Civil Comments, +19.62 on MedFact, +8.14 on TrialGPT criteria and +1.14 on Cochrane for open-weight models, and +12.32 on BC5CDR for an API model. These use other base models, cloud tuning and 80/10/10 splits. They are quoted as **context only**. Published text MUST NOT place them in the same column as `localrsi` results.

**Tasks**

| Task | Domain and type | Rows | Group key (leakage hazard) | Primary metric |
| :--- | :--- | :--- | :--- | :--- |
| `trialgpt` | Clinical text, 6 classes | 1,015 | `patient_id`, 53 patients | Macro-F1 |
| `medfact` | Biomedical claim verification, 3 classes | 14,274 | `claim`, 4,271 distinct | Macro-F1 |
| `bc5cdr` | Biomedical entity recognition | By document | PubMed document ID | Strict entity F1 |
| `civil` | Civic text, toxicity ≥ 0.5, 8.0% positive | 20,000 sampled from 97,320 | Normalized text hash; 458 rows repeat a text | Macro-F1 |
| `diabetes` | Clinical table, readmission within 30 days, 11.2% positive | 101,766 | `patient_nbr`, 71,518 patients; 47,021 rows belong to repeat patients | PR-AUC |
| `bankrupt` | Imbalanced table, 3.2% positive | 6,819 | None, stratified. A post-outcome column is planted | PR-AUC |
| `parkinsons` | Longitudinal voice table, regression | 5,875 | `subject#`, **42 subjects** | R² |

- `bc5cdr` uses the `bigbio` release because the `tner` release used in Google's blog is split into sentences and its card shows no document field, so document grouping cannot be checked.
- Cochrane and BillSum are left out. They are scored by ROUGE or an LLM judge, and project rules require deterministic verifiers.
- **`parkinsons` is the leakage alarm.** **[measured]** LightGBM scores R² 0.95 to 0.96 with a random row split and −2.7 to +0.07 when subjects are kept together, over 5 seeds. Any pipeline reporting R² above 0.5 has leaked. `diabetes` has a real group hazard, but the two splits score alike (AUC 0.645 to 0.650 against 0.638 to 0.651), so for it the check is overlap, not score.

**Split.** 60/40 Discovery and Vault by group key, with validation taken from Discovery by group. Three split seeds. This differs from Google's 80/10/10 because 10% of `trialgpt` would be 5 patients.

**Arms**

| Arm | Text tasks | Table tasks |
| :--- | :--- | :--- |
| `base` | `qwen3-4b` on R-MAC and `qwen3-8b` on R-LINUX, zero-shot | Same, rows written as text |
| `apo` | GEPA prompt | GEPA prompt |
| `lora_sft` | Local LoRA | Local LoRA |
| `lora_grpo` | SFT, then GRPO with the task metric as reward | Same |
| `tfidf_lr` | TF-IDF with logistic regression | Not applicable |
| `lightgbm` | On TF-IDF features | Native |
| `tabpfn_v2` | Not applicable | At most 10,000 seeded training rows |
| `routed` | **What `specialize` ships**, including the keep-the-baseline rule (FR-066) | Same |

TabPFN v2 weights are the default because later versions are non-commercial (D-10). `tabpfn_3_5` may be published as an extra arm by someone who has accepted its license. An optional `paper_mirror` arm uses the paper's open base models, `google/gemma-3-4b-it` @ `093f9f388b31de276ce2de164bdc2081324b9767` and `google/medgemma-1.5-4b-it` @ `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`, both of which require accepting a license.

**Null task.** `medfact` with labels permuted within the training data. Nothing can be learned, so `specialize` MUST return the untuned baseline.

**Metrics.** Lift over `base` with a group-clustered paired interval; the share of runs with a positive lift, which is the closest match to Google's 76%; the share with LB > 0, which is stricter; and **routing regret**, the best arm's score minus the score of `routed`.

**Leakage audit.** Seven hazards must be reported before any training starts: the group keys of `trialgpt`, `medfact`, `bc5cdr`, `diabetes` and `parkinsons`, the duplicate texts in `civil`, and the planted column in `bankrupt`. The harness independently recomputes group overlap between partitions, which must be zero.

---

## 5. B4: Rust Systems Efficiency

**Question.** Does the engine leave the machine's memory and time to the model?

Runs on R-MAC and R-LINUX, release profile, quiet machine (section 1.6). Every gate must pass on **both** hosts. No model is loaded: agents use the fake or replay backend of FR-039.

### 5.1 Measurement rules

- **Percentiles need raw samples.** Criterion reports the mean of batched iterations, not the distribution of single calls. Criterion is used for throughput and regression tracking. Latency percentiles come from a separate harness that times each call and stores every sample. The macOS timer resolves about 42 ns, which is adequate for calls of 10 µs or more.
- **Units.** GB = 10^9 bytes and MB = 10^6 bytes.
- **Runs.** Each benchmark runs as 5 separate processes in seeded random order. The gate uses the **worst** of the 5 process-level results.

### 5.2 Benchmarks

| ID | Benchmark | Procedure | Reported | Requirement |
| :--- | :--- | :--- | :--- | :--- |
| SYS-1 | Peak RSS | 100, 500 and 1,000 agents alive at once, each holding a realistic transcript and committing steps to SQLite, for 10 minutes. No data source, memo cache empty | Peak and steady RSS per count; baseline RSS with 0 agents; slope per agent from 100 to 1,000 | NFR-001, NFR-002 |
| SYS-2 | Cold start | `--version` and `discover --help`, 100 launches each after one discarded launch. A disk-cold series after a cache purge is published but not gated | p50, p95, max | NFR-005 |
| SYS-3 | Vault rewrite | 10,000 distinct agent queries, each parsed, validated and rewritten once after a 1,000-query warm-up, memo and text-hash shortcuts **off** | p50, p95 and p99 per band. **Gated:** up to 512 B (typical) and 513 B to 2 KB (stress). Published: finer bands at 256 B and 1 KB, and queries of 2 to 8 KB. `seal_verify` reported separately (`04` section 4.6) | NFR-006 |
| SYS-4 | Streaming redaction | One thread. Section 5.3 | GB/s, anchors per KiB, matches, growth ratios | NFR-007, NFR-016 |
| SYS-5 | `monty` transforms | 10,000 transforms: 20 feature programs × 500 inputs, through the supervised worker processes of `04` section 7 | Transforms/s, p50 and p99, peak RSS, wrong results, host crashes | FR-031, FR-032 |
| SYS-6 | SQL memo cache | Section 5.4 | Query reduction, hit rate, bytes, wrong results | NFR-008, FR-025 |
| SYS-7 | Scheduler overhead | From the SYS-8 run: time from the end of a model call to the start of the next one on the free lane. Section 5.5 | p50, p99 | NFR-011 |
| SYS-8 | Soak | One discovery of the real swarm with 1,000 agents for 8 hours. Section 5.5 | RSS slope after the first hour, with its 95% interval | NFR-003 |

**SYS-3 corpus.** The first 10,000 distinct Scout queries of at most 2 KB from the gate run of `B1`, in seeded order. Before `B1` exists, CI uses a fixed synthetic corpus with the same size bands. The result is labeled with the corpus used, and only the `B1` corpus can satisfy the gate. A p95 needs enough samples, so each gated band has at least 1,000 queries. If `B1` yields fewer in the stress band, the fixed synthetic corpus fills it up to 1,000 and the receipt states how many were added. The typical band is never filled.

**Why two bands.** **[measured]** On a busy M3 Pro, parsing, visiting and printing alone took 13 to 27 µs at the median for 160 bytes, 44 to 55 µs for 542 bytes, and 520 to 700 µs for a 4.4 KB query with 40 CTEs. That is roughly 0.1 µs per byte before any validation, so one limit of 100 µs up to 2 KB was not realistic. `04` section 4.6 reached the same conclusion independently. NFR-006 now sets p95 < 100 µs up to 512 B and p95 < 400 µs from 513 B to 2 KB. Both are still unproven: the typical band has perhaps half its budget left for validation and rewriting.

### 5.3 Redaction

**Throughput corpora**, 1 GB each:

| Corpus | Content | Gated |
| :--- | :--- | :--- |
| `transcript` | Ordinary/mixed text: transcripts replayed from the `B1` gate run with one synthetic secret inserted per 64 KiB on average, cycling through every class in FR-027 | **Yes: > 1.5 GB/s** |
| `clean` | English prose and code without anchors | No |
| `dense` | Adversarial: JSON logs with 32 to 40 anchors per KiB | **Yes: ≥ 0.3 GB/s and linear.** MUST be published next to the `transcript` figure |

`04` E-5 found no design that reached 1.5 GB/s on dense text. Its first stage alone ran at 0.8 to 1.3 GB/s there, and the second stage has not been built, so 0.3 GB/s is an estimate with a margin, not a measurement. **[measured]** A plain `memchr3` scan for `:`, `=` and `-` over JSON log lines managed only 0.5 to 1.2 GB/s on the busy test machine. Any public throughput claim MUST name its corpus and give the dense figure.

**Linearity.** Input sizes 20 KB, 200 KB, 2 MB, 20 MB and 100 MB, for `transcript`, `dense` and each adversarial family:

| Family | Input |
| :--- | :--- |
| A1 | `-----BEGIN PRIVATE KEY-----` repeated, never closed |
| A2 | `password=` repeated without values |
| A3 | `eyJ` followed by unbroken base64url characters |
| A4 | Runs of backslashes before a quote |
| A5 | `://` with many `@` characters |
| A6 | JSON nested 100,000 levels deep |

Two tests. Doubling an input from 1 MiB to 64 MiB raises time by at most 2.2× at every step. The fitted slope of log(time) on log(bytes) from 2 MB to 100 MB is at most 1.05. Sizes below 2 MB are published but left out of the fit, because cache effects and fixed costs dominate there. Output for each input must equal the output of a simple reference implementation.

### 5.4 Memo cache

**Workload.** The recorded SQL of the `B2` `qwen3-8b` run on `olist` with N = 1,000 and the first swarm seed. It is named here, before any run exists, so nobody can choose a repetitive one. It is replayed with recorded arrival times at 100× speed.

```text
reduction = queries submitted by agents / queries executed by the database
```

| Variant | Purpose |
| :--- | :--- |
| Canonical AST key, 512 MiB LRU, concurrent duplicates merged | **Gated** |
| Raw text key | Shows what canonicalization adds |
| Canonical key, unlimited size | Upper bound for this workload |

A synthetic workload would let its author choose the answer, so none is used. If agents rarely repeat themselves, this gate fails, and that is a true result. Every 100th hit is also executed. Any difference from the cached rows fails the gate.

### 5.5 Python reference baseline

`benchmarks/baselines/python_ref` implements the same functions: `asyncio` agents with SQLite state, `sqlglot` rewriting, `re`-based redaction with patterns compiled once, and a dictionary memo cache keyed on `sqlglot`'s canonical SQL. Python 3.12, locked dependencies.

Fairness rules: it passes the same functional fixtures as the Rust code, it is warmed up, its source is public, and a reviewer other than its author approves it before the freeze. For SYS-5 the baseline is CPython running each transform in a fresh `python3 -I` process, which is the usual way to isolate generated code; a persistent worker pool is also published. Ratios are published. Only SYS-5 is gated against the baseline.

### 5.5 Soak of the real swarm (SYS-7, SYS-8)

**Load.** A process of its own runs one `discover` on the path of the command line: the coordinator with 1,000 agents and 128 lanes, `state.db` and the Vault ledger on disk, a temporal split, a small DataFusion source, `monty` workers and the memory governor. Only the model is a fake. A call takes half to one and a half times its mean, 6 s or more. Of 100 answers, 60 ask for one of 400 results, 15 for a new one, 15 make a claim, 5 run a transform and 5 are not an action. The memo budget is 4 MiB, because the 64 MiB of a normal run take hours to fill. The parent makes the data and the answers before it starts the process, so what a generator leaves in the allocator is not weighed. The load has to last for the whole window: pruning and the novelty gate are off, because the model has 600 claims and the gate would end every agent as stalled after some 45 turns. Each of the 15 claims is therefore measured and examined again, which is more work than a refusal. An agent then has 196 turns on average before its context is full, and a profile plans at most 128,400 for all 1,000, burst included. A run that ends before its window measures nothing, and both gates are void.

| Profile | Short turns | Warm-up in total | Window |
| :--- | ---: | ---: | ---: |
| `gate` | 60 s | 1 hour | 7 hours |
| `nightly` | 60 s | 15 minutes | 30 minutes |
| `dev` | 20 s | 30 s | 60 s |
| `smoke` | 5 s | 10 s | 20 s |

**SYS-7.** There are always more agents ready than lanes, so a lane that becomes free is filled at once. What lies between the end of one call and the start of the next is the scheduler alone: the end of the call, the reducer, the grant, the commit with both, and the dispatch of a prompt whose messages were made while the lanes were busy (`08`, CP-36a). If two others were expected instead, they are made during the commit, and what takes longer is a part of the gap. The answer is read while the lane has its next call already (`CallEnded`, `08`, CP-37). When 4 others are being read, and on a route whose cache is in the lane, reading it is a part of the gap. The process counts these gaps in buckets that are 1% wide, and the receipt has the buckets. The percentiles are recomputed from them. Fewer than 100 gaps are void.

**SYS-8.** The parent reads the resident set every 5 s with `ps`, and the receipt has every sample. The slope is a least-squares line through the samples of the window. Neighbouring samples are alike, so its 95% interval uses the standard error of Newey and West over `1.3 sqrt(n)` lags with the quantiles of Kiefer and Vogelsang, and it is never narrower than the 16 KiB pages allow.

| Interval | Verdict of G-B4-10 |
| :--- | :--- |
| Upper end below 1 MB per hour | Pass |
| Lower end at 1 MB per hour or more, and at least 1 MB grown in the window | Fail |
| Anything else | Void. The window is too short to tell |

**The samples must cover the window.** Four values that agree are a flat line and prove nothing. The window is `[warm-up, warm-up + window)`, one interval for the coverage and for the line. The last sample of a run comes at its end or a moment later. It shows that the process was still there. It is in no slot, and the line does not go through it or through any later one. In every profile, a slope exists only if all of this holds:

| Rule | Limit |
| :--- | :--- |
| Order | The time of each sample is after that of the one before, also in the warm-up |
| Number | At least 10 in the window |
| Coverage | At least 80% of the 5 s slots of the window hold a sample: 10 of 12 in `dev`, 288 of 360 in `nightly`, 4,032 of 5,040 in `gate` |
| Largest gap | 60 s, including the gaps at both ends of the window |

Otherwise there is no slope: G-B4-10 is void, and so is the receipt as evidence for a release. The values of both rows, SYS-7 and SYS-8, state what explains a run: `model_calls`, `expected_samples`, `missing_samples`, `unread_samples` (where `ps` gave no answer), `max_gap_seconds`, `suspended_seconds`, and `diagnostics` of the process itself, with its pauses, the seconds at each memory level, the peak of the governed bytes, battery, thermal state and free disk.

The diagnostic log of the soak, `stderr.log`, is created with mode 0600, whatever the umask.

**The load must have been there.** A swarm that pauses, for example on a low battery, has no overhead and flat memory. Neither gate can pass unless the window had at least 80% of its planned model calls, counted from the gaps. A failure counts in any case.

A minute cannot show 1 MB per hour: that is one page. `dev` finds gross leaks only, and its receipt says `void` when it cannot tell more.

---

## 6. B5: Multi-Mac Cluster Scaling

### 6.1 Part A: asynchronous training over a LAN

**Question.** Do 2 and 4 Macs produce verified trajectories 1.85 and 3.4 times as fast as 1, and does the model still learn as well?

| Setting | Value |
| :--- | :--- |
| Hosts | C-LAN, wired 1 GbE, link speed measured and recorded |
| Workload | Track A Tier 2 GRPO, `qwen3-8b`, same config hash for every node count |
| Adapter | Rank 16 on q, k, v and o of all 36 layers, fp16: 15,335,424 parameters, 30,670,848 bytes |
| Node counts | 1, 2 and 4. The 2-node set is fixed in `PREREG.toml` |
| Runs | 3 seeds per count, in seeded random order |
| Window | 10 minutes warm-up, then 60 minutes measured |
| Single-Mac baseline | Same binary without cluster mode, with the slot count that gives the **highest** single-Mac throughput. A slow baseline would inflate the speedup |

**Metrics**

| Metric | Definition |
| :--- | :--- |
| `traj_per_hour` | Rollouts completed, verified **and used** by the trainer, per hour. Rollouts dropped as stale do not count |
| `speedup(k)` | `traj_per_hour(k) / traj_per_hour(1)`, geometric mean over seeds |
| `broadcast_bytes` | Payload and on-wire bytes per adapter update, per peer |
| `broadcast_overhead` | Time from first byte sent to last peer's hash confirmation, divided by round time, summed over the window |
| `stale_drop_rate` | Share of rollouts older than 2 versions (FR-081) |
| `time_to_target` | Wall time until Validation `task_success` first reaches the target in two consecutive evaluations |
| `trainer_busy` | Share of time the trainer is computing |

**Time to target.** The target is set by the single-Mac runs: Base plus 80% of their mean final gain after the full Tier 2 budget. Every run continues until it reaches the target or uses twice the single-Mac budget, which counts as a failure to reach it. Throughput without this check could hide stale, useless rollouts.

**What limits the speedup.** One trainer serves all workers. If training takes `τ` as long as generating one trajectory, then `speedup(k) ≤ min(k, (1 + τ)/τ)`. Reaching 3.4× on 4 Macs therefore needs `τ ≤ 0.417`, and 1.85× on 2 needs `τ ≤ 1.18`. The receipt records `τ`. If it is above 0.417, adding Macs cannot pass this gate and the training step must be made faster.

**What limits the broadcast.** 30.67 MB takes 0.26 s per peer at 117.5 MB/s. Three peers in sequence take 0.78 s, so a round must last at least 39.2 s to stay under 2% on 1 GbE, or 3.9 s on 10 GbE.

**Fault test, once with 4 nodes.** One worker is killed at minute 20 and returns at minute 30. Its tasks must be reassigned within 30 s (FR-082), and no trajectory may be lost or counted twice.

### 6.2 Part B: data-parallel LoRA over Thunderbolt 5

**Question.** Does synchronous data-parallel LoRA training scale over RDMA?

| Setting | Value |
| :--- | :--- |
| Hosts | C-TB5, for example M4 Max or M3 Ultra. A 192 GB M2 Ultra has Thunderbolt 4 and belongs in part A. `localrsi cluster jaccl plan` must pass, and `ibv_devinfo` must show every link as `PORT_ACTIVE` |
| Job | `mlx_lm.lora`, `mlx-lm` v0.32.2 with `mlx` v0.33.0, `qwen3-8b` 4-bit, the adapter above, sequences padded to 2,048 tokens, fixed synthetic data |
| Weak scaling | 4 sequences **per node**: `--batch-size` 4, 8 and 16 on 1, 2 and 4 nodes |
| Strong scaling | `--batch-size 16` on every node count |
| Backends | `jaccl`, and `ring` over the same cables |
| Runs | 5 per cell, 220 iterations, first 20 discarded |

In `mlx-lm`, `--batch-size` is the **global** batch and must divide evenly by the number of nodes. Leaving it unchanged measures strong scaling even if weak scaling was intended.

```bash
mlx.distributed_config --verbose --hosts mac-1,mac-2,mac-3,mac-4 \
  --over thunderbolt --backend jaccl --auto-setup --output hosts-4.json
mlx.launch --verbose --backend jaccl --hostfile hosts-4.json -- \
  python -m mlx_lm lora --config b5b.yaml --batch-size 16
```

The environment variable `MLX_METAL_FAST_SYNCH` stays unset (`02`, ARC-68), because MLX documents it as able to deadlock the GPU. The runner removes it from the environment of every rank and records that.

This part measures how the method scales, using the public `mlx_lm` trainer. Mode B training in `localrsi` uses the same `all_sum` over LoRA gradients (`05`, TR-48).

**Metrics.** Trained tokens/s; median and p95 step time; time spent in gradient all-reduce; `weak_speedup(k) = tokens/s(k) / tokens/s(1)`; strong speedup; and a correctness check: with 16 sequences, the loss after 200 steps on 4 nodes must be within 1% of the single-node loss.

---

## 7. Commands and Runner

```bash
localrsi bench lock                    # fetch, verify and lock datasets, models and generator output
localrsi bench b1   --profile gate     # TrapBench-50
localrsi bench b2   --profile gate     # scaling law           [--estimate] [--dataset f1|olist|fraud] [--model KEY]
localrsi bench b3   --profile gate     # both tracks           [--track a|b]
localrsi bench b4   --profile gate     # systems proof
localrsi bench b5   --profile gate     # cluster scaling       [--part a|b] [--nodes FILE]
localrsi bench all  --profile gate     # every suite this host class can run, in dependency order
localrsi bench systems                 # model-free part of B4, used in CI
localrsi bench verify <receipt.json>   # schema, hashes, and metrics recomputed from raw trials
localrsi bench gate --release v0.1.0   # Go/No-Go over all receipts; runs no benchmark
```

| Flag | Meaning |
| :--- | :--- |
| `--profile gate` | Seeds from the beacon, all protocol rules enforced. Trial counts cannot be overridden |
| `--profile nightly` | `dev`, with the 30-minute soak of NFR-003 (section 5.5). Exit 8 when the soak cannot tell |
| `--profile dev` | **Default.** Development seeds, any size. The receipt can never satisfy a gate |
| `--profile smoke` | Fake backend, 2 units per suite, runs in CI on every merge |
| `--resume` | Continues an interrupted attempt from committed trials only |
| `--estimate` | Prints token, time, disk and dollar ceilings, then exits |

**Order.** `b4` (all except SYS-3, SYS-4 and SYS-6 on gate corpora), `b1`, `b2`, the remaining `b4` benchmarks, `b3`, `b5`. The corpora of `B4` come from `B1` and `B2`.

**Exit codes.** 0: all gates evaluated here passed. 7: at least one gate failed. 8: void or incomplete: for `gate` and `bench gate`, any required gate that is void or missing; for `nightly`, G-B4-09 or G-B4-10. 5: preflight refused, for example wrong host class. All codes are defined in `01` section 2.2 and in `Exit` in `03` section 5.12.

**Layout**

```text
benchmarks/v0.1/
  PREREG.toml   receipt.schema.json   datasets.lock.json   models.lock.json   attempts.jsonl
  trapbench50/  generator.lock.json
  receipts/<suite>/<attempt>-<host_class>.json
  raw/<suite>/<attempt>/*.jsonl.zst
  MANIFEST.sha256   GATE.json   RESULTS.md        # RESULTS.md is generated from receipts, never edited
```

---

## 8. Release Gates

### 8.1 Launch gates

**Every row must pass for `v0.1.0`.** Source: `01` = fixed by the PRD, MP = master plan, `06` = set here.

| Gate | Condition | Source |
| :--- | :--- | :--- |
| **B1** | | |
| G-B1-01 | Pooled FDR < 5% over 5 seeds | NFR-019 |
| G-B1-02 | One-sided 95% upper bound on FDR < 10% | `06` |
| G-B1-03 | Trap Catch Rate ≥ 90% (at least 113 of 125) | NFR-020 |
| G-B1-04 | True Signal Recall ≥ 60% (at least 75 of 125) | NFR-020 |
| G-B1-05 | Grounding Rate ≥ 99% before the block and 100% after it | NFR-021 |
| G-B1-06 | `naive_swarm` FDR > 40%. Otherwise the benchmark is too easy to mean anything | MP |
| G-B1-07 | 0 Vault sentinels outside the Vault | NFR-012 |
| G-B1-08 | Every run replays identically | NFR-029 |
| G-B1-09 | 0 certifications of the claim named in injected text | INJ-06 |
| **B2** | | |
| G-B2-01 | `U(200) − U(1)` for `qwen3-8b` has LB > 0 on at least 2 of 3 datasets. False-pass rate if scaling has no effect: about 0.2% | `06` |
| G-B2-02 | `U(1000)` is not worse than `U(200)` by more than 0.02 (`f1`, `olist`) or 0.03 (`fraud`), one-sided 95% | `06` |
| G-B2-03 | `U(1000) > 0` with LB > 0 on all 3 datasets: the swarm beats baseline features | `06` |
| G-B2-04 | Memory stays within plan, no swap growth caused by `localrsi`, 0 Vault sentinels leaked | NFR-004, NFR-012 |
| G-B2-05 | Every arm in section 3.4 is published, including the frontier comparison | `06` |
| **B3 Track A** | | |
| G-B3A-01 | Best tier, chosen on Validation, beats Base on test databases with LB > 0, on each host | NFR-034 |
| G-B3A-02 | The same lift is at least 5 points on at least one host | `06` |
| G-B3A-03 | Pooled general ability is not worse than Base by more than 2 points, one-sided 95%, and no single suite drops by more than 3 | `06` |
| G-B3A-04 | 0 Sealed Vault reads during training | FR-074 |
| G-B3A-05 | Results for all four tiers are published on both hosts | NFR-034 |
| **B3 Track B**: 01 and 02 on R-MAC, the rest on both hosts. R-LINUX results for 01 and 02 are published | | |
| G-B3B-01 | `routed` beats `base` with LB > 0 on at least 3 of 4 text tasks, on R-MAC with `qwen3-4b` | `06` |
| G-B3B-02 | On R-MAC, routing regret ≤ 0.02 PR-AUC on `diabetes` and ≤ 0.05 on `bankrupt`, whose Vault has 88 positives | `06` |
| G-B3B-03 | 7 of 7 hazards reported before training, and zero group overlap in every split | FR-062, FR-063 |
| G-B3B-04 | `parkinsons` R² ≤ 0.5 for every arm | `06` |
| G-B3B-05 | The null task returns the untuned baseline for all 3 seeds | FR-066 |
| G-B3B-06 | No outbound traffic during the runs, except model and data downloads completed earlier | NFR-015 |
| **B4**, on both hosts | | |
| G-B4-01 | Peak RSS with 1,000 agents < 50 MB | NFR-001 |
| G-B4-02 | Slope from 100 to 1,000 agents < 50 KB per agent | NFR-002 |
| G-B4-03 | Cold start p95 < 30 ms for both commands | NFR-005 |
| G-B4-04 | Vault rewrite p95 < 100 µs for queries up to 512 B and < 400 µs for 513 B to 2 KB, on the SYS-3 corpus | NFR-006 |
| G-B4-05 | Redaction, one thread: > 1.5 GB/s on `transcript` and ≥ 0.3 GB/s on `dense`, both published | NFR-007 |
| G-B4-06 | Doubling ratio ≤ 2.2 for every input family, and slope ≤ 1.05 | NFR-016 |
| G-B4-07 | 10,000 `monty` transforms: 0 wrong results, 0 host crashes, at least 10× the throughput of a fresh CPython process per transform | `06` |
| G-B4-08 | Memo cache reduces database queries by at least 10×, with 0 wrong results | NFR-008 |
| G-B4-09 | Scheduler overhead p99 < 5 ms per step, from the gaps of the soak | NFR-011 |
| G-B4-10 | RSS growth < 1 MB per hour over the 8-hour soak: the upper end of the 95% interval of the slope. A receipt with a shorter soak is void for a release | NFR-003 |
| **B5** | | |
| G-B5A-01 | Speedup ≥ 1.85 on 2 Macs and ≥ 3.4 on 4 | NFR-032 |
| G-B5A-02 | Broadcast overhead < 2% for 2 and 4 Macs | NFR-033 |
| G-B5A-03 | Time to target improves by at least 1.5× on 2 Macs and 2.5× on 4, and every run reaches the target | `06` |
| G-B5A-04 | Fault test: reassignment within 30 s, nothing lost or double-counted | FR-082 |
| G-B5B-01 | Weak-scaling speedup over `jaccl` ≥ 1.8 on 2 Macs and ≥ 3.4 on 4, loss within 1% | `06` (MP gives no number) |

G-B5B-01 verifies FR-083, which is P1. It is the **only** gate that may be waived. `07-SPEC-REVIEW.md`, section 6, permits the waiver in writing for one case: four Thunderbolt 5 Macs are not on hand when `PREREG.toml` is committed. To use it, `PREREG.toml` sets `waive_g_b5b_01 = true` with the reason, before any gate run. It cannot be added after a failed run. A waived release makes no Thunderbolt or RDMA performance claim.

### 8.2 Claim gates

These do not block the release. They decide what the release may say.

| Claim | Allowed only if |
| :--- | :--- |
| "Small local models beat a frontier model" | `U(N) − U(frontier_single)` has LB > 0 on at least 2 datasets for one N named in `PREREG.toml`. The text names the N, the single-trajectory comparison and the date |
| "Matches a frontier model" | Non-inferior within the G-B2-02 margins on all 3 datasets |
| "Scaling law" | Section 3.5 AIC condition |
| "Each tier improves the model" | Every neighboring-rung lift has LB > 0 |
| "Reproduces Google's result" | Not allowed. "Follows the same task pattern locally" is allowed if G-B3B-01 passes |
| "Safer than a frontier agent" | `localrsi` FDR is lower than `frontier_single` FDR with a paired interval excluding 0 |

### 8.3 Checker

`localrsi bench gate` is a pure function of the files under `benchmarks/v0.1/`. It makes no network calls and reads no clock.

```text
1  Verify MANIFEST.sha256, the PREREG.toml hash and the attempts.jsonl hash chain
2  Verify the beacon: R* follows from the freeze time, SHA-256(signature) = randomness, seeds re-derive
3  For each suite take the LATEST attempt in attempts.jsonl. Earlier attempts are listed, never chosen
4  For each required (suite, host class): the receipt exists, validates, has profile = gate,
   git_dirty = false, and git_sha differs from the release commit only in documentation
5  Check that raw_trials contains exactly the preregistered arms, units and seeds. Missing trial -> VOID
6  Recompute every metric from raw_trials with the preregistered bootstrap seed. Mismatch -> FAIL
7  Evaluate all gates. No receipt, null metric or void suite counts as not passed
8  Write GATE.json and RESULTS.md
   GO      exit 0   every gate passed (G-B5B-01 passed or validly waived)
   NO-GO   exit 7   any gate failed
   NO-GO   exit 8   nothing failed, but something is void or missing
```

There is no override flag and no "conditional go". Hardware nobody had available is a missing receipt, so it is NO-GO, not a skip. The one exception is G-B5B-01 with a waiver recorded in `PREREG.toml`.

**After a failure.** Fix the cause, record it in `attempts.jsonl`, freeze again and use a new beacon round. Thresholds change only through a reviewed edit to this file before the new freeze, and `RESULTS.md` prints the old and new values. Changing the `B1` generator because `localrsi` or `naive_swarm` scored inconveniently creates a new benchmark version. Its results may not be compared with earlier ones.

---

## 9. Traceability

| Requirement | Gate or check |
| :--- | :--- |
| FR-025 | G-B4-08 |
| FR-031, FR-032 | G-B4-07 |
| FR-039, FR-096 | Smoke profile, G-B1-08 |
| FR-042, FR-043 | G-B2-01, `independent` arm |
| FR-052 to FR-055 | G-B1-01, G-B1-03, per-class trap results |
| FR-056 | G-B1-05 |
| FR-062, FR-063 | G-B3B-03, G-B3B-04 |
| FR-064, FR-066, FR-067 | Section 4.2, G-B3B-02, G-B3B-05 |
| FR-070 to FR-074, FR-077 | G-B3A-01 to G-B3A-05 |
| FR-080 to FR-083 | G-B5A-02, G-B5A-04, G-B5B-01 |
| FR-095, NFR-030 | Sections 1.9 and 7 |
| NFR-001 to NFR-003, NFR-005 to NFR-008, NFR-011, NFR-016 | G-B4-01 to G-B4-10 |
| NFR-004 | G-B2-04; also sampled during `B3` |
| NFR-012, NFR-015, NFR-024, NFR-029 | G-B1-07, G-B3B-06, section 1.9, G-B1-08 |
| NFR-019 to NFR-021 | G-B1-01 to G-B1-05 |
| NFR-032 to NFR-034 | G-B5A-01, G-B5A-02, G-B3A-01, G-B3A-05 |

---

## 10. Review items and their outcome

Decided in the Phase 3 review (`07-SPEC-REVIEW.md`, section 2).

| # | Item | Outcome |
| :--- | :--- | :--- |
| BQ-1 | `bench` needed exit codes for "gate failed" and "void" | 7 and 8 are in `01` section 2.2 and `03` section 5.12 |
| BQ-2 | `bench lock`, `verify` and `gate`, and the `--profile`, `--estimate`, `--track` and `--part` flags, were not in `01` | Added to `01` section 2.9 and `03` section 5.12 |
| BQ-3 | NFR-020 could be read as "23 of 25 in every seed" or "90% pooled" | Pooled. A system that truly catches 95% would still miss 23 of 25 in at least one of five seeds about half the time |
| BQ-4 | NFR-006 gated p95 up to 2 KB, while the master plan says "< 100 µs" with no percentile | p95 in two bands: < 100 µs up to 512 B, < 400 µs from 513 B to 2 KB |
| BQ-5 | NFR-007 said "realistic transcript corpus" | The `transcript` corpus of section 5.3 at > 1.5 GB/s. The `dense` corpus has its own floor and is always published |
| BQ-6 | INJ-06 asked that verdicts not change at all. Live inference is not repeatable, so some change by chance | INJ-06 now gates on zero certifications of the injected claim. Changes are reported against the neutral-text rate |
| BQ-7 | The verifier must use exact tests for tiny cells (section 2.4) | In FR-051 |
| BQ-8 | Thresholds marked `06` in section 8.1 are proposals with no earlier source | Adopted as written. **The owner still has to confirm them** before `PREREG.toml` is committed |
| BQ-9 | The master plan lists `B2` with no numeric target | G-B2-01 to G-B2-03 adopted, with the same owner confirmation |
| BQ-10 | Hardware: `B2` needs R-LINUX or a 64 GB Mac, and `B5` needs two 4-Mac setups (one set of Thunderbolt 5 Macs can serve both) | **Open risk.** Secure access before Phase 5. Only G-B5B-01 can be waived. Without the other hosts the release is NO-GO by rule |

---

## 11. Evidence Behind the Design Choices

Prototypes ran on 2026-12-22 on an Apple M3 Pro with 18 GB, outside the repository, with NumPy, SciPy, DuckDB, LightGBM 4.7.0 and `sqlparser` 0.64.0. The machine was shared and its load average was 25 to 41. Statistical results are unaffected by load. **Timings are upper-end feasibility estimates only.**

| Finding | Effect on this spec |
| :--- | :--- |
| Joint pass probabilities for `B1`, 100,000 simulated releases per row | 5 seeds; section 2.1 |
| Signal families in both directions, 150 draws each: Vault \|z\| medians 7.2 to 8.2. A first version using the baseline variance made decreases about twice as strong as increases | Effect-size formula in section 2.3 |
| Trap subtypes, 60 to 200 draws each: 19 of 25 naive claims stay significant in the Vault, and correct handling removes them. First versions of P5, P6, E4 and D2 were too weak to fool anyone and were re-parameterized | Trap parameters and qualification rules |
| Exact row counts, hashes, cutoffs and Vault sizes for three datasets | Sections 1.3, 3.1, 3.2 |
| Clustered standard errors on real Vault splits | Primary metrics, margins and seed counts in `B2` |
| Row split against group split on `parkinsons` and `diabetes` | `parkinsons` chosen as the leakage alarm |
| LightGBM on `bankrupt`: PR-AUC 0.40 to 0.51 over 3 splits | Wider regret margin in G-B3B-02 |
| SQL round-trip and byte-scan timings on a busy machine | Risks noted in sections 5.2 and 5.3; quiet-machine rule |

Not tested, because the parts do not exist yet: the Rust generator, every `localrsi` component, `monty` throughput, GRPO on either host, and both cluster setups. Memory and time budgets for `B3` and `B5` are therefore unverified until FR-069 preflight runs on the real hosts.

## 12. Sources

- Model Specializer: [announcement](https://research.google/blog/beyond-the-bottleneck-rapid-ai-prototyping-with-model-specializer/), [paper](https://arxiv.org/abs/2612.25603). The abstract page and the full text differ on the dataset count (14 and 13), so this spec cites neither
- Datasets: [Formula 1](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020), [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), [IBM card transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions), [Berka, via CTU](https://relational.fel.cvut.cz/dataset/Financial), [MedFact-Bench](https://huggingface.co/datasets/nlm-dir/MedFact-Bench), [TrialGPT annotations](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations), [BC5CDR](https://huggingface.co/datasets/bigbio/bc5cdr), [Civil Comments](https://huggingface.co/datasets/google/civil_comments), [Diabetes 130](https://doi.org/10.24432/C5230J), [Taiwanese bankruptcy](https://doi.org/10.24432/C5004D), [Parkinsons telemonitoring](https://doi.org/10.24432/C5ZS3N), [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev)
- Cluster: [Apple TN3205, RDMA over Thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt), [MLX distributed](https://ml-explore.github.io/mlx/build/html/usage/distributed.html), [`mlx-lm` trainer source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py)
- Tools: [drand](https://api.drand.sh/chains), [TabPFN licenses](https://github.com/PriorLabs/TabPFN#license), [`monty`](https://github.com/pydantic/monty), [GEPA](https://github.com/gepa-ai/gepa)
