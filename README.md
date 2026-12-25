# localrsi

**Single-binary Rust 2024 engine for local recursive self-improvement (RSI) and verifiable 1,000-agent research swarms.**

`localrsi` runs 1–1,000 autonomous research trajectories (default 200) against your datasets on hardware you own — or across local and cloud LLM routes under a hard dollar cap — returning *only* findings that survive a read-only AST-enforced **Sealed Holdout Vault**, a five-battery deterministic **Skeptic falsification suite**, and a zero-LLM **Vault Gate** with cumulative multiple-testing control. Certified findings compile into deterministic `.localrsi.yaml` monitoring programs that run with **zero LLM tokens**, while verified trajectories feed local specialization and RLVR training (`GEPA`, `RFT`, `Dr.GRPO`, and self-play; DPO is also implemented in the training library/workers).

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024%20%7C%201.97%2B-orange.svg)](Cargo.toml)
[![Unsafe](https://img.shields.io/badge/unsafe__code-forbid-brightgreen.svg)](Cargo.toml)

---

## Why localrsi exists

Running an LLM swarm against a relational database produces plausible-looking findings that fail for **two distinct reasons**:

1. **Chance (multiple testing and adaptive overfitting):** Testing 1,000 null hypotheses at naive `p < 0.05` yields ~50 expected false positives (and scales linearly with search volume), while letting agents inspect holdout results invalidates statistical calibration.
2. **Systematic bias (replicates on holdout):** ETL outages, Simpson's Paradox confounders, target leakage, fragility, and naive-baseline illusions reproduce cleanly on untouched holdout data.

`localrsi` enforces both defenses structurally in compiled Rust:

- **Sealed Holdout Vault + Cumulative `M`:** Agents only query the Discovery partition (targeting a 60/40 split with a default 55–65% Discovery acceptance range, physically split for local Parquet/CSV/DuckDB or `--snapshot`, and `OFFSET 0` fenced for live PostgreSQL; static tables may appear on both sides and malformed rows are quarantined). A zero-LLM Vault Gate opens the Sealed Vault once by consuming a single-use `VaultTicket` (while `Box<dyn SealedVault>` is non-cloneable at compile time), applying two-stage Benjamini–Hochberg FDR by default with `alpha / 2^k` repeat-look decay and persistent population-bound `M` in `vault-ledger.db`.
- **Five Deterministic Skeptic Falsifiers:** Candidates must survive five deterministic falsifier batteries — **ETL outage** (including denominator drift and unit breaks), **Simpson's paradox**, **leakage**, **naive baseline**, and **fragility** — plus independent Skeptic agents stripped of Scout prose.
- **Zero-Token Compiled Programs:** `localrsi compile` freezes a certified finding into a typed `.localrsi.yaml` DAG (SQL + optional supervised `monty` transform + the finding's statistical test) that `localrsi watch` executes with zero LLM tokens. *(In v0.1, `watch --once` or live PostgreSQL sources reflect updated data; scheduled `watch --cron` reuses its initial staged file snapshot, and predictive forecast enrollment for self-scoring ledgers lands in v0.2 per [`12-V02-MASTER-SPEC.md`](docs/sdlc/12-V02-MASTER-SPEC.md) §1.1.)*
- **Local-First, Cloud-Optional:** Default `--allow-egress none` keeps traffic on loopback, your data source, and paired LAN nodes. Opt into `--allow-egress transcripts` to route redacted prompts to OpenRouter, Sarvam, OpenAI, Together, Fireworks, or a custom HTTPS OpenAI-compatible endpoint (subject to address, capability, and pricing checks) with role-based `--hybrid-frontier` routing and per-attempt durable `--max-dollars` enforcement for `discover`.

---

## Measured v0.1.0 Numbers

All measurements below were collected on `aarch64-apple-darwin` (Apple M3 Pro, 18 GiB RAM, macOS, declared minimum Rust `1.97`, stripped release binary `target/release/localrsi`). Receipt integrity is checked via `localrsi bench verify`.

### Systems & Real-Swarm Efficiency (`B4` Nightly Profile — 45-Min Simulated-Model Soak)

Measured at audited commit `c4c778a` (45-minute nightly profile: 900 s warm-up + 1,800 s window, real coordinator + simulated model, independently recomputed from raw trials in [`docs/sdlc/11f-ASTRA-VERIFY-P5C2B.md`](docs/sdlc/11f-ASTRA-VERIFY-P5C2B.md) Round 4; subsequent commits through `d1ae3f9` touched only H-2 population matching and the ARC-20 `keep_body` clamp).

| Gate | Requirement | Measured (`c4c778a`, binary at `d1ae3f9`) | Status |
| :--- | :--- | :--- | :--- |
| **Binary size** (`NFR-035`) | `<= 40.0 MB` CI cap (35 MB spec target), `0` host paths | **39.48 MB** (`39,475,136 B` / `37.65 MiB`), `0` `/Users/` strings | **PASS** |
| **`G-B4-01`** (`SYS-1`) | Peak RSS `< 50 MB` @ 1,000 agents (scaffold workload) | **27.66 MB** *(real-swarm SYS-8 peak RSS: **87.39 MB**, peak governed: **37.68 MB**)* | **PASS** |
| **`G-B4-02`** (`SYS-1`) | Memory slope `< 50 KB/agent` | **0.73 KB/agent** | **PASS** |
| **`G-B4-03`** (`SYS-2`) | Cold start p95 `< 30 ms` | **5.51 ms** (`--version`) / **5.29 ms** (`discover --help`) | **PASS** |
| **`G-B4-04`** (`SYS-3`) | AST Vault SQL rewrite p95 `< 100 / 400 us` | **38.9 us** (`<=512 B`) / **170.7 us** (`513 B–2 KB`) | **PASS** |
| **`G-B4-05`** (`SYS-4`) | Streaming redaction `> 1.5 / >= 0.3 GB/s` | **2.44 GB/s** transcript / **0.45 GB/s** dense | **PASS** |
| **`G-B4-06`** (`SYS-4`) | Linear `O(N)` scaling (`<= 2.2` ratio, `<= 1.05` slope) | **2.103** worst doubling ratio / **1.018** log-log slope | **PASS** |
| **`G-B4-07`** (`SYS-5`) | Supervised `monty` `>= 10x` vs fresh CPython | **179.5x** (`36,740` transforms/s; nightly: 2,000 transforms vs 40 Python launches, `0` wrong, `0` crashes) | **PASS** |
| **`G-B4-08`** (`SYS-6`) | SQL memo query reduction `>= 10x` on `B2` workload | **43.96x** fewer queries on synthetic Zipf traffic (4,000 submissions -> 91 executions) | **VOID (synthetic)** |
| **`G-B4-09`** (`SYS-7`) | Real-swarm scheduling overhead p99 `< 5 ms` | **4.44 ms** p99 (`0.79 ms` p50) over **37,687 steps**, `99.7%` load, `0 s` Emergency | **PASS** |
| **`G-B4-10`** (`SYS-8`) | Soak RSS slope `< 1.0 MB/h` (95% CI upper bound) | **0.277 MB/h** (`95% CI [0.182, 0.372]`, `360/360` slots, `87.39 MB` peak RSS, `37.68 MB` peak governed) | **PASS (nightly)** |

### Verification & Test Coverage

- **Rust workspace (193.3k physical lines across 428 files, 13 crates, `unsafe_code = "forbid"`, 0 cycles):** **1,579 passed, 0 failed, 0 ignored** (full workspace run + `clippy -D warnings` independently verified at `c4c778a` in `11f` Round 4), plus **138 focused debug/release tests** independently verified on the final two commits (`c25e124`, `11f` Round 6).
- **Python sidecars (19.7k lines across 71 files under `workers/`):** **174 passed, 7 skipped** (optional `numpy`/`mlx`/`torch` not installed in the base venv) in `workers/pretrain-runner` (independently verified in `11f` Round 4), plus unit suites in `workers/rlvr-mlx`, `workers/rlvr-cuda`, and `workers/ml-zoo`.
- **TrapBench-50 offline verifier fixture (`localrsi bench b1 --profile dev` on `d1ae3f9`, `scripted_verifier_fixture`, `findings_claimable: false`, verified via `bench verify`):**
  - `0.0%` pooled FDR (`0/20` false discoveries, 95% upper bound `13.91%`, vs `55.4%` naive baseline `31/56`)
  - `80.0%` signal recall (`20/25`)
  - `80.0%` active trap rejection (`20/25`: `100%` ETL `6/6`, `100%` Leakage `5/5`, `100%` Simpson `6/6`, `66.7%` Denominator, `20.0%` Noise; the 5 non-rejected traps remained `candidate` and were never certified)
  - **`G-B1-05` PASS:** `100.0%` numeric grounding (`340/340`)
  - **`G-B1-08` PASS:** `100.0%` identical structured replay outcomes with zero model calls (`50/50`)
  - All other 7 `B1` gates (`G-B1-01..04`, `G-B1-06`, `G-B1-07`, `G-B1-09`) remain `void` — this offline fixture never satisfies a release gate.

### Honest v0.1 Scope Boundaries & Pending Release Gates

`localrsi bench gate --release <version>` enforces strict empirical honesty — non-`gate` profiles and unimplemented or hardware-gated suites never pass certification:

- **Implementation-blocked benchmarks (v0.2):** `bench b2`, `bench b3` (all 4 RLVR tiers + specialization track), and `bench b5` (4-Mac LAN & TB5 RDMA cluster scaling; `G-B5B-01` waivable only via advance preregistration) currently return `BenchVoid` in the CLI, and live-model `bench b1` scoring (`G-B1-07`/`G-B1-09` + production gate entropy) is not yet complete.
- **Hardware / duration-gated `B4` release receipts:** Full 8-hour `bench systems --profile gate` soak (`NFR-003`) and Linux x86_64 (`R-LINUX`) release receipts are pending dedicated hardware runs.
- **Specialization promotion gate (`v0.2.0`):** `localrsi specialize` and `--template classical-ml` execute the 7-hazard leakage audit and baseline-retention paths, while positive candidate promotion calls `Gate::compare`, which returns `NotImplemented` until the unified Gate FSM lands in v0.2 ([`12-V02-MASTER-SPEC.md`](docs/sdlc/12-V02-MASTER-SPEC.md) §1.1).
- **Contract-only templates (planned v0.2):** `lora-research` and `rl-env` are schema-validated declarative contracts refused at runtime in v0.1.

---

## Quick Start

### Prerequisites

- **Rust 1.97+** (Edition 2024)
- Optional local LLM server (`llama-server`, `mlx_lm.server`, `vllm`, `sglang`, or Ollama) **or** a cloud API key (`OPENROUTER_API_KEY`, `SARVAM_API_KEY`, `OPENAI_API_KEY`, `TOGETHER_API_KEY`, `FIREWORKS_API_KEY`)
- Optional runtime helpers when using specific features: `python3` (for `bench systems` CPython comparison and `templates/validate.py`), `duckdb` CLI (for DuckDB inputs), and `uv` + Python `>=3.11,<3.14` (for `workers/ml-zoo`, `workers/rlvr-mlx`, `workers/rlvr-cuda`, and `workers/pretrain-runner`)

### Build

```bash
cargo build --release -p localrsi-cli --locked
export PATH="$PWD/target/release:$PATH"
localrsi --version
```

### 10-Command CLI Walkthrough

```bash
# 1. Introspect hardware, Metal/CUDA ceilings, and available local backends
localrsi probe --bench --json

# 2. Local discovery behind a physical Sealed Vault (default --allow-egress none)
localrsi discover ./warehouse/ --trajectories 200 --seed 42 --min-isolation physical
# Remote PostgreSQL requires verified TLS (add --allow-private-net for private LAN hosts)
localrsi discover postgres://analyst@db.example.com/sales --snapshot --trajectories 500 --seed 7

# 3. Cloud or hybrid-frontier discovery with explicit egress consent & durable spend cap
export OPENROUTER_API_KEY="sk-or-..."
localrsi discover ./warehouse/ \
  --allow-egress transcripts \
  --provider openrouter \
  --model deepseek/deepseek-v4-flash \
  --hybrid-frontier anthropic/claude-sonnet-5.6 \
  --max-dollars 5.00

# 4. Deterministic zero-LLM replay or crash-safe resume
# (Cloud resume requires the original --allow-egress; Postgres replay/resume reads LOCALRSI_DSN)
localrsi discover --replay <run_id>
localrsi discover --resume <run_id>

# 5. Freeze a certified finding into a zero-token program and run monitoring checks
localrsi compile <run_id> --finding F-0001 -o churn.localrsi.yaml
localrsi watch churn.localrsi.yaml --once
localrsi watch churn.localrsi.yaml --cron "0 6 * * *"
localrsi watch churn.localrsi.yaml --ledger

# 6. Audited local Model Specializer (7 leakage guards; positive promotion gated on v0.2 Gate::compare)
localrsi specialize visits.csv --target readmitted --group patient_id --time admit_ts --audit-only
localrsi specialize visits.csv --target readmitted --group patient_id --time admit_ts --route auto

# 7. Improve your local model from verified runs (3-way Discovery / InnerHoldout / SealedVault split)
# (Tier 2 requires a compatible certified adapter or --from-base, local weights & backend; --cluster lan requires paired nodes)
localrsi train --from-runs <run_id> --tier auto
localrsi train --from-runs <run_id> --tier 2 --from-base --cluster lan
localrsi train --rollback

# 8. Multi-machine pairing (default coordinator 7979, pairing port 7980), stored-run TUI, HTTP API & benchmarks
localrsi cluster init
localrsi cluster join 192.168.1.20:7980 --code <one-time-code>
localrsi tui <completed_or_paused_run_id>   # Live TUI attaches automatically during `localrsi discover`
localrsi serve --bind 127.0.0.1:7878
localrsi bench systems --profile dev
localrsi bench b1 --profile dev
localrsi bench verify <receipt.json>
```

---

## Research Templates (`templates/`)

`localrsi` defines a four-slot declarative `ResearchTemplate` contract validated by `python3 templates/validate.py` against [`templates/template.schema.json`](templates/template.schema.json):

| Template | v0.1 Status | Sidecar / Executor | Command Example |
| :--- | :--- | :--- | :--- |
| **`db-discovery`** | Executable | Core Rust (`sql_monty` + `__sandbox-worker`) | `localrsi discover ./warehouse/ --trajectories 200` |
| **`classical-ml`** | Executable *(audit/baseline paths; promotion awaits v0.2 `Gate::compare`)* | `workers/ml-zoo` (LightGBM + TabPFN v2) | `localrsi discover ./tabular.parquet --template classical-ml --target churned` |
| **`pretrain-research`** | Executable | `workers/pretrain-runner` (v2 `cluster_sign_flip.v1`) | `localrsi discover ./corpus/ --template pretrain-research --trajectories 100` |
| **`lora-research`** | Declarative contract *(planned v0.2)* | `workers/rlvr-mlx`, `workers/rlvr-cuda` | Refused at runtime in v0.1 |
| **`rl-env`** | Declarative contract *(planned v0.2)* | Planned `workers/rl-env` | Refused at runtime in v0.1 |

---

## Architecture: 4-Layer Acyclic 13-Crate Workspace

Workspace invariants (`13 crates, 28 internal edges, 0 cycles, 8 forbidden paths`) are enforced automatically by [`scripts/check_workspace_invariants.py`](scripts/check_workspace_invariants.py). Epistemic isolation is guaranteed at compile time: `verifier`, `specialize`, `inference`, and `cluster` cannot import `SealedVault`, and `swarm` cannot bypass trait boundaries to reach `inference`.

| Layer | Crates | Responsibility |
| :---: | :--- | :--- |
| **3** | `localrsi-cli` | Composition root wiring all 12 crates into 10 commands, bearer-auth `serve`, `TrapBench-50`, and `bench` verifiers |
| **2** | `localrsi-swarm`, `localrsi-data-fabric`, `localrsi-inference` | 1,000-agent deterministic control plane + SQLite WAL durability (with PostgreSQL DDL parity migrations); DataFusion physical splits + population-bound lineage + anti-SSRF PostgreSQL data source; 7-provider SSE router + role-based hybrid routing (bandit available in library) + durable per-attempt discovery billing + 1 s `ARC-20` `PromptGuard` |
| **1** | `localrsi-sql-vault`, `localrsi-verifier`, `localrsi-redact`, `localrsi-sandbox`, `localrsi-specialize`, `localrsi-cluster`, `localrsi-probe`, `localrsi-tui` | `sqlparser` AST allowlist & role provenance; log-space stats (`1e-300`), 5 joined-table falsifiers, HiGHS MILP, grounding; `O(N)` streaming redaction (`S01..S72`); supervised `monty` worker pool; 7-guard local Specializer & RLVR orchestration; mTLS+bearer LAN gRPC & JACCL planner; HW probe; `ratatui` Observatory (60 fps target) |
| **0** | `localrsi-types` | Frozen wire schemas, traits, error taxonomy, and `PromptGuard` (zero workspace dependencies) |

---

## Running Tests & Invariant Checks

```bash
# Workspace formatting, lints, crate-graph invariants, and template schema validation
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --offline --locked -- -D warnings
python3 scripts/check_workspace_invariants.py
python3 templates/validate.py

# Full Rust test suite (all 13 crates + integration + E2E)
cargo test --workspace --locked

# Python worker test suites (inside each worker's venv)
(cd workers/pretrain-runner && pytest -q)
(cd workers/ml-zoo && pytest -q)
(cd workers/rlvr-mlx && pytest -q)
(cd workers/rlvr-cuda && pytest -q)
```

---

## Specifications, Audit Trail & v0.2 / v0.3 Roadmap

Core specifications, cross-reviews, and scoped adversarial audits live under [`docs/sdlc/`](docs/sdlc/):

- **v0.1.0 Specifications:**
  - [`01-PRD-FR-NFR.md`](docs/sdlc/01-PRD-FR-NFR.md) — Product requirements, egress model, HW x tier matrix (`FR-001..096`, `NFR-001..040`)
  - [`02-ARCHITECTURE.md`](docs/sdlc/02-ARCHITECTURE.md) — 4-layer crate DAG, memory/concurrency model, cluster modes, `.localrsi.yaml`
  - [`03-CRATE-CONTRACTS.md`](docs/sdlc/03-CRATE-CONTRACTS.md) — Frozen Rust trait contracts, wire schemas, SQL migrations
  - [`04-SECURITY-VAULT-SPEC.md`](docs/sdlc/04-SECURITY-VAULT-SPEC.md) — Threat model, SQL AST allowlist, Sealed Vault, `O(N)` redaction, `monty` sandbox
  - [`05-VERIFICATION-RLVR-SPEC.md`](docs/sdlc/05-VERIFICATION-RLVR-SPEC.md) — Log-space statistics, two-stage BH-FDR, 5 falsifiers, Specializer, conformal calibration, RLVR tiers
  - [`06-BENCHMARK-SPEC.md`](docs/sdlc/06-BENCHMARK-SPEC.md) — Reproducible protocols and 40 launch gates (`B1`–`B5`)
  - [`07-SPEC-REVIEW.md`](docs/sdlc/07-SPEC-REVIEW.md) — Cross-spec reconciliation & Phase 3B scaffold gate
  - [`08-SWARM-CONTROL-PLANE-SPEC.md`](docs/sdlc/08-SWARM-CONTROL-PLANE-SPEC.md) — 1,000-agent arena (512 bytes per agent slot), barrierless epochs, Warm-KV + DRR scheduler, 12-invariant DST
  - [`09-RESEARCH-TEMPLATES-AND-KERNEL.md`](docs/sdlc/09-RESEARCH-TEMPLATES-AND-KERNEL.md) — Four-slot `ResearchTemplate` registry & kernel extraction ADR
- **Independent Pre-Release Audits & Adversarial Verification:**
  - [`11-V01-INDEPENDENT-AUDIT.md`](docs/sdlc/11-V01-INDEPENDENT-AUDIT.md), [`11b-V01-AUDIT-PART2.md`](docs/sdlc/11b-V01-AUDIT-PART2.md), [`11c-V01-AUDIT-PRETRAIN-AND-TEMPLATES.md`](docs/sdlc/11c-V01-AUDIT-PRETRAIN-AND-TEMPLATES.md)
  - [`11d-ASTRA-VERIFY-P5A-P5C1.md`](docs/sdlc/11d-ASTRA-VERIFY-P5A-P5C1.md), [`11e-ASTRA-VERIFY-P5C2A.md`](docs/sdlc/11e-ASTRA-VERIFY-P5C2A.md), [`11f-ASTRA-VERIFY-P5C2B.md`](docs/sdlc/11f-ASTRA-VERIFY-P5C2B.md)
- **Approved v0.2 & v0.3 Roadmap (Co-Designed with Codex `gpt-6.3-astra`):**
  - [`12-V02-MASTER-SPEC.md`](docs/sdlc/12-V02-MASTER-SPEC.md) — Unified Gate/ledger FSM (`Gate::compare`), outcome-dominant comparator, forecast enrollment & delayed calibration/CUSUM, zero-trust offline-verifiable `report.html`, online Batched `e-LOND`, advisory `SkillLedger`, bounded L2 `localrsi-causal`, plus Fleet Oversight (`RuleProvenance`, planned zero-LLM `localrsi audit-run`, planned Commander MCP `localrsi serve --mcp`)
  - [`13-V03-KERNEL-20K-MASTER-SPEC.md`](docs/sdlc/13-V03-KERNEL-20K-MASTER-SPEC.md) — Domain-neutral `localrsi-kernel` (`SearchPolicy` vs `FleetPolicy`), 20,480-slot / 32-squad / 256-lane distributed profile (`10.0 MiB` arena), Byzantine-hardened public declarative-recipe pilot, and type-level `HumanDisplayOnly(String)` Anti-Claudish wire invariants

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
