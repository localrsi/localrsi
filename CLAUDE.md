# CLAUDE.md — `localrsi` Engineering Contract

`localrsi` is a single-binary Rust engine for **local recursive self-improvement (RSI)** and **verifiable data science discovery swarms**. It runs 100–1,000+ small open-weights model trajectories against live databases behind an AST-enforced Sealed Holdout Vault, verifies findings deterministically, compiles winning discoveries into zero-token programs, and locally trains workload-specialist LoRAs (`GEPA -> RFT -> GRPO -> Investigator-vs-Skeptic Self-Play`) across single Macs, consumer GPUs, and multi-Mac clusters.

## Authoritative Commands
- **Format check:** `cargo fmt --all -- --check`
- **Lint (zero warnings):** `cargo clippy --workspace --all-targets -- -D warnings`
- **Unit & integration tests:** `cargo test --workspace`
- **Single-crate test:** `cargo test -p <crate-name>`
- **Benchmarks:** `cargo bench --workspace`
- **Python sidecar lint/test (when touching `workers/`):** `uv run --directory workers/<name> ruff check . && uv run --directory workers/<name> pytest -q`

## Architecture & Crate Map
```text
crates/
  localrsi-types        # Frozen shared traits, wire schemas, error types (ZERO business logic)
  localrsi-redact       # Linear-time streaming secret/PEM/PII byte scanner (>1.5 GB/s on ordinary/mixed text)
  localrsi-sql-vault    # sqlparser-rs AST read-only allowlist, PII mask, 60/40 Sealed Vault rewriter, blake3 SQL memo cache
  localrsi-data-fabric  # Apache DataFusion (Parquet/CSV/JSONL/S3) + read-only Postgres + Auto-Ontology + Arrow IPC
  localrsi-sandbox      # Supervised `monty` worker processes (RSS/CPU/wall limits, crash respawn) for deterministic feature transforms
  localrsi-verifier     # Exact tests + two-stage FDR, Mix-Rate attribution, HiGHS MILP, numeric grounding, ETL/Simpson falsifiers, RLVR rewarder
  localrsi-probe        # Local hardware probe (Apple Silicon Metal/RAM/TB5 RDMA, CUDA, CPU) -> Tier 0–5 planner
  localrsi-inference    # Unified OpenAI-compat router (mlx-lm/llama.cpp/muse-inference/vLLM/Ollama/API) + optional mistral.rs LoRA swap
  localrsi-swarm        # Durable tokio+SQLite swarm scheduler, Island partitioner, MAP-Elites, Skeptic pool, Vault Gate, zero-token compiler
  localrsi-specialize   # Audited local Model Specializer (`specialize` mode) + Tier 0 GEPA + Tier 1–3 RLVR orchestrator
  localrsi-cluster      # Async LAN gRPC Rollout/Trainer coordinator + 30 MB LoRA broadcaster + TB5 JACCL launcher
  localrsi-tui          # 60fps Ratatui Live Swarm Observatory
  localrsi-cli          # Single binary entrypoint (`probe`, `discover`, `specialize`, `train`, `compile`, `watch`, `cluster`, `tui`, `serve`, `bench`)
workers/                # Optional lazy-spawned Python Arrow-IPC sidecars (rlvr-mlx, rlvr-cuda, ml-zoo)
docs/sdlc/              # Authoritative FR/NFR, Architecture, Crate Contracts, Security/Vault, RLVR, and Benchmark specs; 07 records review decisions
```

Commands, flags and exit codes are defined in `01` section 2 and mirrored in `03` section 5.12. Change both together.

## Non-Negotiable Engineering Invariants
1. **Error handling:** Use `thiserror` in library crates and `anyhow` only in binaries/CLI. Never call `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, or `unimplemented!()` in non-test production code.
2. **Memory & safety:** Add `#![forbid(unsafe_code)]` to every pure-Rust crate. Any crate requiring FFI (`highs`, `sysctl`, `mlx-rs`) isolates `unsafe` into one audited `ffi.rs` module with `// SAFETY:` proofs on every block.
3. **Zero regexes on SQL or secrets:** SQL validation, PII projection masking, and Sealed Holdout Vault rewriting MUST operate strictly on `sqlparser-rs` ASTs. Secret/PEM/DSN/JWT redaction MUST use linear-time byte scanning (`O(N)` worst-case).
4. **Physical Vault isolation:** No Scout or Skeptic agent may ever receive a SQL connection or DataFusion context capable of reading the Sealed 40% Holdout Vault. Only the zero-LLM Vault Gate holds the `SealedVault` handle, and its one use consumes it. Training uses three partitions (`Discovery` / `InnerHoldout` / `SealedVault`): `r_vault` is computed on `InnerHoldout`, never on `SealedVault`. Files and `--snapshot` are isolated physically. Direct live Postgres relies on the AST rewriter with its `OFFSET 0` fence and sanitized errors, so recommend `--snapshot` there. Every report and certificate states the isolation level.
5. **Determinism & receipts:** Every swarm run, benchmark, and training step MUST accept an explicit seed, emit structured JSON receipts with dataset/code hashes, and avoid wall-clock nondeterminism in tests.
6. **Zero circular deps & frozen contracts:** Respect the crate dependency DAG in `docs/sdlc/02-ARCHITECTURE.md`. If your task requires changing a public trait in `localrsi-types`, STOP and propose the exact diff before editing shared contracts.
7. **Lean dependencies:** Do not add crates to workspace `Cargo.toml` without justification in the spec or PR note.

## SDLC & Parallel Worktree Rules
- Always read the relevant specification in `docs/sdlc/` before writing implementation code.
- No Wave 1 feature work before the Phase 3B gate passes: a scaffold linking the real `datafusion`, `highs`, `monty`, `tonic` and `sqlx` that compiles all contracts and measures binary size, cold start and 1,000-agent RSS (`docs/sdlc/07-SPEC-REVIEW.md`, section 7).
- Work strictly inside your assigned git worktree (`.trees/<branch>`) and only edit files owned by your workstream.
- Detailed domain rules live in `.claude/rules/` (`rust-standards.md`, `security-and-vault.md`, `verification-and-rlvr.md`, `sdlc-and-worktrees.md`).

## Definition of Done
Before reporting a task complete:
1. Every requirement ID (`FR-*` / `NFR-*`) in scope is implemented and linked to tests.
2. `cargo fmt --all -- --check` passes.
3. `cargo clippy --workspace --all-targets -- -D warnings` passes.
4. `cargo test --workspace` (or `cargo test -p <owned-crates>`) passes with zero ignored/skipped failures.
5. No secrets, credentials, personal paths, or temporary scratch files remain in the tree.
