# `localrsi` — Master Agentic SDLC Plan

> **Mission:** Build the canonical open-source, single-binary **Rust** engine for **local recursive self-improvement (RSI)** and **verifiable data science discovery swarms**—combining Google Model Specializer's leakage-audited local model adaptation, AlphaEvolve/MAP-Elites parallel hypothesis & feature search, an AST-enforced Sealed 40% Holdout Vault, and hardware-adaptive local RLVR (`Tier 0` GEPA through `Tier 5` elastic burst, including Async Multi-Mac LAN & Thunderbolt 5 RDMA `JACCL` clustering).

## Agentic SDLC Phases & Exit Gates

| Phase | Deliverables | Driven By | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1: Repo & Governance** | `CLAUDE.md`, `.claude/settings.json`, `.claude/rules/*`, `docs/MASTER-PLAN.md` | Orchestrator | Clean git baseline, hooks & deny rules active |
| **Phase 2: Requirements, Design & Formal Specs** | `docs/sdlc/01-PRD-FR-NFR.md`, `02-ARCHITECTURE.md`, `03-CRATE-CONTRACTS.md`, `04-SECURITY-VAULT-SPEC.md`, `05-VERIFICATION-RLVR-SPEC.md`, `06-BENCHMARK-SPEC.md` | 4 Parallel Claude Code (`claude-opus-5-6`, `--effort xhigh`) Architect Threads | Every FR/NFR numbered, every crate trait specified, zero TBDs |
| **Phase 3: Independent Spec Review** | `docs/sdlc/07-SPEC-REVIEW.md`, `docs/sdlc/08-SWARM-CONTROL-PLANE-SPEC.md` | Independent Opus 5.6 Principal Reviewer | Zero spec contradictions |
| **Phase 3B: Scaffold & Contract Freeze** | Compiling 13-crate workspace linking the real `datafusion`, `highs`, `monty`, `tonic` and `sqlx`; frozen `crates/localrsi-types`; both SQL dialects | Scaffold Thread | Checklist in `07-SPEC-REVIEW.md` section 7: binary `<= 40 MB`, cold start p95 `< 30 ms`, `< 50 MB` RSS at 1,000 agents |
| **Phase 4A: Core Rust Primitives (Wave 1)** | `localrsi-redact`, `localrsi-sql-vault`, `localrsi-data-fabric`, `localrsi-sandbox` + `localrsi-verifier`, `localrsi-probe` + `localrsi-inference` | 5 Parallel Claude Code (`claude-opus-5-6`) Worktree Threads | `cargo fmt/clippy/test` 100% green + `localrsi bench systems` and `B4` with `--profile dev` pass (`<50 MB` RSS, `>1.5 GB/s` redact). The full `B4` gate runs in Phase 5, because three of its gates need corpora from `B1` and `B2` |
| **Phase 4B: Swarm, Specialize, RLVR, Cluster & UI (Wave 2)** | `localrsi-swarm`, `localrsi-specialize` + Python Arrow-IPC sidecars (`workers/`), `localrsi-cluster`, `localrsi-tui` + `localrsi-cli` | 4 Parallel Claude Code (`claude-opus-5-6`) Worktree Threads | End-to-end `probe`, `discover`, `specialize`, `train`, `compile`, `cluster`, `tui` working & tested |
| **Phase 5: Benchmarks (`B1`–`B5`) & Adversarial Audit** | `benchmarks/v0.1/` receipts (`TrapBench-50`, Swarm Scaling Law, Local RSI Lift, Rust Systems Proof, Multi-Mac Scaling) + independent security/bug audit | Opus 5.6 Benchmark & Adversarial Hunter Threads | All 5 Go/No-Go release bars hit with reproducible 1-command scripts |
| **Phase 6: Beta & Launch (`v0.1.0`)** | Homebrew formula, `cargo binstall`, Hugging Face LoRA adapters, 2-min demo, Show HN + `r/LocalLLaMA` launch | Orchestrator + Owner | Clean install on fresh macOS arm64 & Linux x86_64 |

## The 5 Launch-Gating Benchmarks
1. **`B1` (`TrapBench-50`):** 25 genuine multi-table signals + 25 planted traps (ETL outages, Simpson's Paradox, leakage, noise). Target: Sealed Vault FDR `< 5%` (vs `> 40%` naive swarm), Trap Catch `>= 90%`, Grounding `>= 99%`.
2. **`B2` (Swarm Scaling Law `N = 1 -> 1,000`):** Multi-table holdout `+Δ AUC` / `-Δ MAPE` on Formula 1, Olist, and Fintech Fraud across small OSS models (`Qwen3-8B`, `Mistral Small 3.2 24B`, `Qwen3-30B-A3B`, `Muse Glimmer 1.5 30B`) vs 1× frontier model.
3. **`B3` (Local RSI & Model Specializer Lift):** Base -> Tier 0 (GEPA/APO) -> Tier 1 (RFT LoRA) -> Tier 2 (MLX/Unsloth GRPO) -> Tier 3 (Investigator vs. Skeptic Self-Play) on both unlabeled DB discovery and labeled `specialize` tasks.
4. **`B4` (Rust Systems Proof):** `< 50 MB` RSS at 1,000 concurrent agent state machines, `< 30 ms` cold start, p95 `< 100 µs` AST Vault rewrite for queries up to 512 B and `< 400 µs` for 513 B to 2 KB, `> 1.5 GB/s` streaming redaction, `>= 10×` DB query reduction via AST memo cache.
5. **`B5` (Multi-Mac Cluster Scaling):** `>= 1.85×` (2 Macs) / `>= 3.4×` (4 Macs) Async LAN RLVR throughput with `< 2%` LoRA-diff broadcast overhead + TB5 RDMA `JACCL` scaling.
