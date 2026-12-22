# Agentic SDLC & Multi-Worktree Workflow

## Gated SDLC Phases
1. **Requirements (`docs/sdlc/01-PRD-FR-NFR.md`)**: Numbered `FR-*` and `NFR-*` with explicit measurable acceptance criteria.
2. **Architecture & Contracts (`docs/sdlc/02-ARCHITECTURE.md`, `03-CRATE-CONTRACTS.md`)**: Frozen crate dependency DAG, public traits, wire formats, and error taxonomy.
3. **Domain Specs (`docs/sdlc/04-SECURITY-VAULT-SPEC.md`, `05-VERIFICATION-RLVR-SPEC.md`, `06-BENCHMARK-SPEC.md`)**: Formal algorithms, threat model, reward math, and reproducible benchmark protocols.
4. **Cross-Review Gate (Phase 3, `docs/sdlc/07-SPEC-REVIEW.md`)**: Independent review thread audits all specs for contradictions before scaffolding `localrsi-types`, and records every decision.
5. **Scaffold Gate (Phase 3B)**: One thread builds the workspace scaffold and `localrsi-types` from `03`, linking the real `datafusion`, `highs`, `monty`, `tonic` and `sqlx`. It MUST compile, pass `fmt`/`clippy`/`test`, and measure binary size (`<= 40 MB`, target 35), cold start (p95 `< 30 ms`) and RSS with 0 and 1,000 fake agents (`< 50 MB`). The contracts are frozen, and Wave 1 starts, only when the checklist in `07` section 7 is complete.
6. **Parallel Worktree Implementation**: Each workstream runs in `.trees/<name>` on its own `feat/<crate>` branch with strict crate ownership.
7. **Integration, Adversarial Audit & Benchmarks**: Merge onto `main`, run full workspace checks, run `B1`–`B5` benchmarks, and run an independent adversarial bug hunter before tagging a release.

## Parallel Worktree Hygiene
- Never edit files outside your assigned crate(s) / doc(s).
- Share dependency downloads via standard `~/.cargo`, while keeping each worktree's build artifacts isolated (or explicitly configured via `CARGO_TARGET_DIR`) to prevent Cargo lock contention.
- Every commit must be atomic, green on `fmt`/`clippy`/`test`, and reference the exact `FR-*`/`NFR-*` IDs satisfied.
- Never commit credentials, personal paths, model weights, or raw dataset dumps.
