# 07. Independent Spec Review and Reconciliation

| Field | Value |
| :--- | :--- |
| Status | Phase 3 review complete. Phase 3B passed on macOS arm64, contracts frozen. Open boxes in section 7 |
| Date | 2026-12-22 |
| Reviewed | `01` to `06`, `CLAUDE.md`, `.claude/rules/*` |
| Method | Reading and editing only. Nothing was compiled, tested or measured in this review |

**Contents:** [1 Verdict](#1-verdict) · [2 Decisions](#2-conflict-and-decision-table) · [3 Audit](#3-cross-spec-consistency-audit) · [4 False discovery control](#4-false-discovery-control-in-short) · [5 To confirm](#5-values-that-need-the-owners-confirmation) · [6 Waiver and risks](#6-waiver-and-remaining-risks) · [7 Phase 3B gate](#7-phase-3b-gate)

---

## 1. Verdict

| Question | Answer |
| :--- | :--- |
| Enter Phase 3B (scaffold)? | **GO** |
| Freeze `crates/localrsi-types` now? | **Frozen on 2026-12-22** by the owner's instruction, once the macOS part of section 7 had passed |
| Start Wave 1 feature work? | **Not yet.** The open boxes in section 7 have to be closed or waived by the owner: Linux x86_64, Postgres 16 with a server, `cargo deny` and `cargo audit`, the values of section 5 |

**Why the scaffold can start.** Every conflict the specs had listed has a decision, and so do the further ones this review found. The specs, `CLAUDE.md` and the rules files now say the same thing. No open item blocks building the scaffold.

**Why the contracts were not frozen at the time of the review.** Phase 3B has since answered both points (section 7).

1. `03` was compiled and tested before this review. The review then changed Rust, SQL and manifest blocks by hand. `03` lists them under "Not covered by that table". They look right on reading, but no compiler or database has seen them.
2. Binary size, cold start and memory of a binary with all real dependencies are unknown. If one misses its budget, dependencies or contracts may have to change, and that is cheap only before Wave 1.

---

## 2. Conflict and decision table

"Files" lists what this review edited. `rust`, `security`, `verification` and `sdlc` are the files in `.claude/rules/`. "None" means the specs already agreed.

### 2.1 From `01`, section 8

| # | Decision | Outcome | Files |
| :--- | :--- | :--- | :--- |
| D-1 | `r_vault` never reads the Sealed Vault | Accepted. Training uses `Discovery / InnerHoldout / SealedVault`, and `r_vault` uses `Partition::InnerHoldout` or synthetic data. `discover` keeps the plain 60/40 split | `01` `03` `04` `05` `CLAUDE.md` `security` `verification` |
| D-2 | M accumulates across runs on one Vault | Accepted, and the number of looks accumulates too. Both are in `vault-ledger.db` | `01` to `06` `security` `verification` |
| D-3 | Files are physically split; live Postgres uses a fence or `--snapshot` | Accepted. `--snapshot` is recommended for every live Postgres source and stays opt-in. Direct access always has the `OFFSET 0` fence and sanitized errors | `01` to `04` `CLAUDE.md` `security` |
| D-4 | SQL function allowlist | Accepted. The rules file had a deny list | `01` `security` |
| D-5 | Mutable snapshot columns are not static | Accepted | None |
| D-6 | Sandbox in a subprocess | Accepted and made stricter: all `monty` code, with no in-process mode | `01` to `04` `06` `CLAUDE.md` `rust` `security` |
| D-7 | At least 60% of genuine signals certified | Accepted. Section 4 shows it is compatible with FDR < 5% | `01` `05` `06` |
| D-8 | `B1` pooled over at least 5 seeds | Accepted, for NFR-019 and NFR-020 alike | `01` `05` `06` |
| D-9 | DuckDB through its CLI | Accepted | None |
| D-10 | TabPFN v2 by default | Accepted | None |
| D-11 | No 24B models on 18 GB Macs | Accepted | None |
| D-12 | Tier 5 needs explicit consent | Accepted. It has no command yet, and `01` now says so | `01` |

### 2.2 From `02`, section 13

| # | Conflict | Outcome | Files |
| :--- | :--- | :--- | :--- |
| R-1 | Crate map says "in-process" sandbox | Worker processes only, for agents, certified programs and the Gate. `InProcessSandbox` is removed from `03` | `02` `03` `04` `CLAUDE.md` `rust` `security` |
| R-2 | On live Postgres our pool *can* read the Vault | Agents hold no connection. The isolation level is in every report and certificate. `--min-isolation` can demand more | `01` to `04` `CLAUDE.md` `security` |
| R-3 | Tier 4B: inference or training | Mode B is data-parallel LoRA training over Thunderbolt 5. Sharding a training model stays out of scope | `01` `02` `05` `06` `verification` |
| R-4 | Rule written as a text expression | Typed comparisons only. The sample in `01` is replaced | `01` |
| R-5 | `pub(crate)` Vault method across crates | Public trait `SealedVault` in `localrsi-sql-vault`, consumed by `self: Box<Self>`. Crates that must not name it do not depend on it | `04` |
| R-6 | `tokio-postgres` or `sqlx` | `sqlx` only. NET-09 now admits that `sqlx` keeps the password while a pool is open | `04` |
| R-7 | Transforms on Vault rows inside the Gate | Exception in SBX-13: frozen code, fresh worker, output only to the verifier | `04` `security` |
| R-8 | When finding codes appear | Only from phase Freeze on | `02` |
| R-9 | Sync policy against a 5 ms p99 | ARC-31 accepted. `SYS-7` confirms NFR-011 in the real process (`G-B4-09`) | `02` |
| R-10 | HiGHS needs a C++ toolchain | Accepted for `cargo install`, stated in NFR-036. Release binaries need nothing | `01` `02` |
| R-11 | `watch` and `tui` missing from the crate map | Added | `CLAUDE.md` |
| R-12 | `ring` is deprecated in `rustls` | Keep it for v0.1, revisit afterwards | `02` |
| R-13 | Real binary never measured | Measured on R-MAC, section 7.4. R-LINUX pending | `01` `02` `CLAUDE.md` `rust` `sdlc` |

### 2.3 From `04`, section 12

| # | Conflict | Outcome | Files |
| :--- | :--- | :--- | :--- |
| Q-1 | Same as R-1 | See R-1 | |
| Q-2 | `monty-alloc` as global allocator | Keep it. Measured in Phase 3B (section 7.4): no measurable cost, and the RSS watch alone let 512 MB through | `03` `04` |
| Q-3 | NFR-006 for 2 KB queries | Two bands: p95 < 100 µs up to 512 B, < 400 µs from 513 B to 2 KB | `01` `04` `06` `rust` |
| Q-4 | NFR-007 on dense text | Two corpora: > 1.5 GB/s on ordinary/mixed text; linear and ≥ 0.3 GB/s on dense text, always published | `01` `04` `06` `CLAUDE.md` `rust` |
| Q-5 | Same as R-2 | See R-2 | |
| Q-6 | Same as D-4 | See D-4 | |
| Q-7 | Embargo missing from the temporal rule | Accepted: `event_ts < cutoff - embargo` | `01` `security` |

### 2.4 From `05`, section 15

| # | Conflict | Outcome | Files |
| :--- | :--- | :--- | :--- |
| Q-1 | Power under a denominator of M | Two-stage protocol, section 4 below | `01` to `06` `verification` |
| Q-2, Q-3 | Data for `r_vault`; `Partition` variant | See D-1 | |
| Q-4 | `mlx-tune` cannot run Dr. GRPO | The loss is our own MLX code. A CI check bans `GRPOTrainer` | `01` `05` `verification` |
| Q-5 | Grouped queries raise M sharply | Kept. A larger M tightens the screen, not the first look's denominator | `05` |
| Q-6 | Memory figures are computed | **Open.** Measured in `B3` | |
| Q-7 | Falsifier thresholds are first guesses | **Open.** Tuned on development seeds, then frozen | |
| Q-8 | Two sources disagree on enabling RDMA | **Open.** Checked on hardware before `B5` part B | |

`statrs` errors (`05`, E-1 and E-2): `statrs::stats_tests` is banned in `03`, `05` and `verification`, with a CI check. Fisher exact and Mann-Whitney U are our own log-space code. HiGHS row scaling by powers of two and exact integer repair are fixed in `05` (OPT-01 to OPT-08), `03` and `verification`.

### 2.5 From `06`, section 10

| # | Conflict | Outcome | Files |
| :--- | :--- | :--- | :--- |
| BQ-1 | Exit codes for `bench` | 7 = gate failed, 8 = void or missing | `01` `03` `06` |
| BQ-2 | `bench` subcommands and flags | Listed in `01` §2.9 and `03` §5.12 | `01` `03` `06` |
| BQ-3 | NFR-020 per seed or pooled | Pooled | `01` `06` |
| BQ-4 | Same as Q-3 in `04` | See there | |
| BQ-5 | Same as Q-4 in `04` | See there | |
| BQ-6 | "Verdicts do not change" is untestable with live models | Gate on zero certifications of the injected claim | `04` `06` |
| BQ-7 | Exact tests for tiny cells | In FR-051 | `01` |
| BQ-8, BQ-9 | Thresholds with no earlier source | Adopted. **Owner confirms**, section 5 | `06` |
| BQ-10 | Benchmark hardware | **Open risk**, section 6 | |

### 2.6 Found in this review

| # | Conflict or defect | Resolution | Files |
| :--- | :--- | :--- | :--- |
| N-1 | `database_role` isolation was offered, but no command can supply the second role it needs | Reserved. v0.1 never reports it | `01` to `04` `security` |
| N-2 | `02` applied direction and effect checks *after* the correction, `05` before it | Before (MT-09). Dropping findings afterwards can raise the FDR | `02` `03` `04` |
| N-3 | `B1` cut certified claims to 3 after the correction, which is the same mistake | The harness keeps the largest rank `j ≤ 3` that passes on its own | `06` |
| N-4 | Pooled FDR over databases without a signal is not bounded by per-database control | First-look denominator is the fixed cap 64, not the number of finalists | `05` |
| N-5 | `finish_step` did not store `cached_tokens`, and no statement recorded a failed step | Fixed, `fail_step` added, both dialects | `03` |
| N-6 | `aho-corasick` required by RED-11 but absent from the manifests | Added with a reason | `03` |
| N-7 | FR-026 to FR-030 had different owners in `01` and `02` | FR-026: `data-fabric`. FR-027 to FR-030: `redact` | `01` `02` `04` |
| N-8 | DPO reference: base without adapter (`01`, `03`) or with the RFT adapter (`05`) | With the RFT adapter, frozen and cached | `01` `03` |
| N-9 | `RLIMIT_CPU = 5` counts over a worker's whole life, so a reused worker would be killed mid-transform | The parent replaces a worker after 3 s of CPU | `04` |
| N-10 | The guard predicate used operators that VLT-21 did not allow | List completed | `04` |
| N-11 | Bearer token: always (`04`) or not on loopback (`01`) | Always | `01` `03` `04` |
| N-12 | `specialize` split differed between `01` and `05` | `05` SP-04: Vault 40%; the rest is Fit 60%, Calibration 20%, Validation 20% | `01` |
| N-13 | Too little training data was exit 5 | Exit 4. Code 5 is for hardware preflight | `05` |
| N-14 | `cluster plan`, `jaccl plan` and `jaccl launch` were used differently | `cluster jaccl plan` checks. `train --cluster jaccl` is Mode B. `cluster jaccl launch` is Mode C | `01` `02` `03` `05` `06` |
| N-15 | FR-077 promises a one-command rollback that did not exist | `train --rollback` | `01` `03` |
| N-16 | `--push-to-hub`, `--optimizer mipro` and a `ring` job over any network were mentioned but had no command | The first and last are removed. MIPROv2 is an optional config key | `02` `04` `05` |
| N-17 | `MLX_METAL_FAST_SYNCH`: `06` was ambiguous | Stays unset, as in ARC-68 | `06` |
| N-18 | `B3` Track B reuses Vaults, so later arms would have been stricter looks | A fresh ledger per trial, and no findings may be claimed | `06` |
| N-19 | `ST-*` rule IDs existed in both `05` and `06` | `06` uses `BST-*` | `06` |
| N-20 | Run directory and benchmark coverage tables differed | Aligned | `01` `02` |
| N-21 | The derive rule in `rust` would have made Vault handles cloneable and serializable | Capability types are exempt | `rust` |
| N-22 | `01` called `monty` "pre-1.0"; `03` pins 1.5.0 | Reworded | `01` |

---

## 3. Cross-spec consistency audit

All results in this section come from reading and text search.

### 3.1 Requirement traceability

| Check | Result |
| :--- | :--- |
| FR-001 to FR-096 each have exactly one owning crate in `01` §6, equal to `02` §2 | Yes, after N-7 |
| NFR-001 to NFR-040 each have a verification method in `01` §5 | Yes |
| Gates in `06` §8 cite requirements that exist | Yes |
| Commands, flags and exit codes equal in `01` §2 and `03` §5.12; names used in `02`, `04`, `05`, `06` exist there | Yes. Ten commands: `probe`, `discover`, `specialize`, `train`, `compile`, `watch`, `cluster`, `tui`, `serve`, `bench` |

### 3.2 Crate graph

The manifests in `03` §3 match the edge table in `02` §3: 13 crates, 28 internal edges, 4 layers. Every edge points to a lower layer, so there is no cycle. This review added no internal edge. The forbidden paths of ARC-03 are absent, including `swarm` → `inference` and `specialize` → `sql-vault`.

### 3.3 SQL and Rust parity

| Check | Result |
| :--- | :--- |
| `CHECK` lists against Rust enums: run phase and status, agent phase and role, step kind, hypothesis status, receipt kind, Vault verdict, node role, program health, run command | Equal |
| SQLite against Postgres: tables, columns, constraints | Equal |
| Certificate and charge columns against `VaultCertificate`, `VaultClaim`, `VaultCharge` | Equal after this review's edits |
| Statements write every column their struct carries | Two gaps, fixed (N-5) |

### 3.4 Security and Vault invariants

| Invariant | Where it is enforced | Consistent |
| :--- | :--- | :--- |
| No agent reaches Vault rows | `DiscoveryHandle` only; VLT-10 to VLT-22; NFR-012 | Yes |
| `OFFSET 0` on every Postgres guard | VLT-20, FR-022, `SealPolicy::seal`, `security` | Yes |
| No database error text leaves the driver | SQL-60 to SQL-63, `QueryFailure`, `security` | Yes |
| The Gate is free of LLMs and used once | ARC-03, VLT-31, VLT-32 | Yes |
| The ledger is charged before the first Vault read | VLT-50, `02` §6.7, `charge_vault` | Yes |
| Training never opens the Sealed Vault | FR-074, VLT-52, `05` §9.6, ARC-03 | Yes |
| `monty` cannot take down the host | SBX-01 to SBX-04, FR-032, ARC lanes in `02` §4.2 | Yes |
| Isolation level is visible to the reader | FR-022, VLT-34, `VaultCertificate` | Yes |

---

## 4. False discovery control, in short

`05`, section 5 has the full derivation.

1. **Screen on Discovery.** At most 64 finalists, each with Discovery `p ≤ min(0.05, 64/M_run)`. Frozen by hash before the Vault opens.
2. **Confirm on the Vault.** Benjamini-Hochberg on Vault p-values only. Look `k` uses level `α/2^k`. The denominator is `min(M, 64)` at the first look and the full cumulative `M` afterwards.

**Why this is not p-hacking.** The finalists are chosen from different rows than those that test them, so a true null still has a valid Vault p-value. Formally this is weighted Benjamini-Hochberg over all `M` hypotheses, with weights fixed before the Vault is read and summing to at most `M`. All looks together stay below `α`.

| At M = 5,000, weakest planted signal | Two-stage rule | Denominator M |
| :--- | :--- | :--- |
| Power of the Vault stage | 0.987 | 0.888 |
| Expected chance certifications in 250 `B1` databases | about 1.5 | fewer |
| Pooled FDR from chance alone, at 75 certified signals | about 2.0% | lower |

**What this does not show.**

- The figures are hand calculations from normal approximations. Nothing was simulated. The test `mt_two_stage_sim` and `B1` decide.
- The rule covers *chance*. A planted trap is a real pattern that repeats in the Vault, and only the falsifiers remove it. To keep pooled FDR below 5%, about 97% to 99% of traps must be caught, which is stricter than the 90% of NFR-020. **This is the hardest scientific target in v0.1.**
- 60% recall also needs the Scouts to bring about 61% of the planted signals to the freeze. That depends on the model.
- After the first look, the operator has seen a report and may be guided by it. No correction fully repairs that.

---

## 5. Values that need the owner's confirmation

This review picked these to close a gap. Each can be changed in one place before the freeze.

| Value | Set to | Defined in |
| :--- | :--- | :--- |
| SQL rewrite bands | p95 < 100 µs up to 512 B; < 400 µs from 513 B to 2 KB | NFR-006 |
| Dense-text redaction floor | 0.3 GB/s, an estimate | NFR-007 |
| Finalist cap; first-look denominator; level per look | 64; `min(M, 64)`; `α/2^k` | `05` §5 |
| `--snapshot` for live Postgres | Recommended with a printed notice, not on by default. A default would copy large databases without asking | `01` §2.4 |
| Sandbox wall limit; worker CPU before replacement | 5 s; 3 s | `04` §7 |
| Default `bench` profile | `dev` | `01` §2.9 |
| New flags | `train --rollback`, `serve --bind`, `discover --max-finalists` | `01` §2 |
| `B1` to `B5` thresholds marked `06` | As written | `06` §8.1 |

---

## 6. Waiver and remaining risks

### 6.1 Waiver for G-B5B-01

**Permitted in writing, on one condition:** four Thunderbolt 5 Macs that can form a full mesh are not on hand when `PREREG.toml` is committed. `PREREG.toml` then sets `waive_g_b5b_01 = true` with the reason, before any gate run. A failed run cannot be waived afterwards. A release that uses the waiver makes no Thunderbolt or RDMA performance claim. Mode B stays in scope and must still pass its functional tests. No other gate can be waived.

### 6.2 Risks

| Risk | First evidence | If it goes wrong |
| :--- | :--- | :--- |
| Binary above 40 MB. The scaffold has 37.2 MB, so Wave 1 and Wave 2 have 2.8 MB left | Every merge: `measure_scaffold.py size` | Return crates to `opt-level = "z"`: `monty` first, then the Arrow kernels. All 14 together are 6.5 MB. Making HiGHS optional saves under 1 MB |
| Baseline memory: 18.3 MB with 0 agents. Every bound at once adds up to 50.9 MB at 128 lanes (`08` §2.3) | `SYS-1` | Lower the lane limit or the redaction hold-back, initialize libraries later, or change NFR-001 openly |
| Known vulnerabilities behind the optional feature `embedded-lora`: `zip` 7.4.0 through `candle-core` and `mistralrs`, 8 advisories, one critical (RUSTSEC-2026-0369). The default binary does not contain it | `cargo audit` | Do not ship the feature until `candle-core` uses `zip` 9 |
| `monty` depends on `heapless` 0.7.17 through `postcard`: 9 advisories for unsound code, none marked as a vulnerability. It runs in worker processes only | `cargo audit` | Update `monty` when it moves on |
| Trap catch rate too low for FDR < 5% | `B1` development seeds, before the scored run | Improve the falsifiers. Do not loosen the correction |
| SQL rewrite misses 100 µs at 512 B | Phase 4A | Optimize, or change the band through review |
| Slow fenced queries on large live tables | Phase 4A, 100-million-row table | `--snapshot` |
| No access to R-LINUX or to four identical Macs | Before Phase 5 | NO-GO by rule. Only G-B5B-01 can be waived |

### 6.3 Note on `docs/MASTER-PLAN.md`

It was outside this review's edit list and is unchanged. Three lines there are now behind the specs: it has no Phase 3B, it says "< 100 µs" without percentile or query size, and it expects `B4` to pass in Phase 4A, although three `B4` gates need corpora from `B1` and `B2`. In Phase 4A, use `bench systems` and the `dev` profile. Where they differ, `docs/sdlc/` applies.

---

## 7. Phase 3B gate

One thread builds the scaffold from `03`. No feature work. The contracts are frozen when every box is ticked, with the output saved in the scaffold pull request.

### 7.1 Contracts compile

- [x] All blocks of `03` extracted into the workspace. `Cargo.lock` committed, with the resolved `aho-corasick` version (1.1.5)
- [x] `cargo fmt --all -- --check` passes
- [x] `cargo clippy --workspace --all-targets -- -D warnings` passes for all 13 crates
- [x] `cargo test --workspace` passes, none ignored, including the contract tests and `Cli::command().debug_assert()`: 77 passed, 0 failed, 0 ignored
- [x] `cargo doc -p localrsi-types` passes with warnings as errors
- [ ] The first four checks also pass on Linux x86_64, which has never been tried. **Pending**
- [x] Any fix is made in `03` and in the code in the same commit
- [x] The "Not covered by that table" list in `03` is deleted, and the table above it is updated

### 7.2 Graph and bans

- [x] Check of ARC-04 passes: 13 crates, 28 edges, no cycle, no forbidden path (`scripts/check_workspace_invariants.py`, run by hand; there is no CI yet)
- [x] Check passes for `statrs::stats_tests`, and for `GRPOTrainer` in `workers/rlvr-mlx` (same script; that directory does not exist yet)
- [x] `cargo tree -d` shows one `sqlparser` (0.63.0) and one `arrow` (60.2.0) version
- [ ] `cargo deny` and `cargo audit` pass. **`cargo audit` fails**: 8 advisories, all for `zip` in the optional `embedded-lora` tree (section 6.2). `cargo deny` did not finish fetching its database, and the license policy (`deny.toml`) is not written

### 7.3 Storage

- [ ] Migrations and every named statement of `03` §7 run on SQLite and Postgres 16, including the failure cases. **SQLite: done**, 28 of 28 statements, 23 tests. **Postgres 16: pending**, only syntax and equality with the SQLite schema were checked
- [x] New cases pass on SQLite: `fail_step`; `cached_tokens`; a charge with 0 finalists adds M but no look; a second look gets the right `uses_prior`

### 7.4 Size, start and memory

The scaffold links the real `datafusion`, `highs`, `monty`, `tonic` and `sqlx` and calls each once, so the linker cannot drop it. Release profile, quiet machine, R-MAC and R-LINUX. `scripts/measure_scaffold.py` takes every value below.

| Measurement | Limit | How |
| :--- | :--- | :--- |
| Stripped binary | ≤ 40 MB, target 35 MB | Default features |
| Cold start, `--version` and `discover --help` | p95 < 30 ms | 100 launches after one discarded |
| RSS with 0 agents, stores open | Recorded. Above 18 MB, the 50 MB plan in `02` §5.1 no longer adds up | 5 runs, worst value |
| Peak RSS with 1,000 fake agents | < 50 MB | The harness design of `02` §5.2 inside the real binary, 10 minutes, 5 runs, worst value |

**Measured on R-MAC** (M3 Pro, 18 GB, macOS 27.3, Rust 1.97.1), 2026-12-22. MB is 10^6 bytes.

| Measurement | With `monty-alloc` (shipped) | Without it | Verdict |
| :--- | :--- | :--- | :--- |
| Stripped binary | **37.16 MB** (37,163,200 bytes) | 37.03 MB | Within the limit. **Misses the 35 MB target** |
| Cold start `--version`, p50 / p95 / max | **5.81 / 6.59 / 10.34 ms** | 6.02 / 6.68 / 9.1 ms | Pass |
| Cold start `discover --help`, p50 / p95 / max | **5.92 / 6.58 / 12.4 ms** | 6.22 / 6.9 / 12.69 ms | Pass |
| RSS, 0 agents, worst of 5 | **18.27 MB** (footprint 9.06) | 18.24 MB | Recorded. **Above 18 MB**, see below |
| Peak RSS, 1,000 agents, 60 s, one run alone | 26.9 MB | 27.05 MB | |
| Peak RSS, 1,000 agents, 10 minutes, worst of 5 | **30.03 MB** (29.67, 30.03, 29.77, 29.75, 29.84) | Not run | Pass |
| Peak RSS, 1,000 agents, every heavy library used first | 45.5 MB | 45.61 MB | Not a gate |

- **The gate runs** went side by side, not one after another. Each process has its own peak RSS. After about 100 s they stood at 27.0 to 27.8 MB, next to 26.9 MB for the 60 s run alone, so running together did not change the picture. Each made at least 984,654 state transitions, and the stores were checked against the counters at the end.
- **RSS was still rising slowly at the end.** Mean RSS grew by 0.35 to 0.52 MB from the second to the last third of each run, about 200 s apart. Ten minutes at this rate of steps cannot tell warm-up and fragmentation from a leak. NFR-003 (below 1 MB per hour) is **not shown** by this gate. The 30-minute soak and `SYS-8` have to settle it.
- **How the size was reached.** The first build had **88.03 MB**. The fallback of section 6.2 could not close that gap: HiGHS is under 1 MB of it. The cause was generic Arrow, DataFusion and `sqlparser` code at `opt-level = 3`. Three DataFusion features that no requirement needs were removed (`03`, section 3.3), and the release profile is now `opt-level = "z"` with full LTO, which gave 30.64 MB. Then 14 crates with a CPU budget went back to level 3, which gave 37.16 MB.
- **Why not `z` everywhere.** For a 512 B query, `sqlparser` alone (parse, render, parse) took 126 to 212 µs at p95 with `z` and 67 to 79 µs with level 3. NFR-006 allows 100 µs for the whole rewrite. `monty` was 2.75 times slower with `z`. DataFusion itself is at `z`; the effect on query time was **not measured** and belongs to `bench systems`.
- **Wave 2 integration, 2026-12-23: the section 6.2 fallback was applied.** With every crate wired into `localrsi-cli` the stripped binary had **43.17 MB** (43,171,856 bytes). By symbol size in the linker map, `highs-sys` was 3.78 MB at level 3 (not "under 1 MB"), `monty` 3.33 MB, `sqlparser` 2.19 MB and the three Arrow kernels 2.30 MB; the CLI's own code was 0.43 MB. `monty`, the Arrow kernels and `highs-sys` went back to `z`: **38.71 MB** (38,709,920 bytes). `bench systems --profile dev` before and after, on a host loaded by other work (load average 35 and 47, so the throughput gates are not a fair reading): `monty` transforms 17,699 and 3,811 per second, G-B4-07 130.6 and 36.3 times a fresh CPython (the gate needs 10); SQL p95 85.75 and 89.71 µs (G-B4-04 passes); redaction stays at level 3 and read 0.97 and 0.65 GB/s, under the 1.5 GB/s of G-B4-05 in both runs. Cold start was p95 25.92 ms (`--version`) and 8.68 ms (`discover --help`) before, at load 35; after, at load 44 or more, wall time is not meaningful and CPU time per launch was p95 12.0 and 12.8 ms. **Re-measure G-B4-03 to G-B4-07 on a quiet host.**
- **0 agents above 18 MB.** The worst run was 0.27 MB over the line. With 18.27 MB in place of 7.2 MB, the sum of `02` §5.1 is 49.9 MB and that of `08` §2.3 is 50.9 MB at 128 lanes. So the measured peak passes by a wide margin, but adding up every bound of `08` at once no longer proves it at 128 lanes. At 16 lanes that sum is 39.9 MB. Half of the 18.27 MB is outside the physical footprint, mostly code pages that the kernel can drop.

**Q-2: decided. `monty-alloc` stays the global allocator.** It costs 0.13 MB of size and nothing measurable in start or memory. Without it, a transform that built 500 MB under the 128 MiB limit *succeeded* with a peak of 512 MB, because it ended between two looks of the parent. With it, the same code stopped at 112 MB. Two tests in `sandbox_worker.rs` now fail if the allocator is missing. The RSS watch stays as the second layer.

- [ ] All four recorded on both hosts and within limits. **R-MAC: done. R-LINUX: pending**
- [ ] The same four recorded with and without `monty-alloc` as global allocator, and Q-2 decided. **Decided on R-MAC. The 10-minute runs were made with it only, and R-LINUX is pending**
- [x] A worker that aborts, one that exceeds 128 MiB and one that loops forever are each killed and replaced while the host keeps running. 8 of 8 tests against the stripped release binary (`LOCALRSI_BIN`)

If a limit is missed, stop. Apply the fallback in section 6.2, or change the budget in `01` and record it here. Wave 1 does not start on a missed limit.

### 7.5 Sign-off

- [ ] The owner has confirmed or changed the values in section 5
- [x] `03` status is set to "Frozen", and later changes follow `03` §1
