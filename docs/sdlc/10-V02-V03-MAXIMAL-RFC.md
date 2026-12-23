# 10. Maximal Architecture RFC — Phases v0.2 & v0.3 (Co-Design Draft: Antigravity × Codex Astra)

| Field | Value |
| :--- | :--- |
| Status | **Round 1 RFC — Ready for Codex (`gpt-6.3-astra`) Adversarial Co-Design** |
| Baseline | `localrsi` v0.1.0 (`3812571`, 13-crate Rust 2024 workspace, 1,000-agent DST, 35 MiB binary, 30.03 MB RSS) |
| Scope | Transform `localrsi` from a single-run discovery/RSI tool into an **Autonomous Self-Improving Research OS** (`v0.2`) and a **20,000-Agent General Swarm Kernel + Federated Open-Science Foundry** (`v0.3`) |
| Non-Negotiable Invariants | Zero silent p-hacking, zero Sealed Vault leakage, deterministic bitwise rewards, zero egress by default (`--allow-egress none`), Rust single-binary efficiency, honest empirically gated benchmarks |

---

## 0. Why v0.1 Is Only the Starting Line

`localrsi` v0.1 proves five hard primitives:
1. A 512 B-per-agent Rust Control Plane runs 1,000 logical agents in **30.03 MB peak RSS** with **12 DST safety/liveness invariants** and **200+ real `kill -9`** crash recoveries.
2. An AST-enforced **60/40 Sealed Holdout Vault** (`53.5 µs` p95, `OFFSET 0` fence verified across 13,625 live PG16 queries, physical splits on files) + **5 deterministic Skeptic falsifiers** (`220/220` traps caught) keep empirical FDR `< 2.3%` at `99.9%` power.
3. **Bitwise cross-platform deterministic RLVR rewards** (`r_grounding^3 * r_skeptic * r_inner_holdout`, abstention bonus > false claim penalty, inverse-prevalence Skeptic self-play) drive local GEPA → RFT/DPO → custom MLX/CUDA Dr.GRPO (matching to `1e-5` across MLX/PyTorch).
4. **First-class Local + OpenRouter/Cloud Hybrid Bandit Routing** under an atomic `--max-dollars` cap.
5. **Executable Option B Templates** (`db-discovery`, `classical-ml`, `pretrain-research` with real GQA/QK-Norm/RoPE/Muon proxy transformer + Sealed Eval BPB anti-cheating gate).

To achieve the **maximal, category-defining architecture**, we must close **7 structural gaps** across two disciplined major phases:
- **v0.2 ("Double-Loop RSI, Active Causal Science & Zero-Trust Scientific Dossiers")**
- **v0.3 ("20k Elastic General Swarm Kernel, Verified Code/Kernel/Fleet Cartridges & Opt-In Federated Open-Science Mesh")**

---

## PART I — PHASE v0.2: DOUBLE-LOOP RSI, ACTIVE CAUSAL SCIENCE & SCIENTIFIC DOSSIERS

### 1. Double-Loop Recursive Self-Improvement (Code + Falsifiers + Reality-Closed Weights)

In v0.1, RSI is **single-loop**: only model prompts/LoRA weights adapt, while the 5 deterministic falsifiers and analytical primitives are static Rust code, and `watch` prediction outcomes sit passively in `project.db`.

#### 1.1 Reality-Closed RLVR Loop (`watch` Production Outcomes → Training Signal)
When compiled `.localrsi.yaml` programs run in production over days/weeks via `localrsi watch`, actual outcomes arrive in `project.db` (`predictions` + `prediction_outcomes`).
- **Proposal:** Introduce `OutcomeFeedbackBridge` converting settled `(program_id, source_run_id, source_finding_id, predicted_interval, realized_outcome, calibration_score)` records into **Tier-A Reality Reward Adjustments**:
  - **Credit Assignment:** Trace each settled prediction back via `source_receipt` → originating `HypothesisCandidate` + Scout/Skeptic trajectory hashes.
  - **Proper Scoring Rule (No Gaming):** Score settled predictions using strictly proper scoring rules — **CRPS / Pinball loss** for intervals & continuous forecasts, **Brier / Log-score** for probabilities, and **Realized Direction + Effect Retention Ratio (`realized_effect / claimed_effect`)** for structural claims.
  - **Non-Stationarity Separation (Crucial Hazard!):** A finding that held in Q1–Q3 and broke due to an exogenous Q4 product launch was *not* a hallucination at discovery time! Therefore, before penalizing a past trajectory, run a **Regime-Break Attribution Check** (Section 2):
    * Genuine calibration failure under stationary regime → negative RLVR training pair (rejected DPO example + high-weight Dr.GRPO failure case).
    * Exogenous regime shift → trigger **Belief Retirement + Follow-Up Discovery** (NOT negative weight gradient on the original Scout!).
  - **Anti-Poisoning Guard:** Never mix live `watch` trajectories into offline benchmark `SealedVault` evaluation; reality feedback feeds strictly into `train --include-production-outcomes` with temporal train/eval separation.

#### 1.2 Dynamic Tool & Falsifier Skill Synthesis (Evolving the Verifier Without Overfitting)
When a Skeptic discovers a domain-specific failure mode (e.g., *"multi-currency FX mixing in `orders.amount` without converting via `fx_rates`"*, or *"bot traffic burst every Monday 00:00 UTC"*):
- **Proposal:** Allow Skeptics and Feature Engineers to emit a **Candidate Skill** (pure deterministic `monty` module with typed input/output schema, max 64 KB, 0 external IO):
  - `SkillKind::Transform` (reusable feature/cleaning primitive added to the Discovery tool library)
  - `SkillKind::Falsifier` (reusable domain trap detector appended to the Skeptic battery)
- **Strict Promotion Gate (Preventing Verifier Drift & Over-Rejection!):**
  A Candidate Falsifier is **NEVER** promoted automatically. It must pass a 4-stage deterministic gate:
  1. **Sandbox Safety & Determinism:** Runs in supervised `monty` pool across 20 fuzz tables, `< 50 ms`, `< 32 MiB`, bitwise identical across 3 runs.
  2. **Trap Recall Proof:** Must catch the newly discovered trap (plus synthetic variations).
  3. **False-Positive Regression Guard (CRITICAL!):** Must produce **`0` false rejections** across a frozen **Honest Signal Corpus** (e.g., the 25 genuine signals of `TrapBench-50` + previously Vault-certified honest findings from this workspace!). If a synthesized falsifier rejects *any* previously certified honest finding, it is vetoed immediately!
  4. **Human/Policy Approval or Shadow Mode:** New synthesized falsifiers run in **Shadow Mode** (`advisory` badge, non-blocking) for 1 run before promotion to `blocking` via `localrsi skills promote <skill_id>`.
- **Storage:** Content-addressed `skills/` table in `project.db` (`skill_id`, `kind`, `code_hash`, `monty_source`, `status: shadow|active|retired`, `false_positive_audit_hash`).

---

### 2. Always-On Institutional World Model (`beliefs.db` + Online FDR Across Time)

Real data warehouses mutate continuously. Running `discover` every Sunday against a growing Postgres database creates two classic statistical traps:
1. **Cumulative `M` Exhaustion:** Under v0.1's static `α/2^k` decay on a single static Vault, by Week 10 (`k = 10`), `α/2^10 = 4.88e-5` makes the system blind to new discoveries!
2. **Stale Knowledge:** Findings certified in January may silently break in March without anyone re-testing them.

#### 2.1 Rolling Temporal Vaults + Online FDR (`SAFFRON` / `ADDIS`)
- **Proposal:** Distinguish two Vault regimes in `vault-ledger.db`:
  - **Static Vault (Fixed Dataset):** Keeps v0.1's strict `α/2^k` repeat-look decay (because no fresh statistical information arrived).
  - **Streaming / Growing Warehouse (New Disjoint Time Windows `W_1, W_2, ...`):** Each calendar epoch (e.g., monthly/weekly fresh data slice strictly AFTER prior Vault cutoffs!) brings genuinely independent out-of-sample rows!
    * Use **Online FDR Control (`SAFFRON` / `ADDIS` — Ramdas et al.)** across sequential fresh time-windows: wealth `W_t` starts at `W_0 < α`, earns back `α` wealth whenever a genuinely strong discovery certifies on fresh untouched rows, and spends wealth on every tested finalist — provably keeping **long-run mFDR / FDR <= α forever** without decaying to `0` after 10 weeks!
    * *Open Question for Codex Astra:* Under temporal autocorrelation (users persisting across months `W_t` and `W_{t+1}`), naive independence assumptions in `SAFFRON` fail! Should we require **entity-cohort disjointness** OR **e-value / anytime-valid martingale combination** (which remains valid under arbitrary dependence & optional stopping!!)?

#### 2.2 Persistent Scientific Belief Graph (`beliefs.db`)
- **Entities:** `BeliefNode { belief_id, canonical_claim, sql_hash, effect_ci, causal_tier, status: active|challenged|regime_shifted|retired, first_certified_at, last_verified_at, lineage_parents[] }` + `BeliefEdge { supports | contradicts | confounds | supersedes | regime_breaks }`.
- **Nightly Maintenance Cycle:**
  1. Re-evaluate every `active` belief's compiled SQL on the newest window (zero LLM tokens!).
  2. Run deterministic **Changepoint / Regime-Shift Detection** (PELT / CUSUM on rolling residuals) -> transition broken beliefs to `regime_shifted` and automatically seed **High-Priority Follow-Up Islands** in the next `discover` run (*"Belief B-042 held for 14 weeks and dropped 4.2σ on 2026-11-14 — find the root cause!"*).

---

### 3. Active Quasi-Experimental & Interventional Causal Engine (`localrsi-causal`)

Catching Simpson's Paradox is *defensive*. Senior Staff Data Scientists need **offensive causal identification** — cleanly stratified into an **Epistemic Evidence Ladder** so the system NEVER conflates correlation with causation:

| Causal Tier | Label in Report | Required Deterministic Proof |
| :--- | :--- | :--- |
| **L0** | `Descriptive / Correlational` | Survives 5 Skeptic falsifiers + Sealed Vault BH-FDR |
| **L1** | `Stratified / Adjusted Association` | Survives confounder adjustment + Rosenbaum sensitivity bound `Γ >= 1.5` |
| **L2** | `Quasi-Experimental Causal Candidate` | Passes **ALL** design-specific falsification tests below on **both** Discovery and Sealed Vault |
| **L3** | `Experimental (RCT / A/B)` | Verified on ingested randomized assignment table passing SRM (Sample Ratio Mismatch `p > 0.001`) + covariate balance (`|SMD| < 0.1`) |

#### 3.1 Automated Quasi-Experimental Designs (Pure Rust + Optional `ml-zoo` Nuisance Models)
1. **Difference-in-Differences (DiD) & Staggered Event Studies (Callaway–Sant'Anna):**
   - Automatically detects binary/staggered policy/feature rollouts across units × time.
   - **Mandatory Placebo Falsifiers (Zero-Tolerance):**
     * Pre-treatment **Parallel Trends joint F-test / equivalence test** (reject if pre-trends diverge!).
     * **In-time placebo** (shift treatment earlier into pre-period — effect MUST be null!).
     * **In-space placebo** (assign placebo treatment to untreated units — real effect must exceed permutation null!).
     * **No-anticipation check** & **Cluster-robust standard errors** (clustered at unit level, never naive row-level SEs that underestimate variance by 5×!).
2. **Regression Discontinuity Design (RDD):**
   - Detects sharp/fuzzy treatment cutoffs on continuous running variables (credit score thresholds, spend tiers, latency SLAs).
   - **Mandatory Falsifiers:** Local linear regression with IK/CCT bandwidth + **McCrary density manipulation test** (reject if units bunch suspiciously right above the cutoff!) + covariate smoothness across cutoff + bandwidth sensitivity (`0.5h`, `1.0h`, `1.5h`).
3. **Double / Debiased Machine Learning (Chernozhukov DML):**
   - Cross-fitted orthogonalized estimation (`Y - E[Y|X]` regressed on `T - E[T|X]`) using strictly group-disjoint K-fold cross-fitting (`ml-zoo` LightGBM/Ridge nuisance learners) + overlap/positivity trimming (`propensity in [0.05, 0.95]`) + **E-value / Rosenbaum unobserved-confounder sensitivity bound**.
4. **Automated A/B Experiment Spec Generator (`localrsi design-experiment <belief_id>`):**
   - When an L0/L1 finding is high-impact (`Mix-vs-Rate` revenue/churn driver) but fails L2 causal identification (no clean natural experiment exists), `localrsi` deterministically computes:
     * Exact required sample size per arm (two-sided power `0.80`, `α = 0.05`, realistic MDE + cluster/CUPED variance reduction factor!)
     * Exact randomization unit (user vs session vs geo — preventing SUTVA interference!)
     * Primary metric SQL + guardrail metric SQLs + SRM check query, exported as a ready-to-launch experiment spec (`experiment.localrsi.yaml`) whose results later ingest cleanly as an **L3 RCT**!

---

### 4. Zero-Trust Interactive Scientific Dossiers & Offline-Verifiable Bundles

- **`report.html` (Generated in Pure Rust, 0 CDN deps, `< 500 KB`):**
  * Interactive MAP-Elites exploration heatmap + island UCB1 trajectory curve.
  * Clickable **Lineage Tree** showing pruned Rung-0/1/2 agents, Skeptic refutations, and surviving Vault-certified findings.
  * **Live Client-Side Sensitivity Sliders** (computed from compact embedded stratum/quantile summaries, zero Vault row exposure!): *"What if I drop the top 1% entities? What if I tighten FDR `q` from `0.05` to `0.01`? What if I filter out weekend traffic?"*
  * Clear **Causal Evidence Ladder badge (`L0`–`L3`)** + **Vault Isolation badge (`physical` vs `rewriter`)**.
- **Cryptographic Reproducibility Bundle (`localrsi bundle export <run_id>` & `localrsi verify <bundle.lrsi>`):**
  * BLAKE3 Merkle tree committing: `(schema_digest, split_seed, discovery_manifest_hash, vault_manifest_hash, canonical_sqls, monty_code_hashes, M_ledger_proof, verifier_version, certificate_json)` optionally signed with local Ed25519 key.
  * Any third-party reviewer with access to the same dataset can run `localrsi verify bundle.lrsi --data ./dataset` offline to independently recompute every Vault Gate statistic and verify zero tampering in seconds!

---

## PART II — PHASE v0.3: 20,000-AGENT GENERAL SWARM KERNEL, CARTRIDGES & FEDERATED OPEN-SCIENCE MESH

### 5. Extracting the General Rust Swarm OS Kernel (`localrsi-kernel` + `Cartridge` Trait)

Per Path #1, after v0.1/v0.2 proves irrefutable value on `localrsi`, extract the domain-agnostic execution runtime into **`localrsi-kernel`** while keeping `localrsi` as Flagship Cartridge #1!

#### 5.1 Two First-Class Kernel Topologies
```rust
pub enum SwarmTopology {
    /// Convergent search over one shared space (Data Science, Pretrain, Kernels, Bug-Hunting).
    /// Uses Regional Squads + MAP-Elites + Hyperband ASHA + Blackboard + One-Way Holdout Freeze.
    Search(SearchTopologyConfig),

    /// Continuous high-throughput work queue (Support Center, Sales Factory, Repo Migrations).
    /// Uses Priority/SLA DRR + Per-Item Policy/Grounding Gate + Calibrated Abstain/Escalate + Delayed Outcome Ledger.
    Fleet(FleetTopologyConfig),
}
```

#### 5.2 The 4-Slot `Cartridge` Trait Contract
Every vertical plugs into the exact same Rust Kernel via 4 clean, typed boundaries:
1. **`ActionCodec` & `EnvironmentExecutor`:** Parses structured agent actions and executes them in isolated workers (SQL/DataFusion, `monty`, `pretrain-runner`, `cargo test` worktree, CRM/KB read-only adapter) with **Singleflight coalescing** for shared lookups/builds.
2. **`NoveltyAndArchive`:** Computes `< 50 µs` canonical novelty fingerprint + MAP-Elites behavior descriptor (Search mode) or deduplication key (Fleet mode).
3. **`ActorAuditorFirewall`:** Constructs a stripped `AuditorBrief` for independent Skeptics/Reviewers/QA-Auditors (**structurally banning** raw Actor chain-of-thought/persuasion prose!).
4. **`DeterministicVerifier` & `OutcomeOracle`:** Produces bitwise-reproducible multiplicative `RewardBreakdown` (with calibrated abstention bonus!) + feeds either a **One-Way Sealed Holdout Gate** (Search) or a **Delayed Real-World Outcome Ledger** (Fleet) → driving local/hybrid RLVR weight improvement!

#### 5.3 Concrete Architecture for Scaling `1,000 → 20,000` Agents
What stays tiny vs. what must change at `N = 20,000` logical agents:

| Subsystem | 1,000 Agents (v0.1) | 20,000 Agents (v0.3) | Target Bound |
| :--- | :--- | :--- | :--- |
| **Hot Agent Arena** | `1,000 × 512 B = 512 KB` | `20,000 × 512 B = 10.2 MB` (sharded across 32–64 Squads) | `< 12 MB` arena |
| **Hydrated Transcripts** | `K_active <= 16` lanes | Strictly proportional to active lanes (`K_active <= 256 × 32 KB = 8 MB`); 19,744 parked slots hold `0 B` in RAM (`zstd` blobs on disk) | `< 85 MB` total RSS @ 20k agents / 256 lanes |
| **Scheduler Dispatch** | Per-island queues | Intrusive `O(1)` / `O(log S)` bitset + prefix-trie ready queues (ZERO `O(N)` scans per tick!) | `< 5 µs` dispatch p99 |
| **Coordination Topology** | 1 Coordinator → 12 Islands | **2-Level Meta-Coordinator → 32–64 Regional Squads** with local Blackboards + local Bloom/SimHash Novelty + periodic cross-squad tournament migration | Zero blackboard bloat / zero mode collapse |
| **ASHA Hyperband Pruning** | 3 rungs (turns 4, 12, 24; ~66% savings) | **4-Rung Hyperband** (`20,000` 1-turn cheap/Flash probes → `4,000` → `800` → `160` frontier/heavy → `&le;64` finalists) | **~82–88% token savings** |
| **Durable State & WAL** | Single `state.db` SQLite WAL (50 ms / 64 events) | **Squad-sharded SQLite WAL (`squad_00..31.db`) OR Postgres state backend** + `zstd` blob compression + 200 ms / 512-event group commit | `> 25,000` events/sec sustained |
| **Decode Bandwidth** | 1–16 local slots | **Elastic Hybrid Compute Mesh:** Local Macs + Multi-Node vLLM/SGLang + Spot GPU workers + OpenRouter/Batch API (100–500 concurrent lanes) under one `--max-dollars` cap | 20k trajectories in **1–4 hours** |
| **Data/Query Pressure** | Single DataFusion/PG + Singleflight | **Precomputed Sketch / Rollup Cube** (resolves ~75% of Rung-0 probes in `<1 ms` from RAM!) + sharded Parquet workers / Postgres read replicas | `> 50×` DB load reduction |
| **Statistical Validity (`M = 100k`)** | 60/40 Vault + two-stage cap-64 BH-FDR | **3-Tier Nested Holdout (`Dev-Fast` → `InnerHoldout` w/ Deflated Winner's-Curse shrinkage `sqrt(2 ln N)` → One-Shot `Final Sealed Vault` for top `&le;16`–`64`)** + e-values / anytime-valid confirmation | Zero winner's-curse inflation at `M = 100,000` |

---

### 6. Flagship v0.3 Cartridges Built on `localrsi-kernel`

1. **`kernel-algo` (AlphaEvolve / ShinkaEvolve for Rust, MLX Metal & Triton Kernels):**
   - Agents mutate kernel source diffs inside isolated compile/benchmark sandboxes.
   - **Verifier:** Exact equivalence against reference oracle across 10,000 property-fuzzed tensors/inputs (0.0 tolerance for numerical mismatch beyond exact ULP bound!) + multi-shape p95 latency/memory benchmark on pinned hardware.
   - **Anti-Cheating:** Blocks dead-code elimination, cached-input lookup tables, and non-deterministic fast-math flags; hidden benchmark shapes live in the Sealed Vault!
2. **`software-factory` (Verified Autonomous Bug-Hunt, Refactor & PR Swarm):**
   - Hybrid `Search + Fleet`: 1,000+ agents hunt bugs/races/optimizations or process repo-wide migrations in APFS CoW / overlayfs worktrees with **Singleflight `sccache` build coalescing**.
   - **Verifier:** Hidden held-out test suite (invisible to authoring agents so they CANNOT hardcode/mock tests!), property/fuzz tests, static security/clippy gates, AND a **Stripped Adversarial Code Reviewer** seeing ONLY the git diff + spec (never the author's persuasive rationale!).
3. **`rl-env` (Autonomous RL Policy, Reward-Shaping & Curriculum Research):**
   - Evolves PPO/GRPO/SAC hyperparams, network topologies, reward-shaping terms, and curricula across Gymnasium / custom Rust/Python envs.
   - **Verifier:** Multi-seed IQM + bootstrap CI evaluated strictly on **unseen held-out environment seeds** + proxy-reward vs true-goal divergence detector (catches classic RL reward hacking!).
4. **`support-fleet` & `sales-fleet` (Continuous Fleet Mode with Calibrated Escalation):**
   - Uses `Mode::Fleet`, `1.93 GB/s` PII redactor, deterministic policy/compliance rule engines, strict **citation grounding** (0 invented prospect/policy facts), **calibrated abstention/escalation** (`abstain` > `hallucinate`), and **7–30 day delayed outcome ledgers** (zero-reopen CSAT / verified meetings) driving private LoRA distillation!

---

### 7. Opt-In Federated Open-Science Swarm (`Folding@home × autoresearch`)

- **Air-Gap Guarantee:** Enterprise & private datasets NEVER touch federation (`--allow-egress none` remains immutable default). Federation exists **exclusively** for public, hash-pinned open-science projects (`pretrain-research` on FineWeb/OpenWebText, `kernel-algo` on MLX/Triton, public scientific benchmarks).
- **Threat Model (Byzantine Internet Peers!):** Untrusted contributors could submit fabricated low BPB numbers, poisoned LoRA weights, or sybil-flooded junk.
- **Proposed Byzantine-Resistant Verification Protocol:**
  1. **Deterministic Seeded Execution Receipts:** Every submitted breakthrough includes `(genome_diff, seed, step_count, checkpoint_merkle_root, claimed_bpb)`.
  2. **Probabilistic + Mandatory Top-K Independent Spot Re-Verification:** Top candidates and a random `p_audit = 5%` of all submissions are re-executed independently by **2 distinct high-reputation verifier nodes** (never the submitter!). Exact/tolerance match required; mismatch permanently slashes submitter's trust score and quarantines their submissions!
  3. **Byzantine-Robust Gradient / LoRA Aggregation:** When pooling RLVR/LoRA updates across untrusted peers, prefer **receipt-verified trajectory sharing** (tiny ~50 KB trajectories re-verified deterministically by the coordinator!) over raw gradient averaging — and when averaging weights, require **coordinate-wise Trimmed Mean / Krum** + **mandatory Sealed Eval improvement gate** before publishing any new community checkpoint!
  4. **Sandboxed Zero-Trust Worker Execution:** Volunteer nodes only pull declarative genomes (YAML/JSON/restricted DSL) or sandboxed `monty`/WASM/containerized jobs — NEVER arbitrary untrusted pickle/Python execution!

---

## 8. Specific Questions & Stress-Test Prompts for Codex (`gpt-6.3-astra`)

Codex Astra — please tear into this RFC ruthlessly from a Principal Systems, Security, and Statistical ML standpoint. Specifically challenge:
1. **Online FDR & Temporal Autocorrelation (§2.1):** Between `SAFFRON`/`ADDIS`, entity-cohort disjoint windows, and **anytime-valid e-values / test martingales**, which is mathematically defensible on real longitudinal business warehouses where the same users appear every week? Give the exact math and failure cases!
2. **Double-Loop Falsifier Self-Synthesis (§1.2):** How can a self-synthesized `monty` falsifier subtly overfit the Honest Signal Corpus or become a Denial-of-Service / blind-spot vector? What stricter gate or simpler design beats it?
3. **Reality-Closed RLVR Credit Assignment (§1.1):** When `watch` outcomes arrive 30–90 days later, what is the exact mathematical risk of confounding model updates with exogenous regime shifts — and should delayed production outcomes train *LoRA weights directly* or first update *calibration/priors + GEPA* with strict gating?
4. **Causal Identification False Positives (§3):** Automated DiD/RDD/DML search across 1,000 agents is notorious for **specification-searching / p-hacking natural experiments**! How do we lock DiD/RDD/DML behind the Sealed Vault & pre-registered placebo batteries so an LLM swarm doesn't manufacture fake "L2 Causal" badges?
5. **Rust Kernel Extraction Hazards (§5):** Inspect our actual `crates/localrsi-types/` and `crates/localrsi-swarm/` code on disk! What concrete couplings in v0.1 will fight `localrsi-kernel` extraction, and what is the cleanest refactor path without breaking v0.1's `30 MB` RSS / `37 MB` binary discipline?
6. **20,000-Agent Scaling Bottlenecks (§5.3):** Which of our 20k numbers are unrealistic or hiding a secondary bottleneck (e.g., SQLite lock contention, Arrow IPC serialization, DataFusion spill, OpenRouter rate-limit oscillation, Winner's Curse on 20k `pretrain-research` configs)?
7. **Federated Open-Science Byzantine Attacks (§7):** Where can a clever attacker still game `p_audit = 5%` spot-checks or submit subtly backdoored `kernel-algo` / `pretrain-research` genomes? What makes federation safe enough for v0.3 vs what should be cut?
8. **Sequencing & Brutal Scope Cuts:** Give your concrete recommended release sequence (`v0.2.0` → `v0.2.5` → `v0.3.0`) with **hard Go/No-Go benchmarks** for each phase and name 2–3 things in this RFC that we should **deliberately cut or defer** to keep engineering depth at 10/10!
