# 12. Phase v0.2 Master Specification — Evidence Integrity, Online e-LOND, Delayed Outcomes, Causal Lock & Dossiers

| Field | Value |
| :--- | :--- |
| Status | **APPROVED — Jointly Co-Designed & Signed Off (Antigravity × Codex `gpt-6.3-astra`, Round 3c `VERDICT: APPROVED`)** |
| Supersedes | Round 1 Draft `10-V02-V03-MAXIMAL-RFC.md` (Part I), incorporating all accepted critiques from `10b-ASTRA-CODESIGN-REVIEW.md` and Round 3 audit patches 1–17, 27, 29–31 |
| Target Releases | **`v0.2.0`** (Evidence Integrity, Forecast Plumbing & Baseline Quality) and **`v0.2.5`** (Online e-LOND, Delayed Calibration/GEPA, Advisory Skills & Bounded Causal Pilot) |
| Governing Law | Agents search Discovery freely. Only the zero-LLM Gate holds statistical authority; only the durable coordinator triggers external effects; no learned verifier ever gains automatic veto power. |

---

## 1. Release Scope, v0.1 Prerequisites & Explicit Scope Cuts

### 1.1 `v0.2.0` — Evidence Integrity, v0.1 Repair Prerequisites & Forecast Plumbing

1. **Unify & Harden Gate/Ledger State Machine & Static Reuse Continuity:**
   - Enforce `Frozen -> Charged -> Evaluating -> Decided -> Published` with full-manifest digest comparison, non-resetting project family sequence (immune to directory renames, date flips, split seeds, or restarts), and atomic crash-safe recovery.
   - **Static Reuse & Crash Continuity (`04` VLT-53 amendment):** Allow one untouched static opening. Subsequent interactive looks require separately reserved independent evidence. Preserve overlap accounting alongside the non-resetting family sequence. Persist a lease-fenced plan digest, full sorted manifest, thresholds, ranges, and immutable decision. Retry returns the committed decision. Unknown openings are spent (consuming the slot with zero positive claims). Offline continuity is local-only without an independent append-only witness. Amend `VLT-53` accordingly before implementation.
2. **Fix v0.1 Reward, Pretrain Gate, Specialization & Benchmark Prerequisites Caught in Co-Design:**
   - **Outcome-Dominant Training Comparator (`reward.rs`, `trajectory.rs`, `train.rs`, `prompts.rs`):** Reject security cases before training eligibility. Require complete grounding and resolved mandatory checks for positive examples. Apply the versioned outcome-dominant ordering (`SecurityEvent < FalseClaim < Abstention < VerifiedClaim`, with process score breaking ties *only within the same outcome class*) consistently to selection, preference gaps, prompt scoring, and training rewards. Test every process-score extreme. Preserve historical mixed totals exclusively for v1 replay.
   - **Pretraining Gate Isolation & Integrity (`template.rs:732-944`):** Spawn a dedicated fresh supervised Gate worker for `pretrain-research` Sealed evaluation and preserve the worker list digest separately. Commit stable corpus lineage, split, run, backend, base steps, policy, alpha, environment, baseline, tests, and ordered finalists. Distinct empty freezes record `M` without a look or conflict. Threshold changes cannot recertify existing evidence. Remove CLI `bh`. Require exact ordered receipts, matching baseline receipts, immutable read capabilities, matching locks, seeds, versions, byte counts, status, and finite in-range statistics. Reject the entire malformed batch.
   - **Pretraining Statistical Test (`runner.py:302-347`, `eval_gate.py:432-474`):** Freeze evaluation context and byte alignment. Use independent source/document clusters and fresh training seeds. For preregistered capped paired improvements $D_g \in [-B, B]$ under the nonpositive-mean null, use:
     $$p = \exp\!\left[-\frac{G\,(\bar{D}_+)^2}{2 B^2}\right].$$
     Refuse one-cluster certification. Separate conditional-seed and across-seed uncertainty. Uncapped corpus BPB remains descriptive without a justified test.
   - **Exact Capacity-Bounded Accounting & Durable Command Idempotency (`core/hyps.rs`, `core/state.rs`):** Mandatory from `v0.2.0` (see `13-V03-KERNEL-20K-MASTER-SPEC.md` §2.2). Replace silent `false` cap collisions with `New | Duplicate | CapacityExceeded` (blocking display on pressure!) and persist durable command idempotency `(run, actor, command_id, payload_digest, ack)` so retries after 64 commands never re-execute.
   - **Specialization Comparison & B1 Scoring Blockers (`gate.rs:271-281`, `pipeline.rs:944-950`, `b1.rs:480-505,847-864`):** Implement durable frozen paired comparisons and `Gate::compare` before claiming operational specialization. Implement real-model predicate grading and `G-B1-05`/`07`/`09` instrumentation before release scoring. Version B1 scoring for online decisions without silently applying legacy BH truncation. Unmeasured gates cannot pass.
3. **Wire End-to-End Forecast Enrollment (`compile -> predict -> mature -> score -> replay`):**
   - Enrollment is explicit for predictive programs (`PredictionSpec` at `localrsi compile`: target, estimand, predictive distribution type, horizon, unit, baseline, release lag, outcome query, versioned availability contract). Nonpredictive programs retain drift monitoring.
   - Recompute program identity and persist source binding. Verify `prediction -> program -> hypothesis -> source receipt -> frozen author/auditor steps` inside a trusted broker. Missing links block learning. Remove certificate values, Gate outcomes, and winner identity before any model-facing task generation.
   - Upgrade `watch` settlement queue from oldest-1,000 FIFO to fair per-program due queues (`next_attempt_at`), bounded retries, watermark checks, and explicit `pending | mature | censored | disputed | superseded` states. Chain versioned settlements to drafts. Identical deliveries are idempotent. Transient failures cannot stop unrelated due work. Conflicting late updates quarantine the observation and invalidate dependent calibration versions.
4. **Zero-Trust Discovery-Only Interactive Dossier (`report.html`) & Staged Offline Bundle Verifier (`localrsi verify`):**
   - Prohibit operator text, hidden benchmark shapes, split secrets, outgoing network traffic, and interactive recomputation of sealed decisions. Escape by output context (strict text-only DOM rendering / zero external CDN).
   - Ship a `<= 500 KB` summary plus paginated local evidence (Discovery-only exploratory sensitivity sliders, clearly labeled exploratory, zero row-level or differencable Sealed summaries, zero raw prompts/secrets).
   - Commit canonical evidence, negative decisions, and environment locks to a witnessed ledger head (domain-separated BLAKE3 Merkle commitments + external pinned Ed25519 root).
   - Staged offline verifier (`1. Integrity -> 2. Signer Trust -> 3. Ledger Continuity -> 4. Statistical Recomputation`) reports each verification stage independently, executes no untrusted code, mutates no production ledgers, recomputes only on authorized immutable inputs without additional Gate disclosure, and publishes verification time by corpus size.

### 1.2 `v0.2.5` — Online e-LOND, Delayed Outcomes, Advisory Skills & Bounded L2 Causal Pilot

1. **Online Multiple-Testing Family Ledger** (Batched `e-LOND` + Independent Clusters / IPW Test Supermartingales).
2. **Production Outcome Dispatch:** Stable-regime calibration refitting (`>= 100` mature units), pre-registered CUSUM regime-shift alarms (`<= 1%` false alarms/program-year), and opt-in prospective GEPA prompt challengers (zero direct production-to-LoRA gradients).
3. **Advisory-Only Skeptic Skill Proposals:** Append-only `SkillLedger`, declarative bounded predicates from a closed library (plus strictly sandboxed `monty` prototyping), evaluated on hidden fresh non-Vault families; promotion to blocking happens **only** via a reviewed, versioned verifier release.
4. **Bounded L2 Causal Pilot (`localrsi-causal`):** Preregistered, externally documented Staggered DiD and Sharp RDD behind the Intersection-Union TOST Conjunction Lock + Lifetime 1% FWER cap; Cross-Fitted AIPW DML ships as **L1 Adjusted Association** by default.

### 1.3 Deliberate v0.2 Cuts (Protected Depth)

- **CUT:** Self-modifying blocking falsifiers (auto-promotion via 1 shadow run + click).
- **CUT:** Direct production-outcome gradients into LoRA weights (RFT/DPO/Dr.GRPO remain strictly on independently truth-labeled synthetic or `InnerHoldout` tasks).
- **CUT:** Unsupervised "causal badge factory" (automatic fuzzy RD, standalone L2 DML without external identification, one-command live A/B deployment).

---

## 2. Online Multiple-Testing Protocol (Longitudinal Dependence Safe)

### 2.1 Why Naive `SAFFRON`/`ADDIS` Are Banned on Repeated-User Warehouses

Under persistent user/segment latent factors $Z_{j,t} = \sqrt{\rho} U_j + \sqrt{1-\rho}\epsilon_{j,t}$, selecting the maximum of $m = 1,000$ segments in Month 1 and re-testing in Month 2 at $u = 0.001$ yields a **63.23%** false-positive rate at $\rho = 1$ even when every Month 2 row has a brand-new primary key. `SAFFRON` and `ADDIS` require conditional superuniformity + independence/conservativeness assumptions violated by longitudinal entity correlation and discrete p-value piles.

### 2.2 The Mandatory v0.2.5 Protocol (Batched `e-LOND`)

Every project owns one durable append-only **Scientific Family Registry** spanning all squads, templates, and dataset aliases:

1. **Immutable Pre-Mining Scientific Plan:** Before mining, register reporting scope and canonical claim identity. Freeze component map, assignment mechanism, estimand, direction, effect floor, eligibility, code, seed, immutable snapshot, availability watermarks, stopping rule, horizon, evidence method, and expiry. Require `event_ts < cutoff - embargo` and `available_at <= decision_time`. Purge overlapping label horizons. Late data creates revisions. Unchanged claims earn credit once.
2. **Exact Discovery Accounting & Batch Commitment (`b = 1, 2, ...`):**
   - Distinguish exact `M_run`, cumulative `M`, and preregistered finalist cap `m_max <= 64`. Discovery screening uses `min(0.05, m_max / M_run)` for nonempty runs. The online denominator remains `64` including padding. Any configured `M_max` is an operational admission limit, never permission to truncate accounting.
   - Each non-empty frozen batch reserves exactly `64` slots sorted by canonical study ID (unused slots padded with $E = 0$; aliases collapsed before allocation; full $M$ manifest logged separately).
3. **Pre-Read Level Allocation, Adaptive Validity & Rejection Invariant (Conservative Batched `e-LOND`):**
   - For $j = \lfloor \log_2 b \rfloor$, set the dyadic spending weights $\gamma_b = \frac{1}{2^j (j+1)(j+2)}$ ($\sum_{b=1}^\infty \gamma_b = 1$).
   - Let $r_b$ be the irreversible count of prior rejections durably committed **before** batch $b$ reserves its slots (concurrent batches may use stale lower counts; zero intra-batch earnings).
   - Freeze the per-slot level before reading confirmation data:
     $$a_b = \min\!\left\{1,\ \frac{q \gamma_b (1 + r_b)}{64}\right\}, \qquad q = 0.05.$$
   - For every adaptively selected slot require $\mathbb{E}[\mathbf{1}_{\{H_{bi}\text{ true}\}} E_{bi}] \le 1$, accounting for all prior releases, steering, selection, and censoring. Failed, missing, ineligible, and invalidated slots receive $E = 0$. Reject iff $E \ge 1/a_b$ and every frozen gate passes. Publish whole batches atomically. Never recycle slots or allocate by completion order. Report expected FDP separately from mFDR and pooled empirical error.
   - *Honest Power Disclosure:* During a discovery drought, $a_b$ decays ($3.91 \times 10^{-4}$ at $b=1$ down to $4.88 \times 10^{-6}$ at $b=10$ with $r_b = 0$). No valid procedure provides perpetual free purchasing power under arbitrary dependence.
4. **Permitted Confirmation Evidence Mechanisms (Otherwise `monitor_only`!):**
   - **Mechanism A — Fresh Disjoint Connected-Component Clusters:** Partition entire connected components of `(account, household, store, exposure, duplicate)` links; allocate untouched sealed components once; quarantine cross-links; confirm fixed-look conditionally valid p-value via $E = \mathbf{1}\{p \le a_b\} / a_b$.
   - **Mechanism B — Recurrent-User Randomized Assignment Test Supermartingale:** Require fresh conditionally randomized assignments ($\pi_t \in [\epsilon, 1-\epsilon]$ logged before outcome realization), consistency, complete outcomes ($Y_t \in [0, 1]$), no interference, synchronized non-overlapping blocks, and the stepwise conditional null $\Delta_t \le \delta$. Lock bets $\lambda_t \in [0, 1]$ before assignment:
     $$X_t = \frac{A_t Y_t / \pi_t - (1 - A_t) Y_t / (1 - \pi_t) - \delta}{1/\epsilon + |\delta|}, \qquad E_n = \prod_{t=1}^n (1 + \lambda_t X_t).$$
     Use the equal mixture of four wealth processes ($\lambda \in \{1/8, 1/4, 1/2, 1\}$) starting at one, stopped at first crossing $E_n \ge 1/a_b$ or expiry. Prohibit partial-return peeking. Record conservatively rounded stopped evidence. Shared shocks require justified assignment modeling or abstention. Unsupported panels remain `monitor_only` (no confirmatory FDR badge!).
5. **Denominator Preservation & Legacy Replay Compatibility:** Append every batch decision (including rejections/negatives) atomically once. Retiring a belief updates status only — filtered subsets ("active beliefs only") carry no inherited FDR guarantee and MUST render the full family horizon & denominator alongside filters. Retain v0.1 `Look::new`/`adjust` solely for legacy replay (never mixed into the `e-LOND` family ledger).

---

## 3. Advisory-Only Skill Synthesis & Verifier Battery Governance

1. **Append-Only `SkillLedger` & Mandatory-Check Isolation:**
   - Persist an append-only `SkillLedger` containing `digest`, `kind`, `applicability`, `provenance`, `evaluation_version`, `status`, and `audit_digest`.
   - Freeze the mandatory battery at run start. Require unique exact-set receipts `(battery_version, check_id, input_hash, result)` and reproduce all five historical checks.
   - Reserve mandatory capacity. Mandatory failures block certification. Skeptic-proposed checks live strictly in `status = advisory` (`Shadow`) and NEVER alter candidate ranking, RLVR training pairs, or Vault certificates. Excess advisory work increments a coverage counter.
   - Only reviewed releases with independent tests and rollback may add blocking checks (`battery_version`).
2. **Closed Declarative Predicate Language & Hostile Prototyping Envelope:**
   - Prefer typed declarative predicates over units, join cardinality, conversion timestamps, and provenance (`Missing metadata -> Unknown`, never `Pass` or auto-veto).
   - Reject unrestricted loops, recursion, joins, strings, and raw-row output. Enforce AST/input/fuel limits, process-group termination, and digest quarantine.
   - Any experimental `monty` skill runs in a fresh supervised subprocess with zero FS/net/clock/creds/shared-cache, `<= 64 KiB` source, `<= 32 MiB` alloc, process-RSS enforcement, `<= 50 ms` CPU, `<= 100 ms` wall, `<= 256 B` fixed-schema output, and strict per-run advisory budget (`<= 2` workers, `<= 2` checks/candidate, `<= 100` CPU-sec/run, bounded queue `128`).
3. **Anti-Overfitting Multiplicity Budget & Zero-Vault Isolation:**
   - **ZERO Vault-derived examples, decisions, or artifacts** may ever enter skill generation, evaluation, caches, or rewards (verified by differential Vault-perturbation test!).
   - For $K$ frozen statistical claims including combined-battery and subgroup claims, require zero false rejections on at least $\lceil \log(0.05 / K) / \log(0.99) \rceil$ independent representative honest datasets per claim (`K = 100` requires `757`; `K = 101` requires **`758`**). Draw hidden families after candidate freeze, retire them after use, and return delayed aggregate feedback only.

---

## 4. Delayed Production Outcomes (Calibration, Regime Shifts & Prospective GEPA)

1. **Calibration Partition Separation & Conformal Guarantees:**
   - Calibration uses a distinct untouched partition, excluded from fitting, tuning, selection, and validation. Classical ML retains **`36 / 12 / 12 / 40`** (`Fit / Calibration / Validation / Sealed`).
   - Use integer conformal rank `ceil((n + 1) * 0.8)` and refuse fewer than `100` eligible units. Exchangeability is required for split-conformal coverage; repeated entities require independent representatives. Temporal coverage is horizon-specific and approximate, measured prospectively. Define any `b_k` estimator, calibration population, and update rule before enabling it.
2. **Proper Scoring Rules & Missingness Bounds:**
   - Score matured forecast vintages using **Interval Score** ($u - l + \frac{2}{\alpha}[(l-y)_+ + (y-u)_+]$), **Pinball loss**, **CRPS**, or **Brier score** paired against a locked naive baseline (`realized / claimed` ratio & direction are diagnostics only).
   - Log all eligible vintages including abstentions, exposure, propensity, intervention, snapshot, and model versions. Evaluate by predetermined forecast vintage maturity cut. For bounded loss in $[0, 1]$ with unresolved fraction $m$, compute worst-case full-mean interval $[(1-m)\bar{L}_{\text{obs}},\ (1-m)\bar{L}_{\text{obs}} + m]$; block promotion whenever worst-case missingness reverses the decision. Unbounded losses require complete outcomes or a justified missingness model.
3. **Regime-Break Detection & Delayed-Learning Eligibility:**
   - Maintain a pre-registered calendar of interventions + negative-control series.
   - Standardize baseline-adjusted CUSUM loss $C_t^\pm = \max(0, C_{t-1}^\pm \pm z_t - 0.5)$ on non-overlapping mature blocks using frozen preperiod scale and calibrate jointly across horizons to `<= 1%` false alarms/program-year. PELT localizes retrospective breaks only.
   - **Mature + Stationary:** Update per-(program, horizon, regime) calibration once `>= 100` independent mature units accrue.
   - **Regime Shift / Intervention / Schema Change / Unknown Exposure:** Unknown exposure, missing scale, or historical sealed overlap blocks transfer. Mark belief `challenged`, partition timeline, suspend transfer, start new calibration version after review (NEVER create negative DPO/GRPO pairs!).
   - **Persistent Stationary Weakness** (`2` consecutive eligible blocks with coverage below floor or loss `> 110%` of positive baseline): Freeze **one challenger per cycle** and queue aggregated non-Vault error categories to an opt-in **Prospective GEPA Challenger**, evaluated using identical prospective shadow units **only when predictions cannot affect outcomes** (otherwise cluster-randomized intention-to-treat evaluation is mandatory) across `2` untouched cohorts (`>= 200` independent units each, `>= 99%` settlement, embargo `>= max_horizon + lag`, cluster/time-block intervals with one-sided `97.5%` lower CI bound `> 2%` paired loss reduction in both cohorts, coverage within `±2 pp`, zero unsafe-action regression). Consume failed cohorts. Register repeated superiority claims under §2.
4. **Zero Direct Production-to-LoRA Gradients (Through v0.3.0):** Production outcomes may select synthetic task classes for local replay, NEVER inject raw production losses directly into LoRA weights.

---

## 5. Preregistered L2 Causal Lock (`localrsi-causal`)

### 5.1 Crate Isolation Boundary (`02` ARC-01–05, `03` §1)

`localrsi-causal` is a **pure estimator crate** depending internally **only on `localrsi-types`**. Zero Vault, SQL, data-fabric, inference, or swarm dependencies are permitted. `localrsi-cli` injects its implementation through a reviewed typed contract. Only the zero-LLM Gate authorizes confirmation and badges. Enforce transitive dependency prohibitions in CI (`scripts/check_workspace_invariants.py`).

### 5.2 Two Locks, Selection/Refusal Rules, Intersection-Union Conjunction & Lifetime 1% FWER

1. **Pre-Search Design Registration:** An independent design owner registers external policy/threshold provenance, assignment & interference cluster units, causal graph, outcome family, estimand, and material effect $\delta$. Agent-discovered cutoffs without external provenance stay exploratory.
2. **Pre-Confirmation Single-Spec Freeze & Variant Accounting:**
   - Register every variant before measurement, including failed fits and discarded arms. Resolve aliases centrally.
   - Select ONE primary specification per estimand on Discovery alone; freeze assignment, population, windows, exclusions, missingness, nuisance learners, weights, tolerances, normalized AST, feature DAG, cohort map, support rules, bandwidth/placebos/margins, clustering, seeds, all controls, and signed review. Keep entire assignment clusters and histories together on one side of the split.
   - Any changed plan requires fresh evidence. Release no interim placebo results. If any of $K$ variants can win, use $\min(1, K \cdot \min_j p_j)$ or a valid locked joint test. No post-failure L1 fallback. Label L2 **"quasi-experimental candidate under stated assumptions"**.
3. **Identical Battery on Discovery & Once Inside Vault (Intersection-Union Conjunction):**
   - Primary directional null: $H_0: \theta \le \delta$ (`p_primary`).
   - Every required placebo $d_k$: Two One-Sided Equivalence Tests (TOST) against prespecified material margins $m_k$ (e.g., $\delta/4$): $p_{\text{eq},k} = \max(p_{d_k \le -m_k}, p_{d_k \ge m_k})$.
   - Conjunction p-value (valid under union null with zero independence assumption):
     $$p_* = \max(p_{\text{primary}}, p_{\text{eq},1}, \dots, p_{\text{eq},K})$$
     (`p_* = 1.0` on any hard failure, support violation, or non-convergence!).
4. **Separate Lifetime 1% L2 FWER Cap & Tail Validity:**
   - In addition to the §2 `e-LOND` slot threshold, every L2 badge MUST satisfy $p_* \le 0.01 \gamma_b / 64$ — bounding the lifetime probability of *even one* false statistical L2 conjunction to `<= 1%`.
   - *Numerical Tail Reality:* Batch-one L2 requires $p_* \le 0.01 \times 0.5 / 64 = 0.000078125$, which is **unreachable with 10,000 plus-one Monte Carlo draws** (floor $1/10{,}001 \approx 0.0001$). Unsupported tails MUST remain report-only.
5. **Design-Specific Pilot Rules & Negative Controls:**
   - **Staggered DiD (Callaway–Sant'Anna):** Never-treated or not-yet-treated controls outside anticipation exclusions, fixed cohort weights, `>= 4` pre-periods, simultaneous lead equivalence bands, in-time placebo, in-space placebo respecting adoption strata, negative outcome, exchangeability justification for permutations, and cluster-robust SEs (`>= 50` independent clusters, `>= 20`/arm, no cluster `> 10%` weight). Reject concurrent differential interventions and spillovers.
   - **Sharp RDD (Calonico–Cattaneo–Titiunik):** External assignment rule, triangular local linear at Discovery-locked $h$ with fixed quadratic bias fit, directional stability bounds across `{0.5h, h, 1.5h}`, density & covariate continuity equivalence margins, 2 placebo cutoffs, and mandatory refusal for manipulation, competing jumps, or inadequate distinct support.
   - **Cross-Design Screens:** Apply independent-assignment-cluster screens across designs and require justified multiway inference for residual common shocks.
   - **Cross-Fitted AIPW DML (`L1 Adjusted Association` default):** Pretreatment-only covariates, 5 component-disjoint forward-only folds, fold-local transforms, nested tuning, effective sample size & nuisance diagnostics, doubly-robust score $\hat{m}_1 - \hat{m}_0 + \frac{A(Y-\hat{m}_1)}{\hat{e}} - \frac{(1-A)(Y-\hat{m}_0)}{1-\hat{e}}$, and strict `[0.05, 0.95]` positivity check (no silent population trimming!).
   - **L3 Experiment Spec Export:** Outputs assumption-dependent design (cluster size, ICC, allocation, attrition, corrected $\alpha$, SRM & ITT diagnostics — never an unconditional "exact N" claim).

---

## 6. Hard v0.2 Go/No-Go Release Gates (`PREREG.toml`)

**Binding Benchmark Contract:** All existing `06` gates remain binding. Commit `PREREG.toml` before scoring. Use quiet release-build `R-MAC` and `R-LINUX` hosts, five runs unless explicitly overridden, worst-run resource measurements, and all statistical seeds. Publish failed runs, raw counts, distributions, and confidence bounds. Missing evidence is **NO-GO**. Disable failed optional profiles. Online certification requires joint evidence-and-ledger acceptance. The 20k claim (see `13`) requires scientific quality, recovery, bounded spend, and throughput demonstrated together.

| Release | Deliverable | Pass every applicable condition |
| :--- | :--- | :--- |
| **v0.2.0** | Evidence integrity and forecast plumbing | 100% of 1,000 frozen replay fixtures agree on historical rewards and decisions. Zero positive decisions across 10,000 malformed, mismatched, duplicate or partial receipts. Zero premature effects, uncharged reads, duplicate charges or state divergence in ≥200 process kills spanning every Gate transition plus simulated power loss at each durability boundary. Include empty pretrain freezes, threshold changes, command eviction and conflicting settlements. |
| **v0.2.0** | Security and baseline quality | B1 on ≥250 datasets across ≥5 seeds. Pooled false fraction <5%, one-sided 95% upper bound <10%, genuine recall ≥60%, trap catch ≥90%, post-block grounding 100%, zero injected-claim certifications and zero Vault sentinels outside the Gate. Repeat 10,000 hostile advisory jobs with zero host failures or unauthorized reads. Require an end-to-end CLI compile → predict → mature → score → replay fixture for 30, 60 and 90 days. |
| **v0.2.0 and later** | Preserve local efficiency | Same-host, same-feature pre/post measurements. At 1,000 agents and 16 lanes, worst of five 10-minute runs <50 MB RSS and ≤5% over the matched baseline. For a 30.03 MB baseline that is ≤31.53 MB. Stripped binary <40 MB and ≤1% over baseline, with 37 MB as a tracked goal. Cold start p95 <30 ms, scheduler overhead p99 <5 ms, warm RSS growth <1 MB/h over 6 h. No change to `AgentSlot` size or alignment. |
| **v0.2.5** | Online family and causal lock | Run the stream suite below. Zero certifications for unsupported dependency structures and zero successful post-freeze edits in 10,000 variant, alias, retry and split attacks. For each enabled L2 design, ≥10,000 independent null studies with 1,000 proposals each, one-sided 95% exact upper bound ≤1% on any false badge per study, and ≥60% power on separately locked, adequately powered identified alternatives. Leave designs without justified tails report-only. |
| **v0.2.5** | Delayed feedback and advisory skills | Replay ≥10,000 synthetic program histories spanning 30–90 day lags, selective labels, backfills, directed interventions and abrupt/gradual shifts. Zero transfers from ineligible cohorts or direct production gradients. Stationary alarm rate ≤1% per program-year and ≥90% detection within five mature blocks for planted persistent 3-SD shifts. Stable 80% interval coverage within ±2 points at ≥2,000 independent evaluation units per declared slice. Require the §3.3 joint error bound, ≥95% trap recall on ≥500 fresh trap families and zero changes to blocking outcomes from shadow mode. |

**Stream suite.** Use 200,000 independent simulated histories per scenario, each with 104 weekly batches. Include all-null, mixed effects, persistent user correlation $\rho=0,.5,.9,1$, shared shocks, adaptive segment choice, overlapping labels, optional stopping, incomplete batches and deliberate ledger restarts. Separate valid randomized or independent-cluster streams from those that must abstain. For each of ≤20 preregistered scenario/end-point pairs measure mean FDP at the horizon or at a prespecified adaptive stopping time. Require the simultaneous one-sided Hoeffding upper bound $\overline{\mathrm{FDP}}+\sqrt{\log(20/.05)/(2n)}\le.055$. At $n=200{,}000$ the margin is .00387. The .005 tolerance is a simulation regression threshold. The analytic target remains .05. Require ≥60% power in eligible positive controls with a locked conditional standardized effect of 8 standard errors at maturity and ≥99% eligible-batch completion. A policy that always abstains fails.

*(Exact Hoeffding margin at `n = 200,000`: `sqrt(ln(20 / 0.05) / 400_000) = 0.00387023`, matching the `.00387` rounded value above.)*

---

## 7. Agentic SDLC Execution Contract (`03` §1, `02` ARC-04, `09` §0)

Before implementation begins on any v0.2.0 or v0.2.5 workstream:
1. Land reviewed contract-change notes for every new crate (`localrsi-causal`), workspace edge, wire schema, CLI command/flag change, hash domain, and SQLite/PostgreSQL migration.
2. Update `01-PRD-FR-NFR.md`, `02-ARCHITECTURE.md`, `03-CRATE-CONTRACTS.md`, `07-SPEC-REVIEW.md`, and `scripts/check_workspace_invariants.py` consistently before merging code.
3. Assign stable requirement IDs, owning workstreams, dependencies, and executable acceptance tests to every deliverable.
4. **Never edit published migrations** — always append strictly ordered, forward-versioned migrations with legacy replay readers intact.

---

## 8. Fleet Oversight Addendum — Anti-Claudish Wire Law, `RuleProvenance` & Commander Digest

*(Added jointly as binding architectural invariants across `v0.2.5+` and `v0.3.0`, directly addressing emergent inter-agent jargon, ghost bureaucracy, and audit-legibility failures observed in large multi-agent fleets.)*

1. **Mandatory `RuleProvenance` on Every Refusal, Prune, Quarantine, or Veto:**
   - Every blocking or filtering action across Discovery, Skeptic audits, `SkillLedger`, Gate, and `watch` MUST attach a typed `RuleProvenance { rule_id, rule_version, spec_ref, policy_digest }` pointing to a **human-reviewed, versioned rule** in the compiled release or signed project policy.
   - Advisory rules proposed by agents (`status = advisory`) cannot construct a blocking `RuleProvenance` token at the type level — making "ghost bureaucracy" (an agent inventing a rule and enforcing it against humans or other agents) unrepresentable.
2. **Deterministic Oversight Auditor (`localrsi audit-run <run-id>`):**
   - Zero-LLM structural audit over the single-writer event journal and `RuleProvenance` log, producing a concise **Oversight Digest** (JSON + section in `report.html`): rule-trigger breakdown by `RuleProvenance`, circular retry/delegation loops, abnormal rejection or abstention spikes, rule-evasion clustering (e.g., repeated invalid lineage/AST probes), verbosity/token inflation, and spend anomalies.
   - Runs offline in milliseconds on any frozen run bundle without reading raw agent chatter or invoking an LLM.
3. **Commander MCP Surface (`localrsi serve --mcp`):**
   - Exposes a bounded, typed **Commander MCP server** so a human operator (or their primary coding/research agent) can launch a campaign from a signed `ResearchTemplate` spec, inspect the **Oversight Digest** (certified claims, statistical receipts, `RuleProvenance` summary, anomaly flags, spend), and issue audited `ControlCommand`s — never exposing unbounded raw inter-agent chatter or Vault rows over MCP.

