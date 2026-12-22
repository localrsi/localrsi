# Statistical Rigor, Verification & Local RLVR Rules

## 1. Anti-P-Hacking & Scientific Verification (`localrsi-verifier`)
- All p-values MUST preserve scientific precision (never round `1e-12` to `0.0`).
- Reject non-finite floats (`NaN`, `+/-Infinity`) at every JSON boundary (`serde` serialization must fail or normalize cleanly—never emit invalid JSON).
- Multiple-testing adjustment: two stages, calibrated to `M = total_hypotheses_tested` across the entire swarm and all earlier runs on the same Vault, never to the finalists alone (`05`, section 5).
  1. **Discovery screen:** at most 64 finalists with Discovery `p <= min(0.05, 64 / M_run)`, chosen from Discovery results only and frozen by hash before the Vault opens.
  2. **Vault confirm:** Benjamini-Hochberg on Vault p-values. Look `k` at a Vault uses level `alpha / 2^k`, with denominator `min(M, 64)` for the first look and the full cumulative `M` for every later one. `k` and `M` come from `vault-ledger.db`, never from a flag.
  - Falsifier, direction and minimum-effect failures set `p = 1` BEFORE the correction. Never drop findings after it.
- **`statrs::stats_tests` is banned** (CI checks imports). Fisher exact is our own log-space code, and so is Mann-Whitney U with its asymptotic log tail: the `statrs` versions were found to return wrong or underflowed p-values. `statrs` distributions may be used where `05` section 2 allows it.
- Built-in Skeptic checks MUST deterministically test:
  1. **ETL / Ingestion Outage Check:** partition row-count cliffs, null-rate spikes, duplicate PK surges coinciding with anomaly window.
  2. **Simpson's Paradox Check:** top confounding strata sign-reversal test.
  3. **Leakage & Naive-Baseline Check:** reject features correlated with future target timestamps or models failing to beat seasonal/majority baselines out-of-sample.
  4. **Numeric & Fraction Grounding:** every number, scientific notation value (`3.75e-7`), scaled value (`$4.75M`), and ratio (`a/b`) cited in reports must reconcile against verified tool receipts.

## 2. Exact MILP & Numerical Stability
- Any HiGHS MILP solve MUST scale rows by powers of 2, round, then check every row and bound in exact integer arithmetic (never trust `1e-6` solver tolerance on `>= 10^6` scaled coefficients). If the rounded solution violates an exact bound, repair it with cuts and solve again, at most 50 rounds, then return `Unverified` with no solution. Reported values are recomputed exactly, never read from the solver (`05`, OPT-01 to OPT-08).
- Conformal prediction intervals (`coverage_80_pct`) MUST be calibrated strictly out-of-sample (nested/OOF on train split, never on `y_val`).

## 3. Composite Deterministic RLVR Reward (`localrsi-specialize`)
- Zero neural reward model required: rewards are computed strictly from deterministic verifiers (`r_sql`, `r_tool`, `r_grounding`, `r_skeptic`, `r_vault`).
- `r_vault` is computed on `Partition::InnerHoldout` or on synthetic databases with planted truth, NEVER on `Partition::SealedVault`. A training run records zero Vault reads.
- `workers/rlvr-mlx` implements its own GRPO / Dr. GRPO loss in MLX. Never use `mlx-tune`'s GRPO trainer and never pass it `loss_type` or `beta` (`05`, TR-32). `mlx-tune` may load models and add LoRA layers.
- Multi-Mac training: Mode A is async LAN rollouts on any Macs. Mode B is data-parallel LoRA over JACCL and needs Thunderbolt 5 on every Mac (M4 Max, M3 Ultra or later); a 192 GB M2 Ultra has Thunderbolt 4 and uses Mode A. Sharding a model for training is out of scope.
- Hardware-Adaptive Tiers (`localrsi-probe`) MUST enforce conservative unified-memory / VRAM ceilings so local training never triggers OS swap thrashing or Metal 5-second command-buffer timeouts.
