# Statistical Rigor, Verification & Local RLVR Rules

## 1. Anti-P-Hacking & Scientific Verification (`localrsi-verifier`)
- All p-values MUST preserve scientific precision (never round `1e-12` to `0.0`).
- Reject non-finite floats (`NaN`, `+/-Infinity`) at every JSON boundary (`serde` serialization must fail or normalize cleanly—never emit invalid JSON).
- Multiple-testing adjustment: Vault certification MUST apply Benjamini-Hochberg FDR calibrated to `M = total_hypotheses_tested` across the entire swarm, not just the finalists.
- Built-in Skeptic checks MUST deterministically test:
  1. **ETL / Ingestion Outage Check:** partition row-count cliffs, null-rate spikes, duplicate PK surges coinciding with anomaly window.
  2. **Simpson's Paradox Check:** top confounding strata sign-reversal test.
  3. **Leakage & Naive-Baseline Check:** reject features correlated with future target timestamps or models failing to beat seasonal/majority baselines out-of-sample.
  4. **Numeric & Fraction Grounding:** every number, scientific notation value (`3.75e-7`), scaled value (`$4.75M`), and ratio (`a/b`) cited in reports must reconcile against verified tool receipts.

## 2. Exact MILP & Numerical Stability
- Any HiGHS MILP solve MUST validate exact integer/decimal feasibility after rounding (never trust `1e-6` solver tolerance on `>= 10^6` scaled coefficients; scale rows by powers of 2 and apply lazy cuts if rounded solutions violate exact bounds).
- Conformal prediction intervals (`coverage_80_pct`) MUST be calibrated strictly out-of-sample (nested/OOF on train split, never on `y_val`).

## 3. Composite Deterministic RLVR Reward (`localrsi-specialize`)
- Zero neural reward model required: rewards are computed strictly from deterministic verifiers (`r_sql`, `r_tool`, `r_grounding`, `r_skeptic`, `r_vault`).
- Hardware-Adaptive Tiers (`localrsi-probe`) MUST enforce conservative unified-memory / VRAM ceilings so local training never triggers OS swap thrashing or Metal 5-second command-buffer timeouts.
