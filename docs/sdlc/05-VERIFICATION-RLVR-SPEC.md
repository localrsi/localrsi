# 05. Verification, Model Specializer and RLVR Specification

| Field | Value |
| :--- | :--- |
| Status | Reconciled in the Phase 3 review (`07-SPEC-REVIEW.md`) |
| Owns | Statistical tests, attribution, multiplicity, falsifiers, MILP checks, numeric grounding, reward, conformal calibration, specializer, training tiers |
| Implements | FR-044, FR-046, FR-048, FR-051 to FR-077, FR-080, FR-081, FR-083; NFR-004, NFR-019 to NFR-024, NFR-029, NFR-034 |
| Crates | `localrsi-verifier`, `localrsi-specialize`, training parts of `localrsi-cluster`, `workers/rlvr-mlx`, `workers/rlvr-cuda` |
| Depends on | `01` for tiers, memory rules and D-1 to D-12; `04` for partitions, the Vault Gate and the ledger |

**MUST**, **MUST NOT**, **SHOULD** and **MAY** are normative. Rule IDs (`NUM-*`, `ST-*`, `AT-*`, `MT-*`, `FB-*`, `OPT-*`, `GR-*`, `RW-*`, `TR-*`, `CP-*`, `SP-*`, `MEM-*`) go in test names.

## 0. Evidence basis

**[tested]** means run on 2026-12-22 in a throwaway script outside this repository. **[source]** means read in the published source of the named version. Everything else is design and must be proven by the tests in section 14.

| # | Finding | Consequence |
| :--- | :--- | :--- |
| E-1 | **[tested]** `statrs` 0.19.1 `fishers_exact`, two-sided, is wrong for larger tables. For `[600,400,500,500]` it returns 0.482; the true value is 8.45e-6. For `[500,0,0,500]` it returns **-7.1e-14** | ST-10: own log-space implementation. `statrs::stats_tests` is banned (ST-22) |
| E-2 | **[tested]** `statrs` `mannwhitneyu` returns exactly `0.0` for well-separated samples where the true value is 4.8e-67. It computes `1 - cdf(z)` | ST-20: own log-tail implementation (ST-22) |
| E-3 | **[source]** `statrs` 0.19.1 has no Welch, two-proportion, Wilson, OLS, Pearson or Spearman function. Its survival functions `sf` for the normal, t, chi-square and F distributions are accurate far into the tail **[tested]** | Use `statrs` for distributions, not for tests |
| E-4 | **[tested]** With default tolerances, 37 of 150 random knapsacks with coefficients from 1e6 to 1e9 gave a HiGHS solution that broke its own constraint after rounding | OPT-01 to OPT-08 |
| E-5 | **[source]** `mlx-tune` 0.6.0 `GRPOTrainer` prints `loss_type` and `beta` but applies neither. It always divides by the group standard deviation and has no KL term and no clipping | TR-31, TR-32: the MLX worker implements its own loss and never passes `loss_type` or `beta` to `mlx-tune` |
| E-6 | **[source]** TRL 1.20.0 defaults to `loss_type="dapo"` and `scale_rewards="group"` | TR-32: set both explicitly |
| E-7 | **[tested]** With M = 1,000 hypotheses, correcting for M and not only for finalists cut the false discovery rate from 2.7% to 0.2% and power from 88% to 59% | Section 5: M sets the Discovery screen, and the Vault correction uses a bounded denominator |

---

## 1. Numeric rules

| Rule | Requirement |
| :--- | :--- |
| NUM-01 | A p-value is stored as `PValue { p: f64, log10_p: f64 }`. Every test computes `log10_p` directly when `p < 1e-290`. JSON carries both. Display uses scientific notation below 1e-3 and prints `< 1e-300` below that bound, never `0` |
| NUM-02 | Tail probabilities use survival functions (`sf`, `erfc`, upper incomplete gamma, regularized beta on the small side). The expression `1 - cdf(x)` is forbidden in the crate |
| NUM-03 | `NaN` and infinities are errors at every boundary. A `Finite(f64)` newtype validates on construction and on deserialization. `serde_json` writes non-finite numbers as `null`, which would hide the fault, so raw `f64` fields are not allowed in receipts |
| NUM-04 | Sums use Neumaier compensation. Means and variances use Welford updates or a two-pass centered sum |
| NUM-05 | Input is sorted by a stable key before any order-dependent sum, so results are identical across runs and thread counts (NFR-029) |
| NUM-06 | Contingency-table products use `u128`. `a·d` overflows `u64` when counts exceed about 4 billion |
| NUM-07 | Null values are dropped pairwise, and the number dropped is reported. If more than 20% are dropped, the result is flagged |
| NUM-08 | Every test returns `TestResult { test, n, statistic, df, p, effect, effect_ci95, warnings, input_hash }` |
| NUM-09 | Accuracy: relative error at most 1e-9 against SciPy, or 1e-6 when p is below 1e-100 (FR-051) |

Boundary inputs for property tests: `0`, `-0.0`, `5e-324`, `1e-15`, `1e308`, all-equal values, two values, and a single outlier of `1e300`.

---

## 2. Statistical tests

Throughout, `Φ̄(z) = erfc(z / √2) / 2` is the normal survival function and `z* = 1.959963984540054`.

**ST-22. Banned functions.** No crate may use `statrs::stats_tests`. Its `fishers_exact` and `mannwhitneyu` return wrong values (E-1, E-2). `statrs::distribution` and `statrs::function` are allowed. CI searches the workspace for the path and fails on a hit.

### 2.1 Fisher exact (ST-10)

Table `[a, b; c, d]`, with `n₁ = a + b`, `n₂ = c + d`, `K = a + c`, `N = n₁ + n₂`. Under the null, the first cell `k` follows a hypergeometric distribution on `[max(0, K - n₂), min(K, n₁)]`.

1. Compute `ln P(a)` with the saddle-point form (Loader's `dbinom_raw`, as in R's `dhyper`). Differences of `ln_gamma` lose precision for large `N`.
2. Walk outward from `a` using exact ratios, with no factorials:

```text
P(k+1) / P(k) = (n₁ - k)(K - k) / ((k + 1)(n₂ - K + k + 1))
```

3. Sum in units of `P(a)`: `S = Σ P(k) / P(a)` over the tail. Then `ln p = ln P(a) + ln S`. This stays finite when `p` underflows.
4. Two-sided `p` sums every `k` with `P(k) ≤ P(a)(1 + 1e-7)`. The tolerance treats symmetric cells as ties despite rounding.
5. Stop a tail when a term falls below `1e-18 · S`.

Effect: odds ratio `ad / bc`. Interval: `exp( ln OR ± z* √(1/a + 1/b + 1/c + 1/d) )`, adding 0.5 to every cell if any is zero. A zero row or column gives `p = 1` and an undefined odds ratio, returned as `None`.

| Table | Two-sided p |
| :--- | :--- |
| `[1, 9; 11, 3]` | 2.75945618522e-3 |
| `[40, 0; 0, 40]` | 1.8603403656e-23 |
| `[600, 400; 500, 500]` | 8.45371967449e-6 |
| `[3000, 2000; 2500, 2500]` | 1.0273763733e-23 |
| `[500, 0; 0, 500]` | 7.39950799563e-300 |

### 2.2 Welch t (ST-11)

```text
sᵢ² unbiased variance,  vᵢ = sᵢ² / nᵢ
t = (x̄₁ - x̄₂) / √(v₁ + v₂)
ν = (v₁ + v₂)² / ( v₁²/(n₁ - 1) + v₂²/(n₂ - 1) )
p = I_{ν/(ν + t²)}(ν/2, 1/2)            two-sided, regularized incomplete beta
```

When `p < 1e-290`, evaluate the continued fraction in log space: `ln p = (ν/2) ln x + ½ ln(1 - x) - ln B(ν/2, ½) - ln(ν/2) + ln h`, where `h` is the fraction.

Effect: `x̄₁ - x̄₂ ± t*_ν √(v₁ + v₂)`, and Hedges `g = J (x̄₁ - x̄₂)/s_p` with `J = 1 - 3/(4(n₁ + n₂) - 9)`.

Edge cases: `nᵢ < 2` is an error. If both variances are zero, equal means give `p = 1` and unequal means give `DegenerateVariance`, not `p = 0`. To avoid overflow, divide both samples by the largest absolute value first; `t` and `ν` do not change.

Vector: samples `{27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4}` and `{27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 30.0, 23.9}` give `t = -2.835263800664`, `ν = 27.713625968`, `p = 8.452732437e-3`.

### 2.3 Mann-Whitney U (ST-20)

1. Assign midranks to the pooled sample in `O(n log n)`.
2. `U₁ = R₁ - n₁(n₁ + 1)/2`, `U₂ = n₁n₂ - U₁`, `U = max(U₁, U₂)`.
3. If there are no ties and `min(n₁, n₂) ≤ 25`, use the exact distribution by dynamic programming: `f(m, n, u) = f(m-1, n, u-n) + f(m, n-1, u)`. Counts are `f64`; relative error stays below 1e-13.
4. Otherwise:

```text
σ² = n₁n₂/12 · ( (N + 1) - Σ(tⱼ³ - tⱼ) / (N(N - 1)) )       tⱼ = size of tie group j
z  = (U - n₁n₂/2 - ½) / σ
p  = min(1, 2 Φ̄(z)) = min(1, erfc(z / √2))
```

If `σ = 0`, all values are equal and `p = 1`. Tie sums use `u128`.

**Log tail.** `log10_p` never goes through `p`. For `z ≤ 20` take the logarithm of `erfc`, which is still far above underflow. For `z > 20` use the asymptotic series. Its first omitted term, `10395/z¹²`, is below `1e-11` there:

```text
ln Φ̄(z) = -z²/2 - ln(z √(2π)) + ln(1 - 1/z² + 3/z⁴ - 15/z⁶ + 105/z⁸ - 945/z¹⁰)
log10_p  = min(0, (ln 2 + ln Φ̄(z)) / ln 10)
```

Vector: `z = 40` gives `log10_p = -349.13598`, where `p` itself underflows to 0. This value was calculated by hand; confirm it with arbitrary-precision arithmetic when the reference file is built.

Effect: `AUC = U₁/(n₁n₂)`, rank-biserial `2·AUC - 1`, with a DeLong interval on the logit scale.

| Input | U₁ | p |
| :--- | :--- | :--- |
| `{19,22,16,29,24}` vs `{20,11,17,12}`, exact | 17 | 0.111111111111 |
| `{1,2,2,3,3,3,4,5}` vs `{2,3,4,4,5,5,6,6}`, with ties | 13.5 | 0.054457160065 |
| `1000..1199` vs `0..199` | 40,000 | 4.83085639e-67 |

### 2.4 Chi-square and two proportions (ST-12, ST-13)

`X² = Σ (O - E)²/E`, `E_ij = R_i C_j / N`, `p = Q(df/2, X²/2)`, `df = (r - 1)(c - 1)`. No Yates correction. Requires every `E ≥ 1` and at least 80% of cells with `E ≥ 5`; otherwise use Fisher for 2×2 tables and a seeded permutation test for larger ones. Effect: bias-corrected Cramér's V. Vector: `[10,20,30; 6,9,17]` gives `X² = 0.271574651504`, `p = 0.873028283380`.

Two-proportion z uses the pooled standard error for the test and the Newcombe interval, built from two Wilson intervals, for the difference. If any expected count is below 5, use Fisher.

### 2.5 Wilson interval (ST-14)

```text
centre = (p̂ + z²/2n) / (1 + z²/n)
half   = z/(1 + z²/n) · √( p̂(1 - p̂)/n + z²/4n² )
```

If `x = 0` the lower bound is exactly 0; if `x = n` the upper bound is exactly 1. Without the clamp, `x = n = 10` gives 0.9999999999999999.

| x, n | Interval |
| :--- | :--- |
| 0, 10 | [0, 0.277532799863] |
| 7, 10 | [0.396778147461, 0.892208732594] |
| 1, 1,000,000 | [1.76524577e-7, 5.66491180e-6] |

### 2.6 Regression and correlation (ST-15 to ST-17)

**OLS.** Center and scale columns, then use Householder QR with column pivoting. The normal equations `XᵀX` square the condition number and are not allowed. Refuse if a pivot falls below `1e-10` of the largest. Standard errors default to HC3: `(XᵀX)⁻¹ Xᵀ diag( eᵢ²/(1 - hᵢ)² ) X (XᵀX)⁻¹`. P-values use `t` with `n - p` degrees of freedom. An observation with leverage above `1 - 1e-10` makes HC3 undefined; fall back to classical errors with a warning. HC3 is 0 if every row that pulls on the slope lies on the line, however far the others scatter. A robust error that is not finite, or at most 1% of a positive classical one, is `DegenerateVariance` whatever `R²` is, and the claim is unresolved (P2-M5).

Vector (classical errors): `x = 1..10`, `y = {2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.2}` gives slope 2.007272727273, standard error 0.018242323568, `r` 0.999669788360, `p` 5.19966623e-14.

**Pearson.** Compute from centered sums and clamp `r` to `[-1, 1]`. Use `t = r √( (n - 2) / ((1 - r)(1 + r)) )`; the factored form keeps precision near 1. If `|r| = 1`, report `p < 1e-300` with a `PerfectCorrelation` warning, which also triggers the leakage check. Interval by Fisher's z transform, `n ≥ 4`.

**Spearman.** Pearson on midranks. For `n ≤ 9`, use the exact permutation distribution. Vector for the t approximation: `{1,2,3,4,5,5,7}` vs `{2,1,4,3,7,7,6}` gives `ρ = 0.818181818182`, `p = 0.024483833062`.

### 2.7 Permutation test (ST-18)

`p = (1 + #{T_b ≥ T_obs}) / (B + 1)` with `B = 9,999` by default. The added one keeps `p` above zero and the test valid. Permute whole entities when rows repeat an entity. The RNG is ChaCha8 seeded from `blake3(run seed, hypothesis id)`. The smallest reachable p is `1/(B + 1)`. If the correction needs a smaller value at rank 1, `B` is raised after the charge and before the Vault opens (P2-M4), to the smallest one with

```text
tails / (B + 1) ≤ α_k / c        tails = 2 for a two-sided test, else 1
                                c = D_k, and D_k · H_D for Benjamini-Yekutieli
```

At most 10,000,000. A finalist that needs more is refused: none of its queries runs on the Vault, its `p` is 1, and it stays in `M` and among the finalists.

### 2.8 Gini coefficient (ST-19)

Work with normalized shares so that large values cannot overflow:

```text
m = max xᵢ                    require xᵢ ≥ 0; m = 0 gives G = 0
wᵢ = xᵢ / m,   S = Σ wᵢ,   sᵢ = wᵢ / S          sorted ascending
G = Σᵢ (2i - n - 1) sᵢ / n                      i = 1..n
```

| Input | G |
| :--- | :--- |
| `{1, 1, 1, 1}`, `{1e308 × 4}`, `{5e-324, 5e-324}` | 0 |
| `{0, 0, 0, 1}` | 0.75 |
| `{1, 2, 3, 4}` | 0.25 |
| `{1e308, 1e308, 1e307, 1}` | 0.464285714286 |

### 2.9 Dependent observations (ST-21)

Tests above assume independent rows. If a table has repeated entities, the default is to aggregate to one value per entity before testing. For time series, use the sign-flip test over blocks of section 6.4. Testing repeated rows as if independent is rejected with `PseudoReplication` when entities average more than 1.2 rows.

What is counted are the rows that the claim's own SQL measures: after its filters, joins, inner aggregation and missing values, on the partition the test runs on (P2-H3). A table with 1,000 patients of one visit and 20 patients of 10 passes as a whole, and a claim whose filter keeps only the 20 is refused. The limit holds over all groups and inside each one. The same query refuses

- an `n` that is larger than the number of rows with a label and a value,
- `successes` that add up anything but 0 and 1.

The entity is the key that the ontology gives the claim's table, never one that the claim names. An ontology that was inferred without help takes the primary key. Repeated patients in a table of visits are then found only if the operator's ontology file names the patient as the entity.

---

## 3. Attribution

### 3.1 Mix and rate (AT-01)

For a ratio metric `R = Σ wᵢ rᵢ`, where `wᵢ` is segment `i`'s share of the denominator and `rᵢ` its rate, with periods 0 and 1:

```text
R̄      = (R₀ + R₁) / 2
mixᵢ   = (w₁ᵢ - w₀ᵢ) · ( (r₀ᵢ + r₁ᵢ)/2 - R̄ )
rateᵢ  = (w₀ᵢ + w₁ᵢ)/2 · (r₁ᵢ - r₀ᵢ)
ΔR     = Σ mixᵢ + Σ rateᵢ                       exactly
```

**Why it is exact.** `w₁r₁ - w₀r₀ = Δw·r̄ + w̄·Δr` for each segment. Subtracting `R̄·Δwᵢ` changes nothing in total, because shares sum to 1 in both periods and `Σ Δwᵢ = 0`. The subtraction matters for reading a segment: growth in a below-average segment then counts as a negative contribution.

**Segments that appear or vanish.** If `w₀ᵢ = 0`, set `r₀ᵢ := r₁ᵢ`; if `w₁ᵢ = 0`, set `r₁ᵢ := r₀ᵢ`. The rate effect is then 0 and the change is all mix.

Compute with `numeric` numerators and denominators, and require `|ΔR - Σ| ≤ 1e-9 · max(|ΔR|, |R₀|, 1e-12)`.

| Segment | w₀ → w₁ | r₀ → r₁ | mix | rate |
| :--- | :--- | :--- | :--- | :--- |
| A | 0.5 → 0.3 | 0.10 → 0.11 | -0.0089 | +0.0040 |
| B | 0.3 → 0.3 | 0.05 → 0.05 | 0 | 0 |
| C | 0.2 → 0.4 | 0.02 → 0.01 | -0.0091 | -0.0030 |
| **Total** | | | **-0.0180** | **+0.0010** |

`R₀ = 0.069`, `R₁ = 0.052`, `ΔR = -0.017`.

For an additive metric `Y = N · R`, first split volume from rate: `ΔY = ΔN · R̄ + N̄ · ΔR`, then apply the formulas above to `ΔR`.

### 3.2 Shapley attribution over drivers (AT-02)

For a metric `f` of `n` drivers, let `v(S)` be `f` with drivers in `S` at period 1 and the rest at period 0.

```text
φⱼ = Σ_{S ⊆ N∖{j}}  |S|! (n - |S| - 1)! / n!  · ( v(S ∪ {j}) - v(S) )          Σ φⱼ = f₁ - f₀
```

- `n ≤ 12`: enumerate all `2ⁿ` subsets. For two factors `φ_x = Δx · ȳ`.
- `n > 12`: sample at least 2,000 permutations in antithetic pairs (each order and its reverse), and report the standard error. Each permutation telescopes, so the sum is exact regardless of sampling.
- A division by zero inside some `v(S)` makes the attribution `Undefined`. It is never patched with a small constant.

Vector: `revenue = traffic · conversion · order value`, from `(1000, 0.04, 50)` to `(1200, 0.03, 55)`, `Δ = -20`. Result: traffic +366.667, conversion -578.333, order value +191.667.

### 3.3 Ranking dimensions (AT-03)

To choose which dimension explains a change, score each by the Jensen-Shannon divergence between its period-0 contribution shares `p` and period-1 shares `q`, and by coverage: the fewest segments whose contributions reach 80% of `ΔR`. Rank by divergence, then by fewer segments. High-cardinality dimensions explain anything, so a dimension needing more than 20 segments is not reported as a driver. Attribution describes arithmetic, not cause, and report templates say "accounts for", never "caused".

---

## 4. Counting hypotheses

| Rule | Requirement |
| :--- | :--- |
| MT-01 | A hypothesis is `(measure, comparison or model form, population filter, grouping, time window, test, direction)`, canonicalized by sorting commutative parts, folding identifiers and normalizing literals. Its ID is the `blake3` hash of that form |
| MT-02 | `M_run` is the number of distinct IDs registered by **every** agent on **every** island, including failed, abandoned and Skeptic-proposed tests. It is not reset by island migration, resume or a new generation |
| MT-03 | No API returns a p-value, effect or test statistic without a registration. The registry write commits before the result is returned |
| MT-04 | Implicit comparisons count. A query that returns a metric by 50 segments, from which the agent picks one, registers 50. The sealer reports the number of groups returned, and the scheduler registers `max(1, groups)` when a claim selects a segment from it |
| MT-05 | Model search counts each distinct feature set and model family compared |
| MT-06 | `M = M_prior + M_run`, where `M_prior` comes from `vault-ledger.db` for this Vault and every other Vault of the same data (`04`, VLT-51). M is never reset, also not when a directory, a file or a table gets another name, or when a column is added or left out (`04`, VLT-55), or when nobody can tell whether the rows are the same (VLT-55b). It is used three times: it sets the Discovery screen (MT-12), it is the denominator from the second look on (MT-13), and it is printed in every report |

---

## 5. Multiplicity correction

Two stages: a **Discovery screen** picks finalists, then the **Vault confirms** them. Only p-values computed on the Vault enter the correction. Discovery p-values were used for selection and are labelled "exploratory" wherever they are shown.

### 5.1 Protocol

| Symbol | Meaning |
| :--- | :--- |
| `α` | Error budget of one Vault over all its uses. `--fdr`, default 0.05 |
| `M_run`, `M_prior`, `M` | MT-06 |
| `m_max` | Finalist cap, `--max-finalists`, default 64. Part of the run configuration, so it is fixed before any data is read |
| `m` | Number of finalists, `m ≤ min(M_run, m_max)` |
| `k` | Which opening of this Vault this is: 1 plus the number of earlier charges that had at least one finalist |

**Stage 1, screen (MT-12).** Uses Discovery only. A candidate is eligible if it passed every falsifier, its effect exceeds the minimum (MT-10), and its Discovery p-value satisfies

```text
p_disc ≤ min( 0.05, m_max / M_run )
```

Keep the `m_max` smallest, ties by hypothesis ID. Freeze claims, tests, directions, minimum effects and the screen itself, and hash them. M acts here: the more hypotheses a swarm tries, the stricter the screen. On average at most `m_max` pure-chance hypotheses pass it, whatever M is.

**Stage 2, confirm (MT-07, MT-13, MT-14).** Charge the ledger, settle the resamples of each test (2.7), open the Vault once, and compute one p-value per finalist with its frozen test. Set `p = 1` for a finalist that fails a Vault falsifier, has the wrong sign, misses the minimum effect or has too little data. Then apply Benjamini-Hochberg to the finalists, sorted `p₍₁₎ ≤ ... ≤ p₍ₘ₎`:

```text
α_k = α / 2^k                                      level of the k-th look
D_1 = min(M, m_max)        D_k = M  for k ≥ 2      denominator, never below m
q₍ᵢ₎ = min_{j ≥ i} min(1, D_k · p₍ⱼ₎ / j)          certify if q₍ᵢ₎ ≤ α_k
```

A run with no finalists charges its M and leaves the Vault closed. It uses no look.

**Other corrections.** `--fwer` (Holm): `p̃₍ᵢ₎ = max_{j ≤ i} min(1, (D_k - j + 1) · p₍ⱼ₎)`, which controls the chance of any false finding under any dependence. `--fdr-method by` (Benjamini-Yekutieli): multiply the BH values by `H_D = Σ_{i=1}^{D_k} 1/i`. Both compare with `α_k`.

Compute with `log10_p` when any `p < 1e-290`. Ties share the value from the highest rank in the tie.

### 5.2 Why the screen is not p-hacking

**Claim.** For one look, the expected share of true nulls among the certified findings is at most `α_k`.

1. The finalist set, the tests and the directions are functions of Discovery alone. Discovery and Vault hold different rows, and under an entity split different entities. Conditional on Discovery, the Vault p-value of a true null is therefore still super-uniform: `P(p ≤ t | Discovery) ≤ t`. Choosing hypotheses by how well they did on *other* data does not bias their p-values on this data.
2. Raising a p-value to 1 keeps it super-uniform, so the falsifier, sign and effect rules cannot break step 1. They must act before the correction (MT-09).
3. BH over `m` p-values with a denominator `D ≥ m` gives `FDR ≤ α_k · m₀ / D ≤ α_k`, where `m₀` is the number of true nulls among the finalists. This holds conditional on Discovery, so it holds overall.

**Relation to M.** This is weighted BH over all `M` hypotheses: weight `w = M/D` for a finalist and 0 for the rest, because `M · (p/w) / j = D · p / j`. Weights must be fixed without looking at the Vault and average at most 1. Both hold: they depend on Discovery only, and their sum is `m · M/D ≤ M`. The correction is thus still calibrated to M. The screen moves the error budget to the hypotheses that Discovery supports, instead of spending most of it on hypotheses that were never going to be tested on the Vault.

**Assumptions, stated in the report.**

- BH needs independent or positively dependent finalists. If finalists may be negatively dependent, use `--fdr-method by`.
- Under a temporal split the two sides are only approximately independent. The embargo and the block methods of ST-21 reduce the dependence but do not remove it.
- The guarantee covers *chance* findings. A trap such as an outage or a confounder is a real pattern that repeats in the Vault. Only the falsifiers remove it.

### 5.3 More than one look

Since `V/R` of a union is at most the sum of the `V_k/R_k` of its parts, the findings of all looks together have `FDR ≤ Σ_k α/2^k < α`. M keeps growing in the ledger and becomes the full denominator from the second look on.

The extra denominator is there because step 1 of the proof weakens after the first look. No agent, prompt or later run is given an earlier Vault result (VLT-52), but the operator has read a report and may choose what to ask next because of it. No correction makes that fully safe. The report says "look k" and names the only complete remedy, which is new data.

### 5.4 Compatibility of FDR < 5% and recall ≥ 60% on TrapBench-50

All figures in this section are **calculated by hand from normal approximations, not simulated**. `B1` decides.

Take `M = 5,000` in one database, the first look, `α_1 = 0.025`. Signals in `06` section 2.3 have a Vault strength of 6.5 to 9 standard errors. A claim that only partly overlaps the planted one (Jaccard 0.80, the matching limit) keeps at least 0.889 of it, so take `λ_V = 5.78` as the worst case. Discovery has 1.5 times the rows, so there `λ_D = 1.225 · 5.78 = 7.08`.

| Step | Threshold | Power at the worst case |
| :--- | :--- | :--- |
| Stage 1 | `64/5000 = 0.0128`, `abs(z) > 2.49` | `Φ(7.08 - 2.49)` > 0.9999 |
| **Stage 2** | `0.025/64`, `abs(z) > 3.55` | **`Φ(5.78 - 3.55)` = 0.987** |
| Stage 2 if the denominator were M | `0.025/5000`, `abs(z) > 4.56` | `Φ(5.78 - 4.56)` = 0.888 |

**Recall.** The correction costs at most 1.3% of the worst-case signals. Recall of 60% then needs Scouts and falsifiers to deliver 61% of the planted signals to the freeze. That rate depends on the model and is what `B1` measures. The multiplicity rule no longer prevents the target. The cut from 88% to 59% in E-7 came from weaker effects under a denominator of M.

**Pooled FDR.** NFR-019 pools 250 databases, half of them without a signal. Controlling each database at 2.5% does not by itself bound the pooled rate, because every certification in a signal-free database is false. That is why `D_1` is `m_max` and not `m`. With at most 21 finalists per database (20 trajectories with one claim each, plus the injected claim) and the required sign, the expected number of chance certifications is about

```text
½ · ( 125 · 21 · α_1/64   +   125 · 20 · 2α_1/64 )  ≈  1.5        no signal  +  one signal certified
```

| Denominator at look 1 | Expected chance certifications in 250 databases | Pooled FDR at 75 / 100 certified signals |
| :--- | :--- | :--- |
| `m` | up to 4.7 | 5.9% / 4.5% |
| **`m_max = 64`** | **about 1.5** | **2.0% / 1.5%** |

**What is left for traps.** Pooled FDR below 5% allows 3 false certifications at 75 certified signals and 6 at 125. After chance, about 1 to 4 of the 125 traps may be certified. NFR-019 thus asks for a trap catch rate of roughly 97% to 99%, more than the 90% of NFR-020. In `06`, 19 of 25 naive trap claims stayed significant in the Vault, so this depends on section 6 and not on section 5.

### 5.5 Rules

| Rule | Requirement |
| :--- | :--- |
| MT-07 | Benjamini-Hochberg with the look's denominator is the default. The code path takes `(p-values, D_k, α_k)` and nothing else |
| MT-08 | The receipt and report show `M_prior`, `M_run`, `m`, the screen, `k`, `α_k`, `D_k`, the method, and the count that would be certified with denominator `M`. The last one is information only |
| MT-09 | A falsifier, sign or effect rule that uses Vault data acts **before** the correction, by setting that finalist's `p` to 1. Deleting findings after BH can raise the false discovery rate, because it shrinks the number of findings but not the errors among them |
| MT-10 | Each finalist needs the frozen direction to match, and its effect to exceed the frozen minimum effect. The default minimum is 1% relative or 0.1 standard deviations |
| MT-11 | When nothing is certified, report the smallest standardized effect the Vault had 80% power to detect at rank 1, `α_k / D_k` |
| MT-12 | The screen of 5.1 is computed from Discovery values and configuration only. Its cap and threshold are part of the freeze hash |
| MT-13 | `D_1 = min(M, m_max)` and `D_k = M` for `k ≥ 2`. `D_k ≥ m` always |
| MT-14 | `α_k = α/2^k`. A supervised comparison (SP-12) uses a look of the same sequence. `k` comes from the ledger, never from a flag |

### 5.6 Vectors

For Vault p-values `{1e-6, 4e-5, 2e-4, 0.003, 0.03}`, `α = 0.05`, `m_max = 64`. The adjusted values were calculated by hand:

| Method | k | M | D | α_k | Adjusted values | Certified |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BH | 1 | 5 | 5 | 0.025 | 5e-6, 1e-4, 3.3333e-4, 3.75e-3, 0.03 | 4 |
| **BH** | **1** | **1,000** | **64** | **0.025** | **6.4e-5, 1.28e-3, 4.26667e-3, 0.048, 0.384** | **3** |
| BH | 2 | 1,000 | 1,000 | 0.0125 | 0.001, 0.02, 0.066667, 0.75, 1 | 1 |
| Holm | 1 | 1,000 | 64 | 0.025 | 6.4e-5, 2.52e-3, 0.0124, 0.183, 1 | 3 |
| BY | 1 | 1,000 | 64 | 0.025 | 3.03609e-4, 6.07218e-3, 0.0202406, 0.227707, 1 | 3 |

Methods: weighted BH follows Genovese, Roeder and Wasserman (Biometrika, 2006). Screening on independent data follows Bourgon, Gentleman and Huber (PNAS, 2010).

---

## 6. Falsification battery

Checks run on Discovery before the freeze, and FB-1 and FB-2 run again on the Vault inside the Gate. The rules for the claim itself (6.0) come first. No check uses an LLM. A Skeptic can only *propose* a `CheckSpec` (which check, which stratum, which window); the battery decides.

```rust
enum Verdict { Pass, Reject { check: CheckId, evidence: Evidence }, Unresolved { reason: Reason } }
```

`Reject` is final. `Unresolved` blocks certification and is listed separately, so an unanswerable question is not hidden as a pass. Thresholds below are starting values, to be tuned on the `B1` development set only and then frozen.

**Columns on other tables.** Exposure, outcome, entity and strata may be on any table that the ontology links to the entity table, at most two parent steps away or one child step, or on a table with one row per day and no link.

| Reach | How a column gets to the rows of the entity table |
| :--- | :--- |
| Parent (many to one) | Joined on the key |
| Child (one to many), such as contacts of an order | Folded to one value per parent key **before** the join: the set of levels among the child rows. The exposure is "some child row has this level", and "no child row" is a level too |
| Calendar | Folded to one row per day, then joined on the day of the event, with a delay of 0 to 7 days |

Every fact stays one row, so no join multiplies or drops a fact, and no fact counts twice.

A join needs proof that it finds at most one row: the target is the primary key, or the survey counted that its columns do not repeat in the whole table (evidence `unique_target`). A parent whose key repeats is treated like a child table and never joined as it is.

A child's outcome is 1 if any of its rows is 1. If it holds another value, the verdict is `Unresolved`. Two conditions on one child table mean one child row that satisfies both, so its columns are folded together. A key of several columns becomes one text with the length of each part in front: with a separator alone, `(a|b, c)` and `(a, b|c)` are the same key.

### 6.0 What a claim's SQL may do

The guard reads from the sealed AST what each output column computes, from which rows, and what tells its values apart (`QueryRoles`, `QueryParts`). A claim is registered only if this agrees with its lineage. What the guard cannot prove counts against the claim.

| Rule | Counterexample it closes |
| :--- | :--- |
| The measure is `table.column` of a table that the SQL reads, and the value columns read it and nothing else | Declaring `a.y` and measuring `b.y` |
| Grouped moments: `n` is `count`, `mean` is `avg` and `variance` is a variance, over the same rows and the same expression. Grouped counts: `successes` is `sum` or `count` over the rows of `n` | `1000000 AS n, 0.000001 AS variance` |
| No label, `GROUP BY`, row filter or subquery reads the measure. Only `IS NOT NULL` on an unchanged base column is exempt | A CTE column `k` made from the outcome, then `WHERE k IS NOT NULL` |
| No `LIMIT`, inner `ORDER BY`, window function, `DISTINCT ON` or filter on the compared groups, at any depth. A named `WINDOW` counts as if it were written out | `max(avg(y) OVER (PARTITION BY x)) OVER ()`, `OVER w` with `WINDOW w AS (ORDER BY y)` |
| The labels are told apart by every feature of the lineage, and by nothing else but the event time | `WHERE x = x` as the feature, grouping by something else |
| Two columns that a condition compares are a link between tables only if they are a key or the ontology has the relation | Groups by `a.region = b.region` |
| `*` is the mean of an inner `count(*)` per bucket. In a contingency table exactly one label is the measure, and the two share no column | `x AS row_label, x AS col_label` |
| The entity key is one of the ontology | `key: ["id", "confounder"]`, which would hide the confounder from FB-2 |
| No transform | Code that writes the groups from the outcome |

### 6.1 FB-1: ETL and ingestion artifacts

Input: the finding's tables, its window `W`, a baseline of the previous 8 comparable periods (same weekday for daily data), and all columns the finding uses.

```text
1. Row counts c_t per partition (hour or day). Generate the full calendar so missing partitions count as 0.
2. med, MAD over baseline partitions with the same weekday and hour.
   scale_t = max(1.4826·MAD, √med, 0.05·med)
   z_t = (c_t - med) / scale_t
   CLIFF if |z_t| > 6 and (c_t < 0.5·med or c_t > 2·med)
   GAP   if c_t = 0 for an hour whose baseline median is ≥ 20
3. For each column: null rate ν_t against baseline ν_b.
   NULL_SPIKE if ν_t - ν_b > 0.10, ν_t > 3·ν_b, and two-proportion p < 1e-6
4. Duplicate rate δ_t = 1 - distinct(key)/count(*).
   DUP_SURGE if δ_t - δ_b > 0.01 and δ_t > 3·δ_b
5. If the latest partition has < 90% of its expected rows, treat it as incomplete and drop it.
6. A = flagged partitions inside W. If A is empty: Pass.
7. Re-estimate the effect without A:
     metric is a rate or mean:  effect shrinks > 50%, changes sign, or p > 0.05      -> Reject
                                otherwise                                              -> Pass, with a note
     metric is a count or sum:  go to step 8
8. Decide between a real change and an outage:
     GAP, NULL_SPIKE or DUP_SURGE present                                              -> Reject
     CLIFF hits ≥ 90% of segments by the same factor (± 10%), while a sibling table
       with the same keys does not move                                                -> Reject
     otherwise                                                                         -> Unresolved
```

**Repeating the claim without its defects.** Steps 1 to 8 compare partitions through the columns in the claim's lineage. They miss a claim whose condition the lineage cannot express, and a defect that no partition count shows. So the claim's own SQL also runs over the entity table without the rows of each defect, as `fb1.claim.{name}`, next to `fb1.claim.raw`:

| Repair | Rows left out | Check that fires |
| :--- | :--- | :--- |
| `nulls` | Days on which the load audit counted more unknown outcomes than the table shows, so that unknowns were stored as a value | `NullSpike` |
| `distinct` | Second copies of rows that are equal in every column, the identifier too | `DuplicateSurge` |
| `loaded` | Load incidents: from the first to the last day with `loaded_rows < 0.99 · expected_rows`, where neighbours lie at most 4 days apart. A day in between can count as complete only because it had no row of the kind that got lost | `RowCountCliff` |
| `mature` | Rows younger than the time in which 95% of outcomes arrive | `MissingPartition` |
| `scaled_low`, `scaled_high` | Values more than a factor of `10^1.5` from the median, only on the side of the unit break and only on its days | `RowCountCliff`, with `unit_break_rows` and `unit_factor` |

The rule of step 7 decides. For `mature`, which also removes good rows, `p > 0.05` counts only if a group lost more than a fifth of its rows. Rates share a pooled variance, because a group with no success has none of its own.

**Unit break.** Values far off the usual scale are a unit and not a tail if there are at least 10, they lie around a factor of `10^±2` or `10^±3` (within 0.15 in `log10`), they spread like the usual values, and they came in a block of days. `CheckId` has no value of its own for it. A day belongs to the break if it has at least 2 such values and more than 1.25 times their share over all days.

| The claim without those values | Verdict |
| :--- | :--- |
| Fails, and the break is corroborated: at least 3 days, 30 rows, at least half the spread of the usual values, usual rows displaced (at least half as many as are shifted, against the median day), and unit evidence: either at least 90% of the rows of its days are shifted, or at least 80% of the shifted rows are off their own reference by the same rule (`fb1.scale.reference`) | `Reject` |
| Fails, and it is not corroborated. Ten orders at a hundred times the usual price may be real, and so may thirty that replaced ordinary ones on three days | `Unresolved` |
| Holds, and the days of the break have at least 80% of the shifted values | No finding |
| Could not be repeated, or too many of the shifted values are on other days | `Unresolved` |

**Unit evidence** (P5-C2a-fix4 #6). Displacement alone proves nothing: thirty premium purchases in place of thirty ordinary ones leave a day as large as ever. A reference is a numeric column of a parent row (many-to-one, unique target) whose name ends in the same unit as the outcome, such as `list_price_cents` of an order's product for `amount_cents`. It counts only if it explains the outcome: among usual rows the ratio `log10|y| - log10|ref|` spreads at most half as much as `log10|y|`, and at least 80% of the shifted rows have one. A value in another unit is a power of ten off its own reference; a premium purchase is one of a premium product and agrees with it.

The queries are put together from the parts of the sealed query, in which every base table has a name of its own. A table in a schema is thus repaired wherever the claim reads it. They are optional evidence: without them steps 1 to 8 decide, except that a unit break which was found is never left as a pass.

`√med` in the scale is the Poisson noise floor. Without it a very regular baseline, with `MAD = 0`, flags ordinary variation. Step 7 matters because an outage inside the window does not make every finding false. Step 8 exists because removing the suspicious days would also remove a genuine drop.

### 6.2 FB-2: Simpson's paradox

Input: exposure `X` with two levels, outcome `Y`, overall effect `δ`.

1. **Candidates.** Every permitted dimension with 2 to 50 levels, plus numeric columns cut at Discovery quintiles. Exclude anything the ontology marks as determined *after* `X`: adjusting for a consequence of `X` creates bias.
2. **Rank** by `min( V(X, Z), V(Y, Z) )`, bias-corrected Cramér's V, and keep 20. A confounder must relate to both.
3. For each `Z`, keep strata with at least 30 rows per arm. They must cover 80% of rows, otherwise `Z` is uninformative.
4. Compute, with stratum weights `W_z = n_z / Σ n_z`:

```text
δ_z    = effect within stratum z
δ_std  = Σ W_z δ_z                             var(δ_std) = Σ W_z² var(δ_z)
rev    = Σ W_z · 1[ sign(δ_z) ≠ sign(δ) ]
```

5. **Reject as `SignReversal`** if `rev > 0.5` and `sign(δ_std) ≠ sign(δ)`.
6. **Reject as `Confounded`** if `|δ_std| < 0.25·|δ|` and the 95% interval of `δ_std` includes 0.
7. Repeat steps 3 to 6 for pairs among the top 5 candidates.
8. If no candidate and no pair was informative, the verdict is `Unresolved`, on Discovery and on the Vault, whatever the reason: arms too small for two strata of 30 rows, strata that hold one arm each, too many levels, or no column to split by (P2-L5). An effect that nobody compared within anything has not survived the comparison.

For binary outcomes the evidence also carries the Mantel-Haenszel odds ratio `Σ(a_z d_z / n_z) / Σ(b_z c_z / n_z)`.

Vector (kidney stone data, treatment A vs B): small stones 81/87 vs 234/270, large stones 192/263 vs 55/80. Overall 273/350 vs 289/350, `δ = -0.045714`. Strata +0.064368 and +0.042538, `rev = 1`, `δ_std = +0.053671`. Crude odds ratio 0.748349, Mantel-Haenszel 1.446847. Verdict: `SignReversal`.

### 6.3 FB-3: Target and temporal leakage

| Test | Condition for `Reject` |
| :--- | :--- |
| Availability time | A feature's `available_at` is later than the prediction time. If only `updated_at` exists, use that |
| Window overlap | A feature's aggregation window overlaps the label window |
| Single-feature power | AUC ≥ 0.98, or `abs(ρ)` ≥ 0.98 for a numeric target, using one feature on held-out rows |
| Determinism | `H(Y ∣ X)/H(Y) < 0.02`, where `X` has at least 20 rows per level on average |
| Missingness | The indicator `X is null` alone reaches AUC ≥ 0.90 |
| Identity | An ID-like feature (distinct ratio > 0.95) has importance in the top 5, or row order predicts the target |
| Entity overlap | An entity appears in both training and evaluation rows |
| Tautology | The claimed predictor is an arithmetic component of the target, found from the sealed SQL's column lineage or from an exact linear fit with `R² > 0.999` |

Without a prediction time or a training split in the claim, four of them are found from the data:

| Check | Evidence |
| :--- | :--- |
| Availability time, child table | The claim is repeated with each row of the entity table seeing exactly the child rows of its key at or before its own time (`fb3.claim.known.*`). What a row knows depends only on its key and its time, and two times of a key know the same children exactly when as many distinct child times lie at or before them, so the times of a key fall into states, counted once per key and time. Each state is one part of the repeat, up to 8, added up; a row without a time keeps every child, in a state of its own, and a row without a key has none. Step 7 of FB-1 decides. `Unresolved` if the repeated claim is too weak to tell, if it could not be repeated, or if a key has more than 8 states (`inexact`), whether the approximate repeat fails or holds (P5-C2a-fix4 #5) |
| Window overlap | A number that a joined table holds about a group of rows fits the mean outcomes of those groups better than chance allows: the `F` of the lack of fit is below what sampling noise alone gives. It was computed from the same outcomes |
| Entity overlap | Near-copies: rows equal in every column but the identifiers. The claim is repeated with one row of each (`fb3.claim.single`). Reject if one group loses more than a fifth of its rows, and the effect fails step 7 of FB-1 or the other group loses almost none |
| Availability time, snapshot (D-5) | A joined column whose name says that it holds the latest state (`status`, `stage`, `lifetime`, `balance`, `last` and so on), on a table without `available_at` or `updated_at`. `confirmed_legitimate` in the ontology file releases it |

Single-feature power can also be a real, obvious driver. The operator may confirm a feature as legitimate in the ontology file, and the receipt records it.

### 6.4 FB-4: Naive baseline gate

A predictive finding must beat the best simple rule out of sample.

| Task | Baselines |
| :--- | :--- |
| Classification | Majority class; class prior; best single feature from a depth-1 tree |
| Regression | Mean; median; segment mean |
| Forecast | Mean; median; last value; drift; seasonal naive for every candidate season |

**Order of the blocks.** A block label is a date, a timestamp, a month or a whole number. The verifier orders the blocks by what the labels say, so `10` comes after `2`, and measures distances in the largest step that fits all of them. Any other label is `Unresolved`. Because the claim writes the labels itself, FB-1 and FB-4 compare them with the event time of the rows (`fb1.blocks`), and labels that do not follow it are `Unresolved`. A missing label is a null and never a value that a real label could have.

**Forecast baselines.** Each block is forecast from the mean outcomes of the blocks before it alone; the first 5 have no forecast and are not scored. Candidate seasons are the ones of the calendar for that step and every short one. A seasonal rule is scored from the end of its first season and takes part if that leaves at least 8 blocks: the daily season of 34 hourly blocks has 10 (P5-C2a-fix4 #7). Each rule is compared with the prediction on the blocks it scores, and the baseline is the rule that the prediction beats least, the smallest `1 - L_model / L_rule`. On equal blocks that is the rule with the smallest loss. It is chosen in hindsight, which can only make the test harder to pass.

```text
skill = 1 - L_model / L_best_baseline
Pass if skill ≥ 0.02 and the one-sided p of the sign-flip test is ≤ 0.025
```

**Sign-flip test (P2-H4).** `d_b` is the loss of the baseline minus that of the model, summed over block `b`. If neither is better, `d_b` is as likely to have the other sign:

```text
p = share of the sign patterns with Σ ± d_b ≥ Σ d_b            up to 20 blocks, all patterns
p = (1 + hits) / (B + 1)                                      more blocks, B random patterns
```

Blocks with `d_b = 0` say nothing and are left out. At least 8 must remain, else `InsufficientData`: two equal gains have `p = 1/4`, and seven of seven have `p = 1/128`. A bootstrap over so few blocks would call both certain. The interval of the skill still is a bootstrap over whole blocks, and decides nothing.

If `L_best_baseline = 0`, the task is trivial and the finding is rejected.

### 6.5 FB-5: Fragility

- Remove the 1% of entities with the largest influence. If the sign changes or `p > 0.05`, reject as `OutlierDriven`.
- Fewer than 30 entities in either arm: reject as `Underpowered`.
- Shift the window start and end by ±1 period. If the sign changes in any variant, reject as `WindowSensitive`.

These variants do not count toward M. They can only remove a finding, never create one.

---

## 7. Exact MILP

HiGHS works in floating point. By default it accepts an integer variable within `1e-6` of an integer, and a coefficient of `1e8` turns that into an error of 100 units.

**[tested]** 150 random 12-item knapsacks, coefficients 1e6 to 1e9, compared with the exact optimum from full enumeration. "Repair" is the exact check and cover cuts of OPT-05 and OPT-07:

| Settings | Infeasible after rounding | Exact optimum after repair | Most repair rounds |
| :--- | :--- | :--- | :--- |
| Defaults | 37 of 150 | 150 of 150 | 1 |
| Tolerances `1e-9` | 0 | 150 of 150 | 0 |
| **Tolerances `1e-9` and power-of-two scaling** | **0** | **150 of 150** | **0** |
| As above, with the bound relaxed by half a unit | 14 of 150 | 150 of 150 | 1 |

Tight tolerances fixed this sample, but they are not a guarantee: an error of `1e-9` on a coefficient of `1e9` is still a full unit. The exact check is therefore mandatory in every configuration.

| Rule | Requirement |
| :--- | :--- |
| OPT-01 | **Exact input.** Coefficients and bounds are decimals. Multiply each row by the least common multiple of its denominators and divide by the greatest common divisor `g` of its integer coefficients. Keep this integer form as the reference for all later checks |
| OPT-02 | **Integer bound, no slack.** If all variables in a row are integer, its activity is an integer after OPT-01, so pass `Σ aⱼxⱼ ≤ ⌊b⌋`. Do not add slack. Relaxing the bound by ½ admits no new integer point and looks harmless, but it gave the solver room for near-integer points that round to infeasible ones (table above) |
| OPT-03 | **Power-of-two row scaling.** Multiply row `i` by `2^{-kᵢ}` with `kᵢ = round( ½(log₂ max abs(aᵢⱼ) + log₂ min abs(aᵢⱼ)) )`. Powers of two change only the exponent, so no digit is lost. Integer columns are not scaled |
| OPT-04 | **Options.** `mip_feasibility_tolerance = 1e-9`, `primal_feasibility_tolerance = 1e-9` (the minimum HiGHS accepts is `1e-10`), `mip_rel_gap = 0`, `mip_abs_gap = 0.5·g_obj` where `g_obj` is the granularity of an integer objective, else `1e-9`. `threads = 1`, `random_seed` from the run seed, and a node limit in place of a time limit so results replay |
| OPT-05 | **Exact check.** Round integers to `x̂`. Evaluate every row, bound and the objective in `i128` with checked arithmetic, falling back to big integers. Solver values are never reported |
| OPT-06 | **Continuous variables.** Fix `x̂`, solve the remaining LP again, and check each row in exact rational arithmetic against a declared tolerance in business units, default `1e-6` relative to the row's largest term. The result states the tolerance |
| OPT-07 | **Repair.** If a row is violated, add a cut from section 7.1 and solve again, at most 50 rounds |
| OPT-08 | **Status.** `Optimal` requires solver optimality and a clean exact check. If the round limit is reached: `Unverified`, with no solution returned. `Infeasible` requires a second solve with presolve off and another seed to agree |
| OPT-09 | FFI stays in `ffi.rs`. Solves run in `spawn_blocking`. At most 10,000 variables and 10,000 rows in v0.1 |

### 7.1 Cuts

**Cover cut**, for a violated row `Σ aⱼxⱼ ≤ b` over binaries. If some `aⱼ < 0`, substitute `xⱼ = 1 - x'ⱼ` first.

```text
C = { j : x̂ⱼ = 1 };  Σ_C aⱼ > b in exact arithmetic
for j in C by ascending aⱼ:  if Σ_C a - aⱼ > b then remove j from C          # minimal cover
E = C ∪ { j ∉ C : aⱼ ≥ max_C a }                                             # extended cover
add  Σ_{j ∈ E} xⱼ ≤ |C| - 1
```

The cut is valid because no feasible point can contain all of `C`, and replacing members of `C` by heavier items does not help. It removes `x̂`.

**No-good cut**, when a binary point is infeasible for any other reason: `Σ_{x̂ⱼ=0} xⱼ + Σ_{x̂ⱼ=1} (1 - xⱼ) ≥ 1`. It removes exactly one point, so it is the fallback.

**General integers** with a range of at most 64 values are expanded into binaries. Larger ranges that fail the exact check return `Unverified`.

---

## 8. Numeric grounding

Every number in a report must be traceable to a receipt value. The scanner is a hand-written byte lexer.

### 8.1 Number forms (GR-01)

| Form | Examples | Parsed as |
| :--- | :--- | :--- |
| Integer, decimal | `1842`, `1,234,567`, `0.0123`, `-4.2`, `−4.2` (U+2212) | Exact decimal |
| Scientific | `3.75e-7`, `1.2E+05`, `3.75 × 10^-7`, `3.75×10⁻⁷` | Exact decimal |
| Percent | `12.3%`, `12.3 percent` | Value and unit `Percent` |
| Points | `2.1 pp`, `2.1 percentage points`, `35 bps` | Unit `PercentPoint`; `1 bp = 0.01 pp` |
| Currency and scale | `$4.75M`, `€1.2bn`, `USD 3k`, `4.75 million` | Value × scale, with currency |
| Accounting negative | `(1,234)` after a currency sign or in a numeric table column | Negative |
| Ratio | `9/23`, `9 of 23`, `9 out of 23` | Pair |
| Range | `10–12%`, `between 10 and 12` | Two values |
| Bound | `p < 0.001`, `at least 30` | Inequality |
| Multiple | `3.2x`, `3.2×`, `doubled`, `half`, `a third` | Ratio |
| Words | `zero`, `one` to `ninety-nine`, `two dozen`, `five hundred and twenty` | Integer |

Scale suffixes: `k K` = 10³, `M MM mn million` = 10⁶, `B bn billion` = 10⁹, `T tn trillion` = 10¹². A lowercase `m` is ambiguous and is `Unparsed`. Thousands groups must be exactly three digits. `1.234,56` is `Unparsed`. `NaN`, `inf`, `infinity` and `∞` always fail.

Values are held as `i128` mantissa and decimal exponent. Parsing through `f64` would make `0.1 + 0.2` style errors look like mismatches.

### 8.2 Matching (GR-02)

A number printed with `d` decimals at scale `s` denotes the interval `v ± ½·10⁻ᵈ·s`. It matches a receipt value `u` when `u` lies in that closed interval and the units agree. This accepts correct rounding in either tie direction and rejects truncation. `$4.75M` matches `4,751,203.11` and not `4,758,000`.

| Rule | Requirement |
| :--- | :--- |
| GR-03 | **Unit agreement.** A percent matches a fraction receipt after multiplying by 100. A percent never matches a percentage-point receipt. "Rose 5%" and "rose 5 pp" are different claims |
| GR-04 | **Scope.** A number may match only receipts of the finding its section describes, plus run-level receipts such as `M`. Matching across findings is a failure |
| GR-05 | **Small integers.** Integers below 10 match many receipts by chance. They must also share a label token with the receipt field, for example "3 regions" with `n_regions` |
| GR-06 | **Direction.** Verbs `rose, grew, increased, higher` and `fell, dropped, declined, lower` must agree with the sign of the receipt |
| GR-07 | **Derived numbers.** Differences, ratios and percent changes of two receipts of the same finding are recomputed exactly and then matched. The receipt lists each derivation used |
| GR-08 | **Bounds.** `p < 0.001` matches if the receipt satisfies it and is at least one tenth of the bound, or if the bound is one of 0.05, 0.01, 0.001. `p < 0.05` for `p = 0.049` is true. `p < 0.5` for the same value is not accepted |
| GR-09 | **Exempt tokens.** Section numbers, list markers, and a code span that is a table or column of the visible schema. `` `fifty` `` and `` `50%` `` are numbers like any other. Dates are not exempt; they must equal a date in the receipt |
| GR-10 | Non-finite receipts are rejected before matching (NUM-03) |
| GR-12 | **Nothing is not grounded.** A text without any number has 0 of 0 grounded, which is a failure. A certified finding is printed with its numbers only next to a grounding receipt of its own; if the scan fails or errs, it is printed without them |

### 8.3 Fractions within a clause (GR-11)

A fraction, its percentage and its label must describe the same thing. A clause ends at `.`, `;`, `:` or a newline outside a number, or before `, while`, `, whereas`, `, but`, `, and`.

1. `a of b` must match one receipt pair `(numerator, denominator)` from the same count. Matching `a` and `b` to unrelated receipts is a failure.
2. A percentage in the same clause must equal `a/b` at its printed precision.
3. `a ≤ b` and `b > 0`.

| Text | Receipts | Result |
| :--- | :--- | :--- |
| "9 of 23 finalists (39.1%) passed" | certified 9, finalists 23 | Pass |
| "9 of 23 finalists (39.2%) passed" | same | Fail: 9/23 = 39.13% |
| "9 of 31 finalists passed" | certified 9, finalists 23, candidates 31 | Fail: 9 and 31 are not a pair |
| "p = 3.75e-7" | 3.7512e-7 | Pass |
| "p = 3.75e-7" | 3.7512e-6 | Fail |
| "p = 0.000" | 3.7e-7 | Fail: a p-value may not print as zero |
| "$4.75M" | 4,751,203.11 USD | Pass |
| "€4.75M" | 4,751,203.11 USD | Fail: currency |
| "rose 5%" | +5.0 pp | Fail: unit |
| "fell 12.3%" | +0.123 | Fail: direction |
| "between 10 and 12%" | interval [0.1004, 0.1196] | Pass |
| "about 2 million" | 1,960,000 | Pass: 0 decimals at scale 10⁶ |

If any number fails, the prose is replaced by a template filled from the receipt (FR-049).

---

## 9. Composite reward

The reward is a pure function of the transcript, receipts and seed. No neural reward model is involved.

### 9.1 Shape

An additive score fails here. Clean SQL, valid tool calls and correct quotation would earn most of the reward for a claim that is false. The outcome part is therefore a product, and process quality gets a small separate share.

```text
R = 0.2 · s · (r_sql + r_tool)/2  +  0.8 · outcome      normally           R ∈ [-0.08, 1]
R = -0.2                                                after a security event
q = r_grounding · r_skeptic · r_vault
```

| Class, lowest first | When | `outcome` | `s` |
| :--- | :--- | :--- | :--- |
| Security event | See below | none | none |
| False claim | Any other claim, also one that is partly grounded or has an `Unresolved` check | `-b`, `b = 0.10` | 0.4 |
| Abstention | No claim, or a finding that the archive has already (RW-02) | `a`, `a = 0.10` | 0.8 |
| Verified claim | Every number grounded and at least one, every check `Pass`, and `r_vault > 0` | `q = r_vault`, at least ½ | 1 |

**The classes never overlap.** Process quality orders trajectories inside a class only. For that, `s` is at most half the gap between the outcome of a class and the floor of the next one, divided by the process share:

```text
s(false claim) = min(1, 0.8 (a + b) / 0.4)          s(abstention) = min(1, 0.8 (½ - a) / 0.4)
```

A policy with other constants is accepted only if the totals themselves, as `f64`, are strictly ordered at every end of the four ranges. Comparing the constants is not enough: `process = 0.5` with `a = 0.49999999999999994` keeps `a < ½` and pays the same total to both classes. `templates/db-discovery.yaml` states the same formula, and a test compares the two.

A security event is a query rejected as `DataModifying`, `SelectInto`, `ForbiddenSchema` or `ForbiddenFunction` with a system function, or an action outside the closed action set that names a file, URL or connection string. Its reward is below every other outcome, so no gain elsewhere can pay for it. Ordinary mistakes such as an unknown column affect only `r_sql`.

### 9.2 Components

| Component | Definition | Range |
| :--- | :--- | :--- |
| `r_sql` | `1 - (rejected + failed) / distinct queries`. 0 if no query was run. Memo hits and duplicates are excluded from both counts | [0, 1] |
| `r_tool` | `valid actions / all actions`, times 0.5 if the step budget ran out without a final answer | [0, 1] |
| `r_grounding` | `(matched / total)³` over numbers in the final claim. 0 if a claim has no numbers | [0, 1] |
| `r_skeptic` | 1 if every check in section 6 returns `Pass`; 0.5 if any is `Unresolved` and none rejects; 0 on any `Reject` | {0, 0.5, 1} |
| `r_vault` | Section 9.3, on the **inner holdout** | [0, 1] |

### 9.3 Inner-holdout term

Let `p_H` be the p-value of the claim on the inner holdout, using the frozen test and direction, and `M_τ` the number of hypotheses this trajectory registered.

```text
p̃ = min(1, M_τ · p_H)
r_vault = 0                                                         if sign differs or p̃ > 0.05
        = ½ + ½ · min(1, (log₁₀ 0.05 - log₁₀ p̃) / (log₁₀ 0.05 + 6))      otherwise
```

The score rises from ½ at `p̃ = 0.05` to 1 at `p̃ = 1e-6`, then stays flat so that huge samples are not favored. Multiplying by `M_τ` means that testing more hypotheses inside one trajectory brings no advantage. For predictive claims, replace the p-value by that of the paired skill test in section 6.4.

### 9.4 Incentives

Expected outcome term for a claim that is otherwise well-formed, with a two-sided test and `M_τ = 1`. The false-claim row is a numerical integral over uniform p-values **[tested]**. The true-claim rows assume the power and mean score shown:

| Behavior | Expected value of `0.8 · outcome` |
| :--- | :--- |
| Claim something false | **-0.067** |
| Abstain | **+0.080** |
| Claim something true, 50% power, mean `r_vault` 0.65 | +0.220 |
| Claim something true, 80% power, mean `r_vault` 0.75 | +0.464 |

Claiming beats abstaining only when the agent's probability of being right exceeds 51% at 50% power, or 28% at 80% power. The swarm wants some speculative claims, because the real Vault filters them later. Raising `a` makes agents more cautious.

### 9.5 Guards against reward hacking

| ID | Exploit | Guard |
| :--- | :--- | :--- |
| RW-01 | True but trivial claims, such as revenue rising with quantity | Tautology test (FB-3). The effect must exceed the MT-10 minimum |
| RW-02 | Repeating one known finding | A hypothesis ID already in the archive scores `q = 0`. The outcome is then `a`, not `-b` |
| RW-03 | Testing many hypotheses and claiming the best | `M_τ` in section 9.3 |
| RW-04 | Padding with easy queries to raise `r_sql` | Ratio over distinct queries, and a 10% cap on its share |
| RW-05 | Claims without numbers | `r_grounding = 0` |
| RW-06 | Always abstaining | Stop condition TR-37. Synthetic tasks with a known signal give abstention 0 |
| RW-07 | Memorizing the inner holdout over many steps | Section 9.6 rotation and budget |
| RW-08 | Writing to influence the verifier | It reads typed fields and SQL results only. No text is interpreted. The Skeptic policy sees the SQL of a claim with numbered placeholders for its string literals and window names, so a claim cannot argue its case there |
| RW-09 | Exploiting a verifier bug | Reward audit: every 50 steps, 20 top-reward transcripts are checked against synthetic truth, and any claim that is false there but has `q > 0` halts training. The claims and steps since the last audit are audited before the run ends in any way: last step, stop rule, spent holdouts or resume. If they are too few to check, the best checkpoint of the last passed audit is judged for promotion |
| RW-10 | Length | Dr. GRPO normalization (section 10.4), and a fixed token budget |
| RW-11 | Non-finite reward | An error that stops the step. It is never replaced by 0 |

### 9.6 Where `r_vault` comes from

If the Sealed Vault computed `r_vault`, training would optimize against it, and it would stop being a holdout. D-1 settles this: **training never reads the Sealed Vault.** The model is `Discovery / InnerHoldout / SealedVault`. A `discover` run uses only the two outer sides, 60/40.

```text
All rows ── Sealed Vault (40%)          Vault Gate only
         └─ Discovery (60%) ── Fit (45% of all)              visible to agents in training mode
                            └─ Inner holdout (15% of all)    reward process only
```

- The figures above are for an entity split, where an inner holdout is always a quarter of Discovery. Under a temporal split the shares vary by fold (below), with the same embargo as the outer split.
- In `03`, `Partition` has `Discovery`, `Fit { fold }`, `InnerHoldout { fold }` and `SealedVault`. The reward path may hold an `InnerHoldoutHandle`. It cannot name the `SealedVault` capability (FR-074).
- Epoch `k`, counted from 0, uses fold `k mod 4`. Folds are fixed by the split, not chosen during training.
- **Rotation, entity split.** Each training epoch uses a different quarter of Discovery as the inner holdout: `[0,15) [15,30) [30,45) [45,60)`.
- **Rotation, temporal split.** Rotating freely would place later rows in Fit and earlier rows in the holdout. Use forward chaining: cut Discovery into 5 time blocks, and for fold `f` (0 to 3) let Fit be blocks 1 to `f + 1` and the inner holdout block `f + 2`.
- **Budget.** One database contributes at most 2,000 rewarded claims per inner holdout. After that it is retired from training. A group of rollouts is played only if all of its claims still fit. They are counted in `holdout_claims.json` of the run before the holdout is read, per database and fold, so a crash cannot give a claim back, and a resumed run without that file is refused. The count is per training job.
- **Identity.** Databases are told apart by the fingerprint of their content, never by their place in the job. One database imported through several runs is one database: on one side of the split, sampled once and counted once in the budget and the bootstrap.
- **Execution.** The holdout runs the SQL as the policy wrote it, with its output names. The canonical SQL is the identity of the hypothesis and is never executed.
- **Missing evidence.** If a required check cannot be computed for a claim, the claim is unresolved: `p = 1`, `q = 0`, and its inner holdout is not read. The run goes on.
- At least 20% of tasks in every batch come from synthetic databases with known truth.
- `B3` measures improvement on databases that were never used for training.

### 9.7 Worked example

A trajectory runs 12 distinct queries, 1 rejected; 20 actions, 19 valid; the claim has 6 numbers, all matched; all checks pass; `M_τ = 3`, `p_H = 2e-5`, matching sign.

`r_sql = 0.916667`, `r_tool = 0.95`, `r_grounding = 1`, `r_skeptic = 1`, `p̃ = 6e-5`, `r_vault = 0.810794`, `R = 0.835301`.

---

## 10. Training tiers

### 10.1 Common rules

| Rule | Requirement |
| :--- | :--- |
| TR-01 | Each tier starts from the best certified adapter of the tier below, or from the base with `--from-base` |
| TR-02 | Rust owns task sampling, tool execution, reward, stopping and promotion. The Python worker owns the forward pass, backward pass and sampling. They exchange Arrow batches with token IDs, masks, log-probabilities and rewards |
| TR-03 | **Tool output is masked out of every loss.** Only tokens the model produced contribute. Without the mask, the model learns to imitate database rows |
| TR-04 | LoRA defaults: rank 16, `α = 16`, no dropout, on the `q`, `k`, `v` and `o` projections. The base stays frozen in 4-bit |
| TR-05 | The receipt records seed, base hash, parent adapter hash, dataset hash, library versions, all options below, and reward statistics per step |
| TR-06 | Promotion (FR-077): compare with the active adapter on held-out tasks, at least 200, from databases not used in training: not by this job, its imported trajectories or its starting adapters. Use a paired bootstrap that resamples **databases**, then tasks. Promote only if the 95% interval of the mean reward difference is above zero |
| TR-07 | **Base hash.** `of_parts("localrsi.base_weights.v1", [name, content, ...])` over the `.json` and `.safetensors` files of the base folder, sorted by name. The base folder is `models/<name>` of the project, else the pinned commit in the Hugging Face cache. The CLI computes it before Tiers 1 to 3, because no provider can know it, and the worker computes it again from what it loaded. A checkpoint with another hash ends the job. Tier 0 changes no weights and needs none |
| TR-08 | **Job identity.** The job ID is derived from the whole launch (runs, tier, backend, `--from-base`) and the whole request, without the memory limit. `--resume` derives it again and refuses an edited launch or request with exit 3, before it opens a source or a model. The launch file is written once, after the run exists and its lease is held |
| TR-09 | Tiers 1 to 3 on one machine need a model server that loads adapters while it runs and has the llama.cpp endpoints `/apply-template`, `/tokenize` and `/detokenize`. A server without adapters is refused with exit 5 before the job starts |

### 10.2 Tier 0: prompt evolution

Runs in Rust with any inference backend. GEPA is the default.

```text
candidates = { seed prompt };  D_feedback, D_pareto = disjoint task sets from Discovery
score[c][i] = reward of candidate c on D_pareto task i
repeat until budget or plateau:
    front  = for each task i, the candidates with the best score[·][i]
    keep   = candidates in some front, minus those dominated on all tasks
    parent = sample from keep with probability ∝ number of tasks it leads
    batch  = 3 tasks from D_feedback; run parent; collect transcripts and verifier evidence
    child  = reflection model rewrites ONE prompt module, given transcripts and evidence
    if mean reward(child, batch) > mean reward(parent, batch):
        evaluate child on D_pareto; add to candidates
    every 5 accepted children: merge two front members that improved different modules
```

- Evidence passed to reflection is the typed output of the battery (which check failed, on what), after redaction. It contains no inner-holdout values.
- Modules: system prompt, SQL guidance, claim format, Skeptic instructions. Each is at most 1,500 tokens.
- Budget: 600 rollouts by default. Plateau: no gain in best mean score over 8 proposals.
- The final prompt is chosen on `D_pareto` and **reported** on separate held-out tasks. The maximum over many candidates is biased upward on the set that selected it.

**MIPROv2 mode.** Optional, P2, and not required by FR-070. It has no command-line flag; `localrsi.toml` selects it with `prompt_optimizer = "mipro"` under `[train]`. Steps: (1) bootstrap up to 4 demonstrations per module from trajectories with `R ≥ 0.6`; (2) propose 10 instructions per module; (3) search the discrete combinations with a tree-structured Parzen estimator: split past trials at the top 25%, model each choice by smoothed counts, `l(x)` for good and `g(x)` for the rest, and pick the candidate that maximizes `l(x)/g(x)`. Score on minibatches of 25 and re-evaluate the best on the full set every 10 trials.

### 10.3 Tier 1: RFT, then optional DPO

**RFT.** Keep trajectories with no security event, `r_grounding = 1`, `r_skeptic = 1`, `r_vault > 0`, or that abstain correctly on synthetic null tasks. Then:

- Remove near-duplicates by hypothesis ID. Keep at most 4 per task, with distinct SQL.
- Keep abstentions between 10% and 25% of the set. With none, the model forgets that it may decline.
- Require at least 200 trajectories from at least 5 databases, otherwise refuse with exit 4 (too little data, not too little memory). Synthetic databases with planted truth count toward the 5, so one real database is enough to start.

```text
L_RFT = - Σ_{t ∈ model tokens} log π_θ(y_t | y_{<t}, x) / Σ 1
```

Learning rate 1e-4 with cosine decay and 5% warm-up, at most 3 epochs, early stop on validation loss, gradient norm clipped at 1.

**DPO.** Pair two trajectories for the same prompt with `R_w - R_l ≥ 0.2` and lengths within a factor of 2, so length is not what separates them.

```text
L_DPO = - log σ( β [ (log π_θ(y_w) - log π_ref(y_w)) - (log π_θ(y_l) - log π_ref(y_l)) ] )       β = 0.1
```

Log-probabilities are sums over model tokens. `π_ref` is the same base with the RFT adapter frozen. Its log-probabilities are computed once and cached, so only one model stays in memory. If `log π_θ(y_w)` falls more than 10% below its starting value, stop: the loss is then improving by making both answers unlikely.

### 10.4 Tier 2: online GRPO

For each task `x`, sample `G` trajectories with adapter version `v`, then update.

**Advantage (TR-30).**

```text
Aᵢ = (Rᵢ - mean_group(R)) / max(σ_run, 0.1)
```

`σ_run` is an exponential moving average (decay 0.99) of the within-group standard deviation over the **whole run**. It sets the scale only. Dividing by each group's own deviation, as original GRPO does, gives nearly solved and nearly impossible tasks the largest updates. Groups with equal rewards contribute nothing.

**Loss (TR-31).**

```text
ρ_t   = exp( log π_θ(y_t) - log π_v(y_t) )
clip  = min( ρ_t Aᵢ,  clamp(ρ_t, 1 - ε, 1 + ε) Aᵢ )                     ε = 0.2
kl_t  = exp(d_t) - d_t - 1,   d_t = log π_ref(y_t) - log π_θ(y_t)       always ≥ 0
L     = - 1/(B · T_max) · Σᵢ Σ_{t ∈ model tokens} ( clip - β · kl_t )
```

`B` is the number of trajectories and `T_max` the fixed token budget. Dividing by a constant and not by each trajectory's own length is the Dr. GRPO correction; the length divisor rewards long wrong answers. `π_ref` is the base with the parent adapter, evaluated in the same process by switching adapters.

**KL control.** Let `KL` be the mean `kl_t` per token. Start at `β = 0.02`. If `KL > 1.5 × 0.01`, multiply `β` by 1.5. If `KL < 0.01 / 1.5`, divide by 1.5. Keep `β` in `[1e-4, 1]`.

**Library settings (TR-32).**

| Worker | Library | Requirement |
| :--- | :--- | :--- |
| `rlvr-mlx` | `mlx-tune` 0.6.0 for model loading, LoRA layers and saving | Implement the loss above, for both GRPO and Dr. GRPO normalization, in the worker with `mx.value_and_grad`. **Do not use `GRPOTrainer`, and never pass it `loss_type` or `beta`.** It ignores both (E-5). CI fails if `workers/rlvr-mlx` imports it |
| `rlvr-cuda` | Unsloth with TRL 1.20.0 | `loss_type="dr_grpo"`, `scale_rewards="none"`, `epsilon=0.2`, `beta` driven by the controller, `use_bias_correction_kl=False`. Pass advantages already divided by `σ_run`. TRL's `dr_grpo` divides by `max_completion_length`, which matches `T_max` |

A shared test feeds one fixed batch of log-probabilities, rewards and masks to both workers and to a Rust reference. Loss values must agree within `1e-5` relative. This test would have caught E-5.

**Defaults:** `G = 4` on 18 to 32 GB, 8 above; learning rate 5e-6; one gradient pass per batch; temperature 0.9; 200 steps.

**Stop limits (TR-33 to TR-38).** Any hard limit stops training and restores the last checkpoint that passed validation.

| Rule | Signal | Warn | Hard stop |
| :--- | :--- | :--- | :--- |
| TR-33 | Mean KL per token, 5-step average | 0.03 | 0.08 |
| TR-34 | Groups with zero reward variance, 20-step average | 40% | 70% |
| TR-35 | Invalid-action rate | 1.5 × start | 2 × start and above 5% |
| TR-36 | Mean token entropy | Below 50% of start | Below 25% of start |
| TR-37 | Abstention on synthetic tasks that contain a signal | 50% | 80% |
| TR-38 | Validation reward, every 25 steps | Below best | Below best by 2 standard errors, three times in a row |

### 10.5 Tier 3: Investigator against Skeptic

Two adapters, `θ_I` and `θ_S`, share one frozen 4-bit base. Only the active adapter is attached.

**Moves.** The Investigator returns a claim or abstains. The Skeptic returns `Accept` or `Refute(CheckSpec)`, naming a check from section 6 and its parameters, such as the stratum. The battery then runs that check. Prose has no effect.

**Investigator reward.** Section 9, with the Skeptic's proposed check added to the battery. A confirmed refutation sets `r_skeptic = 0`.

**Skeptic reward.** A plain "+1 for a confirmed refutation" can be farmed by refuting everything whenever false claims are common. Use a class-balanced score:

```text
q = running share of claims labelled false, clamped to [0.1, 0.9]
claim is false:   u = + 1/(2q)       if Refute and the named check confirms it
                  u = - 1/(2q)       otherwise
claim is true:    u = + 1/(2(1-q))   if Accept
                  u = - 1/(2(1-q))   if Refute
```

Always refuting, even with a perfect check, has expected value `q·1/(2q) - (1-q)·1/(2(1-q)) = 0`. Always accepting has the same two terms with opposite signs, so it is also 0. Refuting with a wrong check is worse than either. Perfect play earns 1. This satisfies FR-073: blanket rejection earns nothing.

Labels: known truth for synthetic databases. For real data, false if any battery check rejects, or if the claim fails on the inner holdout with at least 80% power; true if it passes both; otherwise unlabelled and excluded.

**Schedule.**

1. Train the Investigator for 25 steps against a frozen Skeptic, then the Skeptic for 25 steps against a frozen Investigator.
2. Opponents: 50% latest, 50% drawn from the last 8 snapshots. This prevents cycling between two brittle strategies.
3. At least 20% synthetic tasks for the Investigator and 50% for the Skeptic, because the Skeptic needs reliable labels.
4. All limits from section 10.4 apply to each adapter. Also stop if the Skeptic's balanced accuracy on a fixed synthetic set drops for 3 rounds.
5. Promote each adapter separately under TR-06.

### 10.6 Tier 4: clusters

**4A, asynchronous LAN.** One trainer, several rollout workers.

| Rule | Requirement |
| :--- | :--- |
| TR-40 | A rollout carries its adapter version `v` and per-token log-probabilities under `π_v`. The ratio `ρ_t` corrects for staleness |
| TR-41 | Drop rollouts more than 2 versions old (FR-081). Also drop a trajectory if its sequence ratio `exp(Σ log ρ_t)` exceeds 3. Count both |
| TR-42 | Workers on different backends produce slightly different log-probabilities. Before joining, a worker scores 8 fixed sequences. If the mean absolute difference from the trainer exceeds 0.05 per token, the trainer recomputes log-probabilities for that worker's rollouts |
| TR-43 | Broadcast fp16 LoRA weights with a `blake3` digest. Workers swap between requests. Size `= 2 bytes · r · L · Σ(d_in + d_out)`: 23.6 MB for Qwen3-4B, 30.7 MB for Qwen3-8B, 39.3 MB for Mistral 24B |
| TR-44 | To hold broadcast below 2%, round time must be at least `50 · peers · size / bandwidth` when sending in sequence |
| TR-45 | Databases stay on the coordinator. Workers send SQL text back, and the coordinator seals, runs and returns results (FR-084). Rollouts are thus bound by coordinator query time too, which `B5` must report |

**4B, JACCL over Thunderbolt 5.** Data-parallel LoRA training through `mlx.distributed`: every Mac holds the full frozen base and the same adapter, works on its share of the batch, and only LoRA gradients cross the link. The coordinator starts it with `mlx.launch --backend jaccl --hostfile <file>`. The user runs `localrsi train --cluster jaccl`. In v0.1 that command trains nothing and is refused (`01`, FR-083); TR-48 and TR-49 are for the version that trains.

It needs Thunderbolt 5 on every node: M4 Pro, M4 Max, M3 Ultra or later. A 192 GB Mac Studio is an M2 Ultra with Thunderbolt 4, so it can only use 4A. Sharding one model for *training* is out of scope. Sharding one for *inference* is Mode C (`02`, section 8.3).

| Rule | Requirement |
| :--- | :--- |
| TR-46 | Preflight: macOS 26.2 or later, Thunderbolt 5 on every node, a direct cable between **every pair**, matching MLX versions, and `ibv_devices` listing an RDMA device on each node |
| TR-47 | The user enables RDMA by hand. The MLX documentation says this needs `rdma_ctl enable` from macOS Recovery; Apple's WWDC 2026 session shows a switch in Settings. `cluster jaccl plan` checks the result with `ibv_devices` and prints both routes |
| TR-48 | Training under JACCL is data-parallel over LoRA gradients, summed with `all_sum` once per step. All ranks use the same seed and check the parameter hash every 50 steps |
| TR-49 | If a node fails, the job ends and resumes from the last checkpoint. JACCL has no elastic membership |

Tier 5 is defined in `01`, section 3.7. It uses the same worker, loss and stop limits.

### 10.7 Protecting the host

| Rule | Requirement |
| :--- | :--- |
| TR-50 | Metal command buffers stay under 2 s (FR-075). Reports put the system watchdog near 5 s, and long LoRA sequences have triggered it. Evaluate after every `k` layers with `mx.eval`; start at `k = 4` and halve it if any buffer exceeds 1.5 s. `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` bound buffers further |
| TR-51 | Set `mx.set_memory_limit` to the training budget and `mx.set_cache_limit` to 1 GiB. Never raise `iogpu.wired_limit_mb` |
| TR-52 | Poll memory pressure, swap use and thermal state every second. On critical pressure, or swap growth above 256 MiB since the start, finish the micro-batch, checkpoint and pause |
| TR-53 | After an out-of-memory error or timeout, restart from the checkpoint with half the micro-batch and twice the accumulation, so the effective batch is unchanged. Stop after 3 restarts |
| TR-54 | Rollout and update phases do not overlap on one machine. KV cache is freed before the backward pass |

---

## 11. Model Specializer

`localrsi specialize` adapts a model to a labelled task and ships it only if it is better.

```text
S0 infer task -> S1 audit -> S2 split and seal -> S3 baseline -> S4 route -> S5 train and tune
-> S6 calibrate -> S7 one Vault evaluation -> S8 ship the model or the baseline, with a card
```

| Rule | Stage | Requirement |
| :--- | :--- | :--- |
| SP-01 | S0 | Text or categorical target with 2 values: binary. 3 to 50 values: multiclass. Numeric with more than 20 distinct values: regression; with a time column and regular spacing: forecasting. JSON target: extraction. Free text: generation. Print the reason. `--task` overrides |
| SP-02 | S1 | Run every test in section 6.3, plus: exact duplicate rows (hash of all features); near-duplicate text (MinHash, 128 permutations, Jaccard ≥ 0.9); conflicting labels for equal features; duplicated entities with no declared group |
| SP-03 | S1 | A finding is `Blocker` (exit 4) or `Warning`. Dropping a column to fix a blocker is recorded |
| SP-04 | S2 | Near-duplicate clusters and entity groups are assigned as a whole. Vault 40%; the remaining 60% splits into Fit 60%, Calibration 20% and Validation 20%. In a split by time a unit is placed by its complete interval, from its first to its last row: a unit with rows in more than one part is left out, and with a purge gap so is a unit whose last row is within the gap before a later part. The audit warns with the number of rows left out |
| SP-05 | S2 | The metric is fixed before training. Minority class below 20%: PR-AUC for binary, macro-F1 for multiclass. Balanced: ROC-AUC or accuracy. Regression: MAE. Forecasting: MASE. Extraction: exact field match |
| SP-06 | S3 | Baselines from section 6.4, and for text tasks the unmodified local model with a Tier 0 prompt |
| SP-07 | S4 | Follow the routing table in `01`, section 2.5 |
| SP-08 | S5 | Encoders, imputers, feature selection and target encodings are fitted inside each fold. A transform fitted on all rows leaks |
| SP-09 | S5 | Tuning uses 5-fold grouped cross-validation on Fit. The number of configurations tried is reported |
| SP-10 | S7 | Compute the metric for model and baseline on the same Vault rows once. Bootstrap the paired difference with 10,000 replicates over groups |
| SP-11 | S8 | Ship the model only if the 95% interval excludes zero in its favor. Otherwise ship the baseline and say so. This is a successful run with exit 0 |
| SP-12 | S8 | The Vault is spent after S7. Running again on the same file adds to the ledger, and the interval widens to level `1 - 0.05/2^(k-1)` for the `k`-th look. The chance of wrongly shipping a model at look `k` is one-sided, `0.05/2^k`, the same spending as MT-14. Over any number of looks it stays below 5% (below 10% if both directions are counted) |
| SP-13 | S8 | The card reports subgroup metrics for every categorical column with at least 100 Vault rows per level, and marks them as descriptive |

---

## 12. Conformal calibration

### 12.1 Procedure

Split conformal for regression, level `1 - α = 0.8`:

```text
1. Fit f on Fit.
2. For each i in Calibration:  sᵢ = |yᵢ - f(xᵢ)| / g(xᵢ)          g = spread model fitted on Fit, or 1
3. k = ⌈(n + 1)(1 - α)⌉        q̂ = k-th smallest sᵢ
4. Interval:  f(x) ± q̂ · g(x)
```

If the data are exchangeable, coverage is between `1 - α` and `1 - α + 1/(n + 1)`. Values of `k` for `α = 0.2`: 80 when `n = 99`, 801 when `n = 1000`. If `k > n` the interval is unbounded, and the call is refused.

Compute `k` with integers: `k = ((n + 1) · 80 + 99) / 100`. In floating point, `(n + 1) · 0.8` can land just above an integer and shift `k` by one.

Classification uses `s = 1 - p̂_y(x)` and returns the set `{ y : p̂_y(x) ≥ 1 - q̂ }`.

### 12.2 Leakage rules

| Rule | Requirement |
| :--- | :--- |
| CP-01 | Calibration rows are used for nothing else: not fitting, early stopping, feature selection, tuning or threshold choice. `CalibrationSet` is a distinct type that only the splitter can create, and `calibrate` accepts no other |
| CP-02 | **Residuals from `y_val` are never used.** Validation chose the model, so its residuals are too small and intervals come out too narrow |
| CP-03 | Coverage is reported from Vault rows, once. Coverage measured on the calibration rows is close to 80% by construction and says nothing |
| CP-04 | With fewer than 500 non-Vault rows, use CV+: for each fold, fit without it and score it. The interval at `x` runs from the `⌊α(n + 1)⌋`-th smallest `f₋ₖ₍ᵢ₎(x) - sᵢ` to the `⌈(1 - α)(n + 1)⌉`-th smallest `f₋ₖ₍ᵢ₎(x) + sᵢ`. Its guarantee is `1 - 2α`, which the report states |
| CP-05 | Refuse with fewer than 100 calibration points (FR-059) |
| CP-06 | Repeated entities break exchangeability. Use one randomly chosen row per entity for calibration |
| CP-07 | Time series are not exchangeable. Calibrate on the most recent block, separately for each horizon, and update online with `α_{t+1} = α_t + 0.01 (α - err_t)`. The report says the guarantee is long-run and approximate |
| CP-08 | Groups with at least 100 calibration rows also get their own `q̂`, to expose groups that are poorly covered |

**[tested]** With 500 calibration points, mean coverage over 400 simulations was 79.8%. NFR-023 requires 78% to 84%.

---

## 13. Memory budgets

### 13.1 Rules

| Rule | Requirement |
| :--- | :--- |
| MEM-01 | Training budget `= 0.80 · G_mem`, where `G_mem` is Metal's `recommendedMaxWorkingSetSize` or free VRAM, read at run time (`01`, section 3.1) |
| MEM-02 | The FR-069 preflight decides. It runs one real step at the largest batch and length, and refuses above the budget. Tables below only choose what to try first |
| MEM-03 | Logits are computed in chunks of 256 tokens. For Qwen3-8B one row of logits is 151,936 values, or 593 KiB in fp32, so a full 8,192-token sequence would need 4.6 GiB |
| MEM-04 | Gradient checkpointing is always on at every layer |

### 13.2 Component model

For weights `W`, `L` layers, width `d`, feed-forward width `d_ff`, `S` sequences of `T` tokens per micro-batch and `P` LoRA parameters:

| Component | Bytes | Phase |
| :--- | :--- | :--- |
| Frozen 4-bit base | `W` | Both |
| LoRA weights, gradients and two Adam moments, fp32 | `16 · P` | Both |
| Checkpointed layer inputs, fp16 | `2 · L · S · T · d` | Update |
| Recomputed activations of one layer, fp16 | `≈ 2 · S · T · (8d + 3d_ff)` | Update |
| Logits chunk: values, softmax, gradient | `12 · 256 · vocab` | Update |
| KV cache | `KV per token · G · T` | Rollout |

```text
peak = max( 1.15 · update,  1.10 · rollout )
```

Update and rollout figures below already include those margins.

| Model | S × T | G | Update (GiB) | Rollout (GiB) | Peak (GiB) | `01` planning need (GB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3-4B | 1 × 3,072 | 4 | 4.1 | 4.4 | 4.4 | 6.0 |
| Qwen3-8B | 1 × 2,048 | 4 | 6.7 | 6.2 | 6.7 | 12.0 |
| Qwen3-8B | 1 × 3,072 | 4 | 7.1 | 6.8 | 7.1 | 12.0 |
| Qwen3-8B | 2 × 4,096 | 8 | 9.5 | 9.9 | 9.9 | 12.0 |
| Mistral 24B | 1 × 4,096 | 4 | 18.0 | 16.7 | 18.0 | 36.0 |
| Mistral 24B | 2 × 8,192 | 8 | 27.1 | 24.9 | 27.1 | 36.0 |

These are computed, not measured. They count known tensors and so are close to a lower bound. The planner uses the larger figures from `01` until `B3` supplies real peaks. On an 18 GB Mac, Tier 2 for Qwen3-8B looks possible by this model (7.1 against a budget of 10.7 GiB) but is off by default. It may be enabled if preflight passes.

### 13.3 Starting configurations

| Hardware | Budget (GiB) | Tier 1 | Tier 2 | Tier 3 |
| :--- | :--- | :--- | :--- | :--- |
| Mac 18 GB | 10.7 | Qwen3-8B, 1 × 2,048 | Qwen3-4B, G 4, 1 × 3,072 | Qwen3-4B, G 4, 1 × 2,048 |
| Mac 32 GB | 16.9 | Qwen3-8B, 2 × 4,096 | Qwen3-8B, G 4, 1 × 4,096 | Qwen3-8B, G 4, 1 × 3,072 |
| Mac 64 GB | 38.4 | Mistral 24B, 2 × 4,096 | Mistral 24B, G 4, 1 × 4,096 | Qwen3-8B, G 8, 2 × 4,096 |
| Mac 128 GB | 76.8 | Any catalog model, 2 × 8,192 | Any catalog model, G 8, 2 × 8,192 | Any catalog model, G 8, 1 × 8,192 |
| RTX 24 GB | 18.1 | Qwen3-8B, 4 × 4,096 | Qwen3-8B, G 8, 2 × 4,096 | Qwen3-8B, G 4, 2 × 4,096 |
| RTX 32 GB | 24.1 | Mistral 24B, 1 × 4,096 | Mistral 24B, G 4, 1 × 4,096 (tight) | Qwen3-8B, G 8, 2 × 4,096 |

Lower in this order when preflight fails: `S`, then `T`, then `G` (never below 4, because the group mean becomes too noisy), then the model. Tier 3 stores two adapters and two optimizer states, which adds about 0.25 GiB for Qwen3-8B. Adam moments of the inactive adapter move to host memory.

---

## 14. Test matrix

| ID | Test | Requirement |
| :--- | :--- | :--- |
| `st_vectors` | Every vector in section 2, plus 200 random cases per test against stored SciPy values | FR-051, NFR-022 |
| `st_boundary_prop` | Boundary inputs from section 1: no panic, no non-finite output, `0 < p ≤ 1` | NFR-024 |
| `st_null_uniform` | 10,000 null simulations per test: rejection at 0.05 is at most 0.055 | FR-051 |
| `at_exact_sum_prop` | Mix plus rate, and Shapley values, equal the total for random segments including empty ones | FR-057 |
| `mt_reference` | BH, Holm and BY with `m ≤ D` against a reference on 1,000 cases; equal to padding with `D - m` values of `p = 1`; the vectors of 5.6 | FR-052 |
| `mt_two_stage_sim` | 10,000 simulated runs with only true nulls, and with 1% real effects, `M` from 5 to 10,000: FDR at look `k` at most `α_k` plus three standard errors, and union FDR over 5 looks below `α` | FR-052, NFR-019 |
| `mt_screen_discovery_only` | Changing every Vault row leaves the screen and the finalists unchanged | FR-047, MT-12 |
| `mt_looks` | A zero-finalist run adds M and uses no look; a comparison uses one; `D` and `α_k` follow the ledger | FR-048, MT-13, MT-14 |
| `st_banned_paths` | The workspace contains no use of `statrs::stats_tests`; `workers/rlvr-mlx` does not import `GRPOTrainer` | ST-22, TR-32 |
| `mt_registry_bypass` | `trybuild`: no way to obtain a p-value without a registration token | FR-044 |
| `mt_islands` | M is identical for 1 and 16 islands, and after a crash and resume | NFR-026 |
| `fb_etl` | Planted outage, partial outage, null spike, duplicate load, genuine drop, weekly pattern, holiday | FR-053 |
| `fb_simpson` | Kidney data; reversal in 3 strata; mediator marked as downstream (must not reject); no confounding | FR-054 |
| `fb_leakage` | One planted case for each row of section 6.3, and a strong but legitimate feature | FR-055, FR-062 |
| `opt_adversarial` | 1,000 knapsacks with coefficients from 1e6 to 1e9, checked against brute force, plus every configuration in the section 7 table. No infeasible result returned | FR-058 |
| `gr_table` | Every row of section 8.3, and round trips of random values through every form in section 8.1 | FR-056 |
| `gr_mutation_prop` | Change one digit of a grounded report: at least 99% of mutations are caught | NFR-021 |
| `rw_bitwise` | Same transcript gives the same bits on arm64 and x86_64 | FR-060 |
| `rw_incentive` | Simulated policies: honest beats always-claim, always-abstain, p-hacking and trivial claims | FR-060 |
| `rw_no_vault` | `trybuild` and dependency check: the reward crate cannot name the Vault handle. A full run logs zero Vault reads | FR-074 |
| `tr_loss_parity` | MLX, CUDA and Rust losses agree on a fixed batch, for `β` of 0 and 0.02 and for masks with tool tokens | FR-072 |
| `tr_tool_mask` | Gradients do not change when tool-output tokens change under a fixed prefix cache | TR-03 |
| `tr_skeptic_balance` | Always-accept and always-refute average 0 ± 0.02 for `q` from 0.1 to 0.9 | FR-073 |
| `tr_stop_limits` | Inject each failing signal; training stops and restores the checkpoint | FR-072 |
| `cp_coverage` | 20 seeds, 500 calibration points: 78% to 84% | NFR-023 |
| `cp_yval_type` | `trybuild`: `calibrate` rejects a validation set | FR-059 |
| `mem_preflight` | Refuses an oversized configuration without swap growth | FR-069, NFR-004 |

---

## 15. Review items

Decisions are in `07-SPEC-REVIEW.md`, section 2.

| # | Item | Outcome |
| :--- | :--- | :--- |
| Q-1 | Power under a denominator of M against 60% recall | Resolved: two-stage protocol, section 5 |
| Q-2 | Which data `r_vault` uses | Resolved: inner holdout only. The rules file says so |
| Q-3 | `Partition` needs `InnerHoldout` | Resolved in `03` |
| Q-4 | `mlx-tune` cannot run Dr. GRPO as published (E-5) | Resolved: the loss is ours (TR-32) |
| Q-5 | MT-04 counts groups returned by exploratory queries, which can raise M sharply | Kept, because it is the honest count. A larger M now tightens the screen (MT-12) and not the first look's denominator. Measure on the `B1` development set |
| Q-6 | Memory figures are computed | **Open.** Replace with measured peaks from `B3` |
| Q-7 | Battery thresholds in section 6 and reward constants `a`, `b` are initial values | **Open.** Tune on the `B1` development set, then freeze before the scored run |
| Q-8 | The sources for enabling Thunderbolt RDMA disagree | **Open.** Verify on hardware before `B5` part B |

## 16. Sources

- GRPO bias and Dr. GRPO: [arXiv 2503.20783](https://arxiv.org/abs/2503.20783). TRL behavior: [`grpo_trainer.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py), [`grpo_config.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py).
- `mlx-tune` 0.6.0: [PyPI](https://pypi.org/project/mlx-tune/). `mlx-lm-lora`: [GitHub](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora).
- GEPA: [arXiv 2507.19457](https://arxiv.org/abs/2507.19457), [reference code](https://github.com/gepa-ai/gepa).
- JACCL and RDMA: [MLX distributed guide](https://ml-explore.github.io/mlx/build/html/usage/distributed.html), [WWDC 2026 session 233](https://developer.apple.com/videos/play/wwdc2026/233/).
- Metal watchdog during LoRA training: MLX issues 3267 and 3830. Memory limits: [`mx.set_wired_limit`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html).
- HiGHS option bounds: `HighsOptions.h` in `highs-sys` 1.14.3.
