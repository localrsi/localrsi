# 11b — v0.1.0 Independent Pre-Release Audit, Part 2 (Phase 5)

| | |
| :--- | :--- |
| Scope | Branch `audit/p5-v01-part2` at `a11f87b`. The areas that Part 1 (`11`, section 6) did not cover |
| Method | Static source reading only: Read, Grep, Glob. **Nothing was built, run, tested or measured.** Every repro below is a procedure to try, not a result |
| Result | 1 Critical, 7 High, 18 Medium, 20 Low |
| Verdict | **HOLD** |
| Not audited | `workers/pretrain-runner` and its template. No result is recorded for them, neither good nor bad. See section 8 |

Paths are relative to the repository root. IDs start with `P2-`. Part 1 IDs (`C-1`, `M-7`, ...) refer to `11`, and its findings are not repeated here.

---

## 1. Executive Verdict: **HOLD**

The arithmetic is good. The tests, the multiplicity code, the reward math, the exact MILP check and the calibration code hold up. The problems are in what surrounds them: controls that exist but are never called, and inputs that the agent supplies and nobody checks.

1. **The falsifiers trust a description that the agent writes (P2-C1).** A claim names its own measure, entity key and event time. Nothing compares these names with the SQL that was measured. A claim can declare itself a row count, omit the event time, and be certified without any of the five falsifiers running.
2. **`specialize` seals the Vault without the user's `--group` and `--time` columns (P2-H1).** The same patient can be in training and in the Vault, while the model card prints "0 groups shared".
3. **Three statistical controls of `05` are not in force:** claims may select on Vault data (P2-H2), the pseudo-replication check has no caller (P2-H3), and a forecast claim supplies its own baseline (P2-H4).
4. **NFR-003 has never been measured, and the benchmark cannot measure it (P2-H6).** No unbounded collection was found in the swarm code that was read. One cost does grow with run length: the live TUI reloads every finding about once per second (P2-H7).
5. **The RLVR reward can be earned with a circular query (P2-H5).**

**Conditional GO after:** P2-C1 and P2-H1 to P2-H7 are fixed with tests, `SYS-8` has produced a slope on the real coordinator, and `workers/pretrain-runner` has had its own review. The conditions of Part 1 still apply.

---

## 2. Critical

### P2-C1 (Critical, FR-055, `05` section 6): the falsifiers and the certified headline use a lineage that nothing checks against the SQL

**Where:**
- `crates/localrsi-swarm/src/runtime/action.rs:292-361`: `check_claim` checks only that the named columns exist. `event_time` may be missing, and `measure` may be `*`.
- `crates/localrsi-swarm/src/runtime/turn.rs:497-516`: the sealed fingerprint with the tables really read is available here, but it is not compared with `claim.lineage`. The hypothesis ID (`turn.rs:524-543`) leaves the lineage out.
- `crates/localrsi-verifier/src/falsify/mod.rs:93-96`: `is_volume` is true when `measure == "*"` or when the measure is part of the entity key.
- `mod.rs:160`: a falsifier that does not apply counts as passed.

**How each falsifier is switched off:**

| Falsifier | Switched off by | Code |
| :--- | :--- | :--- |
| FB-1 ETL outage | Omitting `event_time`. The report then says "The table has no event time", which is false | `falsify/etl.rs:378-382` |
| FB-2 Simpson | `measure: "*"` | `falsify/simpson.rs:235` |
| FB-3 Leakage | `measure: "*"` | `falsify/leakage.rs:20` |
| FB-4 Naive baseline | Any test other than `paired_skill` | `falsify/baseline.rs:21-23` |
| FB-5 Fragility | `measure: "*"` | `falsify/fragility.rs:19` |

**Impact:** A finding can reach `Certified` with no falsifier applied on Discovery or on the Vault. The headline is a template over the lineage (`crates/localrsi-swarm/src/report.rs:630-641`, `runtime/brief.rs:214-252`), so it can also name a measure that the SQL did not test. A model does not need bad intent for this. Search pressure favors claims that survive, and these always do. The report prints the SQL and "did not apply", so a careful reader can notice.

**Repro:** Use the fake backend to submit this claim on any table `orders(id, revenue, ...)`:

```json
{"table": "orders", "measure": "*", "test": "welch_t",
 "sql": "SELECT CASE WHEN revenue > 100 THEN 'a' ELSE 'b' END AS grp, count(*) AS n, avg(revenue) AS mean, var_samp(revenue) AS variance FROM orders GROUP BY 1"}
```

The group is defined by the outcome, so `p` is close to 0 on both partitions. Expected with today's code: five results with `applicable: false`, `survived: true`.

**Fix:**
1. Derive tables, measure, grouping columns and predicates from the sealed AST. Refuse the claim when the declared lineage differs.
2. Take the event time and the entity key from the ontology, not from the claim. If the table has an event time, FB-1 always applies.
3. Accept `measure: "*"` only when the SQL aggregates nothing except `count(*)`.
4. If no falsifier applied, the verdict is `Unresolved`, never survived.
5. Refuse a grouping expression that reads the measure.
6. Test: the claim above must be refused at registration.

---

## 3. High

### P2-H1 (High, FR-063): `specialize` proposes the Vault split without `--group` and `--time`, and the model card claims 0 shared groups

**Where:**
- `crates/localrsi-cli/src/specialize.rs:175-183`: `--group` and `--time` only choose a `SplitPreference`. The column names are never passed on, and `ontology_yaml` is `None` (`:157`).
- `crates/localrsi-data-fabric/src/plan.rs:75-92`: `propose` receives only the preference.
- `crates/localrsi-specialize/src/split.rs:284`: `groups_shared` covers only the development parts.
- `crates/localrsi-specialize/src/pipeline.rs:1114-1131`: the card prints it in a line that includes the Vault.

**Impact:**
- With `--group` and `--time`, the split is temporal (`plan.rs:85, 108-141`) and ignores entities. One patient's early visits are in Fit and the later ones in the Vault.
- With `--group` alone, the entity is detected automatically (`plan.rs:335-401`). If a unique row ID is chosen instead of the declared group, the split is effectively by row.
- The card then makes a false statement about leakage.

The Vault comparison cannot certify anything today (Part 1, M-7), which hides the first two effects. The false card line is printed already. **This becomes Critical once `Gate::compare` works.**

**Repro:** Run the example of `01`: `localrsi specialize visits.csv --target readmitted --group patient_id --time admit_ts`, on data where patients have several visits. Count the `patient_id` values that occur in both `partitions/` sides, and compare with the card.

**Fix:**
1. Pass the group and time columns into `propose_split` as pinned placements. With `--group`, always split by that column.
2. With both flags, require the entity rule plus a time rule, or refuse the combination with a clear message.
3. Count groups shared between development and Vault inside the fabric, where both sides are visible. Refuse when the count is above 0, and print that number.
4. Test all three flag combinations.

### P2-H2 (High, `05` section 5.2): a claim's SQL can select on Vault rows, which breaks the FDR proof

**Where:** The frozen SQL text is run again on the Vault. No rule in `action.rs:292-361` forbids SQL whose groups depend on the data. For claims, `crates/localrsi-swarm/src/runtime/tool.rs:320-341` also records `implicit: 0`, so the number of groups searched is not counted. Only exploration counts it (`tool.rs:257-261`).

**Impact:** The proof needs a hypothesis that is fixed by Discovery alone. This query picks its winner again on the Vault:

```sql
WITH best AS (SELECT region FROM orders GROUP BY region ORDER BY avg(revenue) DESC LIMIT 1)
SELECT CASE WHEN region = (SELECT region FROM best) THEN 'best' ELSE 'rest' END AS grp,
       count(*) AS n, avg(revenue) AS mean, var_samp(revenue) AS variance
FROM orders GROUP BY 1
```

With pure noise and 50 regions, the Vault p-value is roughly that of the best of 50 and not of one test. The false discovery rate is then not controlled.

**Repro:** Generate noise with 50 regions, submit the claim above over many seeds, and count Vault p-values below 0.05. Whether the SQL guard accepts this exact text was not run.

**Fix:** In claim SQL, refuse `LIMIT`, `ORDER BY`, ranking windows and scalar or `IN` subqueries that aggregate the measure. Alternatively, evaluate them once on Discovery and freeze the result as literals. Add a null-calibration test with adaptive SQL to `B1`.

### P2-H3 (High, ST-21, `05` section 2.9): the pseudo-replication check has no production caller

**Where:** `crates/localrsi-verifier/src/stats/summary.rs:64-73`. The comment says "Whoever builds a `TestSample` calls this first". Only tests do. `engine.rs:253` maps an error that is never raised. The only protection is a sentence in the prompt (`runtime/prompt.rs:82`).

**Impact:** 1,000 visits of 20 patients count as 1,000 independent rows. Standard errors are too small and `p` is far too low, on Discovery and on the Vault, because both sides repeat the same mistake. This is the most common way a real dataset produces a false certificate.

**Repro:** 20 entities with 50 rows each, a random label per entity, and an entity-level random effect. Test with `welch_t` over rows. Expected with today's code: small p-values far more often than 5%.

**Fix:** For every claim, run `count(*)` and `count(DISTINCT entity_key)` under the same predicate, with the entity key from the ontology. Call `check_independence` before `run_test` in `tool.rs`, in the Vault evaluation and in `crates/localrsi-specialize/src/env.rs`.

### P2-H4 (High, FR-055, `05` section 6.4): a forecast claim supplies its own baseline, and a missing loss counts as perfect

**Where:**
- `crates/localrsi-verifier/src/falsify/plan.rs:305-312`: the FB-4 evidence is the claim's own SQL.
- `falsify/baseline.rs:45-49`: `model_loss` and `baseline_loss` are read from it.
- `falsify/evidence.rs:81-84`: `numbers` turns NULL into `0.0`.
- `best_naive_forecast` (`baseline.rs:117`) computes the real baselines, but has no production caller.

**Impact:** `SELECT ..., 1.0 AS baseline_loss` passes against any model. A model that returns nothing on hard rows gets a loss of 0 there. The text "The prediction beats the best simple rule out of sample" is then false.

**Repro:** Submit a `paired_skill` claim whose SQL returns `model_loss = NULL` on half of the rows and a constant `baseline_loss`.

**Fix:** The claim returns the block, the outcome and the prediction. The verifier computes both losses and calls `best_naive_forecast`. Rows with a NULL are dropped in pairs and counted, and above a small share the result is `Unresolved`. Remove the `unwrap_or(0.0)` from `numbers`, or make it return an error.

### P2-H5 (High, `05` RW rules): the RLVR environment accepts a circular test as evidence

**Where:** `crates/localrsi-specialize/src/env.rs:435-439` and `:873-880`. A test belongs to its task if the canonical SQL contains the names of the measure and the feature anywhere. The roles of these columns are not checked.

**Impact:** Grouping by the outcome gives `p` close to 0 on Fit and on InnerHoldout, so `r_vault` agrees. FB-3 looks only at the task's feature. A policy trained on this reward learns the query shape of P2-C1. The reward audit reduces the risk, but it can miss it (P2-M8).

**Repro:** In the environment, answer any task with `CASE WHEN <measure> > c THEN 'a' ELSE 'b' END` as the group, and mention the feature in a predicate that is always true. Compare the reward with that of an honest null answer.

**Fix:** Share the role check of P2-C1: the feature must be in the grouping, the measure only inside an aggregate, and the grouping must not read the measure. Add this query as a red-team test with an expected reward of at most the abstention reward.

### P2-H6 (High, NFR-003, NFR-011): the memory and overhead gates cannot be measured

**Where:**
- `crates/localrsi-cli/src/bench/systems.rs:1042-1056` reads `sys7/overhead.p99_ms` and `sys8/soak.mb_per_hour`. No code writes them.
- `systems.rs:804-863`: `SYS-1` runs the synthetic load of `__scaffold-gate`, not the real coordinator. It reports a peak and a mean, and no slope.
- `systems.rs:47`: the longest soak is 600 seconds.
- `01:782` requires an 8-hour soak before release and a 30-minute soak each night. The tree has no nightly job (P2-M18).

**Impact:** `G-B4-09` and `G-B4-10` are always empty. The only evidence is the Phase 3B run, where RSS was still rising (`07:297`: "NFR-003 ... is **not shown** by this gate"). A release would ship with a P0 requirement unmeasured.

**Repro:** `grep -rn "sys8\|mb_per_hour" crates/` finds the reader only.

**Fix:** Write `SYS-7` and `SYS-8` against `localrsi-swarm` with the fake backend, the real store and a small DataFusion source. Sample RSS every 5 s. Report a least-squares slope with its confidence interval after a 15-minute warm-up. An empty required gate must fail the release, not be skipped. Section 6 lists the runs that separate the causes.

### P2-H7 (High, NFR-001, NFR-003): the live TUI reloads every finding of the run about once per second

**Where:**
- `crates/localrsi-tui/src/feed.rs:235-265`: `read_documents` loads six statuses in full, and cuts to `MAX_FINDINGS = 2_000` only afterwards.
- `crates/localrsi-swarm/src/store/state.rs:718-732`: `SELECT *` with `fetch_all` and no `LIMIT`. Each row parses `claim_json` and `candidate_json` (`state.rs:274-297`).
- `feed.rs:267-272` also reads the whole archive, and `feed.rs:229` clones the whole view.
- `feed.rs:195, 231`: this happens on every change of `last_seq`, so all the time during a run, for up to a tenth of the time.
- `crates/localrsi-cli/src/discover.rs:600-612`: the TUI runs inside the swarm process.

**Impact:** The memory needed per pass grows with the number of findings, up to 24,576 claims. The allocator keeps much of it. The governor counts it as swarm memory, with limits of 35, 45 and 48 MB (`runtime/memory.rs:8-12`). So watching a long run can slow it down or pause it. The size was not measured. As an illustration only: 5,000 findings at an assumed 3 KB of JSON are 15 MB of text per pass, before parsing.

**Repro:** Seed `state.db` with 5,000, 10,000 and 20,000 findings. Attach the TUI, and record RSS with and without it.

**Fix:**
1. Add a store method that returns only the shown columns, with `ORDER BY ... LIMIT 2000`, and a separate `SELECT status, count(*) ... GROUP BY status`.
2. Load only rows changed since the last sequence number.
3. Read the archive only after an epoch close.
4. Report the TUI's memory separately from the governed bytes.

---

## 4. Medium

### P2-M1 (NFR-003): the host sampler can leak a thread and a child process every 5 seconds
**Where:** `crates/localrsi-probe/src/sample.rs:68-85` starts a new thread whenever the last start is older than 5 s, without checking that the previous one has ended. `sample.rs:87-96` runs `df` with `.output()` and no timeout.
**Impact:** If `df -Pk .` hangs, for example on a dead network mount, about 720 threads and 720 processes accumulate per hour. In the normal case the cost is up to 3 processes and 1 thread every 5 s.
**Repro:** Put a script named `df` that sleeps for an hour first in `PATH`, run for 5 minutes, and count the `host-sample` threads.
**Fix:** One long-lived sampler thread, an "in flight" flag, a 2 s timeout with kill, and a `statvfs` call through a safe wrapper instead of `df`.

### P2-M2 (NFR-001, CQ-4, `08` section 7.3): data-plane memory is charged to the swarm, and emptying the memo can raise the governed value
**Where:**
- `governed = max(ledger, rss - data_plane)` (`runtime/coordinator.rs:602-606`).
- `data_plane` is the memo's bytes, the reservations of running queries, and a constant measured once at start (`crates/localrsi-data-fabric/src/source.rs:80-82`, `crates/localrsi-cli/src/discover.rs:59-79`).
- DataFusion's own caches are not in it. `crates/localrsi-data-fabric/src/engine.rs:339` uses the defaults, and `:405` shares them across all queries. In `datafusion-execution` 56.0.0 (`cache_manager.rs:19-25`) these are 50 MiB for Parquet metadata, 20 MiB for statistics and 1 MiB for file lists, per engine.
- On every level change, `limit_memo` replaces the memo by an empty one (`source.rs:86-90`, `coordinator.rs:629-648`). In `discover` its budget is 64 MiB (`discover.rs:496`).

**Impact:** Two effects, both derived from the code and neither reproduced:
1. DataFusion caches that fill during the run move the swarm toward Soft and Hard.
2. When Soft is reached with a full memo, `data_plane` drops by up to 64 MiB at once. RSS drops only if the allocator returns the pages. If it does not, `governed` jumps past the Emergency mark. After 60 s without work the run pauses (CP-112).

**Repro:** Fill the memo to 60 MiB, force `governed` to 35 MB, and log `rss`, `data_plane` and the level for 2 minutes.
**Fix:** Set explicit cache limits on the `RuntimeEnv` (for example 8 MiB, 2 MiB and 1 MiB) and report their use in `resident_bytes`. Evict the memo down to the new budget instead of replacing it. After an eviction, measure the offset again before the level may rise.

### P2-M3 (NFR-003): the result of a WAL checkpoint is ignored
**Where:** `crates/localrsi-swarm/src/store/sqlite.rs:124-132` drops the row `(busy, log, checkpointed)`. Automatic checkpoints are off (`:85`).
**Impact:** A reader that stays open blocks every checkpoint without any message. The WAL and its mapped index then grow for the whole run.
**Repro:** Hold a read transaction on `state.db` over several epochs, and watch the size of the `-wal` file.
**Fix:** Read the row. If `busy = 1` or `checkpointed < log` for 3 closes in a row, log a warning with the WAL size and close idle readers.

### P2-M4 (`05` section 2.7, ST-18): the resample count is fixed, so later looks can never certify
**Where:** `runtime/action.rs:29` sets `RESAMPLES = 10_000`. `required_resamples` (`stats/summary.rs:77-89`) has no production caller.
**Impact:** The smallest possible p-value is about 1e-4. From the second look, with `M` of about 126 or more, a `permutation` or `paired_skill` claim cannot pass at rank 1. This fails closed, but it spends Vault looks for nothing.
**Fix:** Compute the count at the freeze with `required_resamples(alpha / 2^k, D_k)`. If it is above the limit of 10,000,000 in `check_resamples`, refuse the finalist before the Vault opens.

### P2-M5 (ST-16): a perfect fit gives p = 1e-301 for as few as 3 points
**Where:** `crates/localrsi-verifier/src/stats/regression.rs:56-62` and `:254-260`. The warning `PerfectCorrelation` is set (`:81`, `:280`), and nothing acts on it.
**Impact:** Three monthly totals on a line, or a column compared with a copy of itself, rank first in the screen.
**Fix:** Treat the warning as `Unresolved`, or use the exact permutation p-value, which is at least `1/n!`. Require `n >= 10` for a claim.

### P2-M6 (NFR-021): numbers in the author's sentence can avoid grounding
**Where:** The lexer knows number words only up to twenty (`grounding/lexer.rs:92-113`). Numbers in backticks are exempt (`lexer.rs:288-317`). `is_fully_grounded` is `grounded == total`, which is true for 0 of 0 (`crates/localrsi-types/src/verify.rs:434-436`). `report.rs:420-440` prints the sentence if this holds.
**Impact:** "Revenue fell by fifty percent" has no numbers for the lexer, so it is printed as grounded. "Thirty-five percent" is checked as "five percent".
**Fix:** Parse tens, hundreds, "dozen" and hyphenated forms, and mark any other number word as ungrounded. In statements, exempt a backtick span only if it equals a column or table name.

### P2-M7 (FR-052, SP-06): with `--group`, development data overlaps in time and the seasonal baseline is a constant
**Where:** `crates/localrsi-specialize/src/audit.rs:1123-1134` ("Entities win over time"). `predict.rs:470-481` falls back to the median for an unknown entity. `workers/ml-zoo/localrsi_ml_zoo/series.py:131-152` uses a mean over all groups for unknown groups.
**Impact:** Validation contains only unseen entities, so the seasonal baseline always predicts one constant and is easy to beat. Fit also contains periods later than Validation.
**Fix:** For forecasts with groups, use a rolling origin inside each group, plus a purge gap. Report the share of rows on which the baseline used its fallback, and refuse the comparison above 20%.

### P2-M8 (RW-09): the reward audit can skip the claims it should check
**Where:** `crates/localrsi-specialize/src/online.rs:482-486` collects all claims, including those on real databases with no known truth. `:626-633` takes the top 20 and then asks `reward_audit`, which reacts only to `Some(false)` (`grpo.rs:367-371`).
**Impact:** If the top 20 are all from real databases, the audit checks nothing and passes.
**Fix:** Keep only claims with planted truth before `take(AUDIT_TOP)`. Require at least 10 checked claims per audit, and otherwise stop with a named reason.

### P2-M9: a Skeptic row reuses the ID of the Investigator's trajectory
**Where:** `crates/localrsi-specialize/src/train.rs:349-356` sets `id: t.id()` for `tokens: s.row`. The workers look up reference log-probabilities by this ID (`workers/rlvr-mlx/localrsi_rlvr_mlx/trainer.py:331-344, 442-449`).
**Impact:** Two rows with different tokens share one key. Either the step fails because the lengths differ, or the KL term silently uses the wrong reference.
**Fix:** Derive the ID from the role and the tokens of the row. Reject duplicate IDs in `publish` (`batch.rs`).

### P2-M10 (TR-06): promotion can rest on one database, and "held out" ignores the parent adapter
**Where:** `train.rs:97-118` checks the number of held-out tasks, not of databases. `promote.rs:43-69, 96` resamples over databases. The held-out choice does not know which databases trained the parent.
**Impact:** With one held-out database the bootstrap has no spread, so any gain looks certain. With a parent, the test database may have been training data.
**Fix:** Require at least 5 held-out databases. Store the training databases of each adapter in its receipt, and exclude the whole ancestry from the held-out set.

### P2-M11: two ordinary events end training with an error and lose the promotion decision
**Where:**
- After 2,000 claims per inner holdout (`env.rs:42, 568-576`; `train.rs:299`), no rollout is left and `online.rs:500-502` returns an error.
- An execution error of one policy query is passed up (`env.rs:1157, 1256, 1276`).

**Impact:** A long run fails instead of stopping. A best checkpoint may exist, but it is not judged.
**Fix:** Add a stop rule `HoldoutsExhausted` that continues to `decide`. Map permanent query errors to `p = 1` for that claim.

### P2-M12: the policy chooses the seed and the number of resamples of its own test
**Where:** `crates/localrsi-specialize/src/env.rs:232-237` deserializes the agent's action straight into `StatTest`, including `resamples` (up to 10,000,000) and `seed`.
**Impact:** The policy can search for a lucky seed, and one action can take a very long time. The swarm does not have this problem, because it uses its own `Method` enum.
**Fix:** Use the same closed enum in the environment, with the seed and count of the run.

### P2-M13 (`04` section 6.4): a secret that starts with or contains a closing bracket leaks
**Where:** `crates/localrsi-redact/src/bytes.rs:49-51` puts `<`, `>`, `)`, `}` and `]` in `STOP`. `recognize.rs:346-348` returns `Clean` when the value starts with one. `discard.rs:84-104` ends the value at the first one.
**Impact:** For `password=}x9...` nothing is redacted. For `password=ab)rest` only `ab` is. The second case follows the text of `04`, the first is a real gap.
**Fix:** The first byte of a value is part of it unless it is a blank, a newline or a separator. Later, end at a closer only if a blank, comma, quote or the end follows. Change `04` section 6.4 together with the code.

### P2-M14 (RED-07): more than 16 blanks after the separator switch redaction off
**Where:** `bytes.rs:84, 142-148`, used at `recognize.rs:193, 217`. After 16 blanks the next byte is still a blank, `word_ends` is true, and the verdict is `Clean`.
**Impact:** `password:` followed by 17 spaces and the value passes unchanged. Aligned configuration files and tables look like this. RED-07 says "When undecided at a limit, redact".
**Fix:** Keep skipping blanks in a discard state with constant memory, then redact the word. Add a property test with 0 to 200 blanks.

### P2-M15: a private key with a prefix on each line leaks after its first line
**Where:** `discard.rs:221-238` ends the PEM body at the first byte outside `PEMB` (`bytes.rs:34-42`).
**Impact:** Keys quoted in mail (`> `), in container logs (`| `), in comments (`# `) or as joined string literals are redacted only up to the first line break. The other lines have no anchor. `04` section 6.4 allows this, so the specification needs the change too.
**Fix:** After a private-key header, stay in the body until the `END` line, or until 3 lines in a row have no Base64 run of 16 characters.

### P2-M16 (`04` section 6.4, T-18): common secret names and shapes are not recognized
**Where:** `recognize.rs:113-174, 387-431` matches key names by suffix only. `recognize.rs:307-314` accepts a value without `:` or `=` only if it starts with `'`. `json.rs:103-131` looks at the direct key only.
**Impact:** Not redacted, by reading:
- Names: `SECRET_KEY_BASE`, `DB_PASSWORD_PROD`, `DB_PASS`, `PASSWORD1`, `AccountKey`, `encryption_key`, and plurals such as `passwords` or `api_keys`.
- Shapes: `--password value`, `<password>value</password>`, `{"name": "DB_PASSWORD", "value": "..."}`, header tuples, and YAML block scalars (only the `|` is replaced, which looks as if it had worked).

**Fix:** Match lexicon words as whole segments anywhere in a name split at `_`, `-`, `.` and case changes. Add the flag, XML, name/value and block-scalar forms. Put each example above into the corpus.

### P2-M17: the TUI shows "✓ no objection" for falsifiers that did not apply
**Where:** `crates/localrsi-tui/src/view/findings.rs:184-188`. Without a certificate, a survived finding gets `Mark::Passed` for all five falsifiers.
**Impact:** The claim of P2-C1 shows five green ticks, although nothing was checked.
**Fix:** Store `applicable` per falsifier with the hypothesis, and show `–`. Until then show `·` ("no result").

### P2-M18: the documents rely on CI that is not in the tree
**Where:** `01:774, 782, 837`, `02:151, 301`, `05:51` and `.claude/rules/verification-and-rlvr.md` name CI checks: the `statrs` import ban, the nightly soak, the binary-size gate, the dependency DAG and a Postgres 16 job. There is no `.github` directory, and no other CI configuration was seen.
**Impact:** Several requirements count as verified by checks that do not run.
**Fix:** Add the workflow, or list each check in `07` as "manual" with its last date and result.

---

## 5. Low

| ID | Where | Problem | Fix |
| :--- | :--- | :--- | :--- |
| P2-L1 | `localrsi-swarm/src/store/access.rs:203-218` | `shrink_memory` reaches one of the two reader connections and never `checkpoints` | Acquire every connection of each pool |
| P2-L2 | `localrsi-sandbox/src/lib.rs:69, 172-182` | `programs` keeps one small entry per distinct transform and never evicts. The only unbounded map found | LRU limit, keep blocked programs |
| P2-L3 | `localrsi-swarm/src/runtime/memory.rs:108-110` | The ledger counts three 512 KiB page caches, the store opens four (`sqlite.rs:92-95`). Its baseline is 7.2 MB, but 18.27 MB was measured (`08:251`). With many lanes the ledger alone is above Soft | Use the measured values, and decide Q-1 of `08` |
| P2-L4 | `localrsi-verifier/src/grounding.rs:93-115` | True bounded decreases ("fell more than 5%") never ground. Fails closed | Compare magnitudes when the word gives the direction |
| P2-L5 | `falsify/simpson.rs:286-331` | FB-2 says the effect holds "within every candidate stratum" when no stratum had enough data | `Unresolved` if no candidate was informative |
| P2-L6 | `grounding.rs:345-370`, `falsify/etl.rs:104` | Quadratic loops over numbers. A placeholder date such as 9999-12-31 makes FB-1 walk up to 2^20 buckets. Not measured | Sort and search; cut the range to the 0.1% and 99.9% quantiles |
| P2-L7 | `localrsi-verifier/src/milp.rs:133, 770` | `-numerator` and `u - l` can overflow `i128` at the extreme edge. Practically unreachable | `checked_neg`, `checked_sub` |
| P2-L8 | `localrsi-specialize/src/env.rs:987-994` | The Investigator's free text is in the Skeptic's prompt, so self-play can reward persuasion | Pass the structured claim only |
| P2-L9 | `localrsi-specialize/src/online.rs:489-497`; `rlvr-mlx/.../trainer.py:455-482` | Receipts always say `off_policy: 0`. The worker counts these rows but prints the count to stderr only | Return the count in the step metrics (TR-41) |
| P2-L10 | `specialize/src/adapter.rs:177-183`, `text.rs:474-477`, `predict.rs:387-394` | `adapter_config.json` is not in the adapter hash; rows above the length limit are dropped without a count; entity hashes in seasonal artifacts have no salt | Hash the file, report the count, add the run's salt |
| P2-L11 | `workers/rlvr-*/.../models.py:31-47`, `trainer.py:303-312`, `ml-zoo/.../models.py:100-104` | `base_weights_hash` is copied into the checkpoint and not computed. An absolute model name leaves the models directory. Unlisted repositories and TabPFN weights have no pinned revision | Hash the loaded files, refuse absolute names, require a revision |
| P2-L12 | `rlvr-*/.../losses.py:25-27`, `trainer.py:77-109, 457-459` | Off-policy rows get advantage 0, but `exp` is still computed. A log-ratio above 88.7 gives `inf * 0 = NaN` and the step stops. Token IDs are not checked against the vocabulary | Remove these rows before the loss; check the IDs |
| P2-L13 | `rlvr-*/.../protocol.py:403-419, 463` | `job.stop.clear()` can erase a `Cancel` that arrives right after its `Request`. An unexpected exception ends the reader thread while heartbeats go on | New stop event per job; end the process if the reader fails |
| P2-L14 | `templates/validate.py:79, 477-478, 549-562` | A path like `workers/../x` passes TPL-13 (the CLI does not use this path today). A bad escape causes a traceback, and the other templates are not checked. The self-test uses `assert` | Normalize and refuse `..`; catch `JSONDecodeError`; use explicit checks |
| P2-L15 | `templates/classical-ml.yaml:50` | Marked executable and promises 5-fold grouped CV (SP-09), which is not implemented | Implement it, or change the status |
| P2-L16 | `localrsi-redact/src/recognize.rs:645, 691, 816-849` | URL passwords with a quote or space stay readable, `user/pass@host` is not recognized, tokens glued to `_` or `-` are skipped, and several vendor prefixes are missing | Extend `04` section 6.4 and the corpus |
| P2-L17 | `localrsi-probe/src/backends.rs:31-45, 87-130`; `localrsi-cli/src/model.rs:281-296` | The first process that answers on a well-known local port becomes the model server. On a shared machine another user can receive prompts with Discovery data | Print the endpoint and its owner, record it, and ask for `--endpoint` if the owner is another user |
| P2-L18 | `localrsi-probe/src/facts.rs:68-74`, `collect.rs:78, 83`, `sample.rs:99` | Container memory limits are ignored on Linux, so plans are too large. `df` and `nvidia-smi` are found through `PATH` | Read the cgroup limit; use absolute paths |
| P2-L19 | `localrsi-tui/src/terminal.rs:56-62` | LOG-07 is not implemented. The only panic hook restores the terminal and prints the message without redaction. A panic in a library can quote data | Install a redacting hook in `main` |
| P2-L20 | `localrsi-tui/src/fmt.rs:14-26` | `clean` lets U+061C, U+00AD and the tag characters U+E0000 to U+E007F through | Add them to the filter |

---

## 6. NFR-003 Memory Growth Root-Cause Analysis

**Question:** `07:297` reports growth of 0.35 to 0.52 MB between the second and the last third of a 10-minute run, about 200 s apart. Extrapolated, that is 6 to 9 MB per hour, against a limit of 1 MB per hour. What grows?

**Answer in short:** No unbounded collection was found in the swarm code that was read. The growth seen in Phase 3B looks like warm-up: tables and caches that are allocated at once and filled slowly. **This is a hypothesis.** Reading code cannot prove it, and that run used a synthetic load, not today's coordinator. The real `discover` command has further causes that Phase 3B could not show.

### 6.1 What is bounded

| Structure | Bound | Where |
| :--- | :--- | :--- |
| Agent arena | 1,024 slots of 512 B | `core/arena.rs:15, 116` |
| Hypothesis table | 24,576 rows, about 2.6 MB with its indexes | `core/hyps.rs:15-17, 117-125` |
| Archive | 10,001 cells of 24 B | `search/archive.rs:88-94` |
| Blackboard | 257 cards | `search/blackboard.rs` |
| Novelty | No state of its own, scans at most 256 rows | `search/novelty.rs:12` |
| Lanes, breakers, prefixes | 128 lanes, 8 routes, 64 prefixes per route | `scheduler/lanes.rs:5-6`, `scheduler/affinity.rs:16-20` |
| Warm transcript cache | 2 MiB LRU | `runtime/prompt.rs:522-569` |
| Coordinator queues | 1,184 ingress places, 2 batches of 64 events or 512 KiB | `runtime/coordinator.rs` |
| SQLite page caches | 8 MiB in total | `store/sqlite.rs:80-95` |
| SQLite statements | 100 per connection (the `sqlx` 0.9.1 default), and the SQL texts are fixed | `store/recipes.rs` |
| Durable memo | 448 MiB on disk, LRU | `store/memo.rs` |
| In-memory memo | 64 MiB LRU, exact accounting | `sql-vault/src/memo.rs:48-64` |
| Live events | 1,024 in the channel, 2,048 rows in the TUI | `cli/src/discover.rs:597`, `localrsi-tui` |
| Inference telemetry | 64-entry rings, 1,024 agents | `inference/src/telemetry.rs:20-22, 194-200` |

Part 1 suspected the DataFusion session state that is built per query. That is **refuted by reading**: each query builds its state and drops it with the stream (`data-fabric/src/engine.rs:393-426`). What stays is the shared cache set (P2-M2).

### 6.2 What can raise RSS during a 10 to 60 minute run, by expected size

| # | Cause | Size | Ends? | Basis |
| :--- | :--- | :--- | :--- | :--- |
| 1 | In-memory SQL memo fills up (real sources only) | Up to 64 MiB | Yes, at its budget | Read. By design, and outside NFR-001. It hides any smaller slope |
| 2 | DataFusion metadata, statistics and file-list caches | Up to 71 MiB per engine. Real use depends on the Parquet footers and is probably far less | Yes, at the limits | Read. P2-M2 |
| 3 | TUI reload of all findings | Grows with the number of findings | Only at 24,576 claims | Read. P2-H7. Size not measured |
| 4 | SQLite page caches and statements warm up | Up to about 8 MiB | Yes | Read |
| 5 | Preallocated tables are touched for the first time | Up to about 2.6 MB for hypotheses (76 B per claim) and 0.24 MB for the archive | Yes | Read. More than about 13,000 claims per hour exceed 1 MB per hour from this alone |
| 6 | Allocator keeps pages after short peaks: 96 KB prompts, a zstd context per message, result batches | Unknown | Usually levels off | Hypothesis |
| 7 | WAL index grows while checkpoints are blocked | Small, but follows the WAL | No, while a reader blocks | Read. P2-M3 |
| 8 | Host sampler with a hanging `df` | About 720 threads per hour | No | Read. P2-M1 |
| 9 | Sandbox `programs` map | 50 to 100 B per distinct transform | No | Read. P2-L2 |

Without a TUI and a data source, causes 4 to 6 remain. That matches the conditions of Phase 3B, and all of them should level off. `heap_bytes()` counts the full capacity from the start (`core/state.rs:649-681`), so the ledger stays flat while RSS rises. This makes warm-up look like a leak.

### 6.3 Runs that separate the causes

Each run: 1,000 agents, fake backend, fixed seed, RSS every 5 s, 60 minutes, slope over the last 45.

| Run | If the slope drops, the cause is |
| :--- | :--- |
| A. 0 agents, everything open | Not the swarm (baseline of the others) |
| B. Hypothesis table and archive written once at start | Cause 5 |
| C. Memo budget 0, no data source | Causes 1 and 2 |
| D. TUI off: `--json`, or output to a file (`cli/src/discover.rs:600`) | Cause 3 |
| E. Claims stop after 20 minutes, turns go on | Causes 3 and 5 (if the slope stays: 6 or a leak) |
| F. Another allocator in a test build | Cause 6 |

If the slope stays above 1 MB per hour with B, C and D combined, what remains is allocator retention or a real leak that this audit did not find. Run F tells the two apart.

### 6.4 Changes to make now

1. Build `SYS-8` as described in P2-H6. Without it nothing here can be closed.
2. Fix P2-H7, P2-M1, P2-M2 and P2-M3.
3. Touch the preallocated tables at start, so that warm-up ends before the first sample.
4. Log bytes per component each minute: ledger parts, memo, DataFusion caches, SQLite memory, WAL size, TUI view.

---

## 7. Verified Solid Controls

"Verified" means read in full and found consistent with the specification. It does not mean tested.

**Statistics (`localrsi-verifier`)**
- Benjamini-Hochberg, Benjamini-Yekutieli and Holm work in log space. Blocked findings get `p = 1` before the correction, and nothing is dropped after it (`multiplicity.rs:325-350`). The freeze is checked by hash.
- Fisher exact uses its own log-space code. Mann-Whitney has an exact branch and an asymptotic log tail. Welch scales its inputs and refuses zero variance. A NaN becomes `p = 1`, never a pass.
- `reward.rs` treats inconsistent counts as errors, and `SealedVault` cannot be a holdout source.
- MILP rows are checked in exact integers. After 50 repair rounds the result is `Unverified`, and the objective is recomputed exactly.
- Mix-rate attribution checks its sum exactly and never patches an undefined value.

**Specializer (`localrsi-specialize`)**
- Fit, Validation and Calibration rows are different types. Calibration happens after the model choice, with one row per entity, and never on `y_val`.
- Baselines, encoders and scales are fitted on Fit only. The GEPA feedback and selection sets are disjoint and come from Fit only.
- A model must beat its baseline on Validation before it may use the Vault. No training code that was read opens the `SealedVault`.
- `advantages` and the loss stop on values that are not finite. Resume state is atomic, and adapters are verified by hash.

**Python workers (`rlvr-mlx`, `rlvr-cuda`, `ml-zoo`)**
- A search of `workers/**/*.py` found no `pickle`, `torch.load`, `trust_remote_code`, `joblib`, `yaml.load`, `np.load`, `os.system` or `shell=True`.
- Weights are Safetensors with hash checks. File handoff and checkpoint paths are resolved and confined to their directories. Frame sizes are checked before memory is allocated.
- The Rust core binds the socket in a private directory (Part 1, section 5). Error replies carry only type names. Tabular artifacts are written with mode 0600.
- GRPO, Dr. GRPO and DPO agree with `reference.py` by reading. Empty masks are guarded by `max(..., 1)`. A loss or gradient that is not finite stops the step before the update. In `rlvr-cuda`, `trainer.py`, `protocol.py` and `reference.py` say they are copies of the MLX files. They were not compared line by line.

**Redaction (`localrsi-redact`)**
- No quadratic case and no gap at chunk borders was found. A recognizer returns `NeedMore` at a border and never decides there. Look-ahead is bounded, and overflow of the hold-back redacts.
- JSON is walked with an explicit stack. Private and metadata addresses are refused, including IPv4 embedded in IPv6.

**Probe, TUI, templates and the rest of `localrsi-inference`**
- The planner uses integers with checked or saturating math. No panic path was found. Probes stay on loopback, with limits of 256 KiB and 200 ms.
- All text from the store and from events passes `clean` before it is drawn. Screen math cannot underflow. The terminal is restored after an error, a signal or a panic.
- The template parser is a strict YAML subset and runs no code. The Vault share is fixed at 40, and only `vault_gate` holds it.
- `router`, `http1`, `sse`, `scrub`, `retry` and `replay` gave no finding: sizes are bounded, no redirects are followed, and calls are retried only before the first byte.

---

## 8. Not Covered

- **`workers/pretrain-runner` and `templates/pretrain-research.yaml`.** They are not fully audited, and no conclusion is recorded. This includes the requested checks of the corpus controls and the checkpoint paths. They need a separate review before release.
- **`localrsi-specialize`:** `frame`, `lib`, `math`, `metric`, `minhash`, `mipro`, `preflight`, `prompts`, `receipt`, `rollout`, `route`, `sidecar`.
- **`localrsi-swarm`, searched for growing collections but not read in full:** `core/{fsm,fx,hash,note,rng}`, `runtime/{budget,recover}`, `scheduler/drr`, `search/{allot,archetype,bandit,island,parents,route}`, `store/{project,export,ledger,recipes}`, `program/*`, `sql`. Larger files such as `core/reducer.rs` and `runtime/turn.rs` were read in part.
- **Workers:** the `__main__.py` files, the tests, and what the installed `mlx-lm`, `tabpfn` and `timesfm` packages do with local model files.
- **Anything that needs a running program:** memory slopes, timings, actual false discovery rates, and whether each repro behaves as described.

---

## 9. Fix Order

| Step | Items | Why |
| :--- | :--- | :--- |
| 1 | P2-C1, P2-H2, P2-H5 | One shared component: roles of columns from the sealed AST. It closes the certificate gap and the reward gap |
| 2 | P2-H1 | Must be done before `Gate::compare` (Part 1, M-7) is implemented |
| 3 | P2-H3, P2-H4, P2-M4, P2-M5 | The code mostly exists and has to be called |
| 4 | P2-H7, P2-M1, P2-M2, P2-M3, then P2-H6 | Remove the known causes, then measure the slope |
| 5 | P2-M13 to P2-M16 | Change `04` section 6.4 and the code together |
| 6 | P2-M7 to P2-M12 | Before the first real training run |
| 7 | P2-M6, P2-M17, P2-M18, then Low | |
| 8 | Review of `workers/pretrain-runner` | Open scope |
