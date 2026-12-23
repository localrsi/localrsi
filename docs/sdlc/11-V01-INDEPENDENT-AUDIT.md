# 11 — v0.1.0 Independent Pre-Release Audit (Phase 5)

| | |
| :--- | :--- |
| Scope | Branch `audit/p5-v01-security` at `411f219` (integration merge of all 13 crates) |
| Method | Static source reading only: Read, Grep, Glob. **Nothing was built, run or tested.** The test count and binary size in the merge commit message (1,107 tests, 38.71 MB) were not checked |
| Result | 1 Critical, 4 High, 7 Medium, 11 Low |
| Verdict | **HOLD** |

All paths are relative to the repository root. Line numbers refer to `411f219`.

---

## 1. Executive Release Verdict: **HOLD**

v0.1.0 should not be tagged until C-1 and H-1 to H-4 are fixed.

**Why HOLD:**

1. **C-1 breaks invariant 4 (physical Vault isolation) without any attacker.** `train --from-runs` and `compile` open the source again and compute a new split. They never compare it with the `split_hash` stored for the run. Two things make that split differ from the original:
   - The entity salt is derived from the dataset fingerprint.
   - On Postgres, the fingerprint contains `pg_current_snapshot()`, which changes after any committed write.

   A run on Postgres with an entity split therefore gets a different 60/40 assignment every time it is opened again. Rows that were in the run's Sealed Vault become Fit and InnerHoldout rows for training, or Discovery rows for drift guards. File sources behave the same way whenever the files change.
2. **H-3 and H-4 break the hard spend cap (ARC-40).**
   - A cloud model that is not in the built-in price catalog looks free to the CLI. This covers every Together and Fireworks model, and every OpenRouter or OpenAI model not listed. Such a run starts without `--max-dollars` and records a spend of $0.
   - With `--hybrid-frontier`, the durable cap prices frontier turns at the cheap model's rate.
3. **H-1 and H-2 return or certify the wrong thing.**
   - The discover run ID does not depend on the data, so a second dataset gets the first dataset's receipt with exit 0.
   - The multiple-testing ledger (`M` and the look count) is keyed by a name the operator chooses. Renaming the data directory resets the alpha spending on an identical Vault.

**What is strong:** the SQL guard, the Vault capability (ticket, permit and bound vault), the ledger, durable fencing, sandbox supervision, egress pinning and cluster authentication are carefully built (section 5). No path was found by which a Scout or Skeptic **query** reads a Vault row through the rewriter. Every finding below is in integration and policy code around those cores, mostly in `localrsi-cli`.

**Conditional GO after:** C-1, H-1 to H-4, and M-1 are fixed with tests. Reviewing the areas in section 6 that this audit did not reach should be a separate gate.

---

## 2. Critical / High Findings

### C-1 (Critical, Vault isolation): `train --from-runs` and `compile` re-split the data without checking the run's `split_hash`

**Where:**
- `crates/localrsi-cli/src/train.rs:340-384`: `environment_of_run` and `sealed_folds` call `fabric::open`, `propose_split(seed, split)` and `seal(split, true)`. No comparison follows.
- `crates/localrsi-cli/src/program.rs:115-137`: `reopen_discovery` does the same with `seal(split, false)`.
- For contrast, `discover` performs the check: `crates/localrsi-cli/src/discover.rs:534-545`.

**Why the split changes:**
- The entity salt is `blake3::derive_key(seed ‖ dataset_fingerprint)` (`crates/localrsi-data-fabric/src/plan.rs:44-49`, used at `plan.rs:83` and `fabric.rs:354-355`).
- The fingerprint covers file content hashes, or for Postgres the snapshot text, plus row counts (`fabric.rs:290-306`).
- On Postgres the identity is `frozen.snapshot` (`fabric.rs:145`), which is `pg_current_snapshot()::text` (`postgres/mod.rs:450-455`). Its `xmax` moves forward after any committed write anywhere on the server.
- Temporal splits take their cutoff from the row distribution (`plan.rs:60-73`), so it moves as rows are added.

**Impact:**
- `train --from-runs <R>` builds Fit and InnerHoldout from the new Discovery side. About 40% of the new Discovery rows were in R's Sealed Vault. They enter GRPO and RFT rewards, and the InnerHoldout used for `r_vault`.
- Every later Vault look at R's lineage is then on a Vault the policy model has been trained on.
- `compile` builds column types and drift guards from rows that include former Vault rows.
- `Partitions::write` clears and rewrites the finished run's `partitions/` directory (`partition.rs:173-185`). With folds requested, `resume` never matches a manifest without folds (`partition.rs:149-155`). So `train` always overwrites R's physical partition files, and R's on-disk evidence no longer matches its receipt.

**Repro (operator-level):**
1. Run `localrsi discover postgres://…` with an entity split, e.g. `--split entity` or `auto` falling back to entity.
2. Write anything to the database.
3. Run `localrsi train --from-runs <R>`.
4. Compare `split_hash` in `runs/<R>/receipt.json` with the hash of the split built in step 3 (add a log line, or check the manifest that `partitions/` now holds). They differ.

For files: run `discover data/`, append a row to any file, then run `train --from-runs <R>`.

**Fix:**
1. In `environment_of_run` and `reopen_discovery`, read the run record and refuse unless `sealed.report.split_hash == record.split_hash` (and `dataset_fingerprint` matches). Use the policy exit code with the message from `discover.rs:540-543`.
2. Store the split spec of a run (it is small) and seal with that stored spec, instead of proposing a new one.
3. Write fold partitions to their own directory, e.g. `runs/<R>/partitions-folds/<inner_hash>/`. Never `clear_dir` the partitions of a finished run.
4. Add a test: mutate the source after `discover`, then assert that `train --from-runs` and `compile` exit with the policy code.

---

### H-1 (High): the discover run ID ignores the data, so a different source returns the old receipt

**Where:**
- `crates/localrsi-cli/src/discover.rs:221-232`: `run_id_of` hashes only `RunConfig::Discover { SwarmConfig }`, the seed and `0u32`. `SwarmConfig` (`crates/localrsi-types/src/swarm.rs:118-147`) has no source, dataset or location field.
- `discover.rs:480-485`: when status is `Completed` and `receipt.json` exists, `execute` returns the stored receipt before the source is even opened.

**Impact:**
- `localrsi discover a/`, then `localrsi discover b/` in the same project with the same flags: the second command prints "run … is complete; its receipt is unchanged", reports a/'s findings as the result for b/, and exits 0.
- The same happens for the same path with new or changed content.
- If the first run is not finished, the second command fails at `discover.rs:538-544` with a misleading "the source no longer gives the split" refusal.
- `specialize` has the same flaw (`crates/localrsi-cli/src/specialize.rs:54, 84-93, 143-148`). Its run ID includes the path string but not the content.

**Fix:**
- Derive the run ID from `config_hash` plus a credential-free source identity: canonical absolute paths, or `"postgres"` plus host and database without user or password.
- Before the early return, compare `launch.json` and the stored `dataset_fingerprint` with the source being opened.
- For specialize, hash the file content, not the path.

---

### H-2 (High, multiple-testing integrity): the Vault lineage is an operator-chosen name, so `M` and the look count can be reset

**Where:**
- `crates/localrsi-data-fabric/src/fabric.rs:308-311`: lineage is `config.name` plus the schema structure. The name is just the last path component (`crates/localrsi-cli/src/discover.rs:238-248`), or `"postgres"`.
- `charge_vault` sums prior charges only by lineage (`crates/localrsi-swarm/src/store/recipes.sql:130-144`, mirroring `03` around line 9189), although each charge also stores `vault_fingerprint`.
- `pretrain-research` uses the corpus argument string as its lineage (`crates/localrsi-cli/src/template.rs:709-712, 878-881`).

**Impact:**
- Run `mv data data2` and discover again on byte-identical files. The new charge sees `m_prior = 0` and `uses_prior = 0`: the first look again, with level alpha/2 and a denominator of `min(M, 64)`.
- Adding or dropping a single unrelated column changes `structure` and resets the count in the same way.
- This undoes the cumulative-M guarantee of `05` section 5 and the `.claude/rules` text "`M` and the number of looks per Vault across runs".

**Fix:**
- Count a prior charge as the same Vault if it matches on lineage OR `vault_fingerprint` OR the content hashes of the sealed side.
- Remove the operator-chosen name from lineage. Base it on content and keys: table names, key columns, and the hash of the entity-key set or the time range.
- Add a test: rename the directory, rerun, and assert `uses_prior >= 1`.
- First check the definition of lineage in `04` and `05`. If the spec says "name", the spec needs the change too.

---

### H-3 (High, spend): a cloud model without a catalog price runs without `--max-dollars` and records $0

**Where:**
- `crates/localrsi-inference/src/providers.rs:128-129`: the descriptor price is `TokenPrice::default()` (zero) when `catalog_price` returns `None`.
- `crates/localrsi-inference/src/budget.rs:229-351`: the catalog has no Together or Fireworks entries at all, and lists only some OpenRouter and OpenAI models.
- `crates/localrsi-cli/src/model.rs:160-186, 204-206`: `is_priced` reads only `descriptor.price`, so for these models `priced = false` and `--max-dollars` is not required.
- `budget.rs:410-416`: `Billing::new` accepts an unknown price when there is no cap.
- `crates/localrsi-swarm/src/discover.rs:316-319, 365-366`: the swarm's ARC-40 check also reads the zero price. `begin_step` reserves $0, and `turn.rs:131-135` settles $0.
- `--provider custom` (`model.rs:297-299`) uses the generic descriptor, which also has a zero price.

**Impact:**
- `localrsi discover data/ --provider together --model <any> --allow-egress transcripts` runs with no cap.
- The receipt reports a spend of 0. `BudgetSnapshot` marks the cost as `CostSource::Unknown`, "counted as zero".
- This contradicts ARC-40 (`02` section 470) and `01` line 248 ("required when a route is priced").

**Fix:**
- In `model::connect`, treat `preset.is_cloud() || preset == Custom || is_remote_model(descriptor)` as priced, whatever the catalog says.
- Without a known price, require either `--max-dollars` together with explicit prices (a `--price-per-million prompt,completion` flag feeding `CostPolicy::pricing`), or refuse.
- Mirror the rule in `localrsi_swarm::discover`: `RemoteApi` with a zero price is not free.

---

### H-4 (High, spend): with `--hybrid-frontier`, the durable cap prices frontier turns at the cheap model's rate, and the cap resets per process

**Where:**
- `crates/localrsi-inference/src/hybrid.rs:441-444`: `Lane::descriptor()` returns the **cheap** model's descriptor, price included.
- `hybrid.rs:298-310`: Skeptic work (`model.rs:176-177`) goes to the frontier model under the default `Routing::ByRole`.
- `crates/localrsi-swarm/src/discover.rs:275, 365-366`: route prices come from `route.backend.descriptor().price`, which here is the cheap price.
- So `begin_step` reservations and the settled spend (`turn.rs:131-135`) use the cheap rate. In the catalog the frontier rate is 10x to 40x higher.
- `crates/localrsi-cli/src/model.rs:148` makes a new `DollarBudgetGovernor` in every process. It starts at $0 and is the only component that sees the real cost.

**Impact:**
- Within one process, the in-memory governor still stops at `--max-dollars`.
- The durable `spend_settled` undercounts, and every `--resume` gets a fresh in-memory cap. Real spend across N resumes can approach N × `--max-dollars`, while receipts report a fraction of it.
- The same undercount exists for turns that were cancelled or broke off: `turn.rs:174-188` estimates completion tokens from the visible text, missing reasoning tokens. The in-memory governor charges the full reservation, but the durable ledger does not.

**Fix:**
- Give `Lane` a descriptor whose `price` is the **maximum** of both arms, or the frontier price for high-value lanes.
- Settle the durable spend from the governor's per-step cost (`DollarBudgetGovernor::step_cost`), not from route prices.
- Seed the governor at start with the run's durable `spend_settled + spend_reserved`.
- For broken turns, settle the reserved amount, not a text-length estimate.

---

## 3. Medium Findings

### M-1: The CLI defeats the 0700 privacy of the project and run directories
- `crates/localrsi-cli/src/discover.rs:453`, `specialize.rs:110`, `train.rs:132`, `template.rs:741` and `app.rs:99-107` (`write_atomic`) create directories with `std::fs::create_dir_all`, using the default umask, before the store opens.
- `crates/localrsi-swarm/src/store/sqlite.rs:148-156` then uses `DirBuilder::recursive(true).mode(0o700)`, which does not change a directory that already exists.
- Result:
  - `.localrsi/` and `runs/<id>/` are typically 0755.
  - `state.db` (transcripts that contain Discovery rows), `memo.db` (raw query results), `launch.json` and receipts are 0644.
  - On a shared machine, other local users can read Discovery data and model I/O.
- `crates/localrsi-data-fabric/src/private.rs:11-14` already does this correctly: `create_dir` followed by `set_permissions(0o700)`.
- **Fix:** use one private-directory helper everywhere: create, then chmod 0700, then open files with mode 0600. Add a test that checks the modes after `discover`.

### M-2: Postgres runs cannot be resumed or replayed reliably
- This has the same root cause as C-1. The snapshot is part of the identity (`fabric.rs:145`), so `discover --resume <R>` on a live server with an entity split is refused at `discover.rs:538-544` whenever anything was written in between.
- A temporal split is refused whenever new rows move the cutoff.
- **Fix:** store the split spec and reuse it on resume, as in C-1. For Postgres, choose a salt that does not depend on the snapshot: the seed plus a hash of the key set, or of the catalog structure.

### M-3: `train --cluster jaccl` writes the hostfile to the wrong place and never runs Mode B
- `crates/localrsi-cli/src/train.rs:90-91` passes a **file** path to `MeshPlan::write_hostfile`, which expects a directory (`crates/localrsi-cluster/src/jaccl.rs:469-473`).
- The result is a directory `cluster/jaccl-hostfile.json/` holding `jaccl-hosts.json`, and the message names the wrong path. `cluster.rs:220-222` passes the directory correctly.
- Execution then continues into ordinary single-node training with local rollouts (`train.rs:173-196`). `jaccl::data_parallel` is never called from the CLI.
- This contradicts the message, `01` FR-083, and the Mode B row of the `jaccl.rs` module table.
- **Fix:**
  - Call `write_hostfile(&app.project.join("cluster"))`.
  - Either launch `data_parallel` and return, or refuse `--cluster jaccl` with "not in v0.1" and update `01`.

### M-4: `train --resume <ID>` and `--from-base` are ignored, and Tier 2 never starts from a Tier 1 adapter
- `args.resume` is used only at `train.rs:117`, as an alternative to `--from-runs`.
- The job and run IDs come from the label, model, `from_runs` and seed (`train.rs:306-312, 130`). Clap makes `--resume` conflict with `--from-runs` (`cli.rs:292`).
- So `train --resume <ID>` silently starts a **new** job on the five planted environments only.
- `--from-base` (`cli.rs:301-303`) is never read, and `init_adapter: None` is hard-coded (`train.rs:316`). `localrsi-specialize` does use `init_adapter` (`specialize/src/train.rs:445, 504, 708`), but the CLI never sets it.
- **Fix:**
  - Look up the stored `RunConfig::Train` by ID and resume it.
  - Set `init_adapter` from the project's certified Tier 1 adapter, unless `--from-base` is given.
  - Test both flags.

### M-5: The pretrain-runner worker inherits the whole environment
- `crates/localrsi-cli/src/template.rs:386-396` starts `python3 -m localrsi_pretrain_runner` without `env_clear()`.
- That environment can hold `OPENROUTER_API_KEY` and other provider keys, `LOCALRSI_DSN`, `LOCALRSI_SERVE_TOKEN` and cloud credentials, and the worker receives Sealed Vault documents.
- Compare `ProcessSidecarHost`, which passes six variables only (`crates/localrsi-data-fabric/src/sidecar/process.rs:27, 79-83`), uses a process group of its own, and checks the peer uid (`sidecar/mod.rs:314-317`).
- Minor related point: the socket directory is made with `create_dir_all` and then chmodded (`template.rs:367-373`). It has a random name, so this is low risk, but `private::create_dir` would be the uniform choice.
- **Fix:** use the same allowlist and process-group launch, and check `peer_cred().uid()` after `accept`.

### M-6: Weaknesses in `serve` hardening
- `LOCALRSI_SERVE_TOKEN` shorter than 32 characters is silently ignored, and a random token is used instead (`crates/localrsi-cli/src/serve.rs:48-57`).
- An operator-supplied token is printed to stderr (`serve.rs:88`), so it ends up in service logs.
- A non-loopback `--bind` serves plain HTTP with no warning or refusal, so the bearer token crosses the LAN in clear text.
- **Fix:**
  - Refuse a short token with a usage exit.
  - Never echo a token the operator supplied.
  - Refuse a non-loopback bind without TLS or an explicit `--insecure-lan` flag.

### M-7: Vault-certified promotion of `specialize` and `train` cannot happen
- `crates/localrsi-swarm/src/gate.rs:271-281`: `Gate::compare` always returns `NotImplemented`.
- `BoundVault::open_comparison` also refuses (`crates/localrsi-sql-vault/src/vault.rs:196-203`).
- So no paired candidate-versus-baseline comparison is ever measured on a Sealed Vault. This fails closed, which is safe.
- I did not check every README and `01` claim about Vault-certified specialist promotion against this.
- **Fix:** document v0.1 promotion as "InnerHoldout only, not Vault-certified" everywhere it is described, or store `FrozenComparison` in `RunStore` and implement it.

---

## 4. Low / Polish Items

| # | Where | Issue | Fix |
| :--- | :--- | :--- | :--- |
| L-1 | `crates/localrsi-cli/src/cluster.rs:51-55`, `program.rs:186-187` | The cluster registry and `watch` pseudo-runs live under `runs/`. `tui` without an ID and `/api/runs` can pick or list them | Keep them under `cluster/` and `programs/`, or filter them by `RunConfig` |
| L-2 | `cluster.rs:51-55` | `project_store` holds the registry run's exclusive lock, so `cluster status` fails with `LeaseHeld` while `cluster init` or `train --cluster lan` runs | Open the project store read-only, without the run lock |
| L-3 | `crates/localrsi-cli/src/app.rs:99-107` | `write_atomic` renames without fsyncing the file or the directory. `localrsi-cluster/src/files.rs:25-37` and `store/control.rs` do both | Use the same fsync sequence |
| L-4 | `crates/localrsi-cli/src/discover.rs:636-638` | `view.await??` turns a TUI error into a failed run after the run completed | Log the TUI error and keep the run's exit code |
| L-5 | `cluster.rs:100-109` | The join code goes to stdout with `--json`, against the comment "terminal only", and appears in the `cluster join … --code` argv, which `ps` shows | Leave `code` out of the JSON. Read the code from stdin or a prompt in `cluster join` |
| L-6 | `crates/localrsi-cli/src/specialize.rs` | `SpecializeArgs::yes` is never read | Wire it in or remove the flag, in `01` and `03` together |
| L-7 | `discover.rs:486`, `train.rs:149` | The lease owner is always `"cli"`, and `acquire_lease` lets the same owner take an existing lease. Only the kernel file lock prevents two writers | Use a random owner per process |
| L-8 | `crates/localrsi-swarm/src/store/state.rs:541-560` | `ChargeAbandoned` is rolled back with the re-reservation when that is refused | Commit the charge in its own statement before the new reservation |
| L-9 | `crates/localrsi-cli/src/train.rs:463-515, 546-560` | `LlamaCodec` fails open: a missing `prompt` or bad token IDs become empty text. It uses a default `reqwest::Client`, which follows redirects and uses system proxy settings. `localrsi-inference/src/transport.rs:99-107` disables both | Return errors. Build the client with `.no_proxy()` and `redirect::Policy::none()`, through the pinned `Endpoint` |
| L-10 | `crates/localrsi-cli/src/serve.rs:148-165, 277-311` | Documented as "OpenAI-compatible", but `stream`, `model` and content-part arrays are ignored or refused, and handlers call blocking `std::fs` | Document the subset. Use `spawn_blocking` or `tokio::fs` |
| L-11 | `crates/localrsi-cli/src/template.rs:68-70, 704` | `LOCALRSI_PYTHON` and `LOCALRSI_PRETRAIN_BACKEND` are read from the environment and not recorded in the receipt, unlike the code hash | Put the interpreter path, its version and the backend in the receipt (invariant 5) |

---

## 5. Verified Strong Engineering Controls

Each item below was read in source and found sound.

### SQL guard and Vault rewriter (`localrsi-sql-vault`)
- **Exhaustive matches:** `seal.rs:12-15` denies wildcard enum arms and rest patterns. Every AST node is either fully destructured or rejected, so a new `sqlparser` syntax fails to compile (SQL-06).
- **One place meets base tables:** `Sealer::table` (`seal.rs:868-930`) is the only code that meets a base-table name, and it always emits the policy guard. Qualified names never resolve to a CTE (`seal.rs:882-893`). Recursive CTEs without a column list are refused.
- **Hidden columns stay hidden:** withheld columns and the system columns `ctid`, `xmin` and so on are never added to a relation's column list (`policy.rs:33, 292-296`). So `*`, `t.*`, `USING` and bare names cannot reach them. Whole-row forms are refused: `(t).*`, a relation name used as a value, `QualifiedWildcard` in function arguments (`seal.rs:1070-1072, 1484-1486, 1657`, `scope.rs:117-127`).
- **Allowlists:** functions, operators, cast types, literals and `EXTRACT` fields all use allowlists, and the wildcard arm rejects (`allow.rs`). The internal `_localrsi_entity_bucket` is not on the list (`lib.rs:129-133`).
- **Guard text:** guards end with `OFFSET 0` on Postgres (`policy.rs:581-585`). Predicates are wrapped in `IS TRUE`, so `NULL` never counts as visible (`ast.rs:99-102`). Time bounds round towards the Vault side (`policy.rs:902-931`, with a test).
- **Parsing limits:** the input is capped at 64 KiB, and the token-shape pre-check bounds tree depth, joins and set operations before the parser runs (`parse.rs:72-152`). Parser messages are dropped (`parse.rs:55-68`).
- **Round trip:** the rewritten text is parsed again and compared with the checked tree (`parse.rs:163-172`), with `with_unescape(false)` (`ast.rs:1-6`).
- **Memo keys:** the key covers the sealed SQL, the dataset fingerprint, the partition tag, the policy ID, the allowlist version and `max_rows` (`lib.rs:271-281`). This resolves the stale-memo lead. `shareable_key` is `None` for `InnerHoldout` and `SealedVault` (`lib.rs:401-408`).
- **Bounded caches:** the memo LRU has an exact byte budget and refuses entries larger than a quarter of it (`memo.rs:48-64`). Coalescer entries are removed when a query lands or is cancelled (`flight.rs:322-337, 392-414, 445-459`).
- **Vault capability:**
  - `VaultPermit::check` re-reads phase, freeze, freeze hash, split, `vault_fingerprint` and ledger charge from disk (`vault.rs:74-109`).
  - `BoundVault` refuses any other finalist list (`vault.rs:186-194`).
  - The ticket and the vault are consumed by `self: Box<Self>`, with compile-fail doctests (`lib.rs:33-83`).

### Data fabric
- **DSN parsing:**
  - Only the NET-07 parameters are accepted, and `options`, `passfile`, `sslkey` and others are refused by name (`dsn.rs:13-46, 116-151`).
  - The password is held in a zeroizing `Secret`. `Debug` prints hosts only, and errors never repeat the password (with a test).
  - `PGOPTIONS`, `PGSSLCERT` and `PGSSLKEY` are refused (`postgres/mod.rs:130-149`), and statement logging is disabled.
- **Postgres session:**
  - The session settings are applied and **read back** (`postgres/mod.rs:50-71, 225-235`).
  - Superusers and roles that can read server files are refused, and writable roles need an explicit flag (`postgres/mod.rs:73-84, 208-224`).
  - Every query runs in a read-only `REPEATABLE READ` transaction with `SET LOCAL statement_timeout`. A query whose lease is dropped is cancelled on the server.
  - Only the SQLSTATE of an error is read (`postgres/mod.rs:86-97`).
- **Network pinning:**
  - A host name is resolved once and every address checked. Disguised IPv4 forms are refused, and link-local and metadata addresses are refused under every policy (`net.rs:81-137`).
  - TLS is raised to `verify-full` off loopback (`postgres/mod.rs:151-157`).
- **Private files:** `private::create_dir` chmods an existing directory too, and `create_file` uses `create_new` with mode 0600 (`private.rs:11-23`).

### Sandbox
- **Worker start:** empty environment, empty 0500 working directory created with `create_dir` (never an existing one), stderr discarded, `kill_on_drop` (`pool.rs:235-273, 419-445`).
- **Limits:** rlimits for core, file size and CPU (`worker.rs:51-68`). The worker refuses to run when the allocator limit does not hold, using a self-test (`worker.rs:124-135`).
- **Output:** header length is capped, and the output limit is checked before the payload is read (`pool.rs:341-362`, `worker.rs:92-120`).
- **Worker reuse:** a worker that hit a limit is never reused, and workers retire on CPU, job count and leftover RSS (`pool.rs:137-174`).
- **Gate jobs:** each Gate job gets a new worker (`one_job_each`), and quiet mode strips every message that Vault rows could have shaped (`worker.rs:171-184`).
- **Host calls:** host-call names are cleaned before they are reported (`worker.rs:301-311`).
- **Determinism:** clock, sleep and random seed are fixed (`worker.rs:316-328`).

### Inference egress and budget
- **Egress:** a `RemoteApi` backend without `transcripts` consent is refused **before** its name is resolved (`endpoint.rs:77-83`, with a test). Plain HTTP works on loopback only. Credentials, query and fragment in the URL are refused.
- **TLS client:** the client pins the resolved address and uses `no_proxy()` with redirects disabled (`transport.rs:99-107`).
- **Reservations:** `DollarBudgetGovernor` checks and reserves under one lock. Dropping a reservation charges the full amount. A thread test proves it cannot overdraw (`budget.rs:595-771, 912-932`).
- **OpenRouter:** under a cap, OpenRouter receives `max_price` (`providers.rs:242-271`).
- **Headers:** header values are checked against CRLF injection (`providers.rs:161-194`).

### Cluster
- **Authentication:** every RPC needs a CA-signed client certificate **and** that node's bearer token. Tokens are compared as `blake3::Hash`, in constant time. Every failure gets the same answer (`auth.rs:37-69`).
- **Pairing:**
  - The join code carries 128 random bits and is used once, valid for 10 minutes.
  - It never crosses the wire: both directions carry a keyed blake3 MAC, and each side derives the bearer token itself.
  - The listener closes after one pairing, and message size is capped (`pairing.rs:63-98, 210-248`, `identity.rs:94-159`).
- **Adapter files:**
  - Adapter paths must consist of normal components only, and the canonicalized path must stay inside the project. Symlinks out of the project are refused, with a test (`adapters.rs:123-154, 443-456`).
  - The safetensors file may hold LoRA tensors of the stated rank only.
  - Chunks must arrive in order with exact sizes, and nothing reaches disk before the whole-file hash matches.
- **Private files:** written with fsync of file and directory, mode 0600 (`files.rs:25-50`).
- **JACCL launch:** arguments are passed without a shell. Host names that look like options are refused for `ssh`, and `MLX_METAL_FAST_SYNCH` is removed on every rank (`jaccl.rs:177-212, 475-503`).

### Sidecar host
- Six-variable environment allowlist, process group of its own, private directory, peer-uid check, a 256-bit one-time token compared in constant time, socket unlinked after `accept` (`sidecar/mod.rs:290-389`, `sidecar/process.rs:65-112`).
- File handoffs are confined to the private directory and hash-checked. A missing heartbeat or a memory overrun ends the worker. Error text written by the worker is redacted (`sidecar/mod.rs:419-524, 555-594, 809-816`).

### Swarm control plane and ledger (`localrsi-swarm`)
- **Gate:** the ticket is moved once and taken once. The charge is made durable before the Vault opens. `charge` is idempotent by `freeze_hash` and rejects a mismatched manifest.
- **Ledger file:** append-only by trigger, with `m_run` equal to the manifest count. It is opened with `synchronous=FULL` and `fullfsync`. A crash does not double-count `M`.
- **Fencing:**
  - Every write transaction checks `lease_epoch` first.
  - The fence checks the epoch, not expiry. I had suspected that a seal longer than 15 s loses the lease; I checked and refuted this.
  - A kernel file lock guards each run.
- **Control log:**
  - The log is hash-chained, and resume checks epoch hashes and table tallies.
  - Actions run only after their batch is durable, and priced steps are power-loss barriers.
- **Spend in the swarm:** `drive()` refuses priced routes without `max_spend` (subject to H-3). The database enforces reservations atomically, and an abandoned step is charged its full reservation.
- **Finalists:** at most 64 are frozen, from Discovery results only, ties broken by ID, with log-space comparison.
- **Credentials:** the DSN is never persisted (`SourceRecord::Postgres`, `LOCALRSI_DSN`). API keys are stored by variable name only. Top-level errors and CLI output pass through the redactor.

### Repository hygiene (partial)
- `Grep` for `/Users/` and `/home/<name>` outside `target/` found nothing.

---

## 6. Not Reviewed (do not read this report as covering them)

Context limits stopped the audit before these areas. Each needs its own pass before release:

- **`localrsi-verifier`:** Fisher and Mann-Whitney log-space tails, BH and two-stage FDR, MILP exact repair, grounding, ETL and Simpson falsifiers.
- **`localrsi-specialize`:** everything except the `init_adapter` paths cited in M-4, including the leakage audit, GRPO orchestration and reward composition.
- **`localrsi-redact`:** the linear-time scanner, and the PEM, JWT and DSN coverage.
- **`localrsi-probe`, `localrsi-tui`.**
- **`localrsi-inference`:** `router.rs`, `http1.rs`, `sse.rs`, `scrub.rs`, `retry.rs`, `replay.rs`.
- **`localrsi-swarm`:** `core/*`, `scheduler/*`, `search/*`, `program/*`, `store/{memo,export,project}.rs`, `runtime/{prompt,pool,observe}.rs`.
  - Because of this, the **NFR-003 RSS drift lead is unresolved**. Candidates were noted but not confirmed: `HostMonitor.opened` as a one-time offset (`discover.rs:54-84`), per-query DataFusion `SessionState`, growth of `state.hyps`, and `WarmCache`.
- **All Python sidecars** (`workers/*`): Dr. GRPO loss, BPB, NaN handling, UDS frame parsing. Only their Rust-side launch and handshake were reviewed (M-5 and section 5).
- **`templates/*.yaml`, `templates/validate.py`.**
- **The wider hygiene and documentation checks:** a full search for keys and emails, a license and model-weight terms check, and a README and `01` claims versus code comparison, beyond the specific items in M-3, M-4 and M-7.

---

## 7. Fix Order Before Tagging v0.1.0

1. **C-1:** store the split spec of every run, reuse it, and refuse when `split_hash` differs. Give fold partitions their own directory.
2. **H-3 and H-4:** every remote or custom route counts as priced. The hybrid lane advertises the frontier price. Settle the durable spend from governor step costs, and seed the governor from the durable spend on resume.
3. **H-2:** count prior charges by Vault fingerprint or content, not by name.
4. **H-1:** put source identity into the run ID and check it before returning a stored receipt.
5. **M-1:** make every project and run directory and file private.
6. **M-3 and M-4:** fix the CLI flags that do nothing, or remove them from `01` and `03`.
7. Review the areas in section 6, especially the verifier, the Python sidecars, and NFR-003.
