# Security, SQL Isolation & Sealed Holdout Vault Rules

## 1. Read-Only AST SQL Enforcement (`localrsi-sql-vault`)
- Parse EVERY SQL query with `sqlparser-rs`. Reject any input that fails parsing or contains more than one statement.
- Allowlist strictly single `SELECT` / `WITH ... SELECT` / `VALUES` / set-operation queries (`UNION`/`INTERSECT`/`EXCEPT`).
- Reject all DDL, DML, data-modifying CTEs (`INSERT`/`UPDATE`/`DELETE`/`MERGE` inside `WITH`), `SELECT INTO`, `FOR UPDATE/SHARE`, `COPY`, `SET`, `CALL`, `DO`, `EXECUTE`, `TABLESAMPLE`, and cross-schema catalog access (`pg_catalog`, `information_schema`).
- Functions, operators and cast types use an **allowlist**: anything not listed in `04` section 2 is rejected. A deny list would miss extension and user-defined functions. The tests MUST still name the known dangerous ones (`pg_read_file`, `pg_ls_dir`, `dblink`, `pg_sleep`, `lo_import`, `set_config`, `query_to_xml`, `row_to_json`).
- No database error text reaches an agent, a log or a receipt. Read only the SQLSTATE, map it to an error class, drop message, detail, hint and context (a cast error can quote a Vault value).
- Reject whole-row expressions (`t::text`, `ROW(t)`, `(t).*`) on tables containing withheld PII columns, and rewrite `SELECT *` into explicit non-PII column projections.
- Enforce bounded row limits (`LIMIT <= max_rows`) and per-query statement timeouts on every execution.

## 2. Physical 60/40 Sealed Holdout Vault Isolation
- Every discovery or specialization run splits data deterministically before any LLM call:
  - **Temporal Split:** `event_ts < split_cutoff - embargo` (Discovery) vs `event_ts >= split_cutoff` (Sealed Vault). `embargo` is 0 unless a label looks forward in time; rows in the gap are quarantined.
  - **Entity-Group Hash Split:** `hash(entity_id, seed) % 100 < 60` (Discovery) vs `>= 60` (Sealed Vault) — ensuring longitudinal records for the same entity NEVER straddle train and vault!
- Training runs use three partitions: `Discovery` / `InnerHoldout` / `SealedVault`. The inner holdout is carved out of Discovery, and `r_vault` is computed only there or on synthetic data. No training code may name or open the `SealedVault`.
- The AST Vault Rewriter MUST wrap every base table reference in Scout/Skeptic SQL inside a subquery filtered by the Discovery predicate. On Postgres every such subquery MUST end with `OFFSET 0`; without this fence Postgres can evaluate an agent's expression on a Vault row first and leak it through an error.
- Isolation level: files and `--snapshot` are `physical`; direct live Postgres is `rewriter` (`database_role` is reserved in v0.1). Print the level in every report and certificate. The CLI recommends `--snapshot` for every live Postgres source; direct read-only Postgres stays supported.
- `vault-ledger.db` accumulates `M` and the number of looks per Vault across runs. Charge it before the first Vault read. No command deletes it.
- Verify with adversarial tests that CTEs, subqueries, self-joins, window functions, `UNION`, aliases, and quoted identifiers CANNOT read a single row from the Sealed 40% Vault.

## 3. Linear-Time Secret & PII Redaction (`localrsi-redact`)
- Worst-case runtime MUST be `O(N)` (no backtracking regexes).
- Must redact: multiline PEM private keys (literal and JSON-escaped `\n`), Bearer/Basic/Token/ApiKey/Digest/AWS4-HMAC-SHA256 `Authorization` headers, `Cookie`/`Set-Cookie`, key-value credentials (`password`, `passphrase`, `passwd`, `secret`, `token`, `api_key`, `private_key`, `access_key`, `signing_key`), URLs/DSNs with credentials (including empty user and `@` in password), `''`-escaped libpq passwords, and JWTs (including `alg:none` and `=`-padded).
- Must traverse nested JSON values/arrays/objects iteratively with an explicit stack, so deep nesting cannot overflow the call stack.

## 4. Sandbox Isolation (`localrsi-sandbox`)
- ALL `monty` code (agent transforms, certified programs, transforms inside the Vault Gate) runs in a supervised child process, `localrsi __sandbox-worker`. There is no in-process mode.
- Limits per transform: 128 MiB, 2 s CPU, 5 s wall time, 16 MiB output. The parent also watches worker RSS, kills on any limit, and starts a new worker. Code that crashes two workers is blocked for the run.
- Workers get an Arrow stream and no path, connection string, network, clock or environment. Only the Vault Gate may send Vault rows to a worker, for frozen code, with output going only to the verifier.
