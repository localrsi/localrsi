# Security, SQL Isolation & Sealed Holdout Vault Rules

## 1. Read-Only AST SQL Enforcement (`localrsi-sql-vault`)
- Parse EVERY SQL query with `sqlparser-rs`. Reject any input that fails parsing or contains more than one statement.
- Allowlist strictly single `SELECT` / `WITH ... SELECT` / `VALUES` / set-operation queries (`UNION`/`INTERSECT`/`EXCEPT`).
- Reject all DDL, DML, data-modifying CTEs (`INSERT`/`UPDATE`/`DELETE`/`MERGE` inside `WITH`), `SELECT INTO`, `FOR UPDATE/SHARE`, `COPY`, `SET`, `CALL`, `DO`, `EXECUTE`, `TABLESAMPLE`, cross-schema catalog access (`pg_catalog`, `information_schema`), and dangerous DB functions (`pg_read_file`, `pg_ls_dir`, `dblink`, `pg_sleep`, `lo_import`, `set_config`, `query_to_xml`, `row_to_json`).
- Reject whole-row expressions (`t::text`, `ROW(t)`, `(t).*`) on tables containing withheld PII columns, and rewrite `SELECT *` into explicit non-PII column projections.
- Enforce bounded row limits (`LIMIT <= max_rows`) and per-query statement timeouts on every execution.

## 2. Physical 60/40 Sealed Holdout Vault Isolation
- Every discovery or specialization run splits data deterministically before any LLM call:
  - **Temporal Split:** `event_ts < split_cutoff` (Discovery) vs `event_ts >= split_cutoff` (Sealed Vault).
  - **Entity-Group Hash Split:** `hash(entity_id, seed) % 100 < 60` (Discovery) vs `>= 60` (Sealed Vault) — ensuring longitudinal records for the same entity NEVER straddle train and vault!
- The AST Vault Rewriter MUST wrap every base table reference in Scout/Skeptic SQL inside a subquery filtered by the Discovery predicate.
- Verify with adversarial tests that CTEs, subqueries, self-joins, window functions, `UNION`, aliases, and quoted identifiers CANNOT read a single row from the Sealed 40% Vault.

## 3. Linear-Time Secret & PII Redaction (`localrsi-redact`)
- Worst-case runtime MUST be `O(N)` (no backtracking regexes).
- Must redact: multiline PEM private keys (literal and JSON-escaped `\n`), Bearer/Basic/Token/ApiKey/Digest/AWS4-HMAC-SHA256 `Authorization` headers, `Cookie`/`Set-Cookie`, key-value credentials (`password`, `passphrase`, `passwd`, `secret`, `token`, `api_key`, `private_key`, `access_key`, `signing_key`), URLs/DSNs with credentials (including empty user and `@` in password), `''`-escaped libpq passwords, and JWTs (including `alg:none` and `=`-padded).
- Must recursively traverse nested JSON values/arrays/objects iteratively (stack-based, never recursive call stack overflow).
