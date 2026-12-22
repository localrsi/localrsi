# Rust Engineering Standards (`localrsi`)

## Crate & Module Discipline
- Edition: Rust 2024 (`rustc 1.97+`), MSRV pinned in workspace `Cargo.toml`.
- Library crates MUST use `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` in non-test code (`#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]`).
- Prefer zero-copy `&str`, `&[u8]`, `Bytes`, and Arrow `RecordBatch` over repeated `String`/`Vec` cloning in hot loops.
- All async work runs on `tokio`; never block a `tokio` worker thread with CPU-heavy math, SQLite sync I/O, or HiGHS execution—always dispatch via `tokio::task::spawn_blocking`.
- `monty` code NEVER runs in the host process, not even in `spawn_blocking`: an abort or stack overflow inside it would end the whole swarm. It runs only in supervised `localrsi __sandbox-worker` child processes with memory, CPU and wall-time limits, which the parent kills and replaces (`04`, section 7).
- Every public data struct/enum crossing crate boundaries or persisted to SQLite/JSON receipts derives `Debug, Clone, Serialize, Deserialize`; persisted documents carry explicit schema versioning (`schema_version: u32`). Capability types (`SealedVault`, `SealedSql`, `DiscoveryHandle`, connection strings) deliberately leave out the derives that would let a caller copy, forge or print them.

## Performance & Memory Targets
- Swarm state machine overhead must stay `< 50 KB` per active agent (`< 50 MB` RSS at 1,000 concurrent state machines). The Phase 3B scaffold measures this first, with every heavy dependency linked, together with binary size (target 35 MB, limit 40 MB) and cold start (p95 `< 30 ms`).
- SQL parse + validate + rewrite: p95 `< 100 µs` for queries up to 512 B and `< 400 µs` for 513 B to 2 KB. Redaction: `> 1.5 GB/s` on ordinary/mixed text, `>= 0.3 GB/s` and linear on dense-keyword text.
- Avoid unbounded `Vec` or `HashMap` growth in long-running overnight loops: bound event buffers, stream deltas, and LRU-evict the SQL memo cache by exact byte budget.
- Write `criterion` microbenchmarks for `localrsi-redact`, `localrsi-sql-vault`, and `localrsi-verifier` hot paths.

## Testing Standards
- Unit tests live beside code (`#[cfg(test)] mod tests`); integration and property/fuzz tests live in `<crate>/tests/`.
- Use `proptest` for AST SQL security invariants, linear redaction invariants, and numerical boundary invariants (`NaN`, `Inf`, `0.0`, `1e-15`, `1e308`).
- Tests must be deterministic and offline-capable (use deterministic fake inference backends for unit/integration tests; real models belong in `benchmarks/`).
