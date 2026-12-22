# Rust Engineering Standards (`localrsi`)

## Crate & Module Discipline
- Edition: Rust 2024 (`rustc 1.97+`), MSRV pinned in workspace `Cargo.toml`.
- Library crates MUST use `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` in non-test code (`#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]`).
- Prefer zero-copy `&str`, `&[u8]`, `Bytes`, and Arrow `RecordBatch` over repeated `String`/`Vec` cloning in hot loops.
- All async work runs on `tokio`; never block a `tokio` worker thread with CPU-heavy math, SQLite sync I/O, or `monty`/HiGHS execution—always dispatch via `tokio::task::spawn_blocking`.
- Every public struct/enum crossing crate boundaries or persisted to SQLite/JSON receipts derives `Debug, Clone, Serialize, Deserialize` and uses explicit schema versioning (`schema_version: u32`).

## Performance & Memory Targets
- Swarm state machine overhead must stay `< 50 KB` per active agent (`< 50 MB` RSS at 1,000 concurrent state machines).
- Avoid unbounded `Vec` or `HashMap` growth in long-running overnight loops: bound event buffers, stream deltas, and LRU-evict the SQL memo cache by exact byte budget.
- Write `criterion` microbenchmarks for `localrsi-redact`, `localrsi-sql-vault`, and `localrsi-verifier` hot paths.

## Testing Standards
- Unit tests live beside code (`#[cfg(test)] mod tests`); integration and property/fuzz tests live in `<crate>/tests/`.
- Use `proptest` for AST SQL security invariants, linear redaction invariants, and numerical boundary invariants (`NaN`, `Inf`, `0.0`, `1e-15`, `1e308`).
- Tests must be deterministic and offline-capable (use deterministic fake inference backends for unit/integration tests; real models belong in `benchmarks/`).
