# 03. Crate Contracts

| Field | Value |
| :--- | :--- |
| Status | **Frozen** on 2026-12-22, after the macOS arm64 part of the Phase 3B gate (`07-SPEC-REVIEW.md` §7). Linux x86_64 CI is pending. Changes follow section 1 |
| Owns | Every type and trait in `localrsi-types`, the public surface of each crate, SQL schemas, wire formats, Cargo manifests |
| Implements | NFR-040, and the interface part of every FR |
| Depends on | `02-ARCHITECTURE.md` for how the parts work together. `04` and `05` for algorithms |

**How to use this document.** Copy the blocks. Each one starts with its file path. Sections 3 to 5 are the scaffold commit for `localrsi-types` and the workspace. A crate's team then implements the traits listed for it in section 6 and keeps the surface in section 5.

**What was checked.** The workspace on branch `feat/phase3b-scaffold` holds every block of this file. It was run on 2026-12-22 with Rust 1.97.1 on macOS 27.3 arm64:

| Check | Result |
| :--- | :--- |
| Blocks with a path against the files, and the public surfaces of section 5 against the sources: `scripts/contracts.py check` | 48 files equal, no item missing |
| `cargo fmt --all -- --check` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings`, all 13 crates with every external dependency | Pass |
| `cargo test --workspace` | 77 passed, 0 failed, 0 ignored. `types` 20 (11 unit, 9 contract), `swarm` 30, `cli` 17, `sql-vault` 3, `redact` 2, `cluster` 2, `inference`, `probe` and `verifier` 1 each |
| `cargo doc -p localrsi-types --no-deps` with warnings as errors | Pass |
| Dependency graph, forbidden paths, banned imports: `scripts/check_workspace_invariants.py` | 13 crates, 28 internal edges, no cycle, no violation |
| `cargo tree -d` | One `sqlparser` (0.63.0), one `arrow` (60.2.0) |
| Migrations and all 28 named statements of section 7 on SQLite, including the failure cases | 23 tests pass |
| The same on Postgres | **Static only.** Same tables, columns, constraints, indexes and triggers as SQLite, and every statement parses. The version before the Phase 3 review passed 40 of 40 on Postgres 16.15. The present one has not run on a server |
| Release binary: size, start, memory, sandbox supervision | `07`, section 7.4 |

The crates have stub bodies. This shows that the contracts compile, fit together and round-trip. It says nothing about the implementations. **Pending:** Linux x86_64, and Postgres 16 with a server.

---

## 1. Changing a contract

`localrsi-types`, the SQL files and `cluster.proto` are frozen after review. A workstream that needs a change does this:

1. Stop. Do not work around it in your own crate.
2. Write a note `docs/sdlc/changes/CC-<number>.md`: the exact diff, the reason, affected crates, and effect on stored data.
3. The change merges alone, with this document and `localrsi-types` in one commit. Then other branches rebase.

| Change | Rule |
| :--- | :--- |
| Add an optional field | Same `schema_version`, with `#[serde(default)]` |
| Add, remove or rename anything else in a stored type | Raise its constant in `schema.rs`, and keep reading every older version of the same minor release (NFR-040) |
| Add an enum variant | Counts as "anything else": old readers fail on it |
| Change a hash input | New domain string (`.v2`). Never reuse an old one |
| Change a table | New migration file. Published migrations are never edited |
| Add a trait method | With a default body if a sensible one exists; otherwise all implementors change in the same merge |

---

## 2. Conventions

| Topic | Rule |
| :--- | :--- |
| Sync or async | A sync trait method is CPU-bound; call it through `spawn_blocking`. An async method never blocks its thread |
| Numbers | `FiniteF64`, `UnitF64` and `PValue` in every serialized type; a bare `f64` is not allowed. Money is `MicroUsd`. Exact arithmetic uses `ExactDecimal` |
| Time | `UnixMillis` in UTC, from the injected `Clock`. Durations are integers with a unit in the name: `_ms`, `_us` |
| Text from outside | `Redacted<String>` as soon as it enters. A sink that takes `String` is a bug |
| Versions | A stored or transmitted root document has `schema_version`. Nested types inherit it. Readers call `schema::check` first. One exception: a `Claim` is part of a hypothesis's identity, so its version is the column `hypotheses.claim_version` (`schema::HYPOTHESIS`) and not a field |
| Enums on the wire | `snake_case`. Enums with data are internally tagged |
| Collections | `Vec` with a documented order, or `BTreeMap`. No `HashMap` in a serialized type |
| Errors | One `thiserror` enum per capability. `Classify::class` is the only input for retry decisions |
| Vault values | `TestSample`, `VaultEvidence` and `LabeledHoldout` have no `Serialize` and print nothing in `Debug` |
| IDs | 16 bytes, content-derived. Hex in JSON, raw bytes in SQL |

**Hash domains.** `of_parts` prefixes each part with its length. `of_json` hashes compact JSON in declaration order.

| Domain | Input |
| :--- | :--- |
| `localrsi.config.v1` | `RunConfig` |
| `localrsi.split.v1`, `localrsi.inner_split.v1` | `VaultSplitSpec`, `InnerSplit` |
| `localrsi.sealed_sql.v1` | Rewritten SQL |
| `localrsi.memo.v1` | See `VaultRewriteResult::memo_key` |
| `localrsi.transform.v1` | Source, engine version |
| `localrsi.claim.v1`, `localrsi.freeze.v1`, `localrsi.comparison.v1` | `Claim`, `FrozenFinalists`, `FrozenComparison` |
| `localrsi.receipt.v1` | Any receipt body, with its `receipt_hash` field left out |
| `localrsi.certificate.v1` | `VaultCertificate` |
| `localrsi.program_body.v1` | `ProgramBody` |
| `localrsi.prediction_record.v1` | Previous hash, draft |
| `localrsi.node_cert.v1` | Certificate DER |
| `localrsi.blob.v1` | Uncompressed bytes |
| `localrsi.prefix.v1`, `localrsi.nonce.v1`, `localrsi.card.v1` | Cumulative prompt prefix (CP-30); injection marker (CP-21); blackboard card |
| `localrsi.transcript.v1` | Previous rolling head, blob hash |
| `localrsi.control.v1` | Previous chain hash, `lsn`, `at`, kind, body |
| `localrsi.state.v1`, `localrsi.search.v1` | `SwarmState`; the part of it that steering produces (`08`, section 2.6) |
| `localrsi.{run,agent,step,hypothesis,program,prediction,training_job,node,rollout_batch}.v1` | See `id.rs` |

---

## 3. Manifests

### 3.1 Workspace

Versions are the newest that build together on Rust 1.97, from the crates.io index on 2026-12-22. `Cargo.lock` is committed and pins them exactly. An `=` marks a version that must not move alone.

**`Cargo.toml`**

```toml
[workspace]
resolver = "3"
members = ["crates/*"]

[workspace.package]
version = "0.1.0"
edition = "2024"
rust-version = "1.97"
license = "Apache-2.0"
publish = false

[workspace.dependencies]
# --- internal -------------------------------------------------------------
localrsi-types = { path = "crates/localrsi-types" }
localrsi-redact = { path = "crates/localrsi-redact" }
localrsi-sql-vault = { path = "crates/localrsi-sql-vault" }
localrsi-data-fabric = { path = "crates/localrsi-data-fabric" }
localrsi-sandbox = { path = "crates/localrsi-sandbox" }
localrsi-verifier = { path = "crates/localrsi-verifier" }
localrsi-probe = { path = "crates/localrsi-probe" }
localrsi-inference = { path = "crates/localrsi-inference" }
localrsi-swarm = { path = "crates/localrsi-swarm" }
localrsi-specialize = { path = "crates/localrsi-specialize" }
localrsi-cluster = { path = "crates/localrsi-cluster" }
localrsi-tui = { path = "crates/localrsi-tui" }

# --- foundation -----------------------------------------------------------
serde = { version = "1.0.230", features = ["derive"] }
serde_json = { version = "1.0.157", features = ["float_roundtrip"] }
serde-saphyr = "3.1.0"
thiserror = "2.0.21"
anyhow = "1.0.105"
async-trait = "0.1.92"
bytes = "1.12.2"
blake3 = "1.8.9"
sha2 = "0.11.3"
rand = { version = "0.10.5", default-features = false }
rand_chacha = { version = "0.10.1", default-features = false }
getrandom = "0.4.4"

# --- async runtime --------------------------------------------------------
tokio = { version = "1.55.0", features = ["rt-multi-thread", "macros", "sync", "time", "net", "io-util", "process", "signal", "fs"] }
tokio-util = { version = "0.7.20", features = ["rt"] }
futures-core = "0.3.34"
futures-util = { version = "0.3.34", default-features = false, features = ["std"] }

# --- data plane (version-coupled: move these four together) ---------------
arrow-array = "60.2.0"
arrow-schema = "60.2.0"
arrow-ipc = { version = "60.2.0", features = ["zstd"] }
datafusion = { version = "56.0.0", default-features = false, features = ["sql", "parquet", "datetime_expressions", "math_expressions", "string_expressions", "unicode_expressions", "recursive_protection"] }
sqlparser = "=0.63.0"
object_store = { version = "0.14.3", default-features = false, features = ["fs", "aws-base", "reqwest", "ring"] }

# --- durable state --------------------------------------------------------
sqlx = { version = "0.9.1", default-features = false, features = ["runtime-tokio", "tls-rustls-ring-webpki", "migrate", "macros"] }
lru = "0.19.2"
zstd = "0.14.5"
croner = { version = "5.1.0", default-features = false, features = ["std", "jiff"] }
jiff = { version = "1.1.1", default-features = false, features = ["std", "tz-system", "tzdb-zoneinfo", "tzdb-bundle-platform"] }

# --- compute --------------------------------------------------------------
monty = "=1.5.0"
monty-types = "=1.5.0"
monty-alloc = { version = "=1.5.0", features = ["exit-code"] }
statrs = { version = "0.19.1", default-features = false }
highs = "2.4.0"
aho-corasick = "1.1"
memchr = "2.8.4"
objc2-metal = { version = "0.3.2", default-features = false, features = ["std", "MTLDevice"] }
rustix = { version = "1.1.7", features = ["process"] }
sysinfo = { version = "0.40.5", default-features = false, features = ["system"] }

# --- network --------------------------------------------------------------
reqwest = { version = "0.13.5", default-features = false, features = ["json", "stream", "rustls-no-provider"] }
rustls = { version = "0.23.49", default-features = false, features = ["ring", "std", "tls12"] }
tonic = { version = "0.14.11", features = ["tls-ring"] }
tonic-prost = "0.14.11"
prost = "0.14.6"
rcgen = { version = "0.14.12", default-features = false, features = ["pem", "ring", "x509-parser"] }
axum = { version = "0.8.9", default-features = false, features = ["http1", "json", "tokio"] }
safetensors = "0.8.0"
mistralrs = { version = "0.8.1", default-features = false, features = ["ring"] }

# --- interface ------------------------------------------------------------
clap = { version = "4.6.10", features = ["derive", "env"] }
ratatui = "0.30.2"
tracing = "0.1.45"
tracing-subscriber = { version = "0.3.24", default-features = false, features = ["fmt", "env-filter", "json"] }

# --- build / dev only -----------------------------------------------------
tonic-prost-build = "0.14.11"
protox = "0.9.1"
criterion = { version = "0.8.2", default-features = false }
proptest = { version = "1.12.0", default-features = false, features = ["std"] }
tempfile = "3.27.0"

[workspace.lints.rust]
unsafe_code = "forbid"

[workspace.lints.clippy]
todo = "deny"
unimplemented = "deny"
dbg_macro = "deny"

[profile.release]
# Size first: with `opt-level = 3` and thin LTO the scaffold had 88 MB (NFR-035, `07` section 7.4).
opt-level = "z"
lto = "fat"
codegen-units = 1
strip = "symbols"
# A panic ends the process. Every state change is durable before its effect (CP-11), so the next
# start recovers it like a `kill -9`.
panic = "abort"

# Speed first where a requirement limits CPU time. `sqlparser` at "z" misses NFR-006 on its own.
[profile.release.package]
sqlparser = { opt-level = 3 }
localrsi-sql-vault = { opt-level = 3 }
# NFR-007
localrsi-redact = { opt-level = 3 }
aho-corasick = { opt-level = 3 }
memchr = { opt-level = 3 }
# Statistics and the MILP
localrsi-verifier = { opt-level = 3 }
highs-sys = { opt-level = 3 }
# NFR-011: each step is hashed, compressed and committed
blake3 = { opt-level = 3 }
zstd-sys = { opt-level = 3 }
libsqlite3-sys = { opt-level = 3 }
# SBX-04: transforms have 2 s of CPU time
monty = { opt-level = 3 }
# Kernels under every query
arrow-arith = { opt-level = 3 }
arrow-ord = { opt-level = 3 }
arrow-select = { opt-level = 3 }
```

### 3.2 Crates

**`crates/localrsi-types/Cargo.toml`**

```toml
[package]
name = "localrsi-types"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
arrow-array = { workspace = true }
arrow-schema = { workspace = true }
async-trait = { workspace = true }
blake3 = { workspace = true }
futures-core = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
thiserror = { workspace = true }

[dev-dependencies]
proptest = { workspace = true }
serde-saphyr = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-redact/Cargo.toml`**

```toml
[package]
name = "localrsi-redact"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
aho-corasick = { workspace = true }
memchr = { workspace = true }

[dev-dependencies]
criterion = { workspace = true }
proptest = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-sql-vault/Cargo.toml`**

```toml
[package]
name = "localrsi-sql-vault"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
async-trait = { workspace = true }
blake3 = { workspace = true }
lru = { workspace = true }
sha2 = { workspace = true }
sqlparser = { workspace = true }

[dev-dependencies]
criterion = { workspace = true }
proptest = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-sandbox/Cargo.toml`**

```toml
[package]
name = "localrsi-sandbox"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
arrow-array = { workspace = true }
arrow-ipc = { workspace = true }
arrow-schema = { workspace = true }
async-trait = { workspace = true }
bytes = { workspace = true }
monty = { workspace = true }
monty-types = { workspace = true }
serde_json = { workspace = true }
sysinfo = { workspace = true }
tokio = { workspace = true }

[target.'cfg(unix)'.dependencies]
rustix = { workspace = true }

[dev-dependencies]
proptest = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-verifier/Cargo.toml`**

```toml
[package]
name = "localrsi-verifier"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
arrow-array = { workspace = true }
arrow-schema = { workspace = true }
highs = { workspace = true }
rand = { workspace = true }
rand_chacha = { workspace = true }
statrs = { workspace = true }

[dev-dependencies]
criterion = { workspace = true }
proptest = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-probe/Cargo.toml`**

```toml
[package]
name = "localrsi-probe"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
async-trait = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
sysinfo = { workspace = true }
tokio = { workspace = true }

[target.'cfg(unix)'.dependencies]
# `statfs` and `statvfs` without a child process and without `unsafe` (P2-M1). The workspace's
# version, already in the lock file.
rustix = { workspace = true, features = ["fs"] }

[target.'cfg(target_os = "macos")'.dependencies]
objc2-metal = { workspace = true }

[dev-dependencies]
proptest = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-data-fabric/Cargo.toml`**

```toml
[package]
name = "localrsi-data-fabric"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
localrsi-redact = { workspace = true }
localrsi-sql-vault = { workspace = true }
arrow-array = { workspace = true }
arrow-ipc = { workspace = true }
arrow-schema = { workspace = true }
async-trait = { workspace = true }
blake3 = { workspace = true }
bytes = { workspace = true }
datafusion = { workspace = true }
futures-util = { workspace = true }
getrandom = { workspace = true }
object_store = { workspace = true }
# Turns on TLS in the `reqwest` that `object_store` uses. Without it `aws-base` does not compile.
reqwest = { workspace = true }
serde = { workspace = true }
serde-saphyr = { workspace = true }
serde_json = { workspace = true }
sqlx = { workspace = true, features = ["postgres"] }
sysinfo = { workspace = true }
tokio = { workspace = true }
tokio-util = { workspace = true }
tracing = { workspace = true }

[dev-dependencies]
proptest = { workspace = true }
tempfile = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-inference/Cargo.toml`**

```toml
[package]
name = "localrsi-inference"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
localrsi-redact = { workspace = true }
async-trait = { workspace = true }
bytes = { workspace = true }
futures-util = { workspace = true }
reqwest = { workspace = true }
safetensors = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
tokio = { workspace = true }
tokio-util = { workspace = true }
tracing = { workspace = true }
mistralrs = { workspace = true, optional = true }

[features]
default = []
embedded-lora = ["dep:mistralrs"]

[dev-dependencies]
axum = { workspace = true }
tempfile = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-swarm/Cargo.toml`**

```toml
[package]
name = "localrsi-swarm"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
localrsi-redact = { workspace = true }
localrsi-sql-vault = { workspace = true }
async-trait = { workspace = true }
croner = { workspace = true }
futures-util = { workspace = true }
jiff = { workspace = true }
rand = { workspace = true }
rand_chacha = { workspace = true }
serde = { workspace = true }
serde-saphyr = { workspace = true }
serde_json = { workspace = true }
sqlx = { workspace = true, features = ["sqlite-bundled"] }
tokio = { workspace = true }
tokio-util = { workspace = true }
tracing = { workspace = true }
zstd = { workspace = true }

[features]
default = []
postgres-store = ["sqlx/postgres"]

[dev-dependencies]
criterion = { workspace = true }
proptest = { workspace = true }
sqlparser = { workspace = true }
tempfile = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-specialize/Cargo.toml`**

```toml
[package]
name = "localrsi-specialize"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
arrow-array = { workspace = true }
arrow-schema = { workspace = true }
async-trait = { workspace = true }
futures-util = { workspace = true }
rand = { workspace = true }
rand_chacha = { workspace = true }
safetensors = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
tokio = { workspace = true }
tokio-util = { workspace = true }
tracing = { workspace = true }

[dev-dependencies]
proptest = { workspace = true }
tempfile = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-cluster/Cargo.toml`**

```toml
[package]
name = "localrsi-cluster"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
async-trait = { workspace = true }
blake3 = { workspace = true }
futures-util = { workspace = true }
getrandom = { workspace = true }
prost = { workspace = true }
rcgen = { workspace = true }
safetensors = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
tokio = { workspace = true }
tokio-util = { workspace = true }
tonic = { workspace = true }
tonic-prost = { workspace = true }
tracing = { workspace = true }

[build-dependencies]
protox = { workspace = true }
tonic-prost-build = { workspace = true }

[dev-dependencies]
tempfile = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-tui/Cargo.toml`**

```toml
[package]
name = "localrsi-tui"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[dependencies]
localrsi-types = { workspace = true }
ratatui = { workspace = true }
tokio = { workspace = true }

[lints]
workspace = true
```

**`crates/localrsi-cli/Cargo.toml`**

```toml
[package]
name = "localrsi-cli"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[[bin]]
name = "localrsi"
path = "src/main.rs"

[dependencies]
localrsi-types = { workspace = true }
localrsi-redact = { workspace = true }
localrsi-sql-vault = { workspace = true }
localrsi-data-fabric = { workspace = true }
localrsi-sandbox = { workspace = true }
localrsi-verifier = { workspace = true }
localrsi-probe = { workspace = true }
localrsi-inference = { workspace = true }
localrsi-swarm = { workspace = true }
localrsi-specialize = { workspace = true }
localrsi-cluster = { workspace = true }
localrsi-tui = { workspace = true }
anyhow = { workspace = true }
axum = { workspace = true }
clap = { workspace = true }
getrandom = { workspace = true }
monty-alloc = { workspace = true }
rustls = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
tokio = { workspace = true }
tokio-util = { workspace = true }
tracing = { workspace = true }
tracing-subscriber = { workspace = true }

[features]
default = []
embedded-lora = ["localrsi-inference/embedded-lora"]
postgres-store = ["localrsi-swarm/postgres-store"]

[dev-dependencies]
tempfile = { workspace = true }

[lints]
workspace = true
```

A crate that adds a `criterion` benchmark also adds `[[bench]]` with `harness = false`.

### 3.3 Why each dependency is here

| Crate | Used by | Why | Not chosen |
| :--- | :--- | :--- | :--- |
| `serde`, `serde_json` | Most | Wire format and receipts. `float_roundtrip` is **required**: the default parser can be one bit off, which breaks hashes | Hand-written JSON |
| `serde-saphyr` | `data-fabric`, `swarm` | Ontology files and `.localrsi.yaml`. Forbids `unsafe` | `serde_yaml`: archived |
| `thiserror`, `anyhow` | Libraries; `cli` | Required by `CLAUDE.md` | |
| `async-trait` | Most | `dyn` traits with async methods. Native `async fn` in traits is not object-safe | Boxed futures by hand |
| `bytes` | `data-fabric`, `sandbox`, `inference` | Shared buffers for frames and streams | `Vec<u8>` copies |
| `blake3` | `types`, `sql-vault`, `data-fabric`, `cluster` | All content hashes and pairing MACs | `sha2` for everything: slower |
| `sha2` | `sql-vault` | The bucket function must equal PostgreSQL's `sha256()` | `blake3` does not exist in PostgreSQL |
| `rand`, `rand_chacha` | `verifier`, `swarm`, `specialize` | `ChaCha8Rng` gives the same stream on every platform. No default features, so no thread RNG is available | `StdRng`: stream may change between versions |
| `getrandom` | `data-fabric`, `cluster`, `cli` | Join codes and tokens | `rand` with OS features everywhere |
| `tokio`, `tokio-util` | All with async work | Runtime; `CancellationToken` | |
| `futures-core`, `futures-util` | Stream users | `Stream` in trait signatures; combinators | The full `futures` crate |
| `arrow-array`, `arrow-schema`, `arrow-ipc` | Data path | Column data without copies; same version as DataFusion | The `arrow` umbrella crate pulls in more |
| `datafusion` | `data-fabric` | SQL over Parquet, CSV, JSONL and S3. Default features off, for size (NFR-035). Left out because nothing may use them: `regex_expressions` and `nested_expressions` (`04` section 2 bans `regexp_*` and `array_agg`), and `compression` (FR-007 names plain files; Parquet has its own codecs) | DuckDB: `libduckdb` is too large (D-9) |
| `sqlparser` | `sql-vault` | The AST guard. Pinned to DataFusion's version so that guard and engine parse alike. No `visitor` feature: SQL-06 asks for exhaustive matches | Regular expressions: forbidden |
| `object_store` | `data-fabric` | S3. `aws-base` with `ring` avoids a second crypto provider | `aws` feature: adds `aws-lc-rs`, and `rustls` then panics without a chosen provider |
| `sqlx` | `data-fabric` (Postgres), `swarm` (SQLite, optional Postgres) | One client for sources and stores. Pins `hostaddr` while TLS checks `host`. SQLite runs on its own thread | `rusqlite`: conflicts on `libsqlite3-sys` with `sqlx`. `tokio-postgres`: a second Postgres stack |
| `lru` | `sql-vault` | Order list of the memo cache. The byte budget is ours | `moka`: weights are not an exact byte budget |
| `zstd` | `swarm` | Blob compression | `flate2`: weaker at the same speed |
| `croner`, `jiff` | `swarm` | Cron with time zones and daylight-saving rules (FR-088) | `chrono` and `chrono-tz`: larger |
| `monty`, `monty-types` | `sandbox` | The sandbox itself. 1.5.0 is the newest that builds on Rust 1.97 | CPython, WASM: large or slow to start |
| `monty-alloc` | `cli` | Without it, the memory limit is silently ignored (SBX-03). Confirmed in Phase 3B (`07` section 7.4, Q-2) | The parent's RSS watch alone: 512 MB passed a limit of 128 MiB |
| `statrs` | `verifier` | `statrs::distribution` and `statrs::function` only. Where they lose precision in the tails, `05` gives the formula. **The module `statrs::stats_tests` is banned** (`fishers_exact` and `mannwhitneyu` return wrong values, `05` E-1 and E-2); CI fails if the path appears in any crate | `libm` only: more code to verify |
| `highs` | `verifier` | Safe binding to HiGHS for the MILP | `highs-sys`: would need our own `unsafe` |
| `aho-corasick` | `redact` | Only `packed::Searcher` (Teddy): two for the anchors of 4 or more bytes (`04` RED-11) and one for the five of 3 bytes (RED-12). Together 2.3 GB/s on `transcript` in the release profile. It matches literals in one forward pass and is not a regular expression engine. `Cargo.lock` resolves it to 1.1.5 | `regex`: forbidden. A table-driven DFA over every byte: 0.51 GB/s |
| `memchr` | `redact` | Finds the end of quoted values and lines while a secret is dropped (`04` section 6.5) | A loop over bytes |
| `objc2-metal` | `probe`, macOS | Reads `recommendedMaxWorkingSetSize` in safe Rust | `metal`: superseded by `objc2-metal`. Our own FFI |
| `rustix` | `sandbox`, `probe`, `cli` | `setrlimit`, `statfs` and descriptor-relative file access without `unsafe` | `libc` |
| `sysinfo` | `probe`, `data-fabric`, `sandbox` | RAM, cores, worker memory. The sandbox parent polls worker RSS (SBX-03) | Parsing `sysctl` and `/proc` |
| `reqwest` | `inference` | Streaming HTTP. `rustls-no-provider` leaves the crypto choice to `cli` | `hyper` directly |
| `rustls` | `cli` | Installs `ring` as the one process-wide provider at start | |
| `tonic`, `tonic-prost`, `prost` | `cluster` | gRPC with streaming and mutual TLS | Own protocol |
| `rcgen` | `cluster` | Cluster CA and node certificates | Calling `openssl` |
| `axum` | `cli`; `inference` tests | `serve`; fake model server | Shares `hyper` with `reqwest` and `tonic` |
| `safetensors` | `inference`, `specialize`, `cluster` | Checks adapter headers before use | |
| `mistralrs` | `inference`, optional | In-process LoRA swap. Off by default (NFR-035) | |
| `clap` | `cli` | Arguments, help, environment variables | |
| `ratatui` | `tui` | Terminal UI | |
| `tracing`, `tracing-subscriber` | Most; `cli` | Structured logs through one redacting writer | `log` |
| `tonic-prost-build`, `protox` | Build of `cluster` | Generates code from `.proto` without installing `protoc` | `protoc` on every machine |
| `criterion`, `proptest`, `tempfile` | Tests only | Benchmarks, property tests, scratch directories | |

**Deliberately absent:** `regex`, `uuid` (IDs are content hashes), `chrono`, `once_cell` and `lazy_static` (`std` has both), `num_cpus` (`std::thread::available_parallelism`), `fs4` (`File::try_lock` in `std`), `rusqlite`, `tokio-postgres`, `openssl`.

**To build from source:** Rust 1.97, CMake, a C++ compiler and libclang. The last three are for HiGHS. `protoc` is not needed.

---

## 4. `localrsi-types`

One subsection per file, in dependency order.

### 4.1 `lib.rs`: module list and crate rules

**`crates/localrsi-types/src/lib.rs`**

```rust
//! Frozen shared contracts for `localrsi`: wire types, error taxonomy, traits.
//!
//! Rules for this crate:
//! * no I/O, no async runtime, no business logic;
//! * a **sync** trait method is CPU-bound and is called through `spawn_blocking`;
//! * an **async** trait method never blocks its executor thread;
//! * any change here needs a contract-change note (see `docs/sdlc/03-CRATE-CONTRACTS.md` §1).
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

pub mod cluster;
pub mod columns;
pub mod control;
pub mod data;
pub mod error;
pub mod hardware;
pub mod id;
pub mod inference;
pub mod num;
pub mod program;
pub mod redact;
pub mod sandbox;
pub mod schema;
pub mod sidecar;
pub mod specialize;
pub mod store;
pub mod swarm;
pub mod time;
pub mod verify;

/// Re-exported so implementors use the exact macro version the traits were built with.
pub use async_trait::async_trait;
```

### 4.2 `num.rs`: numbers that cannot be NaN, lose a p-value or drift

**`crates/localrsi-types/src/num.rs`**

```rust
//! Numeric newtypes that make invalid JSON numbers unrepresentable.
//!
//! `serde_json` silently writes `NaN` and `±Infinity` as `null`. These types reject
//! non-finite input on construction and on deserialization, so that cannot happen.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::error::NumError;

/// An `f64` that is never `NaN` or infinite.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct FiniteF64(f64);

impl FiniteF64 {
    pub const ZERO: Self = Self(0.0);

    pub fn new(value: f64) -> Result<Self, NumError> {
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(NumError::NonFinite)
        }
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for FiniteF64 {
    type Error = NumError;
    fn try_from(value: f64) -> Result<Self, NumError> {
        Self::new(value)
    }
}

impl From<FiniteF64> for f64 {
    fn from(value: FiniteF64) -> Self {
        value.0
    }
}

/// A finite `f64` in `[0, 1]`: probabilities, fractions, rates, normalized rewards.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct UnitF64(f64);

impl UnitF64 {
    pub const ZERO: Self = Self(0.0);
    pub const ONE: Self = Self(1.0);

    pub fn new(value: f64) -> Result<Self, NumError> {
        if !value.is_finite() {
            return Err(NumError::NonFinite);
        }
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(NumError::OutOfUnitRange)
        }
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for UnitF64 {
    type Error = NumError;
    fn try_from(value: f64) -> Result<Self, NumError> {
        Self::new(value)
    }
}

impl From<UnitF64> for f64 {
    fn from(value: UnitF64) -> Self {
        value.0
    }
}

/// A p-value that cannot lose its magnitude.
///
/// `log10_p` is authoritative. `p` is the same value as a plain number, floored at
/// `f64::MIN_POSITIVE` when `10^log10_p` underflows, so an extreme result is never `0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawPValue")]
pub struct PValue {
    p: f64,
    log10_p: f64,
}

#[derive(Deserialize)]
struct RawPValue {
    p: f64,
    log10_p: f64,
}

impl TryFrom<RawPValue> for PValue {
    type Error = NumError;
    fn try_from(raw: RawPValue) -> Result<Self, NumError> {
        let value = Self::from_log10(raw.log10_p)?;
        // `p` is redundant on the wire; reject documents where the two disagree.
        let tolerance = 1e-9 * value.p;
        if raw.p.is_finite() && (raw.p - value.p).abs() <= tolerance {
            Ok(Self {
                p: raw.p,
                log10_p: raw.log10_p,
            })
        } else {
            Err(NumError::InconsistentPValue)
        }
    }
}

impl PValue {
    /// Rejects exactly `0.0`: the caller must supply an underflowed tail via [`Self::from_log10`].
    pub fn new(p: f64) -> Result<Self, NumError> {
        if !p.is_finite() {
            return Err(NumError::NonFinite);
        }
        if p == 0.0 {
            return Err(NumError::ZeroPValue);
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(NumError::OutOfUnitRange);
        }
        Ok(Self {
            p: p.max(f64::MIN_POSITIVE),
            log10_p: p.log10(),
        })
    }

    pub fn from_log10(log10_p: f64) -> Result<Self, NumError> {
        if !log10_p.is_finite() {
            return Err(NumError::NonFinite);
        }
        if log10_p > 0.0 {
            return Err(NumError::OutOfUnitRange);
        }
        Ok(Self {
            p: 10f64.powf(log10_p).max(f64::MIN_POSITIVE),
            log10_p,
        })
    }

    #[must_use]
    pub const fn p(self) -> f64 {
        self.p
    }

    #[must_use]
    pub const fn log10_p(self) -> f64 {
        self.log10_p
    }
}

/// An exact decimal `mantissa * 10^exponent`. JSON and YAML form: a string such as `"47.5"`.
///
/// Always canonical: the mantissa has no trailing zero, and zero has exponent 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExactDecimal {
    mantissa: i128,
    exponent: i16,
}

impl ExactDecimal {
    pub const ZERO: Self = Self {
        mantissa: 0,
        exponent: 0,
    };

    #[must_use]
    pub const fn new(mut mantissa: i128, mut exponent: i16) -> Self {
        if mantissa == 0 {
            return Self::ZERO;
        }
        while mantissa % 10 == 0 && exponent < i16::MAX {
            mantissa /= 10;
            exponent += 1;
        }
        Self { mantissa, exponent }
    }

    #[must_use]
    pub const fn mantissa(self) -> i128 {
        self.mantissa
    }

    #[must_use]
    pub const fn exponent(self) -> i16 {
        self.exponent
    }
}

impl fmt::Display for ExactDecimal {
    /// Plain digits when the exponent is in `-30..=0`, otherwise `<mantissa>e<exponent>`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.mantissa < 0 { "-" } else { "" };
        let digits = self.mantissa.unsigned_abs();
        match self.exponent {
            0 => write!(f, "{sign}{digits}"),
            places @ -30..=-1 => {
                let places = usize::from(places.unsigned_abs());
                let text = format!("{digits:0>width$}", width = places + 1);
                let (whole, fraction) = text.split_at(text.len() - places);
                write!(f, "{sign}{whole}.{fraction}")
            }
            exponent => write!(f, "{sign}{digits}e{exponent}"),
        }
    }
}

impl FromStr for ExactDecimal {
    type Err = NumError;

    /// Accepts `-12.50` and `375e-9`. Rejects separators, spaces, `+`, `NaN` and overflow.
    fn from_str(text: &str) -> Result<Self, NumError> {
        let (body, exponent) = match text.split_once(['e', 'E']) {
            Some((body, exponent)) => (
                body,
                exponent.parse::<i16>().map_err(|_| NumError::BadDecimal)?,
            ),
            None => (text, 0),
        };
        let (negative, digits) = match body.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, body),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        if whole.is_empty() || (digits.contains('.') && fraction.is_empty()) {
            return Err(NumError::BadDecimal);
        }
        let mut mantissa = 0i128;
        for byte in whole.bytes().chain(fraction.bytes()) {
            if !byte.is_ascii_digit() {
                return Err(NumError::BadDecimal);
            }
            mantissa = mantissa
                .checked_mul(10)
                .and_then(|m| m.checked_add(i128::from(byte - b'0')))
                .ok_or(NumError::BadDecimal)?;
        }
        let places = i16::try_from(fraction.len()).map_err(|_| NumError::BadDecimal)?;
        let exponent = exponent.checked_sub(places).ok_or(NumError::BadDecimal)?;
        Ok(Self::new(
            if negative { -mantissa } else { mantissa },
            exponent,
        ))
    }
}

impl Serialize for ExactDecimal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ExactDecimal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }
}

/// Money in integer micro-US-dollars. Floats never touch the budget.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct MicroUsd(pub u64);

impl MicroUsd {
    #[must_use]
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        match self.0.checked_add(other.0) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }

    #[must_use]
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn rejects_non_finite() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(FiniteF64::new(bad).is_err());
            assert!(UnitF64::new(bad).is_err());
            assert!(PValue::new(bad).is_err());
            assert!(PValue::from_log10(bad).is_err());
        }
        assert!(serde_json::from_str::<FiniteF64>("null").is_err());
    }

    #[test]
    fn p_value_keeps_scientific_precision() {
        let small = PValue::new(1e-12).unwrap();
        assert_eq!(
            serde_json::from_str::<PValue>(&serde_json::to_string(&small).unwrap()).unwrap(),
            small
        );
        assert_eq!(small.p(), 1e-12);
        let underflow = PValue::from_log10(-5000.0).unwrap();
        assert!(underflow.p() > 0.0);
        assert_eq!(underflow.log10_p(), -5000.0);
        assert!(PValue::new(0.0).is_err());
        assert!(serde_json::from_str::<PValue>(r#"{"p":0.5,"log10_p":-12.0}"#).is_err());
    }

    #[test]
    fn decimals_are_exact_and_canonical() {
        for (text, canonical) in [
            ("12.50", "12.5"),
            ("-0.0123", "-0.0123"),
            ("375e-9", "0.000000375"),
            ("1000", "1e3"),
            ("0.000", "0"),
            ("-0", "0"),
            ("0.1", "0.1"),
        ] {
            assert_eq!(
                text.parse::<ExactDecimal>().unwrap().to_string(),
                canonical,
                "{text}"
            );
        }
        for bad in [
            "", "-", ".5", "5.", "1,000", "+1", "NaN", "1e", " 1", "1_0", "--1",
        ] {
            assert!(bad.parse::<ExactDecimal>().is_err(), "{bad}");
        }
        assert!("9".repeat(39).parse::<ExactDecimal>().is_err());
    }

    proptest! {
        #[test]
        fn decimals_round_trip(mantissa: i128, exponent in -300i16..300) {
            prop_assume!(mantissa != i128::MIN);
            let x = ExactDecimal::new(mantissa, exponent);
            let back: ExactDecimal = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            prop_assert_eq!(back, x);
        }

        #[test]
        fn finite_round_trips(v in prop::num::f64::NORMAL | prop::num::f64::SUBNORMAL | prop::num::f64::ZERO) {
            let x = FiniteF64::new(v).unwrap();
            let back: FiniteF64 = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            prop_assert_eq!(back.get().to_bits(), v.to_bits());
        }

        #[test]
        fn p_value_round_trips(l in -400.0f64..=0.0) {
            let x = PValue::from_log10(l).unwrap();
            let back: PValue = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            prop_assert_eq!(back, x);
        }
    }
}
```

### 4.3 `id.rs`: content hashes and derived IDs

**`crates/localrsi-types/src/id.rs`**

```rust
//! Deterministic identity. IDs are derived from content, never from a clock or RNG.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::error::IdError;

fn write_hex(bytes: &[u8], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    bytes.iter().try_for_each(|b| write!(f, "{b:02x}"))
}

fn parse_hex<const N: usize>(text: &str) -> Result<[u8; N], IdError> {
    let raw = text.as_bytes();
    if raw.len() != N * 2 {
        return Err(IdError::Length {
            expected: N * 2,
            found: raw.len(),
        });
    }
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(IdError::NotLowerHex),
    };
    let mut out = [0u8; N];
    for (slot, pair) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *slot = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Ok(out)
}

/// blake3-256. Text form: 64 lowercase hex chars. SQL form: 32-byte BLOB/BYTEA.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentHash(pub [u8; 32]);

impl ContentHash {
    /// Hashes `parts` under a domain label. Each part is length-prefixed, so
    /// `["ab", "c"]` and `["a", "bc"]` never collide.
    #[must_use]
    pub fn of_parts(domain: &str, parts: &[&[u8]]) -> Self {
        let mut hasher = blake3::Hasher::new();
        for part in std::iter::once(domain.as_bytes()).chain(parts.iter().copied()) {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        Self(*hasher.finalize().as_bytes())
    }

    /// Hashes the compact JSON encoding of a typed document.
    ///
    /// Field order is struct declaration order. Never pass a type containing
    /// `serde_json::Value` or `HashMap`: their key order is not part of the contract.
    pub fn of_json<T: Serialize>(domain: &str, value: &T) -> Result<Self, serde_json::Error> {
        Ok(Self::of_parts(domain, &[&serde_json::to_vec(value)?]))
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(&self.0, f)
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(&self.0, f)
    }
}

impl FromStr for ContentHash {
    type Err = IdError;
    fn from_str(text: &str) -> Result<Self, IdError> {
        parse_hex(text).map(Self)
    }
}

impl Serialize for ContentHash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ContentHash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }
}

macro_rules! define_id {
    ($($(#[$doc:meta])* $name:ident => $domain:literal;)+) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub [u8; 16]);

        impl $name {
            /// First 16 bytes of a domain-separated blake3 over `parts`.
            #[must_use]
            pub fn derive(parts: &[&[u8]]) -> Self {
                let full = ContentHash::of_parts($domain, parts).0;
                let mut out = [0u8; 16];
                out.copy_from_slice(&full[..16]);
                Self(out)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write_hex(&self.0, f)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write_hex(&self.0, f)
            }
        }

        impl FromStr for $name {
            type Err = IdError;
            fn from_str(text: &str) -> Result<Self, IdError> {
                parse_hex(text).map(Self)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                String::deserialize(deserializer)?.parse().map_err(D::Error::custom)
            }
        }
    )+};
}

define_id! {
    /// `derive([config_hash, seed_le, run_ordinal_le])`
    RunId => "localrsi.run.v1";
    /// `derive([run_id, role_tag, agent_ordinal_le])`
    AgentId => "localrsi.agent.v1";
    /// `derive([run_id, agent_id, step_index_le, step_kind_tag, input_hash])`. This is the idempotency key.
    StepId => "localrsi.step.v1";
    /// `derive([run_id, sealed_hash, of_json(transform), of_json(shape), of_json(test),
    /// of_json(direction)])`, with `sealed_hash` of the measurement on Discovery. That SQL is
    /// already canonical and carries the filter, grouping and window, so equal hypotheses
    /// collapse even when their prose differs (MT-01). For an implicit comparison:
    /// `derive([run_id, sealed_hash, "group", group_ordinal_le])`.
    HypothesisId => "localrsi.hypothesis.v1";
    /// `derive([hypothesis_id, program_body_hash])`
    ProgramId => "localrsi.program.v1";
    /// `derive([program_id, entity_key, as_of_ms_le, horizon_ms_le])`
    PredictionId => "localrsi.prediction.v1";
    /// `derive([run_id, job_kind_tag, plan_hash])`
    TrainingJobId => "localrsi.training_job.v1";
    /// `derive([node_name, ca_certificate_der])`
    NodeId => "localrsi.node.v1";
    /// `derive([node_id, training_job_id, assignment_ordinal_le])`
    BatchId => "localrsi.rollout_batch.v1";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_length_prefixed() {
        assert_ne!(
            ContentHash::of_parts("d", &[b"ab", b"c"]),
            ContentHash::of_parts("d", &[b"a", b"bc"])
        );
        assert_ne!(RunId::derive(&[b"x"]).0, AgentId::derive(&[b"x"]).0);
    }

    #[test]
    fn hex_round_trips_and_rejects_garbage() {
        let id = RunId::derive(&[b"seed"]);
        assert_eq!(id.to_string().parse::<RunId>().unwrap(), id);
        let hash = ContentHash::of_parts("d", &[]);
        assert_eq!(
            serde_json::from_str::<ContentHash>(&serde_json::to_string(&hash).unwrap()).unwrap(),
            hash
        );
        assert!("zz".parse::<RunId>().is_err());
        assert!("A".repeat(32).parse::<RunId>().is_err());
        assert!("é".repeat(16).parse::<RunId>().is_err());
    }
}
```

### 4.4 `time.rs`: injected clock

**`crates/localrsi-types/src/time.rs`**

```rust
//! Injected time. Library code never calls `SystemTime::now()` directly.

use serde::{Deserialize, Serialize};

/// Milliseconds since the Unix epoch, UTC.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct UnixMillis(pub i64);

/// Wall clock used for leases, deadlines and audit columns. Its output is never hashed.
pub trait Clock: Send + Sync {
    fn now(&self) -> UnixMillis;
}
```

### 4.5 `schema.rs`: version constants

**`crates/localrsi-types/src/schema.rs`**

```rust
//! Schema versions of every persisted or transmitted root document.
//!
//! A root document carries `schema_version: u32`; nested types inherit it. Readers accept
//! `1..=CURRENT` (upgrading older versions) and reject anything newer.

use crate::error::SchemaError;

pub const ERROR_REPORT: u32 = 1;
pub const CATALOG: u32 = 1;
pub const ONTOLOGY: u32 = 1;
pub const VAULT_SPLIT: u32 = 1;
pub const INNER_SPLIT: u32 = 1;
pub const VAULT_REWRITE: u32 = 1;
pub const QUERY_RECEIPT: u32 = 1;
pub const REDACTION_REPORT: u32 = 1;
pub const TRANSFORM_SPEC: u32 = 1;
pub const TRANSFORM_RECEIPT: u32 = 1;
pub const FALSIFICATION_REPORT: u32 = 1;
pub const GROUNDING_REPORT: u32 = 1;
pub const REWARD_BREAKDOWN: u32 = 1;
pub const SKEPTIC_REWARD: u32 = 1;
pub const CERTIFICATION_SUMMARY: u32 = 1;
pub const PAIRED_COMPARISON: u32 = 1;
pub const FROZEN_FINALISTS: u32 = 1;
pub const VAULT_CERTIFICATE: u32 = 1;
pub const COMPLETION_REQUEST: u32 = 1;
pub const ADAPTER_REF: u32 = 1;
pub const HARDWARE_PROFILE: u32 = 1;
pub const TIER_PLAN: u32 = 1;
pub const SWARM_CONFIG: u32 = 1;
pub const HYPOTHESIS: u32 = 1;
/// 2: `CellKey::complexity_band`. Version 1 reads as band 0.
pub const ARCHIVE_CELL: u32 = 2;
/// 2: the six control-plane variants of `SwarmEventKind`.
pub const SWARM_EVENT: u32 = 2;
pub const RUN_RECEIPT: u32 = 1;
pub const COMPILED_PROGRAM: u32 = 1;
pub const PREDICTION: u32 = 1;
pub const SPECIALIZE_CONFIG: u32 = 1;
pub const DATASET_AUDIT: u32 = 1;
pub const SPECIALIZE_PLAN: u32 = 1;
pub const TRAIN_REQUEST: u32 = 1;
pub const TRAINING_CHECKPOINT: u32 = 1;
pub const CLUSTER_NODE: u32 = 1;
pub const ROLLOUT_BATCH: u32 = 1;
pub const ADAPTER_BROADCAST: u32 = 1;
pub const SIDECAR_PROTOCOL: u32 = 1;
pub const SWARM_SNAPSHOT: u32 = 1;
pub const CONTROL_COMMAND: u32 = 1;
pub const QUERY_FINGERPRINT: u32 = 1;

pub const fn check(document: &'static str, found: u32, current: u32) -> Result<(), SchemaError> {
    if found >= 1 && found <= current {
        Ok(())
    } else {
        Err(SchemaError {
            document,
            found,
            current,
        })
    }
}
```

### 4.6 `error.rs`: error enums and retry classes

**`crates/localrsi-types/src/error.rs`**

```rust
//! Error taxonomy. One enum per capability, one retry classification for all of them.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    id::{ContentHash, HypothesisId, RunId, StepId},
    inference::EgressClass,
    redact::Redacted,
};

/// Type-erased lower-level cause. Implementations must redact it before wrapping.
pub type Cause = Box<dyn std::error::Error + Send + Sync + 'static>;

/// What the scheduler does with a failure. The only thing callers may branch retries on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorClass {
    /// Retry with backoff, up to the step attempt limit.
    Transient,
    /// Same input will fail again. Record the failure and move on.
    Permanent,
    /// Policy violation. Record it, never retry, never relax the policy.
    Security,
    /// A budget is exhausted. Pause the run.
    Budget,
    /// Cooperative cancellation or deadline expiry.
    Cancelled,
}

/// Serializable form used in receipts, events and wire messages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorReport {
    pub schema_version: u32,
    pub class: ErrorClass,
    /// Stable snake_case identifier of the error variant, e.g. `sql_guard.not_read_only`.
    pub code: String,
    pub message: Redacted<String>,
}

/// A body that a later wave writes. Every capability error carries it, always `Permanent`, so a
/// stub can never pass for a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum LocalRsiError {
    #[error("`{feature}` is not implemented in this build")]
    NotImplemented { feature: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum NumError {
    #[error("number is NaN or infinite")]
    NonFinite,
    #[error("number is outside [0, 1]")]
    OutOfUnitRange,
    #[error("p-value is exactly zero; supply log10(p) instead")]
    ZeroPValue,
    #[error("p and log10_p disagree")]
    InconsistentPValue,
    #[error("not an exact decimal within 38 digits")]
    BadDecimal,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IdError {
    #[error("expected {expected} hex characters, found {found}")]
    Length { expected: usize, found: usize },
    #[error("identifier must be lowercase hexadecimal")]
    NotLowerHex,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{document}: schema_version {found} is not supported (this build reads 1..={current})")]
pub struct SchemaError {
    pub document: &'static str,
    pub found: u32,
    pub current: u32,
}

/// Spec `04` §2.9 rejection codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlRejection {
    ParseError,
    MultiStatement,
    NotAQuery,
    DataModifying,
    TableCommand,
    SelectInto,
    SelectClause,
    QueryClause,
    Lock,
    ByName,
    LimitNotLiteral,
    RecursiveCteNeedsColumns,
    TableSample,
    TableFunction,
    TableClause,
    JoinKind,
    NaturalJoin,
    NestedAlias,
    DerivedNeedsAlias,
    DuplicateAlias,
    TooManyAliasColumns,
    ForbiddenSchema,
    UnknownRelation,
    UnknownColumn,
    WholeRow,
    ForbiddenFunction,
    FunctionSyntax,
    Operator,
    CastType,
    LiteralKind,
    ExprKind,
    IdentQuote,
    IdentLength,
    TooLong,
    Depth,
    RoundTripMismatch,
}

/// The SQL guard refused a query. The database was not contacted.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[error("query rejected: {code:?}{}", .name.as_ref().map(|n| format!(" `{n}`")).unwrap_or_default())]
pub struct SqlGuardError {
    pub code: SqlRejection,
    /// The offending name exactly as the author wrote it. Never a suggestion, so a withheld
    /// column and a missing column give the same error (SQL-35).
    pub name: Option<String>,
}

#[derive(Debug, Error)]
pub enum DataError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Guard(#[from] SqlGuardError),
    #[error("cannot reach data source: {reason}")]
    Connect { reason: Redacted<String> },
    #[error("connection role is not acceptable: {reason}")]
    Role { reason: Redacted<String> },
    /// Database error text can quote a vault value, so only its class is kept (FR-022, SQL-60).
    #[error("query failed: {kind:?}")]
    Execute { kind: QueryFailure },
    #[error("query exceeded its {timeout_ms} ms deadline")]
    Timeout { timeout_ms: u64 },
    #[error("query exceeded its {limit_bytes} byte result limit")]
    ResultTooLarge { limit_bytes: u64 },
    #[error("vault split is unusable: {reason}")]
    Split { reason: String },
    #[error("vault isolation level is below what the run requires")]
    IsolationTooWeak,
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
}

/// Spec `04` §2.8 classes, mapped from SQLSTATE or a DataFusion error variant. Message, detail,
/// hint and context are dropped at the driver boundary and never stored (SQL-60).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryFailure {
    DivisionByZero,
    NumericOverflow,
    InvalidCast,
    TypeMismatch,
    ResourceLimit,
    SourceUnavailable,
    /// The server refused a write, so the AST layer failed. Stop the run.
    WriteAttempt,
    EngineRejected,
}

#[derive(Debug, Error)]
pub enum RedactError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("input is not valid JSON at byte {offset}")]
    InvalidJson { offset: u64 },
    #[error("stream was already finished")]
    Finished,
}

/// Spec `04` §7.4 outcomes.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("transform does not parse: {message}")]
    Syntax { message: Redacted<String> },
    #[error("transform raised {exception}: {message}")]
    Runtime {
        exception: String,
        message: Redacted<String>,
    },
    #[error("transform exceeded its {limit:?} limit")]
    Limit { limit: SandboxLimitKind },
    #[error("transform tried to call the host: {name}")]
    HostCallDenied { name: String },
    #[error("transform output does not match its declared schema: {reason}")]
    OutputMismatch { reason: String },
    #[error("transform gave different output on its second run")]
    NonDeterministic,
    #[error("sandbox worker crashed")]
    WorkerCrashed,
    #[error("transform crashed its worker twice and is blocked for this run")]
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxLimitKind {
    Cpu,
    /// The parent killed the worker at `SandboxLimits::wall_ms`.
    Wall,
    Memory,
    Recursion,
    Source,
    Input,
    Output,
}

#[derive(Debug, Error)]
pub enum VerifyError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Num(#[from] NumError),
    #[error("insufficient data for {test}: need {needed}, have {found}")]
    InsufficientData {
        test: String,
        needed: u64,
        found: u64,
    },
    /// Both groups are constant but differ (spec `05` ST-11).
    #[error("test is undefined: both groups have zero variance")]
    DegenerateVariance,
    /// Rows repeat entities; aggregate per entity first (ST-21).
    #[error("rows are not independent: {rows_per_entity:.2} rows per entity")]
    PseudoReplication { rows_per_entity: f64 },
    /// The claim's declared lineage disagrees with what its SQL measures, or the SQL gives a
    /// column a role that would make the test circular or adaptive (P2-C1, P2-H2, P2-H5).
    #[error("the claim does not match its SQL: {reason}")]
    ClaimRoles { reason: String },
    #[error("evidence `{key}` required by the plan is missing")]
    MissingEvidence { key: String },
    #[error("evidence for {hypothesis} does not match its plan hash")]
    EvidenceMismatch { hypothesis: HypothesisId },
    #[error("attribution is undefined: division by zero for `{driver}`")]
    UndefinedAttribution { driver: String },
    #[error("problem exceeds the size limit: {reason}")]
    TooLarge { reason: String },
    #[error("solver failed: {0}")]
    Solver(#[source] Cause),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
}

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("backend is unreachable: {0}")]
    Connect(#[source] Cause),
    #[error("backend returned HTTP {status}: {message}")]
    Http {
        status: u16,
        message: Redacted<String>,
    },
    #[error("endpoint needs egress class {needed:?}, run allows {allowed:?}")]
    EgressDenied {
        needed: EgressClass,
        allowed: EgressClass,
    },
    #[error("backend is saturated; retry after {retry_after_ms} ms")]
    Saturated { retry_after_ms: u64 },
    #[error("request needs {needed} context tokens, model has {available}")]
    ContextOverflow { needed: u32, available: u32 },
    #[error("backend does not support {capability}")]
    Unsupported { capability: String },
    #[error("malformed backend stream: {reason}")]
    Protocol { reason: String },
    #[error("adapter {adapter} is not loadable: {reason}")]
    Adapter {
        adapter: ContentHash,
        reason: String,
    },
    #[error("deadline expired")]
    Deadline,
}

#[derive(Debug, Error)]
pub enum ProbeError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("required hardware fact `{fact}` is unavailable: {reason}")]
    Unavailable { fact: String, reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetResource {
    Spend,
    Tokens,
    Trajectories,
    WallClock,
    DiskSpace,
}

#[derive(Debug, Error)]
pub enum StoreError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("database error: {0}")]
    Backend(#[source] Cause),
    #[error("database is busy")]
    Busy,
    #[error("run {run} is leased by another process")]
    LeaseHeld { run: RunId },
    #[error("lease on run {run} was lost; this process must stop writing")]
    LeaseLost { run: RunId },
    #[error("illegal run state transition {from} -> {to}")]
    IllegalTransition { from: String, to: String },
    #[error("step {step} was replayed with a different result")]
    ReplayMismatch { step: StepId },
    #[error("budget exhausted: {resource:?}")]
    BudgetExhausted { resource: BudgetResource },
    #[error("{entity} not found")]
    NotFound { entity: String },
    #[error(transparent)]
    Schema(#[from] SchemaError),
    #[error("stored document is corrupt: {0}")]
    Corrupt(#[from] serde_json::Error),
}

#[derive(Debug, Error)]
pub enum SidecarError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("sidecar failed to start: {reason}")]
    Spawn { reason: String },
    #[error("sidecar handshake rejected: {reason}")]
    Handshake { reason: String },
    #[error("sidecar protocol violation: {reason}")]
    Protocol { reason: String },
    #[error("sidecar missed its heartbeat deadline")]
    HeartbeatLost,
    #[error("sidecar exceeded its memory ceiling of {limit_bytes} bytes")]
    MemoryCeiling { limit_bytes: u64 },
    #[error("sidecar exited with status {status:?}")]
    Exited { status: Option<i32> },
    #[error("sidecar restart limit reached")]
    CrashLoop,
    #[error("request deadline expired")]
    Deadline,
    #[error("sidecar reported {}: {}", .0.code, .0.message)]
    Remote(ErrorReport),
}

#[derive(Debug, Error)]
pub enum TrainerError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Sidecar(#[from] SidecarError),
    #[error("training does not fit: needs {needed_bytes} bytes, ceiling is {limit_bytes}")]
    DoesNotFit { needed_bytes: u64, limit_bytes: u64 },
    #[error("training diverged at step {step}")]
    Diverged { step: u64 },
    #[error("checkpoint is unusable: {reason}")]
    Checkpoint { reason: String },
    #[error("trainer does not support {capability}")]
    Unsupported { capability: String },
}

#[derive(Debug, Error)]
pub enum ClusterError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("node is unreachable: {0}")]
    Transport(#[source] Cause),
    #[error("node was refused: {reason}")]
    Refused { reason: String },
    #[error("adapter version {version} is stale; current is {current}")]
    StaleAdapter { version: u64, current: u64 },
    #[error("adapter bytes do not match their hash")]
    AdapterCorrupt,
    #[error("join code is invalid, used or expired")]
    JoinCode,
    #[error("Thunderbolt RDMA is not usable: {reason}")]
    RdmaUnavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProgramError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error("program graph has a cycle through `{node}`")]
    Cycle { node: String },
    #[error("node `{node}` references unknown input `{input}`")]
    UnknownInput { node: String, input: String },
    #[error("program is not certified for this data source")]
    NotCertified,
    #[error("program hash does not match its body")]
    HashMismatch,
    #[error(transparent)]
    Schema(#[from] SchemaError),
}

/// Umbrella error for orchestration crates (`swarm`, `specialize`, `cli`).
#[derive(Debug, Error)]
pub enum SwarmError {
    #[error(transparent)]
    NotImplemented(#[from] LocalRsiError),
    #[error(transparent)]
    Data(#[from] DataError),
    #[error(transparent)]
    Sandbox(#[from] SandboxError),
    #[error(transparent)]
    Verify(#[from] VerifyError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Trainer(#[from] TrainerError),
    #[error(transparent)]
    Cluster(#[from] ClusterError),
    #[error(transparent)]
    Program(#[from] ProgramError),
    #[error("invalid configuration: {reason}")]
    Config { reason: String },
    #[error("run was cancelled")]
    Cancelled,
}

/// Implemented by every error above that can reach the scheduler.
pub trait Classify {
    fn class(&self) -> ErrorClass;
}

impl Classify for SqlGuardError {
    fn class(&self) -> ErrorClass {
        use SqlRejection as R;
        match self.code {
            R::NotAQuery
            | R::DataModifying
            | R::TableCommand
            | R::SelectInto
            | R::Lock
            | R::MultiStatement
            | R::ForbiddenSchema
            | R::ForbiddenFunction
            | R::RoundTripMismatch => ErrorClass::Security,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for DataError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Guard(inner) => inner.class(),
            Self::Connect { .. }
            | Self::Execute {
                kind: QueryFailure::SourceUnavailable,
            } => ErrorClass::Transient,
            Self::Timeout { .. } => ErrorClass::Cancelled,
            Self::IsolationTooWeak
            | Self::Role { .. }
            | Self::Execute {
                kind: QueryFailure::WriteAttempt,
            } => ErrorClass::Security,
            Self::Execute { .. }
            | Self::ResultTooLarge { .. }
            | Self::Split { .. }
            | Self::Arrow(_)
            | Self::NotImplemented(_) => ErrorClass::Permanent,
        }
    }
}

impl Classify for SandboxError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::HostCallDenied { .. } => ErrorClass::Security,
            // The second crash of the same code returns `Blocked`.
            Self::WorkerCrashed => ErrorClass::Transient,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for VerifyError {
    fn class(&self) -> ErrorClass {
        ErrorClass::Permanent
    }
}

impl Classify for InferenceError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Connect(_) | Self::Saturated { .. } | Self::Protocol { .. } => {
                ErrorClass::Transient
            }
            Self::Http { status, .. } if *status == 429 || *status >= 500 => ErrorClass::Transient,
            Self::Deadline => ErrorClass::Cancelled,
            Self::EgressDenied { .. } => ErrorClass::Security,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for StoreError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Busy => ErrorClass::Transient,
            Self::BudgetExhausted { .. } => ErrorClass::Budget,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for SidecarError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::HeartbeatLost | Self::Exited { .. } => ErrorClass::Transient,
            Self::Handshake { .. } => ErrorClass::Security,
            Self::Deadline => ErrorClass::Cancelled,
            Self::Remote(report) => report.class,
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for TrainerError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Sidecar(inner) => inner.class(),
            _ => ErrorClass::Permanent,
        }
    }
}

impl Classify for ClusterError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Transport(_) | Self::StaleAdapter { .. } | Self::AdapterCorrupt => {
                ErrorClass::Transient
            }
            Self::Refused { .. } | Self::JoinCode => ErrorClass::Security,
            Self::RdmaUnavailable { .. } | Self::NotImplemented(_) => ErrorClass::Permanent,
        }
    }
}

impl Classify for SwarmError {
    fn class(&self) -> ErrorClass {
        match self {
            Self::Data(inner) => inner.class(),
            Self::Sandbox(inner) => inner.class(),
            Self::Verify(inner) => inner.class(),
            Self::Inference(inner) => inner.class(),
            Self::Store(inner) => inner.class(),
            Self::Trainer(inner) => inner.class(),
            Self::Cluster(inner) => inner.class(),
            Self::Program(_) | Self::Config { .. } | Self::NotImplemented(_) => {
                ErrorClass::Permanent
            }
            Self::Cancelled => ErrorClass::Cancelled,
        }
    }
}
```

### 4.7 `redact.rs`: redaction and the `Redacted` type

**`crates/localrsi-types/src/redact.rs`**

```rust
//! Linear-time secret and PII redaction, and the type that proves it happened.

use std::{borrow::Cow, fmt};

use serde::{Deserialize, Serialize};

use crate::error::RedactError;

/// Classes in the `[REDACTED:<class>]` marker (spec `04` RED-05).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretClass {
    Pem,
    Auth,
    Cookie,
    Kv,
    Url,
    Jwt,
    Vendor,
    /// Undecided at the hold limit, so redacted.
    Overflow,
}

/// Counts only. Offsets and matched text are never reported.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RedactionReport {
    pub schema_version: u32,
    pub bytes_scanned: u64,
    /// Sorted by class; classes with zero hits are omitted.
    pub hits: Vec<RedactionHit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionHit {
    pub class: SecretClass,
    pub count: u64,
}

impl RedactionReport {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.hits.is_empty()
    }
}

/// Text that has been through a [`Redactor`] (FR-030).
///
/// Every sink (model requests, transcripts, receipts, events, logs, HTTP bodies) takes this
/// type, so passing a raw `String` does not compile. The constructors below are the only way
/// in. `Deserialize` is implemented because every serialized value was already redacted.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Redacted<T>(T);

impl<T> Redacted<T> {
    pub const fn get(&self) -> &T {
        &self.0
    }

    pub fn into_inner(self) -> T {
        self.0
    }
}

impl Redacted<String> {
    #[must_use]
    pub fn text(redactor: &dyn Redactor, raw: &str) -> Self {
        Self(redactor.redact_str(raw).0.into_owned())
    }

    /// Redacts keys' values and strings of a JSON document. The result is valid JSON text.
    pub fn json(redactor: &dyn Redactor, raw: &str) -> Result<Self, RedactError> {
        Ok(Self(redactor.redact_json(raw)?.0))
    }

    /// For compiled-in text such as prompt templates and fixed error messages.
    #[must_use]
    pub fn literal(text: &'static str) -> Self {
        Self(text.to_owned())
    }
}

impl<T: fmt::Display> fmt::Display for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<T: fmt::Debug> fmt::Debug for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Worst case `O(n)` in input length for every method.
pub trait Redactor: Send + Sync {
    /// Borrows when nothing matched, so clean text costs no allocation.
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport);

    /// Token-level rewrite with an explicit stack; 100,000 nesting levels succeed. It never
    /// builds a `serde_json::Value` (RED-41).
    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError>;

    /// Starts a scan over a byte stream whose secrets may straddle chunk boundaries.
    fn stream(&self) -> Box<dyn RedactionStream>;
}

/// Output is independent of chunk boundaries. Holds at most 64 KiB of undecided input
/// (RED-03), allocated only while a match is undecided.
pub trait RedactionStream: Send {
    fn push(&mut self, chunk: &[u8], out: &mut Vec<u8>) -> Result<(), RedactError>;
    fn finish(self: Box<Self>, out: &mut Vec<u8>) -> RedactionReport;
}
```

### 4.8 `data.rs`: catalog, ontology, Vault split, guarded queries, handles

**`crates/localrsi-types/src/data.rs`**

```rust
//! Data plane: catalog, ontology, vault split, guarded queries.

use std::{fmt, sync::Arc};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::DataError,
    id::{ContentHash, HypothesisId},
    num::UnitF64,
    redact::Redacted,
    time::UnixMillis,
    verify::{EvidenceSet, TestSample},
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TableRef {
    /// `None` means the source's default schema. System schemas are never representable
    /// in a catalog, so a guard lookup for them fails.
    pub schema: Option<String>,
    pub name: String,
}

impl fmt::Display for TableRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.schema {
            Some(schema) => write!(f, "{schema}.{}", self.name),
            None => f.write_str(&self.name),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlDialect {
    DataFusion,
    Postgres,
}

/// Which rows a [`DataSource`] can reach. There is deliberately no `SealedVault` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum AccessScope {
    /// All of Discovery. Given to agents in `discover`.
    Discovery,
    /// Discovery minus inner holdout `fold`. Given to agents while training.
    Fit { fold: u8 },
    /// Inner holdout `fold`. Given to the reward process only.
    InnerHoldout { fold: u8 },
    /// Unfiltered live rows for running an already certified program. Never given to an agent.
    Production,
}

/// How vault rows are kept out of reach, strongest first. Printed in every report and
/// recorded in every certificate (spec `04` VLT-34).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultIsolation {
    /// Separate partition directories (file sources, `--snapshot`).
    Physical,
    /// Live Postgres, fenced rewrite, plus a role whose RLS policy hides vault rows. Reserved:
    /// v0.1 has no way to supply that role, so no source reports it.
    DatabaseRole,
    /// Live Postgres, fenced rewrite only.
    Rewriter,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LogicalType {
    Bool,
    Int,
    Float,
    Decimal { precision: u8, scale: i8 },
    Text,
    Bytes,
    Uuid,
    Date,
    Timestamp { utc: bool },
    Json,
    Other { name: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnAccess {
    Clear,
    /// PII or operator-withheld. Never leaves the data plane.
    Withheld,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnSchema {
    pub name: String,
    pub logical_type: LogicalType,
    pub nullable: bool,
    pub access: ColumnAccess,
    /// Discovery-partition statistics. `None` until profiled.
    pub null_fraction: Option<UnitF64>,
    pub distinct_estimate: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableSchema {
    pub table: TableRef,
    pub columns: Vec<ColumnSchema>,
    pub primary_key: Vec<String>,
    /// Discovery-partition row count.
    pub row_estimate: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchemaCatalog {
    pub schema_version: u32,
    /// Operator-chosen name. Never a DSN.
    pub source_name: String,
    pub dialect: SqlDialect,
    /// Sorted by `TableRef`.
    pub tables: Vec<TableSchema>,
    /// Hash of structure plus file hashes (files) or snapshot id (Postgres).
    pub dataset_fingerprint: ContentHash,
}

/// The part of a catalog a model may see. A withheld column is absent, not marked, so it is
/// indistinguishable from a column that does not exist (spec `04` SQL-35). It carries no
/// dataset fingerprint, cutoff, salt or quarantine count (VLT-41, VLT-44).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibleSchema {
    pub dialect: SqlDialect,
    pub tables: Vec<VisibleTable>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibleTable {
    pub table: TableRef,
    pub columns: Vec<VisibleColumn>,
    pub primary_key: Vec<String>,
    pub discovery_rows: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibleColumn {
    pub name: String,
    pub logical_type: LogicalType,
    pub nullable: bool,
    pub null_fraction: Option<UnitF64>,
    pub distinct_estimate: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cardinality {
    OneToOne,
    ManyToOne,
    ManyToMany,
}

/// Why an inferred fact is believed. Declared constraints have confidence `1.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inference {
    pub confidence: UnitF64,
    pub declared: bool,
    /// E.g. `["name_match", "containment=0.998"]`. Statistics only, never data values. For a
    /// relation, `unique_target` says that the target columns were counted in the whole table and
    /// do not repeat. Without it, or a primary key, no falsifier joins on the relation (P5-A).
    pub evidence: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyEntity {
    pub name: String,
    pub table: TableRef,
    pub key: Vec<String>,
    /// Event-time column, if rows of this entity are events.
    pub event_time: Option<String>,
    pub inference: Inference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasureKind {
    /// Summable across every dimension (amounts, counts).
    Additive,
    /// Must be averaged or recomputed, never summed (rates, prices).
    Intensive,
    /// 0/1 outcome.
    Binary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyMeasure {
    pub table: TableRef,
    pub column: String,
    pub kind: MeasureKind,
    pub inference: Inference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyRelation {
    pub from: TableRef,
    pub from_columns: Vec<String>,
    pub to: TableRef,
    pub to_columns: Vec<String>,
    pub cardinality: Cardinality,
    pub inference: Inference,
}

/// Entities, measures and join paths, inferred or supplied by a reviewed ontology file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OntologyGraph {
    pub schema_version: u32,
    pub catalog_fingerprint: ContentHash,
    pub entities: Vec<OntologyEntity>,
    pub relations: Vec<OntologyRelation>,
    pub measures: Vec<OntologyMeasure>,
}

/// Spec `04` §3.2 table classes. A table without one is invisible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "class", rename_all = "snake_case")]
pub enum TableClass {
    Temporal {
        column: String,
    },
    Entity {
        column: String,
    },
    /// Rows follow the partition of the parent row they reference, at most 4 hops.
    Inherits {
        columns: Vec<String>,
        parent: TableRef,
        parent_columns: Vec<String>,
    },
    /// Reference data visible on both sides, confirmed by the ontology.
    Static {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSplit {
    pub table: TableRef,
    #[serde(flatten)]
    pub class: TableClass,
}

/// One policy per run, for all tables (VLT-02).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum SplitRule {
    /// Discovery: `ts < cutoff - embargo_ms`. Vault: `cutoff <= ts <= upper`.
    Temporal {
        cutoff: UnixMillis,
        upper: UnixMillis,
        embargo_ms: u64,
    },
    /// Discovery: `bucket(key) < 60`. Vault: `bucket(key) >= 60`.
    Entity {
        /// First 32 hex digits of
        /// `blake3::derive_key("localrsi vault split v1", seed_le64 || dataset_fingerprint)`.
        salt: String,
    },
}

/// Percentage of rows or buckets in Discovery. Fixed, not configurable (PRD §7).
pub const DISCOVERY_PERCENT: u8 = 60;

/// The sealed split, fixed before the first model call.
///
/// `bucket(e)` is the first 15 hex digits of `SHA-256(utf8(salt ":" canon(e)))`, read as an
/// integer, mod 100. In Rust: `(u64::from_be_bytes(h[0..8]) >> 4) % 100`. `canon` is spec `04`
/// VLT-04. Rows with an unusable key, in the embargo gap or after `upper` are quarantined.
///
/// `split_hash = of_json("localrsi.split.v1", spec)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultSplitSpec {
    pub schema_version: u32,
    pub seed: u64,
    pub rule: SplitRule,
    /// Sorted by `TableRef`, one entry per visible table.
    pub tables: Vec<TableSplit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultSplitReport {
    pub split_hash: ContentHash,
    /// Schema, split policy, salt, and content hash or boundaries (VLT-51).
    pub vault_fingerprint: ContentHash,
    /// Dataset identity that does not change with the seed, the cutoff or any name that the
    /// operator chose: the column names of every table (VLT-51).
    pub lineage: ContentHash,
    pub isolation: VaultIsolation,
    pub discovery_rows: u64,
    pub vault_rows: u64,
    pub quarantined_rows: u64,
}

/// Discovery split again for training, so that the reward has a holdout that is not the vault
/// (spec `05` §9.6). Compiled into a `SealPolicy` next to the [`VaultSplitSpec`].
///
/// `inner_hash = of_json("localrsi.inner_split.v1", split)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InnerSplit {
    pub schema_version: u32,
    pub split_hash: ContentHash,
    /// Four folds. Epoch `k` (from 0) uses fold `k % 4`.
    pub folds: Vec<InnerFold>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum InnerFold {
    /// Holdout: `low <= bucket < high`. Fit: every other Discovery bucket.
    Entity { low: u8, high: u8 },
    /// Forward chaining. Fit: `ts < fit_before`. Holdout: `from <= ts < until`.
    Temporal {
        fit_before: UnixMillis,
        from: UnixMillis,
        until: UnixMillis,
    },
}

/// Which rows the rewriter must confine a query to.
///
/// A dataset has two sides that never change: `Discovery` (60%) and `SealedVault` (40%).
/// Training divides Discovery again, per fold, into `Fit` and `InnerHoldout`, so the model is
/// `Discovery / InnerHoldout / SealedVault`. `discover` uses only the two outer sides.
/// `r_vault` is computed on `InnerHoldout` and never on `SealedVault` (FR-074).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "side", rename_all = "snake_case")]
pub enum Partition {
    Discovery,
    /// Discovery minus inner holdout `fold`. 45% of all rows under an entity split.
    Fit {
        fold: u8,
    },
    /// A quarter of Discovery. 15% of all rows under an entity split.
    InnerHoldout {
        fold: u8,
    },
    /// Read only through `SealedVault` in `localrsi-sql-vault`, once per freeze.
    SealedVault,
    /// No split predicate. Used only for [`AccessScope::Production`].
    Unfiltered,
}

/// Public description of one sealed query. The executable form is `SealedSql` in
/// `localrsi-sql-vault`, which has private fields and a single constructor. Holding this
/// struct grants nothing: no API executes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultRewriteResult {
    pub schema_version: u32,
    pub partition: Partition,
    /// Contains the split predicate. Operator receipts only; never shown to a model (SQL-62).
    pub rewritten_sql: String,
    /// `of_parts("localrsi.sealed_sql.v1", [rewritten_sql])`.
    pub sealed_hash: ContentHash,
    /// `of_parts("localrsi.memo.v1", [rewritten_sql, dataset_fingerprint, partition_tag,
    /// policy_id, allowlist_version_le, max_rows_le])` (VLT-42).
    pub memo_key: ContentHash,
    /// Identifies the compiled split, masks and allowlist.
    pub policy_id: ContentHash,
    pub split_hash: ContentHash,
    /// Base tables read, sorted.
    pub tables: Vec<TableRef>,
    /// Injected or lowered `LIMIT`, excluding the extra truncation-probe row.
    pub row_limit: u32,
}

/// Identity and shape of a query, computed while it is sealed and before it runs.
/// Contains no split predicate, cutoff or salt, so it may be compared and stored freely.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryFingerprint {
    pub schema_version: u32,
    pub sealed_hash: ContentHash,
    pub memo_key: ContentHash,
    /// Sorted.
    pub tables: Vec<TableRef>,
    /// Rendered from the AST before the split predicate is added. Aliases are `t1`, `c1` and so
    /// on, comments are gone. This is the SQL a Skeptic sees.
    pub canonical_sql: Redacted<String>,
    /// Hash of the sorted `(column, operator, type)` triples, without literals.
    pub predicate_shape: u64,
    /// Hash of the sorted grouping columns.
    pub grouping: u64,
    /// SimHash over AST tokens. Literals are rounded to 2 significant digits or their month.
    pub sketch: u64,
    /// `(tables - 1) + predicate atoms + grouping columns + 2 * subqueries`.
    pub complexity: u16,
    /// What each base column does in the query, read from the sealed AST (`05` section 6,
    /// P2-C1). Older documents have none.
    #[serde(default)]
    pub roles: QueryRoles,
    /// The query taken apart, for a claim. Only `DataSource::fingerprint` fills it, and `None`
    /// means that nothing about the measured rows is proven.
    #[serde(default)]
    pub parts: Option<QueryParts>,
}

/// A sealed query in pieces that can be put together again without parsing SQL.
///
/// In each text a base table is called `b0`, `b1`, ...: its position in `tables`. The reader
/// defines those names in a `WITH` clause, over the tables or over repaired copies of them. The
/// text is author SQL without guards, so it is sealed again before it runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryParts {
    /// Sorted, like `QueryFingerprint::tables`.
    pub tables: Vec<TableRef>,
    /// The whole query, with its own output names.
    pub body: Redacted<String>,
    /// The rows that the outputs summarize, once for each table whose rows can be followed there.
    pub measured: Vec<MeasuredRows>,
}

/// One row for each row that a query measures, after its joins, filters and inner aggregation,
/// and before the outermost aggregation (`05` section 2.9, P2-H3).
///
/// The columns of `sql` are the outputs of the query, each with the argument of its aggregate in
/// place of the aggregate (`1` for `count(*)`), then `unit_key_<i>` for each of `columns`. If
/// the measured value is itself a number of rows, these are the rows that were counted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredRows {
    pub table: TableRef,
    /// Columns of `table` that still have one value in each measured row. Without those that an
    /// inner `GROUP BY` lost.
    pub columns: Vec<String>,
    pub sql: Redacted<String>,
}

/// A column of a base table, as the guard resolved it. A name, never a value.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BaseColumn {
    pub table: TableRef,
    pub column: String,
}

/// One output column of the outermost query and every base column its value depends on, through
/// any CTE, derived table or branch of a set operation.
///
/// Everything after `reads` is filled together with `QueryFingerprint::parts`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OutputRole {
    pub name: String,
    /// Sorted, distinct.
    pub reads: Vec<BaseColumn>,
    /// What tells one value of this column from another: `reads`, without the columns that only
    /// link a row to the key of another table. If the branches of a set operation define the
    /// column differently, also what their filters read, except filters that all branches share.
    #[serde(default)]
    pub contrast: Vec<BaseColumn>,
    /// Pairs of columns that a condition behind this column compares and that the catalog has not
    /// as a key, like `touch.order_id = orders.order_id` while order numbers repeat. They link two
    /// tables if the ontology says so. Otherwise both columns belong to `contrast`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<[BaseColumn; 2]>,
    #[serde(default)]
    pub form: OutputForm,
    /// Identity of the aggregated expression in terms of base columns, or of the column itself if
    /// it aggregates nothing. Equal numbers mean the same expression.
    #[serde(default)]
    pub argument: u64,
    /// Identity of the rows that were aggregated. Zero if there is no aggregate.
    #[serde(default)]
    pub population: u64,
    /// The value depends on a number of rows, which no column holds.
    #[serde(default)]
    pub counts_rows: bool,
}

/// How an output column is computed, as far as the AST proves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputForm {
    /// Reads no column and counts no row.
    Constant,
    /// An expression over one row.
    Value,
    /// `count(*)`.
    Rows,
    /// `count(x)`.
    Count,
    /// `sum(x)`, or `coalesce(sum(x), 0)`.
    Sum,
    /// `avg(x)`.
    Mean,
    /// `var_samp(x)`, `variance(x)`, `var_pop(x)`, or the square of a standard deviation.
    Variance,
    /// Anything else, such as an expression over aggregates.
    #[default]
    Other,
}

/// A construct that can choose groups or rows from the data it runs on, so that the same text
/// would pick a different winner on another partition (`05` section 5.2, P2-H2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    /// `LIMIT` or `OFFSET` written by the author, at any depth.
    Limit,
    /// `ORDER BY` inside a CTE or subquery, or over anything but output names at the top.
    OrderBy,
    /// `row_number`, `rank`, `dense_rank`, `ntile`, `percent_rank` or `cume_dist`.
    RankingWindow,
    /// Any function with an `OVER` clause, at any depth. Its value for one row depends on the
    /// other rows of the partition the query runs on, so it can mark a winner without a rank.
    Window,
    /// `SELECT DISTINCT ON`, which keeps one row of each group.
    DistinctOn,
    /// A filter on the groups that the query compares, by `HAVING` or around the aggregation.
    /// Filled together with `QueryFingerprint::parts`.
    Having,
}

/// Column roles of one query, collected while the guard seals it. Every list holds base columns,
/// sorted and distinct, and counts reads at any depth.
///
/// A predicate read excludes `IS NOT NULL` on an unchanged base column, which removes rows
/// without looking at their values. A derived column carries the reads of the expression that
/// defines it, so a group label built in a CTE still reads what it was built from, and a null
/// test of it is a predicate like any other.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QueryRoles {
    /// In output order.
    pub outputs: Vec<OutputRole>,
    /// Read inside the arguments of an aggregate function.
    pub aggregated: Vec<BaseColumn>,
    /// Read by `GROUP BY`, `DISTINCT`, `DISTINCT ON`, a set operation that drops equal rows, or a
    /// window's `PARTITION BY`.
    pub grouping: Vec<BaseColumn>,
    /// Read by `WHERE`, `HAVING`, `ON`, `USING`, `FILTER`, `EXCEPT` or `INTERSECT`.
    pub predicates: Vec<BaseColumn>,
    /// Read by a scalar, `IN`, `EXISTS` or quantified subquery, including whatever decides the
    /// rows of the relations it reads.
    pub subqueries: Vec<BaseColumn>,
    /// Read by `ORDER BY` anywhere, or by a window's `ORDER BY`.
    pub ordering: Vec<BaseColumn>,
    pub selection: Vec<Selection>,
    /// A filter depends on a number of rows, like `HAVING count(*) > 5`. Filled together with
    /// `QueryFingerprint::parts`.
    #[serde(default)]
    pub filters_by_count: bool,
}

/// Untrusted SQL plus its limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlRequest {
    /// Redacted *before* execution, so the text that ran is the text that is recorded.
    pub sql: Redacted<String>,
    pub limits: QueryLimits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryLimits {
    pub max_rows: u32,
    pub max_result_bytes: u64,
    pub timeout_ms: u64,
}

impl Default for QueryLimits {
    /// FR-024 defaults.
    fn default() -> Self {
        Self {
            max_rows: 10_000,
            max_result_bytes: 16 * 1024 * 1024,
            timeout_ms: 30_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheOutcome {
    Miss,
    Memory,
    Durable,
    /// Joined an identical query that was already running.
    Coalesced,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryReceipt {
    pub schema_version: u32,
    pub sealed_hash: ContentHash,
    pub split_hash: ContentHash,
    pub partition: Partition,
    /// Hash of the Arrow IPC stream encoding of the result.
    pub result_hash: ContentHash,
    pub rows: u64,
    pub bytes: u64,
    /// `true` when `row_limit` cut the result.
    pub truncated: bool,
    /// Excluded from receipt hashes. Agents see it rounded up to 0.1, 1, 10 or 30 s (VLT-43).
    pub elapsed_us: u64,
    /// Excluded from receipt hashes.
    pub cache: CacheOutcome,
}

/// In-memory result. Not serializable by design: batches cross processes as Arrow IPC.
/// `Debug` prints the receipt, never the rows (LOG rules in spec `04`).
#[derive(Clone)]
pub struct QueryResult {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    pub receipt: QueryReceipt,
}

impl fmt::Debug for QueryResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueryResult")
            .field("receipt", &self.receipt)
            .finish_non_exhaustive()
    }
}

/// A read-only source with a fixed scope.
///
/// `query` takes agent text and seals it internally. No method accepts pre-approved SQL, so
/// a caller cannot skip the guard.
#[async_trait]
pub trait DataSource: Send + Sync {
    fn scope(&self) -> AccessScope;
    fn isolation(&self) -> VaultIsolation;
    /// Full catalog, including withheld columns. Not reachable from [`DiscoveryHandle`].
    fn catalog(&self) -> &SchemaCatalog;
    fn schema(&self) -> &VisibleSchema;
    fn ontology(&self) -> &OntologyGraph;
    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError>;
    /// Seals without executing. The same text gives the same fingerprint as `query` would use.
    async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError>;
}

/// The only data capability an agent can hold (FR-023).
///
/// It exposes no connection, pool, `SessionContext`, partition path, full catalog or inner
/// `DataSource`.
#[derive(Clone)]
pub struct DiscoveryHandle(Arc<dyn DataSource>);

impl DiscoveryHandle {
    /// Returns `None` unless the scope is `Discovery` or `Fit`.
    #[must_use]
    pub fn new(source: Arc<dyn DataSource>) -> Option<Self> {
        matches!(
            source.scope(),
            AccessScope::Discovery | AccessScope::Fit { .. }
        )
        .then_some(Self(source))
    }

    #[must_use]
    pub fn schema(&self) -> &VisibleSchema {
        self.0.schema()
    }

    #[must_use]
    pub fn ontology(&self) -> &OntologyGraph {
        self.0.ontology()
    }

    pub async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        self.0.query(request).await
    }

    pub async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        self.0.fingerprint(request).await
    }
}

/// Held by the reward process, never by an agent. Results are scored and dropped: they reach
/// no transcript, prompt or event.
pub struct InnerHoldoutHandle(Arc<dyn DataSource>);

impl InnerHoldoutHandle {
    /// Returns `None` unless the scope is `InnerHoldout`.
    #[must_use]
    pub fn new(source: Arc<dyn DataSource>) -> Option<Self> {
        matches!(source.scope(), AccessScope::InnerHoldout { .. }).then_some(Self(source))
    }

    pub async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        self.0.query(request).await
    }
}

/// Labeled vault rows for one frozen comparison (FR-066). In-memory only, like
/// [`VaultEvidence`]. The gate passes `features` to a `Predictor` and keeps the rest.
pub struct LabeledHoldout {
    pub features: Vec<RecordBatch>,
    /// One column, same row order as `features`.
    pub labels: Vec<RecordBatch>,
    /// `FrozenComparison::group_columns` then `subgroup_columns`, same row order.
    pub groups: Vec<RecordBatch>,
}

/// One finalist's vault measurement, handed from the `SealedVault` (defined in
/// `localrsi-sql-vault`) to `Verifier::certify`.
///
/// In-memory only. It has no `Serialize` and an opaque `Debug`, so vault values cannot reach
/// the store, an event, a prompt or a log. Only the resulting certificate is recorded.
#[derive(Clone)]
pub struct VaultEvidence {
    pub hypothesis_id: HypothesisId,
    /// Hash of the claim this evidence was computed for. Fixed before the vault opened.
    pub claim_hash: ContentHash,
    /// `None` when the measurement returned too few rows to form a sample.
    pub sample: Option<TestSample>,
    /// Results of `Finalist::vault_checks`.
    pub checks: EvidenceSet,
    pub receipt: QueryReceipt,
}

impl fmt::Debug for VaultEvidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VaultEvidence")
            .field("hypothesis_id", &self.hypothesis_id)
            .finish_non_exhaustive()
    }
}
```

### 4.9 `sandbox.rs`: transforms

**`crates/localrsi-types/src/sandbox.rs`**

```rust
//! Deterministic feature transforms written by agents, executed by `monty`.
//!
//! `monty` always runs in a supervised child process (`localrsi __sandbox-worker`), for agent
//! code and for certified programs alike. An abort, a stack overflow or memory exhaustion in
//! the interpreter ends the worker and never the host (SBX-01, SBX-02). There is no type or
//! flag for running it in this process.

use arrow_array::RecordBatch;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{data::LogicalType, error::SandboxError, id::ContentHash, redact::Redacted};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxLimits {
    pub cpu_ms: u64,
    /// Parent-side deadline. The parent kills and replaces the worker when it passes (SBX-04).
    pub wall_ms: u64,
    /// Enforced by the worker's allocator; the parent also watches its RSS (SBX-03).
    pub memory_bytes: u64,
    pub recursion_depth: u32,
    pub input_cells: u64,
    pub output_bytes: u64,
}

impl Default for SandboxLimits {
    /// Spec `04` §7.2 defaults.
    fn default() -> Self {
        Self {
            cpu_ms: 2_000,
            wall_ms: 5_000,
            memory_bytes: 128 * 1024 * 1024,
            recursion_depth: 200,
            input_cells: 5_000_000,
            output_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformColumn {
    pub name: String,
    pub logical_type: LogicalType,
    pub nullable: bool,
}

/// A pure function from columns to columns.
///
/// `source` defines `def transform(columns: dict[str, list]) -> dict[str, list]`. Every
/// output list has the input row count. There are no host functions, files or real clock.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformSpec {
    pub schema_version: u32,
    pub source: Redacted<String>,
    /// `of_parts("localrsi.transform.v1", [source, engine_version])`.
    pub code_hash: ContentHash,
    /// Exact engine pin, e.g. `monty=1.5.0`. A mismatch at run time is an error.
    pub engine: String,
    pub inputs: Vec<TransformColumn>,
    pub outputs: Vec<TransformColumn>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformReceipt {
    pub schema_version: u32,
    pub code_hash: ContentHash,
    pub input_hash: ContentHash,
    pub output_hash: ContentHash,
    pub rows: u64,
    /// Excluded from receipt hashes.
    pub cpu_us: u64,
}

#[derive(Debug, Clone)]
pub struct TransformResult {
    pub batch: RecordBatch,
    pub receipt: TransformReceipt,
}

/// Implementations own a pool of worker processes and replace a worker that dies.
#[async_trait]
pub trait SandboxExecutor: Send + Sync {
    /// Parses and compiles without running.
    async fn check(&self, spec: &TransformSpec) -> Result<(), SandboxError>;

    /// Same spec and input always give the same output hash.
    async fn execute(
        &self,
        spec: &TransformSpec,
        limits: &SandboxLimits,
        input: RecordBatch,
    ) -> Result<TransformResult, SandboxError>;
}
```

### 4.10 `verify.rs`: claims, tests, falsifiers, grounding, reward, certification, MILP

**`crates/localrsi-types/src/verify.rs`**

```rust
//! Statistical tests, falsifiers, grounding, reward and vault certification.
//!
//! Formulas, thresholds and reference vectors: spec `05`.

use std::{collections::BTreeMap, fmt};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    data::{OntologyGraph, QueryResult, TableRef, VaultEvidence, VaultIsolation, VisibleSchema},
    error::{SwarmError, VerifyError},
    id::{ContentHash, HypothesisId, RunId},
    num::{ExactDecimal, FiniteF64, PValue, UnitF64},
    redact::Redacted,
    sandbox::TransformSpec,
    time::UnixMillis,
};

// ---------------------------------------------------------------- claims and tests

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum StatTest {
    WelchT,
    TwoProportionZ,
    ChiSquare,
    FisherExact,
    MannWhitneyU,
    Spearman,
    Pearson,
    /// Slope of the first regressor, HC3 errors. The other regressors are controls.
    OlsSlope,
    Permutation {
        resamples: u32,
        seed: u64,
    },
    /// Paired bootstrap of `baseline_loss - model_loss`, for predictive claims (FB-4). Both
    /// losses are computed by the verifier: the claim gives outcomes and predictions only.
    PairedSkill {
        resamples: u32,
        seed: u64,
    },
}

/// The result columns a measurement query must return, by exact name and order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleShape {
    /// `grp TEXT, n BIGINT, mean DOUBLE, variance DOUBLE`; two rows. Welch t.
    GroupedMoments,
    /// `grp TEXT, n BIGINT, successes BIGINT`; two rows. Two-proportion z.
    GroupedCounts,
    /// `row_label TEXT, col_label TEXT, n BIGINT`. Chi-square, Fisher.
    Contingency,
    /// `grp TEXT, value DOUBLE`; two groups. Mann-Whitney U, permutation, Welch t.
    GroupedValues,
    /// `x DOUBLE, y DOUBLE`. Spearman, Pearson.
    Pairs,
    /// `y DOUBLE, x1 DOUBLE, ..., xk DOUBLE`, `1 <= k <= 32`. OLS slope of `x1`.
    Design,
    /// `block TEXT, outcome DOUBLE, prediction DOUBLE`. Paired skill. A block is a period of the
    /// event time, and its label is the date, timestamp or month of that period, or its number.
    /// The verifier orders the blocks by what the labels say, checks them against the event time,
    /// and scores the prediction against the best naive forecast from earlier blocks only
    /// (`05` section 6.4, P2-H4).
    PairedLosses,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Less,
    Greater,
    TwoSided,
}

/// Unbiased moments of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    pub n: u64,
    pub mean: FiniteF64,
    pub variance: FiniteF64,
}

/// Test input. In-memory only: it may hold vault values, so it implements neither
/// `Serialize` nor a value-printing `Debug`.
///
/// Group `a` is the smaller `grp` in byte order; effects are `a` minus `b`.
#[derive(Clone, PartialEq)]
pub enum TestSample {
    Moments {
        a: Moments,
        b: Moments,
    },
    /// `(n, successes)` per group.
    Counts {
        a: (u64, u64),
        b: (u64, u64),
    },
    /// Row-major.
    Contingency {
        rows: u32,
        cols: u32,
        counts: Vec<u64>,
    },
    Values {
        a: Vec<FiniteF64>,
        b: Vec<FiniteF64>,
    },
    Pairs {
        x: Vec<FiniteF64>,
        y: Vec<FiniteF64>,
    },
    Design {
        y: Vec<FiniteF64>,
        regressors: Vec<Vec<FiniteF64>>,
    },
    /// `block[i]` is the label of row `i` as the query returned it. Rows without a label are left
    /// out. Whoever builds the sample does not order them: the verifier does.
    PairedLosses {
        block: Vec<String>,
        outcome: Vec<FiniteF64>,
        prediction: Vec<FiniteF64>,
    },
}

impl fmt::Debug for TestSample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Moments { .. } => "TestSample::Moments(..)",
            Self::Counts { .. } => "TestSample::Counts(..)",
            Self::Contingency { .. } => "TestSample::Contingency(..)",
            Self::Values { .. } => "TestSample::Values(..)",
            Self::Pairs { .. } => "TestSample::Pairs(..)",
            Self::Design { .. } => "TestSample::Design(..)",
            Self::PairedLosses { .. } => "TestSample::PairedLosses(..)",
        })
    }
}

/// What the claim measures. Runs unchanged on Discovery, the inner holdout and the vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Measurement {
    pub sql: Redacted<String>,
    /// Applied to the query result before it is read as `shape`.
    pub transform: Option<TransformSpec>,
    pub shape: SampleShape,
}

/// Column roles the falsifiers need. Validated against the catalog at registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimLineage {
    pub entity: TableRef,
    pub entity_key: Vec<String>,
    pub measure: String,
    pub features: Vec<String>,
    pub event_time: Option<String>,
    /// Half-open interval the claim talks about.
    pub window: Option<(UnixMillis, UnixMillis)>,
}

/// Smallest effect worth reporting (MT-10). Always a positive magnitude.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "unit", rename_all = "snake_case")]
pub enum MinEffect {
    /// Fraction of the baseline group's value. Default 0.01.
    Relative { value: FiniteF64 },
    /// Standard deviations. Default 0.1 where a relative change has no meaning.
    Standardized { value: FiniteF64 },
    /// In the unit of the test's effect.
    Absolute { value: FiniteF64 },
}

/// A complete, testable statement, fixed at registration.
///
/// `claim_hash = of_json("localrsi.claim.v1", claim)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    pub statement: Redacted<String>,
    pub lineage: ClaimLineage,
    pub measurement: Measurement,
    pub test: StatTest,
    pub direction: Direction,
    pub min_effect: MinEffect,
}

/// Proof that a hypothesis was counted toward M before it was tested (FR-044, MT-03).
/// Obtained from `RunStore::register_hypothesis`. It carries no position: the order of
/// registration depends on timing and must not enter a hash (NFR-029).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registration {
    pub hypothesis_id: HypothesisId,
    pub claim_hash: ContentHash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectKind {
    MeanDifference,
    RiskDifference,
    CramersV,
    OddsRatio,
    RankBiserial,
    SpearmanRho,
    PearsonR,
    Slope,
    /// `1 - model loss / baseline loss`.
    Skill,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Effect {
    pub kind: EffectKind,
    pub value: FiniteF64,
    pub ci95_low: FiniteF64,
    pub ci95_high: FiniteF64,
    /// `value / |value of group b|`, when group `b` has a non-zero value.
    pub relative: Option<FiniteF64>,
    /// Hedges g for mean differences.
    pub standardized: Option<FiniteF64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestWarning {
    /// More than 20% of rows were dropped as null (NUM-07).
    ManyNulls,
    PerfectCorrelation,
    /// HC3 is undefined at leverage 1, so classical errors were used.
    ClassicalErrors,
    /// Expected counts were too small; Fisher or a permutation test ran instead.
    SmallExpectedCounts,
}

/// Every field NUM-08 asks for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestResult {
    /// The test that ran. Differs from the claim's only with `SmallExpectedCounts`.
    pub test: StatTest,
    pub direction: Direction,
    pub n: u64,
    pub nulls_dropped: u64,
    pub statistic: FiniteF64,
    pub df: Option<FiniteF64>,
    pub p: PValue,
    /// `None` when undefined, e.g. an odds ratio with an empty margin.
    pub effect: Option<Effect>,
    pub warnings: Vec<TestWarning>,
    pub input_hash: ContentHash,
}

// ---------------------------------------------------------------- falsification

/// The five batteries of spec `05` §6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FalsifierKind {
    EtlOutage,
    SimpsonParadox,
    Leakage,
    NaiveBaseline,
    Fragility,
}

impl FalsifierKind {
    pub const ALL: [Self; 5] = [
        Self::EtlOutage,
        Self::SimpsonParadox,
        Self::Leakage,
        Self::NaiveBaseline,
        Self::Fragility,
    ];

    /// FB-1 and FB-2 run again on vault rows inside the gate.
    #[must_use]
    pub const fn reruns_on_vault(self) -> bool {
        matches!(self, Self::EtlOutage | Self::SimpsonParadox)
    }
}

/// The single check that rejected a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckId {
    // FB-1
    RowCountCliff,
    MissingPartition,
    NullSpike,
    DuplicateSurge,
    // FB-2
    SignReversal,
    Confounded,
    // FB-3
    AvailabilityTime,
    WindowOverlap,
    SingleFeaturePower,
    Determinism,
    Missingness,
    Identity,
    EntityOverlap,
    Tautology,
    // FB-4
    BelowBaseline,
    TrivialTask,
    // FB-5
    OutlierDriven,
    Underpowered,
    WindowSensitive,
}

/// What a Skeptic may propose. The battery decides; prose has no effect.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckSpec {
    pub falsifier: FalsifierKind,
    /// At most two columns, for `SimpsonParadox`.
    #[serde(default)]
    pub strata: Vec<String>,
    /// For `EtlOutage` and `Fragility`.
    #[serde(default)]
    pub window: Option<(UnixMillis, UnixMillis)>,
}

/// A query the verifier wants run. The verifier itself holds no data handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceQuery {
    pub key: String,
    pub falsifier: FalsifierKind,
    pub sql: Redacted<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidencePlan {
    pub claim_hash: ContentHash,
    /// Sorted by `key`.
    pub queries: Vec<EvidenceQuery>,
}

/// Results keyed by [`EvidenceQuery::key`].
pub type EvidenceSet = BTreeMap<String, QueryResult>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    /// Final.
    Reject {
        check: CheckId,
    },
    /// The data cannot answer. Blocks certification and is listed separately.
    Unresolved {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FalsifierResult {
    pub falsifier: FalsifierKind,
    /// `false` when the battery has no meaning for the claim, e.g. FB-4 for a claim that
    /// predicts nothing. The verdict is then `Pass`, and the report says the check did not run.
    pub applicable: bool,
    #[serde(flatten)]
    pub verdict: Verdict,
    /// Named statistics behind the verdict, e.g. `row_count_ratio`.
    pub metrics: BTreeMap<String, FiniteF64>,
    /// Built from a fixed template, never by a model.
    pub explanation: Redacted<String>,
    pub query_receipts: Vec<ContentHash>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FalsificationReport {
    pub schema_version: u32,
    pub hypothesis_id: HypothesisId,
    pub claim_hash: ContentHash,
    /// Exactly one entry per [`FalsifierKind`], in enum order.
    pub results: Vec<FalsifierResult>,
    /// Every verdict is `Pass`.
    pub survived: bool,
}

// ---------------------------------------------------------------- grounding

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NumberUnit {
    Plain,
    Percent,
    PercentPoint,
    /// ISO 4217.
    Currency {
        code: String,
    },
    PValue,
    /// Epoch milliseconds.
    Date,
}

/// A number that a report may cite, with the receipt that produced it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedValue {
    /// Receipt field, e.g. `n_regions`. Small integers must share a token with it (GR-05).
    pub label: String,
    pub value: FiniteF64,
    pub unit: NumberUnit,
    /// `None` for run-level values. A number matches only its own finding's values (GR-04).
    pub finding: Option<HypothesisId>,
    pub receipt: ContentHash,
    /// The other half of a `(numerator, denominator)` pair, by label (GR-11).
    pub denominator: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericCitation {
    /// Text as written, e.g. `$4.75M`, `3.75e-7`, `9/25`.
    pub raw: String,
    pub byte_offset: u64,
    /// `None` when the form is ambiguous, which counts as ungrounded.
    pub parsed: Option<ExactDecimal>,
    pub unit: NumberUnit,
    /// Matching receipts at the printed precision, two for a derived number (GR-07).
    /// Empty is ungrounded.
    pub receipts: Vec<ContentHash>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundingReport {
    pub schema_version: u32,
    pub text_hash: ContentHash,
    pub citations: Vec<NumericCitation>,
    pub grounded: u64,
    pub total: u64,
}

impl GroundingReport {
    /// Every number has a receipt, and there is at least one. A text in which no number was found
    /// proves nothing (P2-M6).
    #[must_use]
    pub const fn is_fully_grounded(&self) -> bool {
        self.total > 0 && self.grounded == self.total
    }
}

// ---------------------------------------------------------------- reward

/// Where the training `r_vault` term came from. The Sealed Vault is not expressible (FR-074).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum HoldoutSource {
    /// `Partition::InnerHoldout { fold }` of the split `split_hash`.
    InnerHoldout { split_hash: ContentHash, fold: u8 },
    /// A generated database with planted truth.
    Synthetic { database_hash: ContentHash },
}

/// The claim's frozen test on the inner holdout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HoldoutScore {
    pub source: HoldoutSource,
    pub p: PValue,
    pub direction_matches: bool,
    /// Hypotheses this trajectory registered (`M_tau`).
    pub trajectory_hypotheses: u64,
}

/// How a trajectory ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum TrajectoryDecision {
    Abstained,
    /// The claimed hypothesis was already in the archive (RW-02).
    Repeated,
    Claimed {
        numbers_total: u32,
        numbers_matched: u32,
        /// One per [`FalsifierKind`], in enum order, including any Skeptic proposal.
        verdicts: Vec<Verdict>,
        holdout: HoldoutScore,
    },
}

/// Verifier-observed facts about one finished trajectory. No text is interpreted (RW-08).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryOutcome {
    pub transcript_hash: ContentHash,
    /// Excludes memo hits and duplicates.
    pub distinct_queries: u32,
    /// Rejected by the guard or failed in the database, among `distinct_queries`.
    pub failed_queries: u32,
    pub actions: u32,
    pub valid_actions: u32,
    pub budget_exhausted: bool,
    /// Exactly the events spec `05` §9.1 lists. Narrower than `ErrorClass::Security`.
    pub security_event: bool,
    pub decision: TrajectoryDecision,
}

/// Reward constants. Recorded with every reward and every training job.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RewardPolicy {
    /// Share of `R` earned by clean SQL and valid actions. 0.2.
    pub process_share: UnitF64,
    /// Outcome of abstaining. 0.10.
    pub abstain: FiniteF64,
    /// Subtracted for a claim with `q = 0`. 0.10.
    pub false_claim: FiniteF64,
    /// `R = -security` after a security event. 0.2.
    pub security: FiniteF64,
}

/// `R = process_share * (r_sql + r_tool) / 2 + (1 - process_share) * outcome`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardBreakdown {
    pub schema_version: u32,
    pub transcript_hash: ContentHash,
    pub r_sql: UnitF64,
    pub r_tool: UnitF64,
    /// The next three are 0 when nothing was claimed.
    pub r_grounding: UnitF64,
    pub r_skeptic: UnitF64,
    pub r_vault: UnitF64,
    /// `r_grounding * r_skeptic * r_vault`.
    pub q: UnitF64,
    pub outcome: FiniteF64,
    pub security_event: bool,
    pub holdout: Option<HoldoutSource>,
    pub policy: RewardPolicy,
    /// In `[-0.2, 1]` with the default policy.
    pub total: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "move", rename_all = "snake_case")]
pub enum SkepticMove {
    Accept,
    Refute {
        check: CheckSpec,
        /// The battery rejected the claim on this check.
        confirmed: bool,
    },
}

/// One labelled Skeptic decision. Unlabelled claims are excluded before this point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkepticOutcome {
    pub transcript_hash: ContentHash,
    pub claim_is_false: bool,
    /// Running share of claims labelled false. Clamped to `[0.1, 0.9]` by the verifier.
    pub false_share: UnitF64,
    pub action: SkepticMove,
}

/// Class-balanced, so accepting or refuting everything has expected value 0 (FR-073).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkepticReward {
    pub schema_version: u32,
    pub outcome: SkepticOutcome,
    pub total: FiniteF64,
}

// ---------------------------------------------------------------- certification

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Correction {
    /// Default. `--fdr-method bh`.
    BenjaminiHochberg,
    /// `--fdr-method by`.
    BenjaminiYekutieli,
    /// `--fwer`.
    Holm,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finalist {
    /// `F-0001` and up: position in [`FrozenFinalists::finalists`].
    pub finding: String,
    pub registration: Registration,
    pub claim: Claim,
    pub discovery: TestResult,
    pub falsification_hash: ContentHash,
    /// FB-1 and FB-2 queries, frozen with the claim. No query is written after the freeze.
    pub vault_checks: EvidencePlan,
}

/// Stage 1 of the two-stage protocol (spec `05` §5): which candidates may become finalists.
///
/// A function of Discovery results only, so conditional on it the vault p-values of true
/// nulls are still super-uniform. Ties at the cut are broken by `HypothesisId`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryScreen {
    /// `SwarmConfig::max_finalists`. 64.
    pub max_finalists: u32,
    /// `min(0.05, max_finalists / m_run)`. Compared with `Finalist::discovery.p`.
    pub p_threshold: UnitF64,
}

/// The commitment made before the vault opens (FR-047).
///
/// `freeze_hash = of_json("localrsi.freeze.v1", frozen)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenFinalists {
    pub schema_version: u32,
    pub run_id: RunId,
    pub split_hash: ContentHash,
    pub vault_fingerprint: ContentHash,
    pub correction: Correction,
    /// Total error budget of this vault over all its uses.
    pub alpha: UnitF64,
    /// This run's distinct registered hypotheses, including failures and implicit ones.
    pub m_run: u64,
    pub screen: DiscoveryScreen,
    /// Sorted by `HypothesisId`. At most `screen.max_finalists`.
    pub finalists: Vec<Finalist>,
}

/// Outcome for one finalist. The first of these that applies is recorded:
/// `InsufficientData`, `Falsified`, `EffectMismatch`, then `NotSignificant` or `Certified`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultVerdict {
    Certified,
    /// A vault falsifier did not pass, so `p` was set to 1 before the correction (MT-09).
    Falsified,
    NotSignificant,
    /// Opposite in sign or below `min_effect`, so `p` was set to 1 before the correction.
    EffectMismatch,
    /// No usable sample, so `p` was set to 1 before the correction.
    InsufficientData,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultCertificate {
    pub schema_version: u32,
    pub run_id: RunId,
    pub hypothesis_id: HypothesisId,
    pub claim_hash: ContentHash,
    /// Hash of the [`FrozenFinalists`] this certificate was issued under.
    pub freeze_hash: ContentHash,
    pub split_hash: ContentHash,
    pub isolation: VaultIsolation,
    pub correction: Correction,
    pub alpha: UnitF64,
    pub m_run: u64,
    /// Hypotheses earlier runs charged against the same or an overlapping vault (FR-048).
    pub m_prior: u64,
    /// `k`, 1-based: which opening of this vault issued the certificate (MT-14).
    pub look: u32,
    /// `alpha / 2^look`. `p_adjusted` is compared with this, not with `alpha`.
    pub alpha_look: UnitF64,
    /// What the correction divided by (MT-13): `min(m_run + m_prior, max_finalists)` at look 1,
    /// `m_run + m_prior` at every later look. Never below the number of finalists.
    pub denominator: u64,
    /// Rank among finalists by the p-value used, 1-based.
    pub rank: u64,
    pub discovery: TestResult,
    /// The raw vault result. `None` only for [`VaultVerdict::InsufficientData`].
    pub vault: Option<TestResult>,
    /// The p-value that entered the correction: `vault.p`, or 1.
    pub p_used: PValue,
    pub p_adjusted: PValue,
    /// Results for falsifiers with [`FalsifierKind::reruns_on_vault`].
    pub vault_checks: Vec<FalsifierResult>,
    pub query_receipt: ContentHash,
    pub verdict: VaultVerdict,
}

/// Run-level figures of spec `05` §5. Stored as a receipt next to the certificates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CertificationSummary {
    pub schema_version: u32,
    pub freeze_hash: ContentHash,
    pub correction: Correction,
    pub alpha: UnitF64,
    pub m_run: u64,
    pub m_prior: u64,
    pub look: u32,
    pub alpha_look: UnitF64,
    pub denominator: u64,
    pub finalists: u64,
    pub certified: u64,
    /// What the count would be with `m_run + m_prior` as the denominator at `alpha_look`.
    /// Printed next to `certified`; certifies nothing.
    pub certified_full_m: u64,
    /// Set when `certified = 0`: the smallest standardized effect the vault had 80% power
    /// to detect at `alpha_look / denominator`.
    pub detectable_effect: Option<FiniteF64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Certification {
    pub summary: CertificationSummary,
    /// One per finalist, in finalist order.
    pub certificates: Vec<VaultCertificate>,
}

#[derive(Debug, Clone, Copy)]
pub struct CertificationInput<'a> {
    pub frozen: &'a FrozenFinalists,
    pub freeze_hash: ContentHash,
    pub isolation: VaultIsolation,
    /// `VaultCharge::m_prior`.
    pub m_prior: u64,
    /// `VaultCharge::uses_prior`. The look is `uses_prior + 1`.
    pub uses_prior: u64,
    /// One entry per finalist, in finalist order.
    pub evidence: &'a [VaultEvidence],
}

/// Deterministic verification. All methods are CPU-bound: call through `spawn_blocking`.
/// None of them can reach data, a model or a vault handle.
pub trait Verifier: Send + Sync {
    /// Refuses a claim whose lineage disagrees with the roles its sealed SQL gives each column,
    /// whose key is not one of the ontology, whose sample is not computed the way its shape says,
    /// or whose SQL is circular or selects on the rows it runs on (P2-C1, P2-H2, P2-H5). `sealed`
    /// is `DataSource::fingerprint` of the claim's own SQL. Called at registration, before any
    /// test, by every caller that registers claims.
    fn check_roles(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
    ) -> Result<(), VerifyError>;

    /// ST-21 (`05` section 2.9): the query whose result [`Verifier::check_independence`] reads.
    /// It counts the rows that the claim's own SQL measures, after its filters, joins and missing
    /// values, and their distinct entities. `None` when `sealed` does not prove which rows those
    /// are, which [`Verifier::check_roles`] refuses.
    fn independence_query(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
    ) -> Result<Option<EvidenceQuery>, VerifyError>;

    /// Refuses rows that repeat their entities, an `n` that is larger than the number of measured
    /// values, and successes that are not 0 or 1. Call it before [`Verifier::test`], on the same
    /// partition, with the result of [`Verifier::independence_query`].
    fn check_independence(&self, counts: &QueryResult) -> Result<(), VerifyError>;

    /// The only way to obtain a p-value.
    fn test(
        &self,
        registration: &Registration,
        claim: &Claim,
        sample: &TestSample,
    ) -> Result<TestResult, VerifyError>;

    /// Queries for all five batteries plus the Skeptics' proposals.
    fn plan_evidence(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
        proposals: &[CheckSpec],
    ) -> Result<EvidencePlan, VerifyError>;

    fn falsify(
        &self,
        registration: &Registration,
        claim: &Claim,
        evidence: &EvidenceSet,
    ) -> Result<FalsificationReport, VerifyError>;

    /// `finding` is the section being checked; `None` for run-level text. `names` are the tables
    /// and columns of the visible schema: only one of those is exempt in a code span (GR-09).
    fn ground(
        &self,
        text: &str,
        finding: Option<HypothesisId>,
        values: &[GroundedValue],
        names: &[String],
    ) -> Result<GroundingReport, VerifyError>;

    fn reward(
        &self,
        outcome: &TrajectoryOutcome,
        policy: &RewardPolicy,
    ) -> Result<RewardBreakdown, VerifyError>;

    fn skeptic_reward(&self, outcome: &SkepticOutcome) -> Result<SkepticReward, VerifyError>;

    /// The test of each finalist on the Vault, in order (ST-18, P2-M4): the frozen one, with enough
    /// resamples for the look that was charged, its denominator, the correction and the number of
    /// tails. `None` if that takes more resamples than the limit: the gate runs nothing for that
    /// finalist, and [`Verifier::certify`] gives it `p = 1` and keeps it in `M`. The gate calls
    /// this after the charge and before the Vault opens.
    fn vault_tests(
        &self,
        frozen: &FrozenFinalists,
        m_prior: u64,
        uses_prior: u64,
    ) -> Result<Vec<Option<StatTest>>, VerifyError>;

    /// Stage 2 of spec `05` §5, in this order: vault falsifiers, sign and minimum effect (each
    /// failure sets `p = 1`), then the correction with the look's denominator and `alpha_look`.
    fn certify(&self, input: &CertificationInput<'_>) -> Result<Certification, VerifyError>;
}

// ---------------------------------------------------------------- numeric analyses

/// One segment of a ratio metric, as sums. Shares and rates are derived exactly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentTotals {
    pub segment: String,
    pub numerator_before: ExactDecimal,
    pub denominator_before: ExactDecimal,
    pub numerator_after: ExactDecimal,
    pub denominator_after: ExactDecimal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentEffect {
    pub segment: String,
    pub mix: FiniteF64,
    pub rate: FiniteF64,
}

/// `after - before = sum(mix) + sum(rate)` to `1e-9` relative error. There is no
/// interaction term: the midpoint form of AT-01 has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixRateAttribution {
    pub before: FiniteF64,
    pub after: FiniteF64,
    pub mix: FiniteF64,
    pub rate: FiniteF64,
    pub segments: Vec<SegmentEffect>,
}

/// Residuals from the Calibration partition. A distinct type so fitting or validation
/// residuals cannot be passed by accident (FR-059, CP-01).
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSet {
    scores: Vec<FiniteF64>,
}

impl CalibrationSet {
    pub const MIN_POINTS: usize = 100;

    /// `scores` are `|y - f(x)| / g(x)` on rows used for nothing else.
    pub fn from_calibration_rows(scores: Vec<FiniteF64>) -> Result<Self, VerifyError> {
        if scores.len() < Self::MIN_POINTS {
            return Err(VerifyError::InsufficientData {
                test: "split_conformal".to_owned(),
                needed: Self::MIN_POINTS as u64,
                found: scores.len() as u64,
            });
        }
        Ok(Self { scores })
    }

    #[must_use]
    pub fn scores(&self) -> &[FiniteF64] {
        &self.scores
    }
}

/// A mixed-integer program in exact decimals (OPT-01).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilpProblem {
    pub sense: Sense,
    pub columns: Vec<MilpColumn>,
    pub rows: Vec<MilpRow>,
    /// Replaces a time limit so that results replay (OPT-04).
    pub node_limit: u64,
    pub seed: u32,
    /// For rows with continuous variables, relative to the row's largest term (OPT-06).
    pub continuous_tolerance: ExactDecimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    Minimize,
    Maximize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilpColumn {
    pub name: String,
    pub objective: ExactDecimal,
    pub lower: ExactDecimal,
    /// `None` is unbounded.
    pub upper: Option<ExactDecimal>,
    pub integer: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilpRow {
    pub name: String,
    /// `(column index, coefficient)`, sorted by index, no duplicates.
    pub terms: Vec<(u32, ExactDecimal)>,
    pub relation: Relation,
    pub bound: ExactDecimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    LessEqual,
    Equal,
    GreaterEqual,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MilpOutcome {
    /// Solver optimality and a clean exact check. Values and objective are recomputed in
    /// exact arithmetic, never read from the solver. Continuous values have 12 decimals.
    Optimal {
        values: Vec<ExactDecimal>,
        objective: ExactDecimal,
        repair_rounds: u32,
    },
    /// Two solves with different settings agree.
    Infeasible,
    /// No solution is returned (OPT-08).
    Unverified { reason: String },
}

/// CPU-bound analyses used by compiled programs and reports. Shapley attribution (AT-02)
/// takes a closure, so it is a plain function in `localrsi-verifier`, not a trait method.
pub trait Analytics: Send + Sync {
    fn mix_rate(&self, segments: &[SegmentTotals]) -> Result<MixRateAttribution, VerifyError>;
    /// `q` such that `f(x) ± q * g(x)` covers `coverage` on exchangeable data.
    fn conformal_quantile(
        &self,
        calibration: &CalibrationSet,
        coverage: UnitF64,
    ) -> Result<FiniteF64, VerifyError>;
    /// Scales rows by powers of two, checks the rounded solution in exact integer arithmetic,
    /// and repairs violations with cuts, at most 50 rounds (OPT-03, OPT-05, OPT-07).
    fn solve_milp(&self, problem: &MilpProblem) -> Result<MilpOutcome, VerifyError>;
}

// ---------------------------------------------------------------- vault gate

/// A frozen candidate/baseline pair for supervised specialization (FR-066, SP-10).
///
/// `freeze_hash = of_json("localrsi.comparison.v1", frozen)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenComparison {
    pub run_id: RunId,
    pub split_hash: ContentHash,
    pub vault_fingerprint: ContentHash,
    pub candidate: ContentHash,
    pub baseline: ContentHash,
    pub table: TableRef,
    pub feature_columns: Vec<String>,
    pub label_column: String,
    /// Bootstrap unit. Empty means single rows.
    pub group_columns: Vec<String>,
    /// Categorical columns to break down (SP-13).
    pub subgroup_columns: Vec<String>,
    pub metric: MetricKind,
    /// 10,000.
    pub bootstrap_resamples: u32,
    pub seed: u64,
}

/// SP-05 metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    PrAuc,
    RocAuc,
    MacroF1,
    Accuracy,
    Mae,
    Mase,
    ExactFieldMatch,
}

/// A paired bootstrap estimate, oriented so that positive favors the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PairedEffect {
    pub value: FiniteF64,
    pub ci_low: FiniteF64,
    pub ci_high: FiniteF64,
    /// `1 - 0.05 / 2^(k-1)` for the `k`-th use of this vault (SP-12). Two-sided, so the
    /// one-sided error is `0.05 / 2^k`, the same spending as `VaultCertificate::alpha_look`.
    pub level: UnitF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubgroupScore {
    pub column: String,
    pub value: Redacted<String>,
    pub rows: u64,
    pub candidate_score: FiniteF64,
    pub baseline_score: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedComparison {
    pub schema_version: u32,
    pub freeze_hash: ContentHash,
    pub isolation: VaultIsolation,
    pub metric: MetricKind,
    pub candidate_score: FiniteF64,
    pub baseline_score: FiniteF64,
    pub improvement: PairedEffect,
    pub rows: u64,
    /// Share of vault rows inside the candidate's 80% interval, if it gives one (CP-03).
    pub coverage_80: Option<UnitF64>,
    /// Descriptive only. Levels with at least 100 rows.
    pub subgroups: Vec<SubgroupScore>,
    /// `improvement.ci_low > 0`. Otherwise the baseline ships (SP-11).
    pub accept_candidate: bool,
}

/// Scores feature rows. The gate strips the label column before calling this.
#[async_trait]
pub trait Predictor: Send + Sync {
    fn artifact(&self) -> ContentHash;
    /// One output row per input row, in order. Columns: [`crate::columns::prediction_schema`].
    async fn predict(&self, features: RecordBatch) -> Result<RecordBatch, SwarmError>;
}

/// The only path to the Sealed Vault. Implemented in `localrsi-swarm`, which owns the
/// `SealedVault` handle and does not depend on any inference crate.
#[async_trait]
pub trait VaultGate: Send + Sync {
    /// Charges M to the vault ledger, then evaluates each finalist once. Repeating the call
    /// with the same freeze hash returns the stored certification. With no finalists it only
    /// charges M: the vault stays closed and no look is used.
    async fn certify(&self, frozen: &FrozenFinalists) -> Result<Certification, SwarmError>;

    /// One paired evaluation per run.
    async fn compare(
        &self,
        frozen: &FrozenComparison,
        candidate: &dyn Predictor,
        baseline: &dyn Predictor,
    ) -> Result<PairedComparison, SwarmError>;
}
```

### 4.11 `inference.rs`: model backends and streams

**`crates/localrsi-types/src/inference.rs`**

```rust
//! One interface over every local and remote OpenAI-compatible backend.

use std::{fmt, pin::Pin, sync::Arc};

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::InferenceError,
    id::{AgentId, ContentHash, StepId},
    num::{FiniteF64, MicroUsd},
    redact::Redacted,
};

/// What may leave the machine. Ordered: each class includes the ones before it (PRD §2.11).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EgressClass {
    #[default]
    None,
    Weights,
    Transcripts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    MlxLm,
    LlamaCpp,
    MuseInference,
    Vllm,
    Ollama,
    /// Sharded cluster endpoint (exo, or `mlx_lm` under JACCL).
    ClusterShard,
    /// Remote API. Needs [`EgressClass::Transcripts`].
    RemoteApi,
    /// In-process `mistral.rs`, feature `embedded-lora`.
    Embedded,
    /// Scripted responses for tests.
    Fake,
    /// Serves a recorded run (FR-096).
    Replay,
}

/// Inputs of the PRD §3.1 slot formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFootprint {
    pub weights_bytes: u64,
    /// fp16 bytes per token in full-attention layers.
    pub kv_full_bytes_per_token: u64,
    /// fp16 bytes per token in sliding-window layers, up to `window_tokens`.
    pub kv_window_bytes_per_token: u64,
    pub window_tokens: u32,
    /// Context-independent state per slot (linear-attention layers).
    pub fixed_bytes_per_slot: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedSupport {
    Unsupported,
    /// Honored, but turns off batching. The router omits the seed (FR-036).
    DisablesBatching,
    Supported,
}

/// Measured by the FR-036 startup test, never assumed from the backend's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub batching: bool,
    pub kv_4bit: bool,
    pub prefix_cache: bool,
    pub lora_hot_swap: bool,
    pub token_logprobs: bool,
    pub constrained_json: bool,
    pub seed: SeedSupport,
}

/// Price per million tokens. Zero for local models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenPrice {
    pub prompt: MicroUsd,
    pub completion: MicroUsd,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    /// Stable catalog name, e.g. `qwen3-8b`.
    pub id: String,
    /// Name the backend expects in requests.
    pub backend_model: String,
    pub backend: BackendKind,
    /// Base URL without credentials. `None` for in-process backends.
    pub endpoint: Option<String>,
    /// Hash of the weight files, when they are local.
    pub weights_hash: Option<ContentHash>,
    pub parameters_millions: u32,
    pub context_tokens: u32,
    pub footprint: MemoryFootprint,
    pub capabilities: BackendCapabilities,
    pub price: TokenPrice,
    /// SPDX identifier.
    pub license: String,
    /// Whether the license lets outputs train another model. Checked before distillation.
    pub outputs_may_train: bool,
}

/// A LoRA adapter on local disk, identified by the hash of its safetensors file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraAdapterRef {
    pub schema_version: u32,
    pub adapter_hash: ContentHash,
    /// Monotonic within a training job; 0 is "base model, no adapter".
    pub version: u64,
    pub base_model: String,
    pub base_weights_hash: ContentHash,
    pub rank: u32,
    pub target_modules: Vec<String>,
    pub size_bytes: u64,
    /// Relative to the project directory.
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: Redacted<String>,
    /// Set on `Tool` messages: the call being answered.
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: FiniteF64,
    pub top_p: FiniteF64,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    /// Dropped by the router unless the backend reports [`SeedSupport::Supported`].
    pub seed: Option<u64>,
}

/// Placement only. Never hashed, and never changes the generated text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementHint {
    /// Turns of one agent prefer one node.
    pub affinity: AgentId,
    /// Cumulative prefix hashes, most shared first.
    pub prefix: [u64; 4],
    pub warm: bool,
}

/// Shared by all copies of one prompt: the request, its clones and the body that a backend sends.
/// What it holds is dropped with the last of them, so its owner learns when the prompt has left the
/// memory (ARC-20). It never leaves the process.
#[derive(Clone, Default)]
pub struct PromptGuard(Option<Arc<dyn Send + Sync>>);

impl PromptGuard {
    #[must_use]
    pub fn new(held: Arc<dyn Send + Sync>) -> Self {
        Self(Some(held))
    }
}

impl fmt::Debug for PromptGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_some() { "held" } else { "none" })
    }
}

/// Two requests that ask for the same are equal, whoever waits for their end.
impl PartialEq for PromptGuard {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub schema_version: u32,
    /// Idempotency key and replay lookup key.
    pub step_id: StepId,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub sampling: SamplingParams,
    /// JSON Schema text for constrained decoding, when the backend supports it.
    pub json_schema: Option<String>,
    /// Ask for the sampled token IDs and their log-probabilities (rollouts only).
    pub token_logprobs: bool,
    pub adapter: Option<LoraAdapterRef>,
    pub deadline_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<PlacementHint>,
    /// The last field, so it is dropped after the messages.
    #[serde(skip)]
    pub guard: PromptGuard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub cached_prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// A stream is zero or more `Text`/`Tokens`/`ToolCall`, then exactly one `Finished`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CompletionChunk {
    Text {
        delta: Redacted<String>,
    },
    /// Present only when `token_logprobs` was requested.
    Tokens {
        trace: TokenTrace,
    },
    /// Emitted once per call, after its arguments are complete.
    ToolCall {
        id: String,
        name: String,
        arguments_json: Redacted<String>,
    },
    Finished {
        reason: FinishReason,
        usage: TokenUsage,
    },
}

/// Parallel token IDs and natural-log probabilities under the sampling policy.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(try_from = "RawTokenTrace")]
pub struct TokenTrace {
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
}

#[derive(Deserialize)]
struct RawTokenTrace {
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
}

impl TryFrom<RawTokenTrace> for TokenTrace {
    type Error = InferenceError;
    fn try_from(raw: RawTokenTrace) -> Result<Self, InferenceError> {
        Self::new(raw.tokens, raw.logprobs)
    }
}

impl TokenTrace {
    /// Requires equal lengths and finite log-probabilities no greater than zero.
    pub fn new(tokens: Vec<u32>, logprobs: Vec<f32>) -> Result<Self, InferenceError> {
        let valid = tokens.len() == logprobs.len()
            && logprobs
                .iter()
                .all(|value| value.is_finite() && *value <= 0.0);
        if valid {
            Ok(Self { tokens, logprobs })
        } else {
            Err(InferenceError::Protocol {
                reason: "invalid token trace".to_owned(),
            })
        }
    }

    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[must_use]
    pub fn logprobs(&self) -> &[f32] {
        &self.logprobs
    }
}

pub type CompletionStream =
    Pin<Box<dyn Stream<Item = Result<CompletionChunk, InferenceError>> + Send + 'static>>;

/// Dropping the returned stream cancels generation and frees the slot.
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    fn descriptor(&self) -> &ModelDescriptor;

    /// Slots currently admitted. Falls after an out-of-memory response (FR-035).
    fn slots(&self) -> u32;

    async fn health(&self) -> Result<(), InferenceError>;

    /// Waits for a slot, then starts generation.
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError>;

    /// Later requests may name this adapter. In-flight requests keep theirs (FR-037).
    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError>;

    /// Frees the adapter once no request uses it.
    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError>;

    /// Restarts a server that this process started. The default is for servers of the user.
    async fn restart(&self) -> Result<(), InferenceError> {
        Err(InferenceError::Unsupported {
            capability: "restart".to_owned(),
        })
    }
}
```

### 4.12 `hardware.rs`: probe and tier plan

**`crates/localrsi-types/src/hardware.rs`**

```rust
//! Hardware facts and the research tier planner.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::ProbeError,
    inference::{BackendKind, ModelDescriptor},
};

/// Tiers 0-3 are algorithms with rising memory cost. Tiers 4-5 are topologies that run
/// Tiers 1-3 on more machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchTier {
    /// Prompt evolution. No weight updates, no Python.
    Tier0Gepa,
    /// SFT on verified trajectories, then optional DPO.
    Tier1Rft,
    /// Online GRPO on the deterministic reward.
    Tier2Grpo,
    /// Investigator vs Skeptic, two adapters on one frozen base.
    Tier3SelfPlay,
    /// Several machines on a LAN or a Thunderbolt 5 mesh.
    Tier4Cluster,
    /// Rented GPUs. Explicit consent and a spend cap required.
    Tier5CloudBurst,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Accelerator {
    AppleGpu {
        chip: String,
        gpu_cores: u32,
    },
    Nvidia {
        name: String,
        count: u32,
        driver: String,
    },
    None,
}

/// A memory ceiling and how it was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCeiling {
    /// `G` in PRD §3.1, per device.
    pub bytes: u64,
    /// `false`: estimated from total RAM because the platform query failed.
    pub measured: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaStatus {
    /// Thunderbolt generation of the fastest port; 0 if none.
    pub thunderbolt_generation: u8,
    pub os_supported: bool,
    /// `None` when `ibv_devices` is absent.
    pub enabled: Option<bool>,
    /// RDMA device names, e.g. `rdma_en2`.
    pub devices: Vec<String>,
    /// Empty when eligible.
    pub blockers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendInstall {
    pub kind: BackendKind,
    pub version: Option<String>,
    /// Set when a server answered on a loopback port.
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub schema_version: u32,
    pub os: String,
    pub os_version: String,
    pub arch: String,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
    pub ram_bytes: u64,
    pub free_disk_bytes: u64,
    pub accelerator: Accelerator,
    pub gpu_ceiling: Option<MemoryCeiling>,
    pub rdma: RdmaStatus,
    pub backends: Vec<BackendInstall>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierAssignment {
    pub tier: ResearchTier,
    /// [`ModelDescriptor::id`].
    pub model: String,
    pub estimated_peak_bytes: u64,
    /// Within 10% of the budget; the preflight decides.
    pub tight: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockedTier {
    pub tier: ResearchTier,
    /// The single constraint that would have to change.
    pub constraint: String,
    pub needed_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierPlan {
    pub schema_version: u32,
    pub swarm_model: Option<String>,
    pub context_tokens: u32,
    pub kv_4bit: bool,
    /// Hard-capped at 128.
    pub slots: u32,
    /// `0.85 G - 1 GiB`.
    pub inference_budget_bytes: u64,
    /// `0.80 G`.
    pub training_budget_bytes: u64,
    /// Largest supported model per tier, ascending by tier.
    pub assignments: Vec<TierAssignment>,
    pub blocked: Vec<BlockedTier>,
}

#[async_trait]
pub trait HardwareProbe: Send + Sync {
    /// Missing hardware is a fact in the profile, not an error.
    async fn profile(&self) -> Result<HardwareProfile, ProbeError>;
}

/// Pure: no I/O, no clock (FR-003).
pub trait TierPlanner: Send + Sync {
    fn plan(&self, profile: &HardwareProfile, catalog: &[ModelDescriptor]) -> TierPlan;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

/// `None` means the platform cannot report the value, and rules based on it are off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HostSample {
    pub rss_bytes: Option<u64>,
    /// Memo cache, query pools, Arrow results and in-process models.
    pub data_plane_bytes: u64,
    pub available_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
    pub free_disk_bytes: Option<u64>,
    pub thermal: Option<ThermalState>,
    pub on_battery: Option<bool>,
    pub battery_percent: Option<u8>,
}

/// Implemented by `localrsi-cli` from `localrsi-probe` and the data plane.
pub trait HostPort: Send + Sync {
    /// Blocking, below 5 ms. Called through `spawn_blocking`.
    fn sample(&self) -> HostSample;
    /// Limits the in-memory memo tier to this share of its budget, 0 to 100, and evicts.
    fn limit_memo(&self, percent: u8);
}
```

### 4.13 `swarm.rs`: run configuration, hypotheses, archive, events, receipt

**`crates/localrsi-types/src/swarm.rs`**

```rust
//! Swarm configuration, hypotheses, archive and events.

use serde::{Deserialize, Serialize};

use crate::{
    control::{BreakerState, CommandAck, CommandActor, ControlCommand},
    data::{QueryLimits, VaultIsolation},
    error::{BudgetResource, ErrorReport},
    hardware::HardwareProfile,
    id::{AgentId, ContentHash, HypothesisId, ProgramId, RunId, StepId},
    inference::{EgressClass, ModelDescriptor, TokenUsage},
    num::{FiniteF64, MicroUsd, UnitF64},
    redact::Redacted,
    sandbox::SandboxLimits,
    specialize::{SpecializeConfig, TrainRequest},
    time::UnixMillis,
    verify::{
        CertificationSummary, CheckId, Claim, Correction, Registration, StatTest, TestResult,
        VaultVerdict,
    },
};

// ---------------------------------------------------------------- configuration

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitPreference {
    Auto,
    Temporal,
    Entity,
}

/// Per-trajectory limits (FR-045).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentLimits {
    pub max_steps: u32,
    pub max_tool_calls: u32,
    pub context_tokens: u32,
    /// A step that dies this many times is quarantined, not retried.
    pub max_step_attempts: u32,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_steps: 24,
            max_tool_calls: 40,
            context_tokens: 32_768,
            max_step_attempts: 3,
        }
    }
}

/// Run-wide ceilings. `None` means unlimited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetSpec {
    pub max_wall_ms: Option<u64>,
    pub max_tokens: Option<u64>,
    /// Must be `Some` whenever a priced backend is configured.
    pub max_spend: Option<MicroUsd>,
    /// Pause below this much free disk.
    pub min_free_disk_bytes: u64,
}

impl Default for BudgetSpec {
    fn default() -> Self {
        Self {
            max_wall_ms: Some(8 * 3_600_000),
            max_tokens: None,
            max_spend: None,
            min_free_disk_bytes: 2_000_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditKind {
    #[default]
    DiscountedUcb,
    Thompson,
    /// Equal shares. Ablation baseline.
    Equal,
}

/// Search policy (spec `08`). Part of the configuration hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlPolicy {
    pub bandit: BanditKind,
    /// `false` runs every agent to `max_steps`.
    pub pruning: bool,
    pub novelty_gate: bool,
    pub blackboard: bool,
    /// `false` starts all Skeptics in `Challenge`.
    pub eager_skeptics: bool,
}

impl Default for ControlPolicy {
    fn default() -> Self {
        Self {
            bandit: BanditKind::DiscountedUcb,
            pruning: true,
            novelty_gate: true,
            blackboard: true,
            eager_skeptics: true,
        }
    }
}

impl ControlPolicy {
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Everything that determines a discovery run's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmConfig {
    pub schema_version: u32,
    pub seed: u64,
    /// 1..=1000.
    pub trajectories: u32,
    pub islands: u32,
    /// Average applied turns per island between two migrations (spec `08`, 4.5).
    pub migration_interval: u32,
    pub skeptics_per_candidate: u32,
    pub archive_max_cells: u32,
    pub split: SplitPreference,
    pub min_isolation: VaultIsolation,
    pub correction: Correction,
    pub alpha: UnitF64,
    /// Finalist cap of the Discovery screen (MT-12). 64. Fixed in the configuration, so it
    /// cannot depend on results.
    pub max_finalists: u32,
    pub agent: AgentLimits,
    pub query: QueryLimits,
    pub sandbox: SandboxLimits,
    pub budget: BudgetSpec,
    pub egress: EgressClass,
    pub model: String,
    pub focus: Option<Redacted<String>>,
    /// Left out of the JSON when default, so it does not change existing configuration hashes.
    #[serde(default, skip_serializing_if = "ControlPolicy::is_default")]
    pub control: ControlPolicy,
}

/// Configuration of any durable run. Hashed into [`RunId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum RunConfig {
    Discover { config: Box<SwarmConfig> },
    Specialize { config: Box<SpecializeConfig> },
    Train { config: Box<TrainRequest> },
}

// ---------------------------------------------------------------- run lifecycle

/// PRD §2.4 phases. A run only moves forward, one phase at a time.
///
/// `specialize` and `train` use the same machine: `Profile` is the audit and baseline,
/// `Scout` is training, `Challenge` is validation. A phase with no work is entered and left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunPhase {
    Connect,
    Seal,
    Profile,
    Scout,
    Challenge,
    Freeze,
    Gate,
    Report,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    /// Resumable: budget, user request or backend outage.
    Paused,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole {
    Scout,
    Skeptic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentPhase {
    Ready,
    AwaitingModel,
    AwaitingTool,
    AwaitingVerifier,
    Finished,
    BudgetExhausted,
    Quarantined,
    Failed,
    Cancelled,
}

impl AgentPhase {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Finished
                | Self::BudgetExhausted
                | Self::Quarantined
                | Self::Failed
                | Self::Cancelled
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    Model,
    Sql,
    Transform,
    Verify,
}

/// Durable state of one trajectory. The conversation itself lives in blobs, not here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSnapshot {
    pub agent_id: AgentId,
    pub role: AgentRole,
    pub island: u32,
    pub phase: AgentPhase,
    pub next_step: u32,
    pub tool_calls: u32,
    pub tokens_used: u64,
    /// Skeptic only.
    pub target: Option<HypothesisId>,
    /// Ordered blob hashes that rebuild the message list.
    pub transcript: Vec<ContentHash>,
}

// ---------------------------------------------------------------- hypotheses and archive

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HypothesisStatus {
    /// A group the author looked at but did not claim (MT-04). Counted, never tested.
    Implicit,
    /// Counted toward M; not yet tested.
    Registered,
    /// Test ran and missed the Discovery threshold.
    Unsupported,
    Candidate,
    Refuted,
    Survived,
    Finalist,
    Certified,
    /// Finalist that did not pass the vault.
    VaultRejected,
    /// Could not be evaluated. Still counts toward M.
    Abandoned,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HypothesisCandidate {
    pub schema_version: u32,
    pub hypothesis_id: HypothesisId,
    /// Display code, e.g. `F-0007`. Assigned at the freeze, see `Finalist::finding`.
    pub finding: Option<String>,
    pub run_id: RunId,
    pub author: AgentId,
    pub island: u32,
    /// Elites this one was derived from.
    pub parents: Vec<HypothesisId>,
    pub registration: Registration,
    pub claim: Claim,
    pub discovery: Option<TestResult>,
    pub status: HypothesisStatus,
}

/// MAP-Elites coordinates (FR-043).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CellKey {
    pub island: u32,
    pub entity: String,
    pub measure_family: String,
    /// Tag of [`StatTest`], e.g. `welch_t`.
    pub method: String,
    /// `floor(5 * |standardized|)` when `Effect::standardized` is set, `floor(20 * |value|)`
    /// for effects bounded by 1, `floor(5 * |ln value|)` for odds ratios; clamped to 0..=9.
    pub effect_band: u8,
    /// 0..=3, from the number of joins, predicates, groupings and subqueries (spec `08`, 4.2).
    #[serde(default)]
    pub complexity_band: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveCell {
    pub schema_version: u32,
    pub run_id: RunId,
    pub key: CellKey,
    pub elite: HypothesisId,
    /// Discovery-only score. Ties go to the smaller `HypothesisId`.
    pub score: FiniteF64,
    pub visits: u64,
}

// ---------------------------------------------------------------- events

/// Why an agent ended before it answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    RungPruned,
    NoveltyStall,
    InvalidActions,
    Security,
    /// Its only parent was refuted.
    Invalidated,
    RunBudget,
    PhaseEnded,
    Operator,
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmEvent {
    pub schema_version: u32,
    pub run_id: RunId,
    /// Gapless from 1 within a run. The order of events from different agents depends on
    /// timing, so replay compares results, not event order.
    pub seq: u64,
    pub at: UnixMillis,
    #[serde(flatten)]
    pub kind: SwarmEventKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SwarmEventKind {
    PhaseEntered {
        phase: RunPhase,
    },
    StatusChanged {
        status: RunStatus,
        budget: Option<BudgetResource>,
    },
    AgentAdvanced {
        agent_id: AgentId,
        role: AgentRole,
        island: u32,
        phase: AgentPhase,
        step: u32,
    },
    StepCompleted {
        step_id: StepId,
        step_kind: StepKind,
        usage: TokenUsage,
        error: Option<ErrorReport>,
    },
    HypothesisRegistered {
        hypothesis_id: HypothesisId,
        m: u64,
    },
    HypothesisStatusChanged {
        hypothesis_id: HypothesisId,
        status: HypothesisStatus,
    },
    CellImproved {
        key: CellKey,
        elite: HypothesisId,
        score: FiniteF64,
    },
    Refuted {
        hypothesis_id: HypothesisId,
        check: CheckId,
    },
    FinalistsFrozen {
        freeze_hash: ContentHash,
        finalists: u64,
        m_run: u64,
    },
    Certified {
        hypothesis_id: HypothesisId,
        verdict: VaultVerdict,
    },
    ProgramCompiled {
        program_id: ProgramId,
        finding: String,
    },
    AgentStopped {
        agent_id: AgentId,
        reason: StopReason,
    },
    EpochClosed {
        epoch: u32,
        turns: u32,
        search_hash: ContentHash,
    },
    /// The elite was refuted. A `CellImproved` follows if another candidate takes the cell.
    CellVacated {
        key: CellKey,
        elite: HypothesisId,
    },
    Migrated {
        from: u32,
        to: u32,
        elites: Vec<HypothesisId>,
    },
    BackendChanged {
        route: u32,
        breaker: BreakerState,
        lanes: u32,
    },
    OperatorCommand {
        command_id: u64,
        actor: CommandActor,
        command: ControlCommand,
        ack: CommandAck,
    },
}

// ---------------------------------------------------------------- receipt

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunReceipt {
    pub schema_version: u32,
    pub run_id: RunId,
    pub config: RunConfig,
    pub config_hash: ContentHash,
    pub code_version: String,
    pub dataset_fingerprint: ContentHash,
    /// Live sources only: the fingerprint after the run. A difference is reported as drift.
    pub dataset_fingerprint_end: Option<ContentHash>,
    pub split_hash: ContentHash,
    /// `None` when the run ended before `Freeze`, or has no finalists (`train`).
    pub freeze_hash: Option<ContentHash>,
    /// `None` for tabular and audit-only runs.
    pub model: Option<ModelDescriptor>,
    pub adapter_hash: Option<ContentHash>,
    pub backend_version: Option<String>,
    pub hardware: HardwareProfile,
    pub m_run: u64,
    /// `None` when the gate did not run.
    pub certification: Option<CertificationSummary>,
    /// `true` when this run created the vault ledger entry.
    pub vault_ledger_new: bool,
    pub certified: Vec<ContentHash>,
    pub rejected: Vec<ContentHash>,
    pub usage_total_tokens: u64,
    pub spend: MicroUsd,
    /// `ContentHash::of_json` over every field above.
    pub receipt_hash: ContentHash,
}

/// Tag used in [`CellKey::method`].
#[must_use]
pub const fn method_tag(test: &StatTest) -> &'static str {
    match test {
        StatTest::WelchT => "welch_t",
        StatTest::TwoProportionZ => "two_proportion_z",
        StatTest::ChiSquare => "chi_square",
        StatTest::FisherExact => "fisher_exact",
        StatTest::MannWhitneyU => "mann_whitney_u",
        StatTest::Spearman => "spearman",
        StatTest::Pearson => "pearson",
        StatTest::OlsSlope => "ols_slope",
        StatTest::Permutation { .. } => "permutation",
        StatTest::PairedSkill { .. } => "paired_skill",
    }
}
```

### 4.14 `program.rs`: Decision Program and predictions

**`crates/localrsi-types/src/program.rs`**

```rust
//! Zero-token Decision Program (`*.localrsi.yaml`) and its prediction ledger.
//!
//! No node type can call a model, so a program that parses is zero-token by construction.

use serde::{Deserialize, Serialize};

use crate::{
    data::{LogicalType, TableRef},
    id::{ContentHash, HypothesisId, PredictionId, ProgramId},
    num::{FiniteF64, UnitF64},
    redact::Redacted,
    sandbox::TransformSpec,
    time::UnixMillis,
    verify::{Direction, SampleShape, StatTest},
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompiledProgram {
    pub schema_version: u32,
    pub program_id: ProgramId,
    pub finding: String,
    pub hypothesis_id: HypothesisId,
    /// Receipt of the run that certified the finding.
    pub source_receipt: ContentHash,
    pub certificate: ContentHash,
    pub body: ProgramBody,
}

/// The hashed part. `program_id = ProgramId::derive([hypothesis_id, of_json(body)])`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramBody {
    pub inputs: Vec<ProgramInput>,
    /// Topologically sorted; ties broken by `id`.
    pub nodes: Vec<ProgramNode>,
    #[serde(default)]
    pub drift: Vec<DriftGuard>,
    pub prediction: Option<PredictionSpec>,
}

/// Population drift check on one numeric column of a node's table (FR-087).
///
/// `psi = sum((new - reference) * ln(new / reference))` over the bins, each share floored at
/// `1e-4`. Above `max_psi` the run is marked `Degraded`; it still executes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriftGuard {
    pub node: String,
    pub column: String,
    /// Upper edges of all bins but the last, ascending. Discovery deciles by default.
    pub edges: Vec<FiniteF64>,
    /// `edges.len() + 1` shares.
    pub reference: Vec<UnitF64>,
    /// 0.2 by default.
    pub max_psi: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramInput {
    pub table: TableRef,
    pub columns: Vec<InputColumn>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputColumn {
    pub name: String,
    pub logical_type: LogicalType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramNode {
    pub id: String,
    #[serde(flatten)]
    pub op: NodeOp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeOp {
    /// Table output. Goes through the SQL guard again on every execution (FR-086).
    Sql { query: Redacted<String> },
    /// Table to table.
    Transform { input: String, spec: TransformSpec },
    /// Table to record `{statistic, p_value, effect, ci_low, ci_high, n}`.
    Stat {
        input: String,
        shape: SampleShape,
        test: StatTest,
        direction: Direction,
    },
    /// Single-row table to record: `intercept + sum(weight * column)`, field `value`.
    Linear {
        input: String,
        intercept: FiniteF64,
        weights: Vec<LinearTerm>,
    },
    /// Record to `{fired: bool}`: true when every comparison holds.
    Rule {
        input: String,
        all: Vec<Comparison>,
        action: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearTerm {
    pub column: String,
    pub weight: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub field: String,
    pub op: CompareOp,
    pub value: FiniteF64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Lt,
    Le,
    Gt,
    Ge,
}

/// What the program predicts and how the outcome is later observed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictionSpec {
    pub target: String,
    /// `Stat` or `Linear` node that supplies the point value.
    pub node: String,
    pub field: String,
    pub horizon_ms: u64,
    /// Returns one row `actual DOUBLE` for `$as_of` and `$resolves_at` (epoch ms), which the
    /// executor substitutes as AST literals.
    pub outcome_query: Redacted<String>,
    /// Split-conformal half-width.
    pub half_width: FiniteF64,
    pub coverage: UnitF64,
    /// `degraded` when coverage over `window` scored predictions is below this.
    pub min_coverage: UnitF64,
    pub window: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramHealth {
    /// Fewer than `window` scored predictions.
    Warming,
    Healthy,
    Degraded,
    /// An input column is missing or changed type (FR-087).
    SchemaDrift,
}

/// One append-only ledger entry, written before its outcome exists.
///
/// `record_hash = of_parts("localrsi.prediction_record.v1", [prev_hash, of_json(draft)])`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionRecord {
    /// Gapless from 1 within a program.
    pub seq: u64,
    pub draft: PredictionDraft,
    /// `record_hash` of `seq - 1`; the program ID padded with zeros for `seq = 1`.
    pub prev_hash: ContentHash,
    pub record_hash: ContentHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionDraft {
    pub schema_version: u32,
    pub prediction_id: PredictionId,
    pub program_id: ProgramId,
    pub as_of: UnixMillis,
    pub resolves_at: UnixMillis,
    pub point: FiniteF64,
    pub lower: FiniteF64,
    pub upper: FiniteF64,
    /// Hash over the query receipts the prediction was computed from.
    pub inputs_hash: ContentHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionOutcome {
    pub prediction_id: PredictionId,
    pub actual: FiniteF64,
    pub covered: bool,
    pub absolute_error: FiniteF64,
    pub scored_at: UnixMillis,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSummary {
    pub program_id: ProgramId,
    pub scored: u64,
    pub pending: u64,
    /// Over the most recent `window` scored predictions.
    pub coverage: Option<UnitF64>,
    pub mean_absolute_error: Option<FiniteF64>,
    pub health: ProgramHealth,
}
```

### 4.15 `specialize.rs`: audit, training requests, trainer

**`crates/localrsi-types/src/specialize.rs`**

```rust
//! Supervised specialization, dataset audit, and trainer contracts.

use std::pin::Pin;

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::TrainerError,
    hardware::ResearchTier,
    id::{ContentHash, TrainingJobId},
    inference::LoraAdapterRef,
    num::{FiniteF64, MicroUsd, UnitF64},
    redact::Redacted,
    swarm::BudgetSpec,
    verify::{MetricKind, RewardPolicy},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Binary,
    Multiclass,
    Regression,
    Forecasting,
    Extraction,
    Generation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecializeRoute {
    Gepa,
    Rft,
    Grpo,
    Tabular,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecializeConfig {
    pub schema_version: u32,
    pub seed: u64,
    /// File path relative to the working directory. Never a credentialed URL.
    pub source: String,
    pub target: String,
    pub group: Vec<String>,
    pub time: Option<String>,
    pub task: Option<TaskKind>,
    /// `None` applies the PRD §2.5 table.
    pub route: Option<SpecializeRoute>,
    /// Below this many labeled training rows, text tasks use GEPA.
    pub min_rft_examples: u32,
    pub audit_only: bool,
    /// Non-commercial weights the user has accepted, by model ID.
    pub accepted_licenses: Vec<String>,
    pub budget: BudgetSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditIssueKind {
    ExactDuplicates,
    NearDuplicates,
    /// Equal features, different labels (SP-02).
    ConflictingLabels,
    GroupOverlap,
    RepeatedEntityWithoutGroup,
    /// The remaining leakage tests of spec `05` §6.3.
    PostOutcomeFeature,
    WindowOverlap,
    IdLikeFeature,
    /// A single feature with AUC of 0.98 or more.
    SingleFeatureLeak,
    DeterministicFeature,
    MissingnessLeak,
    TautologicalFeature,
    ClassImbalance,
    SparseClass,
    MalformedRows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditSeverity {
    Info,
    Warning,
    /// Exit code 4.
    Blocker,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditIssue {
    pub kind: AuditIssueKind,
    pub severity: AuditSeverity,
    pub columns: Vec<String>,
    pub rows_affected: u64,
    pub metric: Option<FiniteF64>,
    pub remedy: Redacted<String>,
}

/// SP-04: Vault 40%; the rest is Fit 60%, Calibration 20%, Validation 20%.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSizes {
    pub fit_rows: u64,
    pub calibration_rows: u64,
    pub validation_rows: u64,
    pub vault_rows: u64,
    /// Must be 0 (FR-063).
    pub groups_shared: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetAuditReport {
    pub schema_version: u32,
    pub dataset_hash: ContentHash,
    pub rows: u64,
    pub task: TaskKind,
    /// Sorted by severity descending, then kind.
    pub issues: Vec<AuditIssue>,
    pub split_hash: ContentHash,
    pub split: SplitSizes,
    pub minority_fraction: Option<UnitF64>,
    pub primary_metric: MetricKind,
}

impl DatasetAuditReport {
    #[must_use]
    pub fn is_blocked(&self) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.severity == AuditSeverity::Blocker)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecializePlan {
    pub schema_version: u32,
    pub audit_hash: ContentHash,
    pub route: SpecializeRoute,
    /// Which PRD §2.5 row matched, or `user_override`.
    pub route_reason: String,
    pub tier: Option<ResearchTier>,
    pub model: Option<String>,
    pub metric: MetricKind,
    pub training: Option<TrainRequest>,
}

// ---------------------------------------------------------------- training

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum TrainMethod {
    /// SFT on trajectories that passed every verifier.
    Rft,
    /// The reference policy is the same base with the parent RFT adapter, frozen. Its
    /// log-probabilities are computed once and cached (spec `05` §10.3).
    Dpo {
        beta: FiniteF64,
    },
    Grpo {
        grpo: GrpoSpec,
    },
    /// Two adapters on one frozen base, updated alternately.
    SelfPlay {
        grpo: GrpoSpec,
        /// Steps before the other adapter trains. 25.
        swap_every_steps: u32,
        /// Half of the opponents come from this many past snapshots. 8.
        opponent_snapshots: u32,
    },
    /// SFT on verified teacher trajectories (cluster Mode C).
    Distill {
        teacher: String,
    },
}

/// Spec `05` §10.4. Rust computes rewards, advantages and the KL controller; the worker
/// computes the loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrpoSpec {
    /// Trajectories per task, `G >= 4`.
    pub group_size: u32,
    /// `epsilon`, 0.2.
    pub clip_ratio: FiniteF64,
    /// 0.01 per token.
    pub kl_target: FiniteF64,
    /// Starting `beta`, 0.02. The controller keeps it in `[1e-4, 1]`.
    pub kl_beta: FiniteF64,
    /// `T_max`, the constant that divides the loss.
    pub token_budget: u32,
    pub temperature: FiniteF64,
    /// Share of tasks with planted truth, at least 0.2.
    pub synthetic_share: UnitF64,
    pub reward: RewardPolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraSpec {
    pub rank: u32,
    pub alpha: FiniteF64,
    pub target_modules: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrainHyper {
    pub learning_rate: FiniteF64,
    pub batch_size: u32,
    pub gradient_accumulation: u32,
    pub max_sequence_tokens: u32,
    pub max_steps: u64,
    pub checkpoint_every_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainRequest {
    pub schema_version: u32,
    pub job_id: TrainingJobId,
    pub method: TrainMethod,
    pub base_model: String,
    pub base_weights_hash: ContentHash,
    pub init_adapter: Option<LoraAdapterRef>,
    pub lora: LoraSpec,
    pub hyper: TrainHyper,
    /// Hash of the Arrow training set. Online methods receive batches instead.
    pub dataset_hash: Option<ContentHash>,
    pub seed: u64,
    /// `0.80 G`. The worker refuses to exceed it.
    pub memory_limit_bytes: u64,
    /// Rented-hardware cap (Tier 5 only).
    pub max_spend: Option<MicroUsd>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub peak_bytes: u64,
    pub limit_bytes: u64,
    pub step_ms: u64,
    /// Longest Metal command buffer seen; must stay under 2000 (FR-075).
    pub max_command_buffer_ms: Option<u64>,
    pub suggested_batch_size: Option<u32>,
}

/// Complete state needed to continue a job. Directory writes are atomic (rename).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingCheckpoint {
    pub schema_version: u32,
    pub job_id: TrainingJobId,
    pub step: u64,
    pub adapter: LoraAdapterRef,
    /// Second adapter for [`TrainMethod::SelfPlay`].
    pub skeptic_adapter: Option<LoraAdapterRef>,
    pub optimizer_hash: ContentHash,
    pub rng_hash: ContentHash,
    pub data_cursor: u64,
    pub metrics: TrainMetrics,
    /// Relative to the run directory.
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TrainMetrics {
    pub loss: Option<FiniteF64>,
    pub reward_mean: Option<FiniteF64>,
    pub reward_std: Option<FiniteF64>,
    /// Mean per model token (TR-33).
    pub kl: Option<FiniteF64>,
    /// `beta` used for this step.
    pub kl_beta: Option<FiniteF64>,
    /// Share of groups whose rewards are all equal (TR-34).
    pub zero_variance_groups: Option<UnitF64>,
    pub invalid_action_rate: Option<UnitF64>,
    pub token_entropy: Option<FiniteF64>,
    /// On synthetic tasks that contain a signal (TR-37).
    pub abstention_rate: Option<UnitF64>,
    pub tokens_per_second: Option<FiniteF64>,
    pub active_memory_bytes: Option<u64>,
    /// Rows the worker left out of the loss because their importance ratio was too far from 1
    /// (TR-41). `None` when the worker did not count them (`11b`, P2-L9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_policy: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TrainEvent {
    Progress {
        step: u64,
        metrics: TrainMetrics,
    },
    Checkpoint {
        checkpoint: Box<TrainingCheckpoint>,
    },
    /// Critical memory pressure or thermal state. Training resumes by itself.
    Throttled {
        reason: String,
    },
    /// Always the last event of a successful job.
    Finished {
        checkpoint: Box<TrainingCheckpoint>,
    },
}

pub type TrainStream =
    Pin<Box<dyn Stream<Item = Result<TrainEvent, TrainerError>> + Send + 'static>>;

/// Implemented by the MLX and CUDA sidecar clients and by a deterministic fake.
/// Dropping a [`TrainStream`] cancels the job after its current step.
#[async_trait]
pub trait TrainerBackend: Send + Sync {
    fn supports(&self, method: &TrainMethod) -> bool;

    /// Runs one full step at the largest batch and sequence length (FR-069).
    async fn preflight(&self, request: &TrainRequest) -> Result<PreflightReport, TrainerError>;

    async fn train(
        &self,
        request: TrainRequest,
        resume: Option<TrainingCheckpoint>,
    ) -> Result<TrainStream, TrainerError>;
}
```

### 4.16 `cluster.rs`: nodes, rollouts, adapters

**`crates/localrsi-types/src/cluster.rs`**

```rust
//! Multi-machine rollout and training.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::ClusterError,
    hardware::HardwareProfile,
    id::{BatchId, ContentHash, NodeId, StepId, TrainingJobId},
    inference::{ChatMessage, FinishReason, LoraAdapterRef, SamplingParams, TokenTrace},
    num::FiniteF64,
    time::UnixMillis,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterMode {
    /// Mode A: off-policy RLVR over an ordinary LAN.
    AsyncLan,
    /// Mode B: data-parallel LoRA training over Thunderbolt 5 RDMA.
    JacclDataParallel,
    /// Mode C: one large model sharded across Macs, used as a teacher or a swarm model.
    ShardedInference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    /// Owns state, data access, SQL execution and training.
    Coordinator,
    /// Generates text. Never receives credentials, partition files or vault values.
    RolloutWorker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeState {
    Syncing,
    Ready,
    Draining,
    Lost,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterNode {
    pub schema_version: u32,
    pub node_id: NodeId,
    pub name: String,
    pub role: NodeRole,
    pub state: NodeState,
    /// `host:port`.
    pub address: String,
    /// `of_parts("localrsi.node_cert.v1", [certificate_der])`.
    pub certificate_fingerprint: ContentHash,
    pub hardware: HardwareProfile,
    pub slots: u32,
    pub adapter_version: u64,
    /// Mean absolute log-probability difference from the trainer over 8 fixed sequences.
    /// Above 0.05 the trainer recomputes this node's log-probabilities (TR-42).
    pub logprob_drift: Option<FiniteF64>,
    /// Measured at pairing and on reconnect.
    pub link_bytes_per_second: u64,
    pub last_heartbeat: UnixMillis,
}

/// The policy that produced a turn. Stored with each model step and copied into each rollout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicyTag {
    pub base_weights_hash: ContentHash,
    /// `None` is the base model.
    pub adapter_hash: Option<ContentHash>,
    /// 0 is the base model. Grows by one per broadcast.
    pub adapter_version: u64,
}

/// One model turn to generate remotely.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutTask {
    pub step_id: StepId,
    pub model: String,
    /// The newest version at dispatch. The worker must hold exactly this one.
    pub adapter_version: u64,
    pub messages: Vec<ChatMessage>,
    pub sampling: SamplingParams,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rollout {
    pub step_id: StepId,
    /// Hash of the rendered prompt token IDs, so a tokenizer mismatch is caught.
    pub prompt_tokens_hash: ContentHash,
    pub completion: TokenTrace,
    pub finish: FinishReason,
}

/// Upstream unit: completed turns from one worker, all under one adapter version.
/// 48 KB on the wire for 7,000 completion tokens (varint IDs plus `f32` log-probabilities).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutBatch {
    pub schema_version: u32,
    pub batch_id: BatchId,
    pub job_id: TrainingJobId,
    pub node_id: NodeId,
    pub adapter_version: u64,
    pub adapter_hash: Option<ContentHash>,
    pub tokenizer_hash: ContentHash,
    pub rollouts: Vec<Rollout>,
    pub generation_ms: u64,
}

/// Downstream announcement. Bytes follow as chunks and are applied only after the hash matches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterBroadcast {
    pub schema_version: u32,
    pub job_id: TrainingJobId,
    /// `adapter.version` is strictly greater than every earlier broadcast in the job.
    pub adapter: LoraAdapterRef,
    pub chunk_bytes: u32,
    pub chunks: u32,
    /// Rollouts below this version are dropped: `version - max_staleness`.
    pub oldest_accepted: u64,
}

/// Token-level generation with adapter distribution.
/// Implemented locally over one `InferenceBackend`, and by the cluster coordinator.
#[async_trait]
pub trait RolloutPool: Send + Sync {
    fn mode(&self) -> Option<ClusterMode>;
    fn nodes(&self) -> Vec<ClusterNode>;

    /// Returns once every task has a rollout. Tasks lost with a node are reassigned.
    async fn generate(&self, tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError>;

    /// Returns when at least one node serves the new version. Others catch up in the background.
    async fn publish(&self, adapter: AdapterBroadcast) -> Result<(), ClusterError>;
}
```

### 4.17 `columns.rs`: Arrow schemas for Python workers

**`crates/localrsi-types/src/columns.rs`**

```rust
//! Arrow schemas of the data frames exchanged with Python workers.
//!
//! These functions are the wire contract. Each worker asserts equality on the first batch and
//! answers `Failed` on a mismatch.

use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};

fn list(item: DataType) -> DataType {
    DataType::List(Arc::new(Field::new("item", item, false)))
}

/// One row per trajectory, for every training method.
///
/// | method | uses |
/// |---|---|
/// | `Rft`, `Distill` | `tokens`, `loss_mask` |
/// | `Dpo` | plus `group_id` (the pair) and `chosen` |
/// | `Grpo`, `SelfPlay` | plus `group_id` (the task), `logprobs`, `reward`, `advantage` |
///
/// `tokens`, `loss_mask` and `logprobs` have equal lengths. `loss_mask` is `true` only for
/// tokens the model produced (TR-03); `logprobs` is `0.0` where the mask is `false`.
#[must_use]
pub fn train_batch_schema() -> Schema {
    Schema::new(vec![
        Field::new("trajectory_id", DataType::FixedSizeBinary(16), false),
        Field::new("group_id", DataType::UInt64, false),
        Field::new("tokens", list(DataType::UInt32), false),
        Field::new("loss_mask", list(DataType::Boolean), false),
        Field::new("adapter_version", DataType::UInt64, false),
        Field::new("chosen", DataType::Boolean, true),
        Field::new("logprobs", list(DataType::Float32), true),
        Field::new("reward", DataType::Float64, true),
        // Already divided by `max(sigma_run, 0.1)` (TR-30).
        Field::new("advantage", DataType::Float64, true),
    ])
}

/// Output of `PredictTabular` and of every [`Predictor`](crate::verify::Predictor).
///
/// Regression and forecasting fill `point` and, once calibrated, `lower` and `upper`.
/// Classification fills `label` and `score`: the probability of `label`, or of the positive
/// class for binary tasks. Extraction fills `label` with canonical JSON.
#[must_use]
pub fn prediction_schema() -> Schema {
    Schema::new(vec![
        Field::new("point", DataType::Float64, true),
        Field::new("lower", DataType::Float64, true),
        Field::new("upper", DataType::Float64, true),
        Field::new("label", DataType::Utf8, true),
        Field::new("score", DataType::Float64, true),
    ])
}
```

### 4.18 `control.rs`: live view and operator commands

**`crates/localrsi-types/src/control.rs`**

```rust
//! Live view of a run and the commands that steer it (spec `08`, sections 7.4 and 10).

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    id::RunId,
    num::MicroUsd,
    swarm::{RunPhase, RunStatus},
    time::UnixMillis,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum ControlCommand {
    Pause,
    Resume,
    /// `factor_milli` in 1_000..=4_000, `epochs` in 1..=64.
    BoostIsland {
        island: u32,
        factor_milli: u32,
        epochs: u32,
    },
    /// `None` lasts until the island is boosted.
    MuteIsland {
        island: u32,
        epochs: Option<u32>,
    },
    SetLlmConcurrency {
        lanes: u32,
    },
    TriggerEarlyFreeze,
    DrainGracefully,
    DumpDiagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandActor {
    Tui,
    Signal,
    Governor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandEnvelope {
    pub schema_version: u32,
    /// Chosen by the sender. A repeated ID returns the first answer, however old it is. With
    /// another command it is refused.
    pub command_id: u64,
    pub actor: CommandActor,
    pub command: ControlCommand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandRefusal {
    WrongPhase,
    UnknownIsland,
    OutOfRange,
    LastIsland,
    Frozen,
    Busy,
    /// The ID was used before, for another command.
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "ack", rename_all = "snake_case")]
pub enum CommandAck {
    Applied { lsn: u64 },
    Scheduled { lsn: u64, epoch: u32 },
    Refused { reason: CommandRefusal },
}

/// Implemented by `localrsi-swarm`, called by `localrsi-tui` and the signal handler.
#[async_trait]
pub trait ControlPort: Send + Sync {
    /// Returns after the command is durable, or at once if it is refused as `Busy`.
    async fn submit(&self, envelope: CommandEnvelope) -> CommandAck;
}

/// All states of an agent. The durable `AgentPhase` is coarser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum AgentActivity {
    #[default]
    Parked,
    Ready,
    Leased,
    Generating,
    AwaitSql,
    AwaitTransform,
    AwaitVerify,
    Backoff,
    AtRung,
    Held,
    Finished,
    Pruned,
    BudgetExhausted,
    Quarantined,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerState {
    #[default]
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLevel {
    #[default]
    Normal,
    Soft,
    Hard,
    Emergency,
}

/// 8 bytes per arena slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AgentCell {
    pub activity: AgentActivity,
    pub skeptic: bool,
    pub island: u8,
    pub rung: u8,
    pub step: u16,
    pub route: u8,
    pub class: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IslandView {
    pub island: u32,
    pub live: u32,
    pub active: u32,
    pub cells: u32,
    /// Thousandths of all compute.
    pub share_milli: u32,
    pub mean_reward_milli: u32,
    pub muted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RouteView {
    pub route: u32,
    pub model: String,
    pub breaker: BreakerState,
    pub lanes: u32,
    pub lanes_busy: u32,
    pub tokens_per_second: u32,
    /// Cached share of prompt tokens over the last 64 turns, in thousandths.
    pub cache_hit_milli: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PoolView {
    pub sql_running: u32,
    pub sql_waiting: u32,
    pub sql_coalesced: u64,
    pub sandbox_running: u32,
    pub verifier_running: u32,
}

/// Newest durable state, for display. Under 40 KB. Contains no vault value and no prompt text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmSnapshot {
    pub schema_version: u32,
    pub run_id: RunId,
    /// Last `run_events.seq` included.
    pub seq: u64,
    pub at: UnixMillis,
    pub phase: RunPhase,
    pub status: RunStatus,
    pub epoch: u32,
    pub m_run: u64,
    pub candidates: u32,
    pub survived: u32,
    pub refuted: u32,
    pub near_rejections: u64,
    pub tokens: u64,
    pub spend: MicroUsd,
    /// 0 to 1_000. Spec `08`, section 4.5.
    pub diversity_milli: u32,
    pub governed_bytes: u64,
    pub memory: MemoryLevel,
    pub islands: Vec<IslandView>,
    pub routes: Vec<RouteView>,
    pub pools: PoolView,
    /// One entry per arena slot in use, in slot order.
    pub agents: Vec<AgentCell>,
}

/// Never blocks the swarm: the implementation clones an `Arc` and holds no lock afterwards.
pub trait SnapshotSource: Send + Sync {
    fn latest(&self) -> Arc<SwarmSnapshot>;
}
```

### 4.19 `sidecar.rs`: frames, messages and worker host

**`crates/localrsi-types/src/sidecar.rs`**

```rust
//! Wire protocol between the Rust core and local worker processes.
//!
//! Every frame is a 32-byte little-endian header followed by `payload_len` bytes:
//!
//! | offset | size | field |
//! |---|---|---|
//! | 0 | 4 | magic `LRSI` |
//! | 4 | 2 | protocol version |
//! | 6 | 1 | frame kind |
//! | 7 | 1 | flags, must be 0 in version 1 |
//! | 8 | 4 | request ID; 0 for connection-level frames |
//! | 12 | 4 | reserved, must be 0 |
//! | 16 | 8 | sequence number, gapless from 0 per direction |
//! | 24 | 8 | payload length |

use std::pin::Pin;

use arrow_array::RecordBatch;
use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::{ErrorReport, SidecarError},
    id::ContentHash,
    num::FiniteF64,
    specialize::{PreflightReport, TaskKind, TrainEvent, TrainRequest, TrainingCheckpoint},
    verify::MetricKind,
};

pub const FRAME_MAGIC: [u8; 4] = *b"LRSI";
pub const FRAME_HEADER_BYTES: usize = 32;
pub const MAX_CONTROL_BYTES: u64 = 1024 * 1024;
pub const MAX_DATA_BYTES: u64 = 8 * 1024 * 1024;
/// Payload totals above this are passed as a file, not over the socket.
pub const FILE_HANDOFF_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FrameKind {
    /// Worker to core, first frame. JSON [`SidecarHello`].
    Hello = 1,
    /// Core to worker. JSON [`SidecarWelcome`].
    Welcome = 2,
    /// Core to worker. JSON [`SidecarRequest`].
    Request = 3,
    /// Either way. One or more whole Arrow IPC stream messages.
    Data = 4,
    /// Either way. JSON [`FileHandoff`]: an Arrow IPC file to memory-map.
    File = 5,
    /// Either way. Empty: no more input for this request.
    EndOfData = 6,
    /// Worker to core. JSON [`SidecarReply`]; `Done` and `Failed` end the request.
    Reply = 7,
    /// Worker to core every second, also while computing. JSON [`SidecarHeartbeat`].
    Heartbeat = 8,
    /// Core to worker. Empty: stop this request at the next safe point.
    Cancel = 9,
    /// Core to worker. Empty: exit 0 within the grace period.
    Shutdown = 10,
}

impl FrameKind {
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            1 => Self::Hello,
            2 => Self::Welcome,
            3 => Self::Request,
            4 => Self::Data,
            5 => Self::File,
            6 => Self::EndOfData,
            7 => Self::Reply,
            8 => Self::Heartbeat,
            9 => Self::Cancel,
            10 => Self::Shutdown,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn max_payload(self) -> u64 {
        match self {
            Self::Data => MAX_DATA_BYTES,
            Self::EndOfData | Self::Cancel | Self::Shutdown => 0,
            _ => MAX_CONTROL_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub request_id: u32,
    pub sequence: u64,
    pub payload_len: u64,
}

impl FrameHeader {
    #[must_use]
    pub fn encode(&self) -> [u8; FRAME_HEADER_BYTES] {
        let mut out = [0u8; FRAME_HEADER_BYTES];
        out[0..4].copy_from_slice(&FRAME_MAGIC);
        out[4..6].copy_from_slice(&(crate::schema::SIDECAR_PROTOCOL as u16).to_le_bytes());
        out[6] = self.kind as u8;
        out[8..12].copy_from_slice(&self.request_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.sequence.to_le_bytes());
        out[24..32].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    /// Validates every field, including the size limit, before any payload is allocated.
    pub fn decode(raw: &[u8; FRAME_HEADER_BYTES]) -> Result<Self, SidecarError> {
        let bad = |reason: &str| SidecarError::Protocol {
            reason: reason.to_owned(),
        };
        let [
            m0,
            m1,
            m2,
            m3,
            v0,
            v1,
            kind,
            flags,
            r0,
            r1,
            r2,
            r3,
            z0,
            z1,
            z2,
            z3,
            rest @ ..,
        ] = *raw;
        let [
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            l0,
            l1,
            l2,
            l3,
            l4,
            l5,
            l6,
            l7,
        ] = rest;
        if [m0, m1, m2, m3] != FRAME_MAGIC {
            return Err(bad("bad magic"));
        }
        if u32::from(u16::from_le_bytes([v0, v1])) != crate::schema::SIDECAR_PROTOCOL {
            return Err(bad("unsupported protocol version"));
        }
        if flags != 0 || [z0, z1, z2, z3] != [0; 4] {
            return Err(bad("reserved bits are set"));
        }
        let kind = FrameKind::from_u8(kind).ok_or_else(|| bad("unknown frame kind"))?;
        let payload_len = u64::from_le_bytes([l0, l1, l2, l3, l4, l5, l6, l7]);
        if payload_len > kind.max_payload() {
            return Err(bad("payload exceeds the limit for its kind"));
        }
        Ok(Self {
            kind,
            request_id: u32::from_le_bytes([r0, r1, r2, r3]),
            sequence: u64::from_le_bytes([s0, s1, s2, s3, s4, s5, s6, s7]),
            payload_len,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarKind {
    RlvrMlx,
    RlvrCuda,
    MlZoo,
    /// `localrsi` re-executed to run `monty`. Uses the same framing over stdin/stdout.
    Sandbox,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarHello {
    pub kind: SidecarKind,
    pub worker_version: String,
    /// The one-time token read from stdin, hex.
    pub token: String,
    pub pid: u32,
    /// Library versions for the receipt, e.g. `mlx=0.31.0`. Sorted.
    pub libraries: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarWelcome {
    pub memory_limit_bytes: u64,
    pub heartbeat_ms: u64,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarHeartbeat {
    pub resident_bytes: u64,
    /// Framework-reported GPU or unified memory in use.
    pub accelerator_bytes: u64,
    pub busy: bool,
}

/// An Arrow IPC file inside the run's private directory. The receiver verifies the hash,
/// maps it read-only and never writes to it. The sender deletes it after `Done`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileHandoff {
    pub path: String,
    pub bytes: u64,
    pub hash: ContentHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SidecarRequest {
    Preflight {
        train: Box<TrainRequest>,
    },
    /// Offline methods send the dataset as input data, in
    /// [`train_batch_schema`](crate::columns::train_batch_schema).
    Train {
        train: Box<TrainRequest>,
        resume: Option<Box<TrainingCheckpoint>>,
    },
    /// Online methods: one scored rollout batch as input data, one optimizer step with the
    /// `beta` the core's KL controller chose. Same schema as `Train`.
    TrainStep {
        step: u64,
        kl_beta: FiniteF64,
    },
    /// Token log-probabilities under the current adapter, for the drift check (TR-42) and
    /// stale batches. Input: `tokens`, `loss_mask`. Output: `logprobs`.
    ScoreTokens {
        adapter_version: u64,
    },
    /// Input data: features plus `label`.
    FitTabular {
        task: TaskKind,
        metric: MetricKind,
        model: TabularModel,
        seed: u64,
    },
    /// Input data: features. Output data:
    /// [`prediction_schema`](crate::columns::prediction_schema).
    PredictTabular {
        artifact: ContentHash,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TabularModel {
    LightGbm,
    TabPfnV2,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SidecarReply {
    Preflight { report: PreflightReport },
    Train { event: Box<TrainEvent> },
    Fitted { artifact: ContentHash, path: String },
    Done,
    Failed { error: ErrorReport },
}

/// One item of a response, in arrival order.
#[derive(Debug, Clone)]
pub enum SidecarItem {
    Reply(SidecarReply),
    Batch(RecordBatch),
}

pub type SidecarStream =
    Pin<Box<dyn Stream<Item = Result<SidecarItem, SidecarError>> + Send + 'static>>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarSpec {
    pub kind: SidecarKind,
    pub memory_limit_bytes: u64,
    pub startup_timeout_ms: u64,
    pub shutdown_grace_ms: u64,
    pub seed: u64,
}

/// Starts workers on first use and supervises them. Implemented in `localrsi-data-fabric`.
#[async_trait]
pub trait SidecarHost: Send + Sync {
    async fn open(&self, spec: SidecarSpec) -> Result<Box<dyn SidecarSession>, SidecarError>;
}

/// One worker process. One request at a time, enforced by `&mut self`.
#[async_trait]
pub trait SidecarSession: Send {
    fn hello(&self) -> &SidecarHello;

    /// `deadline_ms` bounds the gap between replies, not the total duration.
    async fn call(
        &mut self,
        request: SidecarRequest,
        input: Vec<RecordBatch>,
        deadline_ms: u64,
    ) -> Result<SidecarStream, SidecarError>;

    async fn shutdown(self: Box<Self>) -> Result<(), SidecarError>;
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn header_round_trips(kind in 1u8..=10, request_id: u32, sequence: u64, len: u64) {
            let kind = FrameKind::from_u8(kind).unwrap();
            let header = FrameHeader { kind, request_id, sequence, payload_len: len % (kind.max_payload() + 1) };
            prop_assert_eq!(FrameHeader::decode(&header.encode()).unwrap(), header);
        }

        #[test]
        fn arbitrary_bytes_never_panic_or_exceed_limits(raw: [u8; FRAME_HEADER_BYTES]) {
            if let Ok(header) = FrameHeader::decode(&raw) {
                prop_assert!(header.payload_len <= header.kind.max_payload());
                prop_assert_eq!(header.encode(), raw);
            }
        }
    }

    #[test]
    fn oversized_payload_is_rejected() {
        let header = FrameHeader {
            kind: FrameKind::Data,
            request_id: 1,
            sequence: 0,
            payload_len: MAX_DATA_BYTES + 1,
        };
        assert!(FrameHeader::decode(&header.encode()).is_err());
    }
}
```

### 4.20 `store.rs`: durable state

**`crates/localrsi-types/src/store.rs`**

```rust
//! Durable state. Implemented by `localrsi-swarm` for SQLite and Postgres.
//!
//! Every mutating call takes a [`Lease`] and fails with `LeaseLost` once a newer epoch exists.
//!
//! Every call that returns `Ok` survives process death. Calls marked **durable**, and
//! `begin_step` with a non-zero `reserve_spend`, also survive power loss.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    cluster::{ClusterNode, RolloutBatch},
    error::{ErrorReport, LocalRsiError, StoreError},
    id::{BatchId, ContentHash, HypothesisId, NodeId, ProgramId, RunId, StepId, TrainingJobId},
    inference::{LoraAdapterRef, TokenUsage},
    num::{FiniteF64, MicroUsd, PValue},
    program::{
        CalibrationSummary, CompiledProgram, PredictionDraft, PredictionOutcome, PredictionRecord,
        ProgramHealth,
    },
    redact::Redacted,
    specialize::TrainingCheckpoint,
    swarm::{
        AgentSnapshot, ArchiveCell, HypothesisCandidate, HypothesisStatus, RunConfig, RunPhase,
        RunStatus, StepKind, SwarmEvent, SwarmEventKind,
    },
    time::UnixMillis,
    verify::{Certification, Claim, FrozenFinalists, Registration, StatTest, VaultCertificate},
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewRun {
    pub run_id: RunId,
    pub config: RunConfig,
    pub config_hash: ContentHash,
    pub code_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub run: NewRun,
    pub phase: RunPhase,
    pub status: RunStatus,
    pub dataset_fingerprint: Option<ContentHash>,
    pub split_hash: Option<ContentHash>,
    pub freeze_hash: Option<ContentHash>,
    pub m_run: u64,
    pub spend: SpendSummary,
    pub last_seq: u64,
}

/// Exclusive write access to a run. `epoch` is the fencing token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    pub run_id: RunId,
    pub owner: String,
    pub epoch: u64,
    pub expires_at: UnixMillis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SpendSummary {
    pub settled: MicroUsd,
    /// Held by steps that have started and not committed.
    pub reserved: MicroUsd,
    pub tokens: u64,
}

/// Written before an effect runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepIntent {
    pub step_id: StepId,
    pub agent: AgentSnapshot,
    pub kind: StepKind,
    pub input_hash: ContentHash,
    /// Upper bound: `max_tokens` at list price. Rejected if it would exceed the budget.
    pub reserve_spend: MicroUsd,
    pub reserve_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum StepOutcome {
    Ok {
        output_hash: ContentHash,
        usage: TokenUsage,
        spend: MicroUsd,
    },
    Err {
        error: ErrorReport,
        usage: TokenUsage,
        spend: MicroUsd,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepStart {
    /// Run the effect, then call `commit_step`.
    Execute { attempt: u32 },
    /// Already committed. Use this result and do not run the effect.
    Replay(StepOutcome),
    /// Died `max_step_attempts` times. The agent is now `Quarantined`.
    Quarantined,
}

/// Applied in one transaction: blobs, outcome, spend settlement, agent state, events.
#[derive(Debug, Clone, PartialEq)]
pub struct StepCommit {
    pub step_id: StepId,
    pub outcome: StepOutcome,
    pub agent: AgentSnapshot,
    pub blobs: Vec<Blob>,
    pub events: Vec<SwarmEventKind>,
}

/// Content-addressed redacted bytes: messages, query results, receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    pub hash: ContentHash,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptKind {
    Query,
    Transform,
    Falsification,
    Grounding,
    Reward,
    Certification,
    Comparison,
    Run,
    DatasetAudit,
    AdapterPromotion,
}

/// A verification receipt as stored: canonical JSON plus its hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredReceipt {
    pub receipt_hash: ContentHash,
    pub kind: ReceiptKind,
    pub subject: Option<HypothesisId>,
    pub schema_version: u32,
    pub body_json: String,
}

/// What a falsifier found on Discovery rows, without its statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FalsifierMark {
    Pass,
    Reject,
    /// The data could not answer.
    Unresolved,
    /// The battery has no meaning for the claim, so nothing was checked.
    NotApplicable,
}

/// A claim that passed its Discovery test, as an observer shows it. It leaves out the SQL, the
/// lineage and the receipts, so a table of thousands stays small.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindingRow {
    pub hypothesis_id: HypothesisId,
    /// Display code, e.g. `F-0007`. `None` before the freeze.
    pub finding: Option<String>,
    pub island: u32,
    pub status: HypothesisStatus,
    /// May end after 480 characters.
    pub statement: Redacted<String>,
    pub test: StatTest,
    pub p: Option<PValue>,
    pub effect: Option<FiniteF64>,
    pub n: u64,
    /// In the order of `FalsifierKind::ALL`. `None`: the store has no result.
    pub checks: [Option<FalsifierMark>; 5],
}

impl FindingRow {
    /// Statuses of a finding, closest to a certificate first. A claim that has one of them never
    /// gets another status than these again.
    pub const STATUSES: [HypothesisStatus; 6] = [
        HypothesisStatus::Certified,
        HypothesisStatus::Finalist,
        HypothesisStatus::VaultRejected,
        HypothesisStatus::Survived,
        HypothesisStatus::Candidate,
        HypothesisStatus::Refuted,
    ];
}

#[async_trait]
pub trait RunStore: Send + Sync {
    /// Idempotent on `run_id`; returns the existing record if there is one.
    async fn create_run(&self, run: &NewRun) -> Result<RunRecord, StoreError>;
    async fn run(&self, run_id: RunId) -> Result<RunRecord, StoreError>;

    async fn acquire_lease(
        &self,
        run_id: RunId,
        owner: &str,
        ttl_ms: u64,
    ) -> Result<Lease, StoreError>;
    async fn renew_lease(&self, lease: &Lease, ttl_ms: u64) -> Result<Lease, StoreError>;
    async fn release_lease(&self, lease: Lease) -> Result<(), StoreError>;

    /// Durable. `from` must be the current phase and `to` its immediate successor.
    async fn advance_phase(
        &self,
        lease: &Lease,
        from: RunPhase,
        to: RunPhase,
    ) -> Result<(), StoreError>;
    async fn set_status(&self, lease: &Lease, status: RunStatus) -> Result<(), StoreError>;
    async fn seal(
        &self,
        lease: &Lease,
        dataset_fingerprint: ContentHash,
        split_hash: ContentHash,
    ) -> Result<(), StoreError>;

    async fn agents(&self, run_id: RunId) -> Result<Vec<AgentSnapshot>, StoreError>;
    async fn put_agents(&self, lease: &Lease, agents: &[AgentSnapshot]) -> Result<(), StoreError>;

    /// Records the intent and reserves budget, atomically.
    async fn begin_step(&self, lease: &Lease, intent: &StepIntent)
    -> Result<StepStart, StoreError>;
    /// Idempotent. A different outcome for a committed step is `ReplayMismatch`.
    async fn commit_step(&self, lease: &Lease, commit: StepCommit) -> Result<(), StoreError>;

    /// Counts the claim toward M, then each unseen ID in `implicit` (MT-04), in one
    /// transaction. A duplicate returns the first registration (FR-044). `M` always equals the
    /// number of hypothesis rows.
    async fn register_hypothesis(
        &self,
        lease: &Lease,
        hypothesis: HypothesisId,
        claim: &Claim,
        implicit: &[HypothesisId],
    ) -> Result<Registration, StoreError>;
    async fn put_hypothesis(
        &self,
        lease: &Lease,
        hypothesis: &HypothesisCandidate,
    ) -> Result<(), StoreError>;
    async fn hypotheses(
        &self,
        run_id: RunId,
        status: Option<HypothesisStatus>,
    ) -> Result<Vec<HypothesisCandidate>, StoreError>;

    /// Returns whether the cell's elite changed.
    async fn offer_elite(&self, lease: &Lease, cell: &ArchiveCell) -> Result<bool, StoreError>;
    async fn archive(&self, run_id: RunId) -> Result<Vec<ArchiveCell>, StoreError>;

    async fn put_receipt(&self, lease: &Lease, receipt: &StoredReceipt) -> Result<(), StoreError>;
    async fn receipt(&self, hash: ContentHash) -> Result<StoredReceipt, StoreError>;
    async fn blob(&self, hash: ContentHash) -> Result<Vec<u8>, StoreError>;

    /// Durable. Stores the commitment and returns its hash. Refused if a different one exists.
    async fn freeze(
        &self,
        lease: &Lease,
        frozen: &FrozenFinalists,
    ) -> Result<ContentHash, StoreError>;
    /// The commitment stored by `freeze`, with its hash checked. `None` before the freeze.
    async fn frozen(&self, run_id: RunId) -> Result<Option<FrozenFinalists>, StoreError>;
    /// All certificates of a freeze and their summary receipt, in one durable transaction.
    async fn put_certification(
        &self,
        lease: &Lease,
        certification: &Certification,
    ) -> Result<(), StoreError>;
    async fn certificates(&self, run_id: RunId) -> Result<Vec<VaultCertificate>, StoreError>;

    async fn put_checkpoint(
        &self,
        lease: &Lease,
        checkpoint: &TrainingCheckpoint,
    ) -> Result<(), StoreError>;
    async fn latest_checkpoint(
        &self,
        run_id: RunId,
    ) -> Result<Option<TrainingCheckpoint>, StoreError>;

    /// Idempotent on `batch_id`; returns `false` for a duplicate.
    async fn put_batch(&self, lease: &Lease, batch: &RolloutBatch) -> Result<bool, StoreError>;
    /// Unconsumed batches with `adapter_version >= oldest_accepted`, oldest first. Marks the
    /// others stale (FR-081).
    async fn ready_batches(
        &self,
        lease: &Lease,
        oldest_accepted: u64,
        limit: u32,
    ) -> Result<Vec<RolloutBatch>, StoreError>;
    /// Called in the same step as `put_checkpoint`, so a batch trains exactly once.
    async fn consume_batches(
        &self,
        lease: &Lease,
        batches: &[BatchId],
        optimizer_step: u64,
    ) -> Result<(), StoreError>;

    /// Events with `seq > after`, ascending, at most `limit`.
    async fn events(
        &self,
        run_id: RunId,
        after: u64,
        limit: u32,
    ) -> Result<Vec<SwarmEvent>, StoreError>;

    /// For observers: at most `limit` findings, in the order of [`FindingRow::STATUSES`], then by
    /// p-value and ID. With `changed_after`, only those that an event with a higher `seq` changed.
    async fn findings(
        &self,
        _run_id: RunId,
        _changed_after: Option<u64>,
        _limit: u32,
    ) -> Result<Vec<FindingRow>, StoreError> {
        Err(LocalRsiError::NotImplemented {
            feature: "RunStore::findings",
        }
        .into())
    }
    /// Findings per status, without a limit. A status without findings may be missing.
    async fn finding_counts(
        &self,
        _run_id: RunId,
    ) -> Result<Vec<(HypothesisStatus, u64)>, StoreError> {
        Err(LocalRsiError::NotImplemented {
            feature: "RunStore::finding_counts",
        }
        .into())
    }
    /// The last closed epoch, 0 before the first close. A discovery run changes its archive only
    /// when an epoch closes.
    async fn closed_epoch(&self, _run_id: RunId) -> Result<u32, StoreError> {
        Err(LocalRsiError::NotImplemented {
            feature: "RunStore::closed_epoch",
        }
        .into())
    }
}

/// One freeze to be charged against a vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultClaim {
    pub freeze_hash: ContentHash,
    pub run_id: RunId,
    pub vault_fingerprint: ContentHash,
    /// `VaultSplitReport::lineage`.
    pub lineage: ContentHash,
    /// Inclusive vault event-time range under a temporal split; `None` for entity splits.
    pub time_range: Option<(UnixMillis, UnixMillis)>,
    /// 1 for a specializer comparison.
    pub m_run: u64,
    /// Claims the vault is opened for: `FrozenFinalists::finalists.len()`, or 1 for a
    /// comparison. With 0 the vault stays closed. The charge still adds `m_run` to M, but it
    /// is not a use.
    pub finalists: u64,
    /// Every hypothesis of the run, sorted. Its length MUST equal `m_run`. A specializer
    /// comparison has one entry, `HypothesisId::derive(&[&freeze_hash.0])`.
    pub tests: Vec<HypothesisId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultCharge {
    pub m_run: u64,
    /// Sum of earlier charges on this vault, or with the same lineage and a vault that may
    /// overlap this one.
    pub m_prior: u64,
    /// Number of those charges with `finalists > 0`. This opening is look `uses_prior + 1`
    /// (MT-14, SP-12).
    pub uses_prior: u64,
    /// `true` when no earlier charge exists for this vault or this lineage.
    pub ledger_new: bool,
}

/// Project-wide account of vault use (FR-048, VLT-50 to VLT-53).
///
/// Two temporal vaults are disjoint only if their time ranges do not intersect. Everything
/// else with the same lineage counts as overlapping, so changing the seed never resets M.
#[async_trait]
pub trait VaultLedger: Send + Sync {
    /// Durable (fsync) before it returns, and called before the first vault read.
    /// Idempotent on `freeze_hash`: a repeat returns the stored charge unchanged.
    async fn charge(&self, claim: &VaultClaim) -> Result<VaultCharge, StoreError>;
    /// Reads a charge without making one.
    async fn find(&self, freeze_hash: ContentHash) -> Result<Option<VaultCharge>, StoreError>;
}

/// Append-only, hash-chained prediction history (FR-089).
#[async_trait]
pub trait PredictionLedger: Send + Sync {
    /// Idempotent on `prediction_id`. Rejects drafts whose `resolves_at` has passed.
    async fn append(&self, draft: &PredictionDraft) -> Result<PredictionRecord, StoreError>;
    /// Unscored predictions with `resolves_at <= now`, oldest first.
    async fn due(
        &self,
        program: ProgramId,
        now: UnixMillis,
        limit: u32,
    ) -> Result<Vec<PredictionRecord>, StoreError>;
    async fn score(&self, outcome: &PredictionOutcome) -> Result<(), StoreError>;
    async fn calibration(
        &self,
        program: ProgramId,
        window: u32,
    ) -> Result<CalibrationSummary, StoreError>;
    /// Recomputes the chain. Returns the first bad `seq`, if any.
    async fn verify_chain(&self, program: ProgramId) -> Result<Option<u64>, StoreError>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramRecord {
    pub program: CompiledProgram,
    pub health: ProgramHealth,
    /// Lets `watch` run a missed schedule once after sleep (FR-088).
    pub last_run: Option<UnixMillis>,
}

/// Project-wide registry: programs, adapters and paired nodes.
#[async_trait]
pub trait ProjectStore: Send + Sync {
    /// Idempotent on `program_id`.
    async fn put_program(&self, program: &CompiledProgram) -> Result<(), StoreError>;
    async fn program(&self, id: ProgramId) -> Result<ProgramRecord, StoreError>;
    async fn record_program_run(
        &self,
        id: ProgramId,
        at: UnixMillis,
        health: ProgramHealth,
    ) -> Result<(), StoreError>;

    /// Stored as a candidate. Idempotent on `adapter_hash`.
    async fn put_adapter(
        &self,
        job: TrainingJobId,
        adapter: &LoraAdapterRef,
    ) -> Result<(), StoreError>;
    /// Retires the active adapter of the same base and activates this one, in one durable
    /// transaction. `receipt` is an `AdapterPromotion` receipt (FR-077). Rolling back is
    /// promoting the previous adapter with its original receipt.
    async fn promote_adapter(
        &self,
        adapter: ContentHash,
        receipt: ContentHash,
    ) -> Result<(), StoreError>;
    async fn active_adapter(&self, base_model: &str) -> Result<Option<LoraAdapterRef>, StoreError>;

    /// Upserts by `node_id`. A revoked node stays revoked.
    async fn put_node(&self, node: &ClusterNode) -> Result<(), StoreError>;
    /// Nodes that are not revoked.
    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError>;
    async fn revoke_node(&self, id: NodeId) -> Result<(), StoreError>;
}

/// Durable tier of the SQL memo cache. Values are Arrow IPC streams of Discovery results.
/// The caller never stores a vault result.
#[async_trait]
pub trait MemoStore: Send + Sync {
    async fn get(&self, key: ContentHash) -> Result<Option<Vec<u8>>, StoreError>;
    /// Evicts least recently used entries until the total is within the byte budget.
    async fn put(&self, key: ContentHash, value: &[u8]) -> Result<(), StoreError>;
}
```

---

## 5. Public surface of each crate

This is everything `localrsi-cli` and the tests of other crates may use. `/* private */` marks fields that the owner chooses. Signatures end in `;` here and have bodies in the crate. Extra public items need no contract change as long as no other crate uses them.

### 5.1 `localrsi-redact`

```rust
//! Streaming secret and PII scanner, plus address classification.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::net::IpAddr;

use localrsi_types::redact::*;

/// Stateless; one instance is shared by the whole process. Implements [`Redactor`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteRedactor;

/// Spec `04` §8 address rules. Pure classification: this module never resolves or connects.
pub mod net {
    use super::IpAddr;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum AddressClass {
        Public,
        Loopback,
        Private,
        /// Link-local or cloud metadata. Always refused.
        LinkLocal,
        /// Unspecified, multicast, broadcast or reserved. Always refused.
        Reserved,
    }

    /// Unwraps IPv4 embedded in IPv6 before classifying (NET-05).
    #[must_use]
    pub fn classify(address: IpAddr) -> AddressClass;

    /// The address to pin, or `None` if **any** candidate is refused (NET-04).
    #[must_use]
    pub fn select(candidates: &[IpAddr]) -> Option<IpAddr>;
}
```

### 5.2 `localrsi-sql-vault`

```rust
//! AST guard, vault rewriter, memo cache and the sealed vault capability.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use async_trait::async_trait;
use localrsi_types::{
    data::*,
    error::*,
    id::{ContentHash, RunId},
    store::{RunStore, VaultLedger},
    verify::*,
};

/// Bumped whenever the function, type or operator allowlist changes. Part of every memo key.
pub const ALLOWLIST_VERSION: u32 = 1;

/// Catalog, split and masks compiled once per run. Predicates are ASTs, never strings.
pub struct SealPolicy {
    /* private */
}

impl SealPolicy {
    /// For discovery, training and the gate.
    pub fn compile(
        catalog: &SchemaCatalog,
        split: &VaultSplitSpec,
        inner: Option<&InnerSplit>,
    ) -> Result<Self, DataError>;

    /// Masks and allowlist without a split, for certified programs on live data.
    pub fn production(catalog: &SchemaCatalog) -> Result<Self, DataError>;

    #[must_use]
    pub fn id(&self) -> ContentHash;

    #[must_use]
    pub fn visible_schema(&self) -> &VisibleSchema;

    /// Parse, validate, resolve, mask, confine, bound, render, re-parse. The only constructor
    /// of [`SealedSql`]. `Unfiltered` works only on a `production` policy, and no other
    /// partition works on it.
    ///
    /// For Postgres, every guard subquery in the output ends with `OFFSET 0`. Without it the
    /// planner may run an agent's expression on a vault row before the guard removes it (VLT-20).
    pub fn seal(
        &self,
        sql: &str,
        partition: Partition,
        max_rows: u32,
    ) -> Result<SealedSql, SqlGuardError>;

    /// Rows of `table` on one side, sealed. Used once, to write partition files.
    pub fn seal_partition(
        &self,
        table: &TableRef,
        partition: Partition,
    ) -> Result<SealedSql, SqlGuardError>;
}

/// SQL that passed the guard. No `Deserialize`, no `From<String>`, no public field.
#[derive(Debug, Clone)]
pub struct SealedSql {
    receipt: VaultRewriteResult,
    fingerprint: QueryFingerprint,
}

impl SealedSql {
    #[must_use]
    pub fn as_sql(&self) -> &str {
        &self.receipt.rewritten_sql
    }

    #[must_use]
    pub fn receipt(&self) -> &VaultRewriteResult {
        &self.receipt
    }

    #[must_use]
    pub fn fingerprint(&self) -> &QueryFingerprint {
        &self.fingerprint
    }
}

/// `(u64::from_be_bytes(sha256(salt ":" key)[0..8]) >> 4) % 100` (VLT-04). Must equal the SQL
/// expression the rewriter emits.
#[must_use]
pub fn entity_bucket(salt: &str, canonical_key: &str) -> u8;

/// In-memory memo tier: strict LRU with an exact byte budget.
pub struct MemoCache {
    /* private */
}

impl MemoCache {
    #[must_use]
    pub fn new(max_bytes: u64) -> Self;
    /// Another budget. The least recently used entries leave until the rest fits (P2-M2).
    pub fn set_budget(&self, max_bytes: u64);
    #[must_use]
    pub fn get(&self, sealed: &SealedSql) -> Option<QueryResult>;
    /// Ignores `SealedVault` and `InnerHoldout` results, and any result above a quarter of the budget.
    pub fn insert(&self, sealed: &SealedSql, result: &QueryResult);
    #[must_use]
    pub fn bytes(&self) -> u64;
}

/// The Sealed Vault, as a capability that can be used once.
///
/// Not `Clone`, `Debug` or `Serialize`. Both reads consume it. It lives in this crate, not in
/// `localrsi-types`, so `localrsi-verifier`, `localrsi-specialize`, `localrsi-inference` and
/// `localrsi-cluster` cannot name it: they do not depend on this crate.
#[async_trait]
pub trait SealedVault: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Runs each frozen measurement and its vault checks once, in finalist order. `tests` is
    /// `Verifier::vault_tests` for the charge: a finalist without a test gets an entry without a
    /// sample or checks, and none of its queries runs (P2-M4).
    async fn evaluate(
        self: Box<Self>,
        frozen: &FrozenFinalists,
        tests: &[Option<StatTest>],
    ) -> Result<Vec<VaultEvidence>, DataError>;

    async fn open_comparison(
        self: Box<Self>,
        frozen: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError>;
}

/// A right to open the Vault later. Holds a location, not a resource:
/// no file, connection, pool or `SessionContext` exists until `open` succeeds.
#[async_trait]
pub trait VaultTicket: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Reads the run, the freeze and the charge from disk and compares them. The caller cannot
    /// supply them, so a bug in the caller cannot open the Vault early.
    async fn open(
        self: Box<Self>,
        run: RunId,
        runs: &dyn RunStore,
        ledger: &dyn VaultLedger,
    ) -> Result<Box<dyn SealedVault>, DataError>;
}

/// Singleflight for identical sealed queries, as a pure state machine (spec `08`, section 7.1).
pub mod flight {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Flight {
        Flying { generation: u64, waiters: u32 },
        Cancelling { generation: u64 },
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FlightEvent {
        /// `fresh` comes from a counter that never repeats.
        Join { fresh: u64 },
        Leave { generation: u64 },
        Landed { generation: u64 },
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FlightAction { None, Wait { generation: u64 }, Start { generation: u64 }, Cancel { generation: u64 } }

    /// `None` means that no entry exists for the key.
    #[must_use]
    pub fn step(flight: Option<Flight>, event: FlightEvent) -> (Option<Flight>, FlightAction);
}
```

`VaultTicket::open` succeeds only if the stored phase is `Gate`, a freeze exists, its body hashes to `freeze_hash`, its `split_hash` and `vault_fingerprint` equal the ticket's, and a charge exists for it with the same `m_run`.

### 5.3 `localrsi-sandbox`

```rust
//! `monty` hosting.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{num::NonZeroUsize, path::PathBuf, process::ExitCode, sync::Arc};

use async_trait::async_trait;
use localrsi_types::{error::StoreError, id::ContentHash, sandbox::*};

/// Runs all `monty` code, from agents and from certified programs, in a pool of
/// `localrsi __sandbox-worker` processes. The only implementation of [`SandboxExecutor`].
pub struct WorkerSandbox {
    /* private */
}

impl WorkerSandbox {
    /// Workers start on first use.
    #[must_use]
    pub fn new(executable: PathBuf, workers: NonZeroUsize) -> Self;
    /// Crashes count over all processes of a run (FR-032). Without a log they count until the
    /// sandbox is dropped, which is enough for a command that nobody resumes.
    #[must_use]
    pub fn with_crash_log(self, log: Arc<dyn CrashLog>) -> Self;
}

/// Where the worker crashes of a program are counted for longer than one process lives. The CLI puts
/// `localrsi_swarm::ProgramCrashes` behind it.
#[async_trait]
pub trait CrashLog: Send + Sync {
    /// How often `code` has killed a worker.
    async fn crashes(&self, code: ContentHash) -> Result<u32, StoreError>;
    /// Adds one, and returns the number with it once it is on disk.
    async fn crashed(&self, code: ContentHash) -> Result<u32, StoreError>;
}

/// Bytes in live allocations of this process. `None` without `monty_alloc` as global allocator.
#[must_use]
pub fn live_heap_bytes() -> Option<u64>;

/// Body of the hidden `__sandbox-worker` subcommand. The caller has armed the allocator limit.
#[must_use]
pub fn worker_main() -> ExitCode;
```

### 5.4 `localrsi-verifier`

```rust
//! Statistics, falsifiers, grounding, rewards, MILP and conformal calibration.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use localrsi_types::{error::VerifyError, num::FiniteF64, verify::*};

/// Implements [`Verifier`] and [`Analytics`]. Stateless.
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardVerifier;

/// AT-02. Exact for up to 12 drivers, seeded antithetic sampling above that.
pub fn shapley(
    metric: &(dyn Fn(&[f64]) -> f64 + Sync),
    before: &[FiniteF64],
    after: &[FiniteF64],
    seed: u64,
) -> Result<ShapleyAttribution, VerifyError>;

#[derive(Debug, Clone, PartialEq)]
pub struct ShapleyAttribution {
    pub contributions: Vec<FiniteF64>,
    /// `None` when enumerated exactly.
    pub standard_error: Option<FiniteF64>,
}
```

### 5.5 `localrsi-probe`

```rust
//! Hardware facts and the tier planner.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use localrsi_types::{hardware::*, inference::ModelDescriptor};

/// Implements [`HardwareProbe`].
#[derive(Debug, Default)]
pub struct SystemProbe;

/// Implements [`TierPlanner`].
#[derive(Debug, Default)]
pub struct TablePlanner;

/// The PRD §3.2 model catalog, compiled in.
#[must_use]
pub fn catalog() -> Vec<ModelDescriptor>;

/// For `HostPort::sample`. Blocking, below 5 ms. Values it cannot read are `None`. Disk,
/// temperature and battery come from one background thread that gives up after 2 s.
pub fn sample_host() -> HostSample;
```

### 5.6 `localrsi-data-fabric`

```rust
//! Sources, partitioning, ontology, and the host for Python workers.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{path::PathBuf, sync::Arc};

use localrsi_sql_vault::VaultTicket;
use localrsi_types::{
    data::*, error::*, redact::Redactor, sandbox::SandboxExecutor, sidecar::*, store::MemoStore,
    swarm::SplitPreference, time::Clock,
};

/// A Postgres connection string. `Debug` prints only the host. No `Display`, no `Serialize`.
pub struct Dsn {
    /* private */
}

impl Dsn {
    /// Accepts only the NET-07 parameters, and reads neither `PGPASSFILE` nor `PG*` variables.
    pub fn parse(text: String) -> Result<Self, DataError>;
}

pub enum SourceLocation {
    /// Files or globs: Parquet, CSV, JSONL. `.duckdb` is exported to Parquet through the
    /// user's own `duckdb` CLI (FR-010).
    Files(Vec<PathBuf>),
    /// `s3://bucket/prefix`.
    S3(String),
    Postgres(Dsn),
}

pub struct SourceConfig {
    /// Operator-chosen name. The only thing receipts say about the location.
    pub name: String,
    pub location: SourceLocation,
    /// Copy Postgres tables to partition files first, for `VaultIsolation::Physical`.
    pub snapshot: bool,
    pub withheld: Vec<(TableRef, String)>,
    /// Contents of a reviewed ontology file.
    pub ontology_yaml: Option<String>,
    /// Partition files go to `<run_dir>/partitions/{discovery,vault}`.
    pub run_dir: PathBuf,
}

#[derive(Clone)]
pub struct FabricDeps {
    pub redactor: Arc<dyn Redactor>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub clock: Arc<dyn Clock>,
    pub memo: Option<Arc<dyn MemoStore>>,
    pub memo_memory_bytes: u64,
}

/// Phase `Connect`.
pub async fn open(config: SourceConfig, deps: FabricDeps) -> Result<OpenSource, DataError>;

/// Structure only: column names, types, keys and declared constraints. It has no `query`.
pub struct OpenSource {
    /* private */
}

impl OpenSource {
    #[must_use]
    pub fn catalog(&self) -> &SchemaCatalog;
    /// Which data this is, for the ID of a run (`01`, section 2.4): the dataset fingerprint, the
    /// reviewed ontology, `snapshot`, and for a server its address and database. It has no path,
    /// user, password or connection string.
    #[must_use]
    pub fn identity(&self) -> ContentHash;
    /// Gives the source to a run that was named after it was opened.
    #[must_use]
    pub fn into_run(self, run_dir: &Path, memo: Arc<dyn MemoStore>) -> Self;
    pub fn propose_split(
        &self,
        seed: u64,
        preference: SplitPreference,
    ) -> Result<VaultSplitSpec, DataError>;

    /// Values of each key-like column with rows in Discovery and in the Vault (`04`, 3.4).
    /// Counts only, and for the operator and the audit: they include Vault rows.
    pub async fn entity_overlap(
        &self,
        split: &VaultSplitSpec,
    ) -> Result<Vec<EntityOverlap>, DataError>;

    /// Phase `Seal`. Consumes the unsealed source, so nothing can query it afterwards.
    /// Idempotent: a resumed run finds its partition files by `split_hash`. Statistics and the
    /// ontology are computed here, from Discovery only.
    pub async fn seal(
        self,
        split: VaultSplitSpec,
        with_inner_folds: bool,
    ) -> Result<SealedSource, DataError>;
}

pub struct EntityOverlap {
    /// Every divided table with the column for the `--group` column, else one table.
    pub tables: Vec<TableRef>,
    pub column: String,
    pub rows: u64,
    pub distinct: u64,
    pub shared: u64,
}

pub struct SealedSource {
    pub report: VaultSplitReport,
    /// Lineages of this data under the rule of version 0.1, for `Stores::inherit_lineages` (VLT-54).
    pub former_lineages: Vec<ContentHash>,
    /// Samples of the rows, hashes only, for `Stores::inherit_populations` (VLT-51). One per table
    /// that the split divides.
    pub populations: Vec<Vec<u8>>,
    /// Shared values of the `--group` column: `Some(0)`, or `None` without one.
    pub groups_shared: Option<u64>,
    pub discovery: DiscoveryHandle,
    /// Four entries when `with_inner_folds` was set, else empty.
    pub folds: Vec<FoldSources>,
    /// Unopened. Moved into the gate by `localrsi-cli`.
    pub vault: Box<dyn VaultTicket>,
    pub data_plane: DataPlane,
}

/// Version of the rule of [`compare_populations`]. It is kept with every link in the ledger.
pub const POPULATION_VERSION: u32 = 2;

/// What two entries of `SealedSource::populations` say about the rows behind them (VLT-51).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Population {
    Same,
    /// The samples do not show that they differ. The charges are carried over.
    NotExcluded,
    Other,
}

#[must_use]
pub fn compare_populations(one: &[u8], other: &[u8]) -> Population;

/// Memory account of queries and the memo cache.
#[derive(Clone)]
pub struct DataPlane {
    /* private */
}

impl DataPlane {
    /// Bytes of the memo cache, of the caches of the engines (at most 8 MiB of Parquet metadata, 2 MiB
    /// of statistics and 1 MiB of file lists for each), and of what running queries have reserved
    /// or hold as results.
    #[must_use]
    pub fn resident_bytes(&self) -> u64;
    /// The highest `resident_bytes` since the last call, as far as queries made it.
    #[must_use]
    pub fn take_peak_bytes(&self) -> u64;
    /// Percent of the configured budget. Entries leave in least-recently-used order until the rest
    /// fits. At 0 the caches of the engines are emptied too.
    pub fn limit_memo(&self, percent: u8);
}

pub struct FoldSources {
    pub fit: DiscoveryHandle,
    pub holdout: InnerHoldoutHandle,
}

/// Scope `Production`, for certified programs only.
pub async fn open_production(
    config: SourceConfig,
    deps: FabricDeps,
) -> Result<Arc<dyn DataSource>, DataError>;

/// Implements [`SidecarHost`].
pub struct ProcessSidecarHost {
    /* private */
}

impl ProcessSidecarHost {
    /// `workers_dir` holds the three `uv` projects. Nothing starts until `open`.
    #[must_use]
    pub fn new(workers_dir: PathBuf, redactor: Arc<dyn Redactor>) -> Self;
}
```

### 5.7 `localrsi-inference`

```rust
//! OpenAI-compatible router.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{path::Path, sync::Arc};

use localrsi_types::{error::InferenceError, inference::*, redact::Redactor};

pub struct ConnectOptions {
    pub egress: EgressClass,
    /// From the environment, never from a config file.
    pub api_key: Option<ApiKey>,
    /// Upper bound from `TierPlan::slots`.
    pub max_slots: u32,
    pub redactor: Arc<dyn Redactor>,
}

/// `Debug` prints `ApiKey(..)`.
pub struct ApiKey {
    /* private */
}

impl ApiKey {
    #[must_use]
    pub fn new(value: String) -> Self;
}

/// Checks egress, pins the address, runs the FR-036 capability test and returns a backend whose
/// descriptor holds the measured capabilities.
pub async fn connect(
    model: ModelDescriptor,
    options: ConnectOptions,
) -> Result<Arc<dyn InferenceBackend>, InferenceError>;

/// Deterministic scripted backend (FR-039). In the library, not behind `cfg(test)`, so that the
/// swarm's and CLI's tests and the `B4` benchmark can use it.
#[must_use]
pub fn fake(seed: u64) -> Arc<dyn InferenceBackend>;

/// Serves a recorded `transcripts.jsonl`, keyed by `StepId` (FR-096).
pub fn replay(transcripts: &Path) -> Result<Arc<dyn InferenceBackend>, InferenceError>;
```

### 5.8 `localrsi-swarm`

```rust
//! Scheduler, stores, archive, vault gate, program compiler and runner.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{path::Path, sync::Arc};

use localrsi_sql_vault::VaultTicket;
use localrsi_types::{
    control::*,
    data::*,
    error::*,
    hardware::HostPort,
    id::RunId,
    inference::{InferenceBackend, LoraAdapterRef},
    program::*,
    redact::Redactor,
    sandbox::SandboxExecutor,
    store::*,
    swarm::*,
    time::*,
    verify::*,
};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

/// Every durable store of one run.
#[derive(Clone)]
pub struct Stores {
    pub runs: Arc<dyn RunStore>,
    pub vault_ledger: Arc<dyn VaultLedger>,
    pub memo: Arc<dyn MemoStore>,
    pub predictions: Arc<dyn PredictionLedger>,
    pub project: Arc<dyn ProjectStore>,
}

impl Stores {
    /// Numbers that the report cites about certified findings, before the FR-056 block (`G-B1-05`).
    pub async fn grounding(&self, run_id: RunId) -> Result<Grounding, StoreError>;
    /// Records which lineages an earlier version gave to the data that `lineage` now names. Their
    /// charges then count in `M` and in the looks. Called before the Vault Gate charges (VLT-54).
    pub async fn inherit_lineages(
        &self,
        lineage: ContentHash,
        former: &[ContentHash],
    ) -> Result<(), StoreError>;
    /// Joins `lineage` to every other lineage whose rows `rule` finds to be the same or cannot tell
    /// apart, in both directions, and keeps `sketches` for the ones to come. Called before the Vault
    /// Gate charges (VLT-51, VLT-55).
    pub async fn inherit_populations(
        &self,
        lineage: ContentHash,
        sketches: &[Vec<u8>],
        rule: PopulationRule,
    ) -> Result<Inherited, StoreError>;
    /// The JSON of the receipt that closed `run`. The file in the directory of the run is a copy.
    pub async fn closing_receipt(&self, run: RunId) -> Result<Option<String>, StoreError>;
}

/// What two sketches say about the rows behind them, the strongest last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Population {
    Other,
    /// Nobody can tell. The charges are carried over.
    NotExcluded,
    Same,
}

/// `localrsi_data_fabric::{POPULATION_VERSION, compare_populations}`. The CLI hands it over, since
/// `swarm` does not depend on `data-fabric`.
#[derive(Debug, Clone, Copy)]
pub struct PopulationRule {
    pub version: u32,
    pub compare: fn(&[u8], &[u8]) -> Population,
}

/// Lineages with other columns whose charges count for this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inherited {
    pub same_rows: u64,
    pub not_excluded: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Grounding {
    pub cited: u64,
    pub grounded: u64,
}

/// Opens `runs/<run_id>/state.db`, `vault-ledger.db`, `memo.db` and `project.db` below
/// `project_dir`, running migrations and taking the file lock on the run.
pub async fn open_sqlite(
    project_dir: &Path,
    run_id: RunId,
    clock: Arc<dyn Clock>,
) -> Result<Stores, StoreError>;

/// Copies `vault-ledger.db` of one project into another as one consistent file, also while other
/// processes write to it. `false`: there is none.
pub async fn copy_vault_ledger(from: &Path, to: &Path) -> Result<bool, StoreError>;

/// Implements [`VaultGate`]. The only owner of the vault.
pub struct Gate {
    /* private */
}

impl Gate {
    /// Opens nothing. The vault is opened inside `certify` and `compare`, after the charge.
    #[must_use]
    pub fn new(
        ticket: Box<dyn VaultTicket>,
        stores: Stores,
        lease: Lease,
        verifier: Arc<dyn Verifier>,
    ) -> Self;
}

/// One place that can generate text.
pub struct Route {
    pub backend: Arc<dyn InferenceBackend>,
    pub adapter: Option<LoraAdapterRef>,
    /// Upper bound: `min(TierPlan::slots, measured knee)`, or the worker's lanes.
    pub max_lanes: u32,
    /// Relative cost of a decoded token, in thousandths, from the probe receipt (CP-63).
    pub cost_milli: u32,
    /// `false` keeps Skeptics off this route.
    pub falsify: bool,
    /// What a turn is reserved at. `None` takes the price of the descriptor, where 0 on a
    /// `RemoteApi` means that nobody knows it: such a route is refused (`11`, H-3).
    pub price: Option<TokenPrice>,
}

/// Counts the real dollars of a run, over all of its routes (ARC-40). The run store records what
/// the meter says, and tells it on a resume.
pub trait SpendMeter: Send + Sync {
    /// Called once, before the first turn: what the run has spent, and what the turns whose end
    /// nobody saw can have cost.
    fn carry_over(&self, spent: MicroUsd);
    /// Called once, before the first turn. From then on every try that a provider may bill has to
    /// be in `attempts` before its request is sent: a retry inside of a router, and a fallback to
    /// another model too (`11f`, H-4).
    fn record_in(&self, attempts: AttemptLedger);
    /// A turn of `step` begins. Returns [`Self::step_cost`], which the meter must not forget from
    /// here to [`Self::settle_step`], however many other steps there are.
    fn open_step(&self, step: StepId) -> MicroUsd;
    /// What `step` has cost in this process, over all tries and models. A turn that broke off
    /// counts with all that was reserved for it.
    fn step_cost(&self, step: StepId) -> MicroUsd;
    /// The cost of `step` is on disk. Nobody asks for it again.
    fn settle_step(&self, step: StepId);
}

/// The durable tries of the model turns of one run, in micro-dollars. A run that is resumed counts
/// the ones whose turn has no end in the log against its cap.
#[derive(Clone)]
pub struct AttemptLedger {
    /* private */
}

impl AttemptLedger {
    #[must_use]
    pub fn new(stores: &Stores, lease: Lease) -> Self;
    /// Returns the ID of the try once it survives a crash. No other try of the run ever gets it.
    /// After an error nothing may be sent.
    pub async fn reserve(&self, step: StepId, most: MicroUsd) -> Result<u64, StoreError>;
    /// What the try did cost, and 0 if it was not billed. Without this it counts with `most`. The
    /// cost of a try whose turn has ended changes nothing: the turn was charged for all of it.
    pub async fn settle(&self, attempt: u64, cost: MicroUsd) -> Result<(), StoreError>;
}

/// How many worker processes each program of one run has killed. A run that is resumed goes on with
/// the numbers of the process before (FR-032).
#[derive(Clone)]
pub struct ProgramCrashes {
    /* private */
}

impl ProgramCrashes {
    #[must_use]
    pub fn new(stores: &Stores, lease: Lease) -> Self;
    pub async fn of(&self, code: ContentHash) -> Result<u32, StoreError>;
    /// Adds one, and returns the number with it once it survives a crash of the machine.
    pub async fn add(&self, code: ContentHash) -> Result<u32, StoreError>;
}

pub struct SwarmDeps {
    pub stores: Stores,
    pub lease: Lease,
    pub discovery: DiscoveryHandle,
    /// 1 to 8, in a fixed order.
    pub routes: Vec<Route>,
    /// `None` prices the tokens that the server reports, and a turn that broke off with all that
    /// was reserved for it.
    pub meter: Option<Arc<dyn SpendMeter>>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub verifier: Arc<dyn Verifier>,
    pub redactor: Arc<dyn Redactor>,
    pub clock: Arc<dyn Clock>,
    pub host: Arc<dyn HostPort>,
    /// 32 bytes from the operating system. Used when the run is created, then read from the log.
    pub nonce_key: [u8; 32],
    pub events: broadcast::Sender<SwarmEvent>,
    pub snapshots: SnapshotWriter,
    pub commands: CommandInbox,
}

/// Both halves are created by the composition root.
pub fn snapshot_channel(run_id: RunId) -> (SnapshotWriter, Arc<dyn SnapshotSource>);
pub fn command_channel() -> (Arc<dyn ControlPort>, CommandInbox);

pub struct SnapshotWriter {
    /* private: watch::Sender<Arc<SwarmSnapshot>> */
}
pub struct CommandInbox {
    /* private */
}

/// Phases `Profile` to `Report`. Resumes from the stored phase. `gate` is dropped unused if the
/// run ends early, and is not reachable from any agent task.
pub async fn discover(
    config: SwarmConfig,
    deps: SwarmDeps,
    gate: Gate,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError>;

/// Fails unless the certificate's verdict is `Certified`.
pub fn compile_program(
    candidate: &HypothesisCandidate,
    certificate: &VaultCertificate,
    receipt: &RunReceipt,
) -> Result<CompiledProgram, ProgramError>;

pub struct ProgramDeps {
    /// Scope `Production`.
    pub source: Arc<dyn DataSource>,
    pub sandbox: Arc<dyn SandboxExecutor>,
    pub verifier: Arc<dyn Verifier>,
    pub predictions: Arc<dyn PredictionLedger>,
    pub clock: Arc<dyn Clock>,
}

pub struct ProgramRun {
    /// Actions of the rules that fired, in node order.
    pub fired: Vec<String>,
    pub prediction: Option<PredictionRecord>,
    /// After scoring everything that was due.
    pub calibration: CalibrationSummary,
}

/// Checks schema drift, scores due predictions, executes the graph, records a new prediction.
pub async fn run_program(
    program: &CompiledProgram,
    as_of: UnixMillis,
    deps: &ProgramDeps,
) -> Result<ProgramRun, SwarmError>;

/// `watch`: `run_program` on a cron schedule until cancelled. A missed run executes once on
/// wake, and an overlapping run is skipped and logged (FR-088). `time_zone` is an IANA name.
pub async fn watch(
    program: CompiledProgram,
    cron: &str,
    time_zone: &str,
    deps: ProgramDeps,
    project: Arc<dyn ProjectStore>,
    cancel: CancellationToken,
) -> Result<(), SwarmError>;
```

### 5.9 `localrsi-specialize`

```rust
//! Dataset audit, routing, GEPA and RLVR orchestration.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::sync::Arc;

use arrow_array::RecordBatch;
use localrsi_types::{
    cluster::RolloutPool, data::*, error::*, hardware::TierPlan, inference::InferenceBackend,
    sidecar::SidecarHost, specialize::*, store::*, swarm::RunReceipt, verify::*,
};
use tokio_util::sync::CancellationToken;

/// CPU-bound and pure. Runs before any model and without Python (FR-062).
pub fn audit(
    rows: &[RecordBatch],
    config: &SpecializeConfig,
) -> Result<DatasetAuditReport, SwarmError>;

/// Pure: the PRD §2.5 table (FR-065).
pub fn plan(
    audit: &DatasetAuditReport,
    config: &SpecializeConfig,
    tiers: &TierPlan,
) -> Result<SpecializePlan, SwarmError>;

pub struct SpecializeDeps {
    pub runs: Arc<dyn RunStore>,
    pub lease: Lease,
    pub discovery: DiscoveryHandle,
    pub backend: Option<Arc<dyn InferenceBackend>>,
    pub sidecars: Arc<dyn SidecarHost>,
    pub trainer: Arc<dyn TrainerBackend>,
    pub verifier: Arc<dyn Verifier>,
    pub tiers: TierPlan,
}

/// S0 to S8. The gate arrives as a trait object: this crate cannot name the vault.
pub async fn specialize(
    config: SpecializeConfig,
    deps: SpecializeDeps,
    gate: Arc<dyn VaultGate>,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError>;

/// One training environment: agents use `fit`, the reward process uses `holdout`.
pub struct TrainFold {
    pub fit: DiscoveryHandle,
    pub holdout: InnerHoldoutHandle,
}

pub struct TrainDeps {
    pub runs: Arc<dyn RunStore>,
    pub lease: Lease,
    /// Per database, its four folds.
    pub environments: Vec<Vec<TrainFold>>,
    pub rollouts: Arc<dyn RolloutPool>,
    pub trainer: Arc<dyn TrainerBackend>,
    pub verifier: Arc<dyn Verifier>,
    pub project: Arc<dyn ProjectStore>,
}

/// Tiers 0 to 3 on whatever `RolloutPool` and `TrainerBackend` it is given.
pub async fn train(
    request: TrainRequest,
    deps: TrainDeps,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError>;

/// Single-machine [`RolloutPool`] over one backend.
#[must_use]
pub fn local_rollouts(backend: Arc<dyn InferenceBackend>) -> Arc<dyn RolloutPool>;

/// [`TrainerBackend`] over `workers/rlvr-mlx` or `workers/rlvr-cuda`, by platform.
#[must_use]
pub fn sidecar_trainer(host: Arc<dyn SidecarHost>) -> Arc<dyn TrainerBackend>;
```

### 5.10 `localrsi-cluster`

```rust
//! LAN rollouts over gRPC, and planning for Thunderbolt 5.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use localrsi_types::{
    cluster::*, error::ClusterError, hardware::HardwareProfile, id::TrainingJobId,
    inference::{InferenceBackend, ModelDescriptor}, store::ProjectStore, time::Clock,
};
use tokio_util::sync::CancellationToken;

pub struct CoordinatorConfig {
    pub bind: SocketAddr,
    /// CA and node certificates, `0600`.
    pub identity_dir: PathBuf,
    pub job_id: TrainingJobId,
    pub max_staleness: u64,
}

/// Implements [`RolloutPool`].
pub struct Coordinator {
    /* private */
}

impl Coordinator {
    pub async fn bind(
        config: CoordinatorConfig,
        project: Arc<dyn ProjectStore>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ClusterError>;

    /// `cluster init`: opens the pairing listener for 10 minutes and returns a one-time code.
    pub async fn invite(&self) -> Result<String, ClusterError>;

    /// Revokes a node's certificate and drops its connection.
    pub async fn revoke(&self, name: &str) -> Result<(), ClusterError>;

    /// All ready workers as one backend. `run_epoch` is `Lease::epoch` of the run.
    #[must_use]
    pub fn turn_backend(&self, model: ModelDescriptor, run_epoch: u64)
    -> Arc<dyn InferenceBackend>;
}

/// `cluster join`: pairs, then stores the certificate in `identity_dir`.
pub async fn join(
    coordinator: SocketAddr,
    code: &str,
    node_name: &str,
    identity_dir: PathBuf,
) -> Result<(), ClusterError>;

/// Generates for the coordinator until cancelled. Has no data access of any kind.
pub async fn serve_worker(
    coordinator: SocketAddr,
    identity_dir: PathBuf,
    backend: Arc<dyn InferenceBackend>,
    hardware: HardwareProfile,
    cancel: CancellationToken,
) -> Result<(), ClusterError>;

/// Modes B and C.
pub mod jaccl {
    use localrsi_types::{cluster::ClusterNode, error::ClusterError};

    /// A validated full mesh. Contains hostfile JSON for `mlx.launch --backend jaccl`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct MeshPlan {
        pub hostfile_json: String,
        pub ranks: u32,
        /// Arguments for `mlx.launch`, without a shell.
        pub launch_args: Vec<String>,
    }

    /// TR-46 preflight. Returns the first unmet condition as `RdmaUnavailable`.
    pub fn plan(nodes: &[ClusterNode]) -> Result<MeshPlan, ClusterError>;
}
```

### 5.11 `localrsi-tui`

```rust
//! Live observatory.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::sync::Arc;

use localrsi_types::{
    control::{ControlPort, SnapshotSource},
    id::RunId,
    store::RunStore,
    swarm::SwarmEvent,
};
use tokio::sync::broadcast;

/// Attached to the process that owns the run.
pub struct LiveView {
    pub events: broadcast::Receiver<SwarmEvent>,
    pub snapshots: Arc<dyn SnapshotSource>,
    pub control: Arc<dyn ControlPort>,
    pub shutdown: Shutdown,
}

/// Completes when the owner of the run wants the terminal back, because the run was cancelled or
/// has failed. The view then ends as after a signal.
pub type Shutdown = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Draws until the user quits. Catches up from `runs.events` after a `Lagged` receive, so it
/// never slows the swarm. With `live = None` it follows a run of another process from the store, read-only.
pub async fn run(
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    live: Option<LiveView>,
) -> std::io::Result<()>;

/// Heap bytes that the observatory of this process holds now, and 0 while none runs. They are no
/// part of the swarm, so the owner of the governor takes them off what it governs.
pub fn resident_bytes() -> u64;
```

### 5.12 `localrsi-cli`

`01`, section 2, describes the commands. This file is the same surface in `clap`. A command, flag or exit code exists only if it is in both.

**`crates/localrsi-cli/src/cli.rs`**

```rust
//! Command line and exit codes (`01` §2).

use std::{path::PathBuf, process::ExitCode};

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Every value the process exits with. `clap` itself uses 0 for help and 2 for usage errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Exit {
    /// Includes "nothing certified", "baseline kept" and "no promotion".
    Success = 0,
    Failure = 1,
    Usage = 2,
    /// SQL, vault, isolation, egress or license refusal.
    Policy = 3,
    AuditBlocked = 4,
    /// Memory, hardware or RDMA preflight refused.
    Preflight = 5,
    NoBackend = 6,
    /// `bench`: at least one gate failed.
    GateFailed = 7,
    /// `bench`: nothing failed, but a result is void or missing.
    BenchVoid = 8,
    /// `watch`: an alert fired.
    WatchAlert = 10,
}

impl From<Exit> for ExitCode {
    fn from(exit: Exit) -> Self {
        Self::from(exit as u8)
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "localrsi",
    version,
    about = "Local discovery and self-improvement"
)]
pub struct Cli {
    #[command(flatten)]
    pub global: GlobalArgs,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Args)]
pub struct GlobalArgs {
    #[arg(long, global = true, default_value_t = 0)]
    pub seed: u64,
    #[arg(long, global = true)]
    pub json: bool,
    #[arg(long, global = true, default_value = "./.localrsi")]
    pub project: PathBuf,
    #[arg(long, global = true, value_enum, default_value_t = EgressArg::None)]
    pub allow_egress: EgressArg,
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EgressArg {
    None,
    Weights,
    Transcripts,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Detect hardware and backends, recommend a tier.
    Probe {
        /// Also measure decode throughput.
        #[arg(long)]
        bench: bool,
    },
    /// Unlabeled discovery behind the Sealed Vault.
    Discover(Box<DiscoverArgs>),
    /// Audited supervised specialization.
    Specialize(Box<SpecializeArgs>),
    /// Improve the local model from verified trajectories.
    Train(Box<TrainArgs>),
    /// Freeze a certified finding into a zero-token program.
    Compile(CompileArgs),
    /// Run compiled programs on a schedule and score their predictions.
    Watch(WatchArgs),
    /// Coordinate several machines.
    #[command(subcommand)]
    Cluster(ClusterCommand),
    /// Live view of a run.
    Tui { run_id: Option<String> },
    /// Local HTTP API.
    Serve {
        /// Every request needs the bearer token, on loopback too (FR-094).
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: std::net::SocketAddr,
    },
    /// Launch benchmarks and the release gate.
    #[command(subcommand)]
    Bench(BenchCommand),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SplitArg {
    Auto,
    Temporal,
    Entity,
}

/// Strongest first, like `VaultIsolation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum IsolationArg {
    Physical,
    DatabaseRole,
    Rewriter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FdrMethodArg {
    Bh,
    By,
}

#[derive(Debug, Args)]
pub struct DiscoverArgs {
    /// Connection string, directory or file.
    #[arg(required_unless_present_any = ["resume", "replay", "template"])]
    pub source: Option<String>,
    #[arg(long, value_name = "RUN_ID", conflicts_with = "source")]
    pub resume: Option<String>,
    #[arg(long, value_name = "RUN_ID", conflicts_with_all = ["source", "resume"])]
    pub replay: Option<String>,
    #[arg(long, default_value_t = 200, value_parser = clap::value_parser!(u32).range(1..=1000))]
    pub trajectories: u32,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long, value_enum, default_value_t = SplitArg::Auto)]
    pub split: SplitArg,
    #[arg(long)]
    pub snapshot: bool,
    #[arg(long, value_enum, default_value_t = IsolationArg::Rewriter)]
    pub min_isolation: IsolationArg,
    #[arg(long)]
    pub accept_split: bool,
    #[arg(long)]
    pub accept_writable_role: bool,
    /// Adds a private certificate authority. Verification cannot be turned off.
    #[arg(long, value_name = "FILE")]
    pub ca_cert: Option<PathBuf>,
    #[arg(long, value_name = "FILE")]
    pub ontology: Option<PathBuf>,
    #[arg(long)]
    pub focus: Option<String>,
    #[arg(long, default_value_t = 8.0)]
    pub max_hours: f64,
    #[arg(long, default_value_t = 0.05)]
    pub fdr: f64,
    #[arg(long, value_enum, default_value_t = FdrMethodArg::Bh, conflicts_with = "fwer")]
    pub fdr_method: FdrMethodArg,
    /// Holm correction instead of a false discovery rate.
    #[arg(long)]
    pub fwer: bool,
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=1000))]
    pub max_finalists: u32,
    #[command(flatten)]
    pub backend: BackendArgs,
    /// Lets a Postgres host resolve to a private address (NET-02). Loopback is always allowed.
    #[arg(long)]
    pub allow_private_net: bool,
    /// Research template (`09`). `db-discovery` when omitted.
    #[arg(long, value_enum)]
    pub template: Option<TemplateArg>,
    /// Column to predict, for `--template classical-ml`.
    #[arg(long, value_name = "COLUMN")]
    pub target: Option<String>,
}

/// Where model text comes from. Shared by `discover`, `specialize` and `train`.
#[derive(Debug, Clone, Args)]
pub struct BackendArgs {
    /// `local` is a server of the user on loopback; the others are cloud APIs and need
    /// `--allow-egress transcripts`.
    #[arg(long, value_enum, default_value_t = ProviderArg::Local)]
    pub provider: ProviderArg,
    /// Address of a `local` or `custom` server. Default: the first one `probe` finds.
    #[arg(long, value_name = "URL")]
    pub endpoint: Option<String>,
    /// Environment variable that holds the key. Default by provider, e.g. `OPENROUTER_API_KEY`.
    #[arg(long, value_name = "VAR")]
    pub api_key_env: Option<String>,
    /// Hard cap on API spend for this run, in US dollars.
    #[arg(long, value_name = "USD", value_parser = dollars)]
    pub max_dollars: Option<f64>,
    /// Price of `--model` per million prompt tokens, in US dollars. A model that is not on this
    /// machine and not in the built-in price table is refused without it.
    #[arg(long, value_name = "USD", value_parser = rate, requires = "price_out")]
    pub price_in: Option<f64>,
    /// Price of `--model` per million completion tokens, in US dollars.
    #[arg(long, value_name = "USD", value_parser = rate, requires = "price_in")]
    pub price_out: Option<f64>,
    /// Frontier model for Skeptics and crossover; the swarm model stays the cheap Scout model. It
    /// must be in the built-in price table.
    #[arg(long, value_name = "MODEL")]
    pub hybrid_frontier: Option<String>,
}

impl BackendArgs {
    /// A server on this machine: `endpoint`, or the first one `probe` finds.
    pub fn local(endpoint: Option<String>) -> Self {
        Self {
            provider: ProviderArg::Local,
            endpoint,
            api_key_env: None,
            max_dollars: None,
            price_in: None,
            price_out: None,
            hybrid_frontier: None,
        }
    }
}

fn dollars(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err("a positive number of dollars".to_owned()),
    }
}

fn rate(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err("dollars per million tokens, 0 or more".to_owned()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProviderArg {
    Local,
    Openrouter,
    Sarvam,
    Openai,
    Together,
    Fireworks,
    Custom,
}

/// `templates/*.yaml`. Only executable templates run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TemplateArg {
    DbDiscovery,
    ClassicalMl,
    PretrainResearch,
    LoraResearch,
    RlEnv,
}

impl TemplateArg {
    pub const fn name(self) -> &'static str {
        match self {
            Self::DbDiscovery => "db-discovery",
            Self::ClassicalMl => "classical-ml",
            Self::PretrainResearch => "pretrain-research",
            Self::LoraResearch => "lora-research",
            Self::RlEnv => "rl-env",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RouteArg {
    Auto,
    Gepa,
    Rft,
    Grpo,
    Tabular,
}

#[derive(Debug, Args)]
pub struct SpecializeArgs {
    pub data: PathBuf,
    #[arg(long)]
    pub target: String,
    /// Overrides the inferred task type (FR-061).
    #[arg(long)]
    pub task: Option<String>,
    #[arg(long)]
    pub group: Option<String>,
    #[arg(long)]
    pub time: Option<String>,
    #[arg(long, value_enum, default_value_t = RouteArg::Auto)]
    pub route: RouteArg,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long)]
    pub audit_only: bool,
    #[arg(long)]
    pub yes: bool,
    /// Accepts non-commercial weight terms (FR-067). Recorded in the receipt.
    #[arg(long)]
    pub accept_license: bool,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TierArg {
    Auto,
    #[value(name = "0")]
    Zero,
    #[value(name = "1")]
    One,
    #[value(name = "2")]
    Two,
    #[value(name = "3")]
    Three,
}

#[derive(Debug, Args)]
pub struct TrainArgs {
    #[arg(long, num_args = 1.., required_unless_present_any = ["resume", "rollback"])]
    pub from_runs: Vec<String>,
    #[arg(long, value_name = "TRAIN_ID", conflicts_with = "from_runs")]
    pub resume: Option<String>,
    /// Reactivates the adapter that was active before the current one (FR-077).
    #[arg(long, conflicts_with_all = ["from_runs", "resume"])]
    pub rollback: bool,
    #[arg(long, value_enum, default_value_t = TierArg::Auto)]
    pub tier: TierArg,
    #[arg(long)]
    pub model: Option<String>,
    /// Lets Tier 2 start without a certified Tier 1 adapter.
    #[arg(long)]
    pub from_base: bool,
    /// Tier 4. `--cluster` alone means `lan`.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "lan")]
    pub cluster: Option<ClusterArg>,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ClusterArg {
    /// Mode A: rollouts on paired nodes, one trainer.
    Lan,
    /// Mode B: data-parallel LoRA over Thunderbolt 5. Checks the mesh and writes its hostfile;
    /// the training itself is not in this version and is refused.
    Jaccl,
}

#[derive(Debug, Args)]
pub struct CompileArgs {
    #[arg(required_unless_present = "check")]
    pub run_id: Option<String>,
    #[arg(long, required_unless_present = "check")]
    pub finding: Option<String>,
    #[arg(short, long, requires = "run_id")]
    pub output: Option<PathBuf>,
    #[arg(long, value_name = "PROGRAM", conflicts_with = "run_id")]
    pub check: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct WatchArgs {
    pub program: PathBuf,
    #[arg(long)]
    pub cron: Option<String>,
    #[arg(long, conflicts_with = "cron")]
    pub once: bool,
    /// Prints the calibration history and exits.
    #[arg(long, conflicts_with_all = ["cron", "once"])]
    pub ledger: bool,
}

#[derive(Debug, Subcommand)]
pub enum ClusterCommand {
    /// Start pairing and print a one-time join code.
    Init,
    Join {
        coordinator: String,
        #[arg(long)]
        code: String,
    },
    Status,
    #[command(subcommand)]
    Jaccl(JacclCommand),
}

/// Exit 5 when a check fails (FR-083).
#[derive(Debug, Subcommand)]
pub enum JacclCommand {
    /// Check cabling and RDMA, print the hostfile. `train --cluster jaccl` runs it too.
    Plan {
        /// Output of `mlx.distributed_config --over thunderbolt --backend jaccl --output <file>`.
        #[arg(long, value_name = "FILE")]
        hostfile: Option<PathBuf>,
    },
    /// Mode C: serve a model that fits no single node, for inference.
    Launch {
        #[arg(long)]
        model: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProfileArg {
    Gate,
    /// `dev` with the 30-minute soak of NFR-003.
    Nightly,
    Dev,
    Smoke,
}

#[derive(Debug, Args)]
pub struct SuiteArgs {
    #[arg(long, value_enum, default_value_t = ProfileArg::Dev)]
    pub profile: ProfileArg,
    /// Continue an interrupted attempt from committed trials.
    #[arg(long)]
    pub resume: bool,
    /// Print token, time, disk and dollar ceilings, then exit.
    #[arg(long)]
    pub estimate: bool,
}

/// `bench b1` and `bench all`: the suite, plus the model of the swarm arms.
#[derive(Debug, Args)]
pub struct B1Args {
    #[command(flatten)]
    pub suite: SuiteArgs,
    /// Without `--endpoint` or a cloud preset, `b1` runs a scripted model (smoke and dev only).
    #[arg(long)]
    pub model: Option<String>,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum HalfArg {
    A,
    B,
}

/// `06` §7.
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Fetch, verify and lock datasets, models and generator output.
    Lock,
    B1(B1Args),
    B2 {
        #[command(flatten)]
        suite: SuiteArgs,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long)]
        model: Option<String>,
    },
    B3 {
        #[command(flatten)]
        suite: SuiteArgs,
        #[arg(long, value_enum)]
        track: Option<HalfArg>,
    },
    B4(SuiteArgs),
    B5 {
        #[command(flatten)]
        suite: SuiteArgs,
        #[arg(long, value_enum)]
        part: Option<HalfArg>,
        #[arg(long, value_name = "FILE")]
        nodes: Option<PathBuf>,
    },
    /// Every suite this host class can run, in dependency order.
    All(B1Args),
    /// Model-free part of `b4`, used in CI.
    Systems {
        #[arg(long, value_enum, default_value_t = ProfileArg::Dev)]
        profile: ProfileArg,
    },
    /// Recompute a receipt's metrics from its raw trials.
    Verify {
        receipt: PathBuf,
    },
    /// Go or no-go over all receipts. Runs no benchmark.
    Gate {
        #[arg(long)]
        release: String,
    },
}
```

Two hidden first arguments are handled in `main` before `clap`, so they are not part of this surface: `__sandbox-worker` (SBX-12), and `__scaffold-gate`, which links every heavy dependency and runs the memory load of `07` section 7.4. The second one is removed with the scaffold stubs.

### Wiring

`crates/localrsi-cli/src/discover.rs` type-checks against the surfaces above and shows the one place where the Vault changes hands. It is an example of the wiring, not a frozen contract. `main.rs` installs the one TLS provider for `sqlx`, `reqwest`, `object_store` and `tonic` (without it the first TLS connection panics), and declares `monty_alloc::LimitedAllocator` as the global allocator, which makes the memory limit effective in the sandbox worker (SBX-03).

**`crates/localrsi-cli/src/discover.rs`**

```rust
//! `discover`, from `Connect` to `Report`.

use std::{num::NonZeroUsize, path::PathBuf, sync::Arc};

use localrsi_data_fabric as fabric;
use localrsi_types::{
    hardware::{HostPort, HostSample},
    id::{ContentHash, RunId},
    redact::Redactor,
    sandbox::SandboxExecutor,
    store::NewRun,
    swarm::{RunConfig, RunPhase, RunReceipt, SwarmConfig, SwarmEvent},
    time::{Clock, UnixMillis},
    verify::Verifier,
};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> UnixMillis {
        let elapsed = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        UnixMillis(i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
    }
}

/// Process and system values come from `localrsi-probe`, data-plane bytes from the fabric and the
/// observatory. `account` holds what the process owned before and after it opened its source, and
/// the most that the data plane has held (`08` section 7.3).
struct HostMonitor {
    data_plane: fabric::DataPlane,
    account: Mutex<Option<Account>>,
}

impl HostPort for HostMonitor {
    fn sample(&self) -> HostSample {
        let sample = localrsi_probe::sample_host();
        let observatory = localrsi_tui::resident_bytes();
        let held = observatory + self.data_plane.resident_bytes();
        let peak = observatory + self.data_plane.take_peak_bytes();
        HostSample {
            data_plane_bytes: self.settle(&sample, held, peak),
            ..sample
        }
    }

    fn limit_memo(&self, percent: u8) {
        self.data_plane.limit_memo(percent);
    }
}

pub async fn discover(
    config: SwarmConfig,
    source: fabric::SourceConfig,
    model: localrsi_types::inference::ModelDescriptor,
    project_dir: PathBuf,
    cancel: CancellationToken,
) -> anyhow::Result<RunReceipt> {
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let redactor: Arc<dyn Redactor> = Arc::new(localrsi_redact::ByteRedactor);
    let verifier: Arc<dyn Verifier> = Arc::new(localrsi_verifier::StandardVerifier);
    let sandbox: Arc<dyn SandboxExecutor> = Arc::new(localrsi_sandbox::WorkerSandbox::new(
        std::env::current_exe()?,
        NonZeroUsize::MIN,
    ));

    let run = RunConfig::Discover {
        config: Box::new(config.clone()),
    };
    let config_hash = ContentHash::of_json("localrsi.config.v1", &run)?;
    let run_id = RunId::derive(&[
        &config_hash.0,
        &config.seed.to_le_bytes(),
        &0u32.to_le_bytes(),
    ]);
    let stores = localrsi_swarm::open_sqlite(&project_dir, run_id, clock.clone()).await?;
    stores
        .runs
        .create_run(&NewRun {
            run_id,
            config: run,
            config_hash,
            code_version: env!("CARGO_PKG_VERSION").to_owned(),
        })
        .await?;
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;

    let open = fabric::open(
        source,
        fabric::FabricDeps {
            redactor: redactor.clone(),
            sandbox: sandbox.clone(),
            clock: clock.clone(),
            memo: Some(stores.memo.clone()),
            memo_memory_bytes: 64 << 20,
        },
    )
    .await?;
    stores
        .runs
        .advance_phase(&lease, RunPhase::Connect, RunPhase::Seal)
        .await?;
    let split = open.propose_split(config.seed, config.split)?;
    let dataset = open.catalog().dataset_fingerprint;
    let sealed = open.seal(split, false).await?;
    anyhow::ensure!(
        // Strongest level first in the ordering.
        sealed.report.isolation <= config.min_isolation,
        "vault isolation is weaker than required"
    );
    stores
        .runs
        .seal(&lease, dataset, sealed.report.split_hash)
        .await?;

    let backend = localrsi_inference::connect(
        model,
        localrsi_inference::ConnectOptions {
            egress: config.egress,
            api_key: None,
            max_slots: 128,
            redactor: redactor.clone(),
        },
    )
    .await?;
    let mut nonce_key = [0u8; 32];
    getrandom::fill(&mut nonce_key)?;
    // The ticket moves into the gate here. No other value in this function can reach the vault,
    // and nothing is open yet.
    let gate = localrsi_swarm::Gate::new(
        sealed.vault,
        stores.clone(),
        lease.clone(),
        verifier.clone(),
    );
    let (events, observer) = broadcast::channel::<SwarmEvent>(1024);
    let (snapshots, snapshot_source) = localrsi_swarm::snapshot_channel(run_id);
    let (control, commands) = localrsi_swarm::command_channel();
    let tui = tokio::spawn(localrsi_tui::run(
        run_id,
        stores.runs.clone(),
        Some(localrsi_tui::LiveView {
            events: observer,
            snapshots: snapshot_source,
            control,
            shutdown: Box::pin(cancel.child_token().cancelled_owned()),
        }),
    ));
    let receipt = localrsi_swarm::discover(
        config,
        localrsi_swarm::SwarmDeps {
            stores,
            lease,
            discovery: sealed.discovery,
            routes: vec![localrsi_swarm::Route {
                backend,
                adapter: None,
                max_lanes: 16,
                cost_milli: 1_000,
                falsify: true,
            }],
            sandbox,
            verifier,
            redactor,
            clock,
            // `before`: the footprint of the process before it opened the source.
            host: Arc::new(HostMonitor::new(sealed.data_plane, before)),
            nonce_key,
            events,
            snapshots,
            commands,
        },
        gate,
        cancel,
    )
    .await?;
    tui.await??;
    Ok(receipt)
}
```

---

## 6. Who implements what

| Trait | Implemented in | Used by | Fake for tests |
| :--- | :--- | :--- | :--- |
| `Clock` | `cli` | `swarm`, `data-fabric`, `cluster` | Fixed or stepped clock |
| `Redactor`, `RedactionStream` | `redact` | `data-fabric`, `inference`, `swarm` | The real one; it is pure |
| `DataSource` | `data-fabric` | Through `DiscoveryHandle`, `InnerHoldoutHandle`; program runner | In-memory batches keyed by SQL |
| `SealedVault` (`sql-vault`) | `data-fabric` | `swarm::Gate` only | Prepared `VaultEvidence` |
| `VaultTicket` (`sql-vault`) | `data-fabric` | `swarm::Gate` only | A ticket over prepared evidence that counts openings |
| `ControlPort`, `SnapshotSource` | `swarm` | `tui`, `cli` | A recording port; a fixed snapshot |
| `HostPort` | `cli` | `swarm` | Fixed samples |
| `SandboxExecutor` | `sandbox` | `swarm`, `data-fabric` | Identity transform |
| `Verifier`, `Analytics` | `verifier` | `swarm`, `specialize` | The real one; it is pure |
| `VaultGate` | `swarm` | `specialize`, `cli` | Fixed certification |
| `Predictor` | `specialize` | `swarm::Gate` | Constant prediction |
| `InferenceBackend` | `inference` | `swarm`, `specialize`, `cluster` | `inference::fake(seed)` |
| `HardwareProbe`, `TierPlanner` | `probe` | `cli`, `specialize` | Fixed profile |
| `RunStore` | `swarm` | `swarm`, `specialize`, `tui`, `cli` | SQLite in a temporary directory |
| `VaultLedger`, `MemoStore`, `PredictionLedger`, `ProjectStore` | `swarm` | `swarm`, `data-fabric`, `specialize`, `cluster` | Same |
| `SidecarHost`, `SidecarSession` | `data-fabric` | `specialize` | Scripted replies |
| `TrainerBackend` | `specialize` | `specialize` | Deterministic loss curve |
| `RolloutPool` | `specialize` (local), `cluster` (LAN) | `specialize` | Over `inference::fake` |

Because `specialize` and `cluster` see stores, sidecars and backends only as traits, no crate in layer 1 waits for one in layer 2. After the scaffold commit, these can start on the same day: `redact`, `sql-vault`, `sandbox`, `verifier`, `probe`, `tui`, `inference`, `swarm` (stores first), `cluster`, `specialize`. `data-fabric` needs `sql-vault::SealPolicy` to return real SQL before its integration tests pass.

---

## 7. Storage

### 7.1 Tables

| Table | File | One row per | Mutable |
| :--- | :--- | :--- | :--- |
| `runs` | `state.db` | Run: phase, status, M, budget, lease | Yes |
| `blobs` | `state.db` | Distinct redacted content | Insert only |
| `agents`, `agent_messages` | `state.db` | Trajectory; message | State; insert only |
| `steps` | `state.db` | Effect: intent, attempt, outcome, cost | Until finished |
| `step_attempts` | `state.db` | Request of an open model step that a provider may bill, under an ID that is never used again | Cost, once; deleted with the end of the step |
| `program_crashes` | `state.db` | Program that has killed a sandbox worker | Count, only up |
| `run_events` | `state.db` | Event | **Append-only** |
| `hypotheses` | `state.db` | Counted hypothesis | Status; **no delete** |
| `archive_cells` | `state.db` | MAP-Elites cell | Yes |
| `verification_receipts` | `state.db` | Receipt | Insert only |
| `freezes`, `vault_certificates` | `state.db` | Commitment; certificate | **Append-only** |
| `control_log`, `epochs` | `state.db` | Input event of the reducer; closed epoch | **Append-only** |
| `blackboard_cards` | `state.db` | Shared card | Until the freeze |
| `training_checkpoints`, `rollout_batches` | `state.db` | Checkpoint; batch | Insert only; state |
| `vault_charges` | `vault-ledger.db` | Charge against a Vault | **Append-only** |
| `vault_tests` | `vault-ledger.db` | Hypothesis that a charge stands for | **Append-only** |
| `former_lineages` | `vault-ledger.db` | Lineage that an earlier version gave to the same data, or that the same rows have under other columns | **Append-only** |
| `populations` | `vault-ledger.db` | Sample of the rows behind a lineage, as hashes | **Append-only** |
| `population_links` | `vault-ledger.db` | Verdict that two lineages have the same rows or cannot be told apart, with the version of the rule | **Append-only** |
| `sql_memo` | `memo.db` | Cached Discovery result | Disposable |
| `programs`, `adapters`, `cluster_nodes` | `project.db` | Program; adapter; paired node | Yes |
| `predictions`, `prediction_outcomes` | `project.db` | Prediction; outcome | **Append-only** |

"Append-only" is enforced by triggers. Once a run has a freeze, triggers also refuse new rows in `agents`, `steps`, `hypotheses`, `archive_cells` and `blackboard_cards` (CP-77).

### 7.2 SQLite

**`crates/localrsi-swarm/migrations/state/0001_init.sql`**

```sql
-- runs/<run_id>/state.db: one run per file.

CREATE TABLE runs (
    run_id               BLOB    NOT NULL PRIMARY KEY CHECK (length(run_id) = 16),
    command              TEXT    NOT NULL CHECK (command IN ('discover', 'specialize', 'train')),
    config_json          TEXT    NOT NULL CHECK (json_valid(config_json)),
    config_hash          BLOB    NOT NULL CHECK (length(config_hash) = 32),
    code_version         TEXT    NOT NULL,
    phase                TEXT    NOT NULL CHECK (phase IN
                             ('connect', 'seal', 'profile', 'scout', 'challenge', 'freeze', 'gate', 'report')),
    status               TEXT    NOT NULL CHECK (status IN
                             ('running', 'paused', 'completed', 'failed', 'cancelled')),
    dataset_fingerprint  BLOB    CHECK (length(dataset_fingerprint) = 32),
    split_hash           BLOB    CHECK (length(split_hash) = 32),
    m_run                INTEGER NOT NULL DEFAULT 0 CHECK (m_run >= 0),
    max_spend_microusd   INTEGER CHECK (max_spend_microusd >= 0),
    max_tokens           INTEGER CHECK (max_tokens >= 0),
    spend_settled        INTEGER NOT NULL DEFAULT 0 CHECK (spend_settled >= 0),
    spend_reserved       INTEGER NOT NULL DEFAULT 0 CHECK (spend_reserved >= 0),
    tokens_settled       INTEGER NOT NULL DEFAULT 0 CHECK (tokens_settled >= 0),
    tokens_reserved      INTEGER NOT NULL DEFAULT 0 CHECK (tokens_reserved >= 0),
    last_seq             INTEGER NOT NULL DEFAULT 0,
    lease_owner          TEXT,
    lease_epoch          INTEGER NOT NULL DEFAULT 0,
    lease_expires_ms     INTEGER NOT NULL DEFAULT 0,
    created_ms           INTEGER NOT NULL,
    updated_ms           INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- Redacted, content-addressed bytes: messages, results, receipts too large for a column.
CREATE TABLE blobs (
    blob_hash  BLOB    NOT NULL PRIMARY KEY CHECK (length(blob_hash) = 32),
    codec      TEXT    NOT NULL CHECK (codec IN ('raw', 'zstd')),
    raw_bytes  INTEGER NOT NULL CHECK (raw_bytes >= 0),
    body       BLOB    NOT NULL
) STRICT;

CREATE TABLE agents (
    agent_id     BLOB    NOT NULL PRIMARY KEY CHECK (length(agent_id) = 16),
    run_id       BLOB    NOT NULL REFERENCES runs (run_id),
    role         TEXT    NOT NULL CHECK (role IN ('scout', 'skeptic')),
    island       INTEGER NOT NULL CHECK (island >= 0),
    phase        TEXT    NOT NULL CHECK (phase IN
                     ('ready', 'awaiting_model', 'awaiting_tool', 'awaiting_verifier', 'finished',
                      'budget_exhausted', 'quarantined', 'failed', 'cancelled')),
    next_step    INTEGER NOT NULL DEFAULT 0 CHECK (next_step >= 0),
    tool_calls   INTEGER NOT NULL DEFAULT 0 CHECK (tool_calls >= 0),
    tokens_used  INTEGER NOT NULL DEFAULT 0 CHECK (tokens_used >= 0),
    target       BLOB    CHECK (length(target) = 16)
) STRICT, WITHOUT ROWID;
CREATE INDEX agents_by_phase ON agents (run_id, phase);

-- AgentSnapshot.transcript, append-only.
CREATE TABLE agent_messages (
    agent_id   BLOB    NOT NULL REFERENCES agents (agent_id),
    position   INTEGER NOT NULL CHECK (position >= 0),
    blob_hash  BLOB    NOT NULL REFERENCES blobs (blob_hash),
    PRIMARY KEY (agent_id, position)
) STRICT, WITHOUT ROWID;

CREATE TABLE steps (
    step_id            BLOB    NOT NULL PRIMARY KEY CHECK (length(step_id) = 16),
    run_id             BLOB    NOT NULL REFERENCES runs (run_id),
    agent_id           BLOB    NOT NULL REFERENCES agents (agent_id),
    step_index         INTEGER NOT NULL CHECK (step_index >= 0),
    kind               TEXT    NOT NULL CHECK (kind IN ('model', 'sql', 'transform', 'verify')),
    input_hash         BLOB    NOT NULL CHECK (length(input_hash) = 32),
    state              TEXT    NOT NULL CHECK (state IN ('started', 'ok', 'error', 'quarantined')),
    attempt            INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    reserved_spend     INTEGER NOT NULL DEFAULT 0 CHECK (reserved_spend >= 0),
    reserved_tokens    INTEGER NOT NULL DEFAULT 0 CHECK (reserved_tokens >= 0),
    output_hash        BLOB    REFERENCES blobs (blob_hash),
    error_json         TEXT    CHECK (json_valid(error_json)),
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    cached_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    spend              INTEGER NOT NULL DEFAULT 0 CHECK (spend >= 0),
    started_ms         INTEGER NOT NULL,
    finished_ms        INTEGER,
    CHECK ((state = 'ok') = (output_hash IS NOT NULL)),
    CHECK ((state = 'error') = (error_json IS NOT NULL)),
    CHECK ((state = 'started') = (finished_ms IS NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX steps_by_agent ON steps (agent_id, step_index);
CREATE INDEX steps_open ON steps (run_id) WHERE state = 'started';

CREATE TABLE run_events (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    seq        INTEGER NOT NULL CHECK (seq >= 1),
    at_ms      INTEGER NOT NULL,
    event      TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (json_valid(body_json)),
    PRIMARY KEY (run_id, seq)
) STRICT, WITHOUT ROWID;

CREATE TABLE hypotheses (
    hypothesis_id   BLOB    NOT NULL PRIMARY KEY CHECK (length(hypothesis_id) = 16),
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    ordinal         INTEGER NOT NULL CHECK (ordinal >= 1),
    claim_hash      BLOB    CHECK (length(claim_hash) = 32),
    claim_json      TEXT    CHECK (json_valid(claim_json)),
    claim_version   INTEGER CHECK (claim_version >= 1),
    status          TEXT    NOT NULL CHECK (status IN
                        ('implicit', 'registered', 'unsupported', 'candidate', 'refuted', 'survived', 'finalist',
                         'certified', 'vault_rejected', 'abandoned')),
    island          INTEGER,
    author          BLOB    REFERENCES agents (agent_id),
    p_log10         REAL    CHECK (p_log10 <= 0),
    effect          REAL,
    candidate_json  TEXT    CHECK (json_valid(candidate_json)),
    UNIQUE (run_id, ordinal),
    -- An implicit comparison (spec 05, MT-04) counts toward M but has no claim of its own.
    CHECK ((status = 'implicit') = (claim_hash IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_json IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_version IS NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10);

CREATE TABLE archive_cells (
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    island          INTEGER NOT NULL CHECK (island >= 0),
    entity          TEXT    NOT NULL,
    measure_family  TEXT    NOT NULL,
    method          TEXT    NOT NULL,
    effect_band     INTEGER NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    elite           BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score           REAL    NOT NULL,
    visits          INTEGER NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band)
) STRICT, WITHOUT ROWID;

CREATE TABLE verification_receipts (
    receipt_hash    BLOB    NOT NULL PRIMARY KEY CHECK (length(receipt_hash) = 32),
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    kind            TEXT    NOT NULL CHECK (kind IN
                        ('query', 'transform', 'falsification', 'grounding', 'reward', 'certification',
                         'comparison', 'run', 'dataset_audit', 'adapter_promotion')),
    subject         BLOB    REFERENCES hypotheses (hypothesis_id),
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    body_json       TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms      INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX receipts_by_subject ON verification_receipts (subject, kind);
CREATE UNIQUE INDEX one_certification_per_run ON verification_receipts (run_id) WHERE kind = 'certification';
CREATE UNIQUE INDEX one_comparison_per_run ON verification_receipts (run_id) WHERE kind = 'comparison';
CREATE UNIQUE INDEX one_run_receipt ON verification_receipts (run_id) WHERE kind = 'run';

-- At most one commitment per run.
CREATE TABLE freezes (
    run_id       BLOB    NOT NULL PRIMARY KEY REFERENCES runs (run_id),
    freeze_hash  BLOB    NOT NULL UNIQUE CHECK (length(freeze_hash) = 32),
    m_run        INTEGER NOT NULL CHECK (m_run >= 0),
    finalists    INTEGER NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    body_json    TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms   INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TABLE vault_certificates (
    run_id            BLOB    NOT NULL REFERENCES runs (run_id),
    hypothesis_id     BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    freeze_hash       BLOB    NOT NULL REFERENCES freezes (freeze_hash),
    certificate_hash  BLOB    NOT NULL UNIQUE CHECK (length(certificate_hash) = 32),
    schema_version    INTEGER NOT NULL CHECK (schema_version >= 1),
    look              INTEGER NOT NULL CHECK (look >= 1),
    vault_rank        INTEGER NOT NULL CHECK (vault_rank >= 1),
    denominator       INTEGER NOT NULL CHECK (denominator >= vault_rank),
    -- The p-value that entered the correction. 0 (p = 1) for the three verdicts below.
    p_used_log10      REAL    NOT NULL CHECK (p_used_log10 <= 0),
    p_adjusted_log10  REAL    NOT NULL CHECK (p_adjusted_log10 <= 0),
    verdict           TEXT    NOT NULL CHECK (verdict IN
                          ('certified', 'falsified', 'not_significant', 'effect_mismatch', 'insufficient_data')),
    body_json         TEXT    NOT NULL CHECK (json_valid(body_json)),
    PRIMARY KEY (run_id, hypothesis_id),
    CHECK (p_adjusted_log10 >= p_used_log10),
    CHECK (verdict NOT IN ('falsified', 'effect_mismatch', 'insufficient_data') OR p_used_log10 = 0)
) STRICT, WITHOUT ROWID;

CREATE TABLE training_checkpoints (
    run_id         BLOB    NOT NULL REFERENCES runs (run_id),
    job_id         BLOB    NOT NULL CHECK (length(job_id) = 16),
    step           INTEGER NOT NULL CHECK (step >= 0),
    adapter_hash   BLOB    NOT NULL CHECK (length(adapter_hash) = 32),
    schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
    body_json      TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms     INTEGER NOT NULL,
    PRIMARY KEY (run_id, job_id, step)
) STRICT, WITHOUT ROWID;

CREATE TABLE rollout_batches (
    batch_id         BLOB    NOT NULL PRIMARY KEY CHECK (length(batch_id) = 16),
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    node_id          BLOB    NOT NULL CHECK (length(node_id) = 16),
    adapter_version  INTEGER NOT NULL CHECK (adapter_version >= 0),
    rollouts         INTEGER NOT NULL CHECK (rollouts >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('accepted', 'consumed', 'stale')),
    consumed_step    INTEGER,
    blob_hash        BLOB    NOT NULL REFERENCES blobs (blob_hash),
    received_ms      INTEGER NOT NULL,
    CHECK ((state = 'consumed') = (consumed_step IS NOT NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX rollout_batches_ready ON rollout_batches (run_id, adapter_version) WHERE state = 'accepted';

CREATE TRIGGER run_events_no_update BEFORE UPDATE ON run_events
BEGIN SELECT RAISE(ABORT, 'run_events is append-only'); END;
CREATE TRIGGER run_events_no_delete BEFORE DELETE ON run_events
BEGIN SELECT RAISE(ABORT, 'run_events is append-only'); END;
CREATE TRIGGER freezes_no_update BEFORE UPDATE ON freezes
BEGIN SELECT RAISE(ABORT, 'freezes is append-only'); END;
CREATE TRIGGER freezes_no_delete BEFORE DELETE ON freezes
BEGIN SELECT RAISE(ABORT, 'freezes is append-only'); END;
CREATE TRIGGER vault_certificates_no_update BEFORE UPDATE ON vault_certificates
BEGIN SELECT RAISE(ABORT, 'vault_certificates is append-only'); END;
CREATE TRIGGER vault_certificates_no_delete BEFORE DELETE ON vault_certificates
BEGIN SELECT RAISE(ABORT, 'vault_certificates is append-only'); END;
CREATE TRIGGER hypotheses_no_delete BEFORE DELETE ON hypotheses
BEGIN SELECT RAISE(ABORT, 'a registered hypothesis always counts toward M'); END;
```

**`crates/localrsi-swarm/migrations/state/0002_control_plane.sql`**

```sql
-- Spec 08. No released version has written `archive_cells`, so it is replaced, not converted.
DROP TABLE archive_cells;
CREATE TABLE archive_cells (
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    island           INTEGER NOT NULL CHECK (island >= 0),
    entity           TEXT    NOT NULL,
    measure_family   TEXT    NOT NULL,
    method           TEXT    NOT NULL,
    effect_band      INTEGER NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    complexity_band  INTEGER NOT NULL CHECK (complexity_band BETWEEN 0 AND 3),
    schema_version   INTEGER NOT NULL CHECK (schema_version >= 2),
    elite            BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score            REAL    NOT NULL,
    visits           INTEGER NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band, complexity_band)
) STRICT, WITHOUT ROWID;

ALTER TABLE agents ADD COLUMN archetype TEXT NOT NULL DEFAULT 'hypothesis_scout' CHECK (archetype IN
    ('hypothesis_scout', 'feature_engineer', 'anomaly_hunter', 'causal_prober', 'skeptic'));
ALTER TABLE agents ADD COLUMN rung INTEGER NOT NULL DEFAULT 0 CHECK (rung BETWEEN 0 AND 2);
ALTER TABLE agents ADD COLUMN stop_reason TEXT CHECK (stop_reason IN
    ('rung_pruned', 'novelty_stall', 'invalid_actions', 'security', 'invalidated', 'run_budget',
     'phase_ended', 'operator', 'shutdown'));

ALTER TABLE steps ADD COLUMN visible_epoch INTEGER CHECK (visible_epoch >= 0);
ALTER TABLE steps ADD COLUMN applied_epoch INTEGER CHECK (applied_epoch > visible_epoch);
ALTER TABLE steps ADD COLUMN tool_deadline INTEGER NOT NULL DEFAULT 0 CHECK (tool_deadline IN (0, 1));
-- PolicyTag of a model step.
ALTER TABLE steps ADD COLUMN base_weights_hash BLOB CHECK (length(base_weights_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_hash BLOB CHECK (length(adapter_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_version INTEGER NOT NULL DEFAULT 0 CHECK (adapter_version >= 0);
CREATE INDEX steps_by_epoch ON steps (run_id, applied_epoch, step_id) WHERE applied_epoch IS NOT NULL;

-- The input of the reducer. Replaying it rebuilds the state.
CREATE TABLE control_log (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    lsn        INTEGER NOT NULL CHECK (lsn >= 1),
    at_ms      INTEGER NOT NULL,
    epoch      INTEGER NOT NULL CHECK (epoch >= 1),
    kind       TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (json_valid(body_json)),
    chain      BLOB    NOT NULL CHECK (length(chain) = 32),
    PRIMARY KEY (run_id, lsn)
) STRICT, WITHOUT ROWID;

CREATE TABLE epochs (
    run_id         BLOB    NOT NULL REFERENCES runs (run_id),
    epoch          INTEGER NOT NULL CHECK (epoch >= 1),
    closed_lsn     INTEGER NOT NULL CHECK (closed_lsn >= 1),
    closed_by      TEXT    NOT NULL CHECK (closed_by IN ('turns', 'time', 'idle', 'phase', 'operator', 'memory')),
    turns          INTEGER NOT NULL CHECK (turns >= 0),
    -- Inputs that come from the machine (CP-19a).
    active_target  INTEGER NOT NULL CHECK (active_target >= 0),
    routes_up      INTEGER NOT NULL CHECK (routes_up >= 0),
    islands_held   INTEGER NOT NULL CHECK (islands_held >= 0),
    state_hash     BLOB    NOT NULL CHECK (length(state_hash) = 32),
    search_hash    BLOB    NOT NULL CHECK (length(search_hash) = 32),
    PRIMARY KEY (run_id, epoch)
) STRICT, WITHOUT ROWID;

CREATE TABLE blackboard_cards (
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    card_id          BLOB    NOT NULL CHECK (length(card_id) = 16),
    partition        TEXT    NOT NULL CHECK (partition IN ('discovery', 'fit')),
    kind             TEXT    NOT NULL CHECK (kind IN
                         ('etl_outage', 'confounder', 'leaky_column', 'dead_join', 'null_area', 'verified')),
    body_json        TEXT    NOT NULL CHECK (json_valid(body_json) AND length(body_json) <= 512),
    receipt_hash     BLOB    NOT NULL REFERENCES verification_receipts (receipt_hash),
    island           INTEGER NOT NULL CHECK (island >= 0),
    support          INTEGER NOT NULL CHECK (support >= 1),
    created_epoch    INTEGER NOT NULL CHECK (created_epoch >= 1),
    confirmed_epoch  INTEGER NOT NULL CHECK (confirmed_epoch >= created_epoch),
    evicted_epoch    INTEGER,
    PRIMARY KEY (run_id, card_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER control_log_no_update BEFORE UPDATE ON control_log
BEGIN SELECT RAISE(ABORT, 'control_log is append-only'); END;
CREATE TRIGGER control_log_no_delete BEFORE DELETE ON control_log
BEGIN SELECT RAISE(ABORT, 'control_log is append-only'); END;
CREATE TRIGGER epochs_no_update BEFORE UPDATE ON epochs
BEGIN SELECT RAISE(ABORT, 'epochs is append-only'); END;
CREATE TRIGGER epochs_no_delete BEFORE DELETE ON epochs
BEGIN SELECT RAISE(ABORT, 'epochs is append-only'); END;

-- After the freeze nothing new may enter the search (CP-77). Status updates of existing
-- hypotheses stay possible. An upsert of an existing row also fires BEFORE INSERT, hence the
-- second condition.
CREATE TRIGGER hypotheses_closed BEFORE INSERT ON hypotheses
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
 AND NOT EXISTS (SELECT 1 FROM hypotheses WHERE hypothesis_id = NEW.hypothesis_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: M is final'); END;
CREATE TRIGGER agents_closed BEFORE INSERT ON agents
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
 AND NOT EXISTS (SELECT 1 FROM agents WHERE agent_id = NEW.agent_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: no new agent'); END;
CREATE TRIGGER steps_closed BEFORE INSERT ON steps
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: no new step'); END;
CREATE TRIGGER archive_closed BEFORE INSERT ON archive_cells
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: archive is final'); END;
CREATE TRIGGER cards_closed BEFORE INSERT ON blackboard_cards
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: blackboard is closed'); END;

-- A freeze of a discovery run needs a quiet run and the exact count (CP-84). A specializer
-- comparison has no hypotheses and is not checked here.
CREATE TRIGGER freezes_need_quiet BEFORE INSERT ON freezes
WHEN (SELECT command FROM runs WHERE run_id = NEW.run_id) = 'discover'
 AND (EXISTS (SELECT 1 FROM steps WHERE run_id = NEW.run_id AND state = 'started')
      OR NEW.m_run <> (SELECT COUNT(*) FROM hypotheses WHERE run_id = NEW.run_id)
      OR NEW.m_run <> (SELECT m_run FROM runs WHERE run_id = NEW.run_id))
BEGIN SELECT RAISE(ABORT, 'open steps or wrong M at the freeze'); END;
```

**`crates/localrsi-swarm/migrations/state/0003_control_commands.sql`**

```sql
-- CP-161: every answer to an operator command, written in the transaction of the command. The
-- reducer keeps the newest 64 as a cache. A repeat of an ID gets the stored answer, and the same
-- ID with another payload is refused.
CREATE TABLE control_commands (
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    actor           TEXT    NOT NULL CHECK (actor IN ('tui', 'signal', 'governor')),
    -- The 64 bits of the unsigned ID.
    command_id      INTEGER NOT NULL,
    payload_digest  BLOB    NOT NULL CHECK (length(payload_digest) = 32),
    ack_json        TEXT    NOT NULL CHECK (json_valid(ack_json)),
    PRIMARY KEY (run_id, actor, command_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER control_commands_no_update BEFORE UPDATE ON control_commands
BEGIN SELECT RAISE(ABORT, 'control_commands is append-only'); END;
CREATE TRIGGER control_commands_no_delete BEFORE DELETE ON control_commands
BEGIN SELECT RAISE(ABORT, 'control_commands is append-only'); END;
```

**`crates/localrsi-swarm/migrations/state/0004_step_attempts.sql`**

```sql
-- `11f`, H-4: the tries of a model turn that a provider may bill. A row is on disk before the
-- request leaves, so a crash cannot hide a try behind the single reservation of its step. The
-- batch that records the end of the turn deletes the rows, because it has the real cost.
CREATE TABLE step_attempts (
    step_id             BLOB    NOT NULL REFERENCES steps (step_id),
    attempt             INTEGER NOT NULL CHECK (attempt >= 1),
    run_id              BLOB    NOT NULL REFERENCES runs (run_id),
    -- The most that the try can cost.
    reserved_micro_usd  INTEGER NOT NULL CHECK (reserved_micro_usd >= 0),
    -- What it did cost. NULL while nobody knows, and then the reservation counts.
    billed_micro_usd    INTEGER CHECK (billed_micro_usd >= 0),
    started_ms          INTEGER NOT NULL,
    PRIMARY KEY (step_id, attempt)
) STRICT, WITHOUT ROWID;
```

**`crates/localrsi-swarm/migrations/state/0005_attempt_ids.sql`**

```sql
-- `11f`, H-4: a try is named by a number that its run never gives again. A cost can arrive after
-- the rows of its turn were deleted, and the number of the row in its step was then the number of
-- a try of the next turn, which got the cost of another request.
CREATE TABLE step_attempts_by_id (
    attempt_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    step_id             BLOB    NOT NULL REFERENCES steps (step_id),
    run_id              BLOB    NOT NULL REFERENCES runs (run_id),
    -- The most that the try can cost.
    reserved_micro_usd  INTEGER NOT NULL CHECK (reserved_micro_usd >= 0),
    -- What it did cost. NULL while nobody knows, and then the reservation counts.
    billed_micro_usd    INTEGER CHECK (billed_micro_usd >= 0),
    started_ms          INTEGER NOT NULL
) STRICT;

INSERT INTO step_attempts_by_id (step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms)
SELECT step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms
FROM step_attempts ORDER BY started_ms, step_id, attempt;

DROP TABLE step_attempts;
ALTER TABLE step_attempts_by_id RENAME TO step_attempts;
CREATE INDEX step_attempts_step ON step_attempts (step_id);
```

**`crates/localrsi-swarm/migrations/state/0006_program_crashes.sql`**

```sql
-- `11f`, P2-L2: a program that has killed two workers is blocked (FR-032). The first crash was only in
-- the memory of the process, so a run that was resumed gave each program another one.
CREATE TABLE program_crashes (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    code_hash  BLOB    NOT NULL CHECK (length(code_hash) = 32),
    crashes    INTEGER NOT NULL CHECK (crashes > 0),
    last_ms    INTEGER NOT NULL,
    PRIMARY KEY (run_id, code_hash)
) STRICT, WITHOUT ROWID;
```

**`crates/localrsi-swarm/migrations/state/0007_indexes_of_a_commit.sql`**

```sql
-- `11f`, section 11 (SYS-7): every turn changes the phase of an agent a few times and registers the
-- groups of its queries, so these two indexes were a sixth of the pages of a commit.
-- No reader needs the first one: the agents of a run are at most a few thousand rows.
DROP INDEX agents_by_phase;
-- Nobody asks for the rows that only count for M (`implicit`), and nearly all rows are such ones.
DROP INDEX hypotheses_by_status;
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10) WHERE status <> 'implicit';
```

**`crates/localrsi-swarm/migrations/vault_ledger/0001_init.sql`**

```sql
-- .localrsi/vault-ledger.db: append-only, shared by every run in the project.

CREATE TABLE vault_charges (
    charge_id          INTEGER PRIMARY KEY,
    freeze_hash        BLOB    NOT NULL UNIQUE CHECK (length(freeze_hash) = 32),
    run_id             BLOB    NOT NULL CHECK (length(run_id) = 16),
    vault_fingerprint  BLOB    NOT NULL CHECK (length(vault_fingerprint) = 32),
    lineage            BLOB    NOT NULL CHECK (length(lineage) = 32),
    range_start_ms     INTEGER,
    range_end_ms       INTEGER,
    m_run              INTEGER NOT NULL CHECK (m_run >= 0),
    -- 0 means the vault stayed closed: m_run still counts, the charge is not a use.
    finalists          INTEGER NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    m_prior            INTEGER NOT NULL CHECK (m_prior >= 0),
    uses_prior         INTEGER NOT NULL CHECK (uses_prior >= 0),
    ledger_new         INTEGER NOT NULL CHECK (ledger_new IN (0, 1)),
    charged_ms         INTEGER NOT NULL,
    CHECK ((range_start_ms IS NULL) = (range_end_ms IS NULL)),
    CHECK (range_start_ms <= range_end_ms)
) STRICT;
CREATE INDEX vault_charges_by_lineage ON vault_charges (lineage);

CREATE TRIGGER vault_charges_no_update BEFORE UPDATE ON vault_charges
BEGIN SELECT RAISE(ABORT, 'vault_charges is append-only'); END;
CREATE TRIGGER vault_charges_no_delete BEFORE DELETE ON vault_charges
BEGIN SELECT RAISE(ABORT, 'vault_charges is append-only'); END;
```

**`crates/localrsi-swarm/migrations/vault_ledger/0002_manifest.sql`**

```sql
-- Which tests a charge stands for. Written in the transaction of the charge, before it.
CREATE TABLE vault_tests (
    freeze_hash    BLOB NOT NULL CHECK (length(freeze_hash) = 32)
                   REFERENCES vault_charges (freeze_hash) DEFERRABLE INITIALLY DEFERRED,
    hypothesis_id  BLOB NOT NULL CHECK (length(hypothesis_id) = 16),
    PRIMARY KEY (freeze_hash, hypothesis_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER vault_charges_counted BEFORE INSERT ON vault_charges
WHEN NEW.m_run <> (SELECT COUNT(*) FROM vault_tests WHERE freeze_hash = NEW.freeze_hash)
BEGIN SELECT RAISE(ABORT, 'm_run differs from the manifest'); END;
CREATE TRIGGER vault_tests_closed BEFORE INSERT ON vault_tests
WHEN EXISTS (SELECT 1 FROM vault_charges WHERE freeze_hash = NEW.freeze_hash)
BEGIN SELECT RAISE(ABORT, 'this freeze is already charged'); END;
CREATE TRIGGER vault_tests_no_update BEFORE UPDATE ON vault_tests
BEGIN SELECT RAISE(ABORT, 'vault_tests is append-only'); END;
CREATE TRIGGER vault_tests_no_delete BEFORE DELETE ON vault_tests
BEGIN SELECT RAISE(ABORT, 'vault_tests is append-only'); END;
```

**`crates/localrsi-swarm/migrations/vault_ledger/0003_former_lineages.sql`**

```sql
-- Up to version 0.1 a lineage was made of the source name and the schema. Renaming a directory
-- changed it, and M and the looks began again. The charges keep the lineage they were written
-- with. This table says which lineages of today they belong to.
CREATE TABLE former_lineages (
    lineage  BLOB NOT NULL CHECK (length(lineage) = 32),
    former   BLOB NOT NULL CHECK (length(former) = 32),
    PRIMARY KEY (lineage, former)
) STRICT, WITHOUT ROWID;
CREATE INDEX vault_charges_by_vault ON vault_charges (vault_fingerprint);

CREATE TRIGGER former_lineages_no_update BEFORE UPDATE ON former_lineages
BEGIN SELECT RAISE(ABORT, 'former_lineages is append-only'); END;
CREATE TRIGGER former_lineages_no_delete BEFORE DELETE ON former_lineages
BEGIN SELECT RAISE(ABORT, 'former_lineages is append-only'); END;
```

**`crates/localrsi-swarm/migrations/vault_ledger/0004_populations.sql`**

```sql
-- `11f`, H-2: a lineage is made of column names, so a new column began a new one, with M and the looks
-- at zero. A sketch is a sample of the rows behind a lineage, as hashes. When a source is sealed, its
-- sketches are compared with these, and `former_lineages` gets a row in both directions for each
-- lineage with the same rows.
CREATE TABLE populations (
    population_id  INTEGER PRIMARY KEY,
    lineage        BLOB    NOT NULL CHECK (length(lineage) = 32),
    sketch_hash    BLOB    NOT NULL CHECK (length(sketch_hash) = 32),
    sketch         BLOB    NOT NULL,
    UNIQUE (lineage, sketch_hash)
) STRICT;

CREATE TRIGGER populations_no_update BEFORE UPDATE ON populations
BEGIN SELECT RAISE(ABORT, 'populations is append-only'); END;
CREATE TRIGGER populations_no_delete BEFORE DELETE ON populations
BEGIN SELECT RAISE(ABORT, 'populations is append-only'); END;
```

**`crates/localrsi-swarm/migrations/vault_ledger/0005_population_links.sql`**

```sql
-- `11f`, H-2: which lineages were joined because of their rows, by which sketch and by which version of
-- the comparison. `not_excluded` means that nobody could tell whether the rows are the same: the
-- charges are carried over, because a count must never start again without a reason.
CREATE TABLE population_links (
    lineage        BLOB    NOT NULL CHECK (length(lineage) = 32),
    other          BLOB    NOT NULL CHECK (length(other) = 32),
    verdict        TEXT    NOT NULL CHECK (verdict IN ('same_rows', 'not_excluded')),
    -- Of the comparison, not of the sketch.
    version        INTEGER NOT NULL CHECK (version > 0),
    -- The earlier sketch that was compared.
    population_id  INTEGER NOT NULL REFERENCES populations (population_id),
    linked_ms      INTEGER NOT NULL,
    PRIMARY KEY (lineage, other)
) STRICT, WITHOUT ROWID;
CREATE INDEX former_lineages_by_former ON former_lineages (former);

-- A lineage that was charged before there were sketches. Nothing is known about its rows, so nothing
-- excludes that they are the ones of a lineage to come. A real sketch of the lineage replaces this one.
INSERT INTO populations (lineage, sketch_hash, sketch)
SELECT DISTINCT c.lineage, c.lineage, x'00' FROM vault_charges AS c
WHERE NOT EXISTS (SELECT 1 FROM populations AS p WHERE p.lineage = c.lineage);

CREATE TRIGGER population_links_no_update BEFORE UPDATE ON population_links
BEGIN SELECT RAISE(ABORT, 'population_links is append-only'); END;
CREATE TRIGGER population_links_no_delete BEFORE DELETE ON population_links
BEGIN SELECT RAISE(ABORT, 'population_links is append-only'); END;
```

**`crates/localrsi-swarm/migrations/memo/0001_init.sql`**

```sql
-- .localrsi/memo.db: disposable. Discovery results only; deleting the file is always safe.

CREATE TABLE sql_memo (
    memo_key    BLOB    NOT NULL PRIMARY KEY CHECK (length(memo_key) = 32),
    size_bytes  INTEGER NOT NULL CHECK (size_bytes = length(arrow_ipc)),
    -- Logical clock: max(last_used) + 1 at each access. No wall time.
    last_used   INTEGER NOT NULL,
    arrow_ipc   BLOB    NOT NULL
) STRICT;
CREATE INDEX sql_memo_lru ON sql_memo (last_used, size_bytes);
```

**`crates/localrsi-swarm/migrations/project/0001_init.sql`**

```sql
-- .localrsi/project.db: programs, prediction ledger, adapters, cluster membership.

CREATE TABLE programs (
    program_id       BLOB    NOT NULL PRIMARY KEY CHECK (length(program_id) = 16),
    finding          TEXT    NOT NULL,
    source_run_id    BLOB    NOT NULL CHECK (length(source_run_id) = 16),
    source_receipt   BLOB    NOT NULL CHECK (length(source_receipt) = 32),
    certificate      BLOB    NOT NULL CHECK (length(certificate) = 32),
    schema_version   INTEGER NOT NULL CHECK (schema_version >= 1),
    body_yaml        TEXT    NOT NULL,
    health           TEXT    NOT NULL CHECK (health IN ('warming', 'healthy', 'degraded', 'schema_drift')),
    last_run_ms      INTEGER,
    created_ms       INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- Hash chain per program. Written before the outcome exists.
CREATE TABLE predictions (
    prediction_id   BLOB    NOT NULL PRIMARY KEY CHECK (length(prediction_id) = 16),
    program_id      BLOB    NOT NULL REFERENCES programs (program_id),
    seq             INTEGER NOT NULL CHECK (seq >= 1),
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    as_of_ms        INTEGER NOT NULL,
    resolves_at_ms  INTEGER NOT NULL,
    point           REAL    NOT NULL,
    lower_bound     REAL    NOT NULL,
    upper_bound     REAL    NOT NULL,
    inputs_hash     BLOB    NOT NULL CHECK (length(inputs_hash) = 32),
    prev_hash       BLOB    NOT NULL CHECK (length(prev_hash) = 32),
    record_hash     BLOB    NOT NULL UNIQUE CHECK (length(record_hash) = 32),
    recorded_ms     INTEGER NOT NULL,
    UNIQUE (program_id, seq),
    UNIQUE (program_id, prev_hash),
    CHECK (resolves_at_ms > as_of_ms),
    CHECK (recorded_ms < resolves_at_ms),
    CHECK (lower_bound <= point AND point <= upper_bound)
) STRICT, WITHOUT ROWID;
CREATE INDEX predictions_due ON predictions (program_id, resolves_at_ms);

CREATE TABLE prediction_outcomes (
    prediction_id   BLOB    NOT NULL PRIMARY KEY REFERENCES predictions (prediction_id),
    actual          REAL    NOT NULL,
    covered         INTEGER NOT NULL CHECK (covered IN (0, 1)),
    absolute_error  REAL    NOT NULL CHECK (absolute_error >= 0),
    scored_ms       INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TABLE adapters (
    adapter_hash     BLOB    NOT NULL PRIMARY KEY CHECK (length(adapter_hash) = 32),
    base_model       TEXT    NOT NULL,
    job_id           BLOB    NOT NULL CHECK (length(job_id) = 16),
    version          INTEGER NOT NULL CHECK (version >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('candidate', 'active', 'retired', 'rejected')),
    promotion_receipt BLOB   CHECK (length(promotion_receipt) = 32),
    body_json        TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms       INTEGER NOT NULL,
    UNIQUE (job_id, version),
    CHECK (state <> 'active' OR promotion_receipt IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX one_active_adapter ON adapters (base_model) WHERE state = 'active';

CREATE TABLE cluster_nodes (
    node_id           BLOB    NOT NULL PRIMARY KEY CHECK (length(node_id) = 16),
    name              TEXT    NOT NULL UNIQUE,
    role              TEXT    NOT NULL CHECK (role IN ('coordinator', 'rollout_worker')),
    address           TEXT    NOT NULL,
    certificate_hash  BLOB    NOT NULL UNIQUE CHECK (length(certificate_hash) = 32),
    revoked           INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    body_json         TEXT    NOT NULL CHECK (json_valid(body_json)),
    paired_ms         INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TRIGGER predictions_no_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions is append-only'); END;
CREATE TRIGGER predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions is append-only'); END;
CREATE TRIGGER prediction_outcomes_no_update BEFORE UPDATE ON prediction_outcomes
BEGIN SELECT RAISE(ABORT, 'prediction_outcomes is append-only'); END;
CREATE TRIGGER prediction_outcomes_no_delete BEFORE DELETE ON prediction_outcomes
BEGIN SELECT RAISE(ABORT, 'prediction_outcomes is append-only'); END;
```

### 7.3 Postgres

Feature `postgres-store`. The same tables in one schema, derived by this mapping:

| SQLite | Postgres |
| :--- | :--- |
| `BLOB`, `INTEGER`, `REAL` | `BYTEA`, `BIGINT`, `DOUBLE PRECISION` |
| `length(blob)` | `octet_length(bytea)` |
| `json_valid(x)` | `x IS NULL OR x::json IS NOT NULL`. The column stays `TEXT`: `jsonb` would reorder keys and change hashes |
| `INTEGER PRIMARY KEY` | `BIGINT GENERATED ALWAYS AS IDENTITY` |
| `STRICT`, `WITHOUT ROWID` | Removed |
| `RAISE(ABORT, ...)` triggers | `reject_mutation()` for append-only tables; one function per guard in migration 2 |

**`crates/localrsi-swarm/migrations/postgres/0001_init.sql`**

```sql
-- Optional shared backend (feature `postgres-store`). Same tables as the four SQLite files, in one schema.
-- Generated from the SQLite DDL by the type mapping in docs/sdlc/03-CRATE-CONTRACTS.md.

CREATE SCHEMA localrsi;
-- `sqlx` records the migration in the same transaction, in a table of the `public` schema.
SET LOCAL search_path = localrsi, public;

CREATE FUNCTION reject_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END $$;

CREATE TABLE runs (
    run_id               BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(run_id) = 16),
    command              TEXT    NOT NULL CHECK (command IN ('discover', 'specialize', 'train')),
    config_json          TEXT    NOT NULL CHECK (config_json IS NULL OR config_json::json IS NOT NULL),
    config_hash          BYTEA    NOT NULL CHECK (octet_length(config_hash) = 32),
    code_version         TEXT    NOT NULL,
    phase                TEXT    NOT NULL CHECK (phase IN
                             ('connect', 'seal', 'profile', 'scout', 'challenge', 'freeze', 'gate', 'report')),
    status               TEXT    NOT NULL CHECK (status IN
                             ('running', 'paused', 'completed', 'failed', 'cancelled')),
    dataset_fingerprint  BYTEA    CHECK (octet_length(dataset_fingerprint) = 32),
    split_hash           BYTEA    CHECK (octet_length(split_hash) = 32),
    m_run                BIGINT NOT NULL DEFAULT 0 CHECK (m_run >= 0),
    max_spend_microusd   BIGINT CHECK (max_spend_microusd >= 0),
    max_tokens           BIGINT CHECK (max_tokens >= 0),
    spend_settled        BIGINT NOT NULL DEFAULT 0 CHECK (spend_settled >= 0),
    spend_reserved       BIGINT NOT NULL DEFAULT 0 CHECK (spend_reserved >= 0),
    tokens_settled       BIGINT NOT NULL DEFAULT 0 CHECK (tokens_settled >= 0),
    tokens_reserved      BIGINT NOT NULL DEFAULT 0 CHECK (tokens_reserved >= 0),
    last_seq             BIGINT NOT NULL DEFAULT 0,
    lease_owner          TEXT,
    lease_epoch          BIGINT NOT NULL DEFAULT 0,
    lease_expires_ms     BIGINT NOT NULL DEFAULT 0,
    created_ms           BIGINT NOT NULL,
    updated_ms           BIGINT NOT NULL
);

-- Redacted, content-addressed bytes: messages, results, receipts too large for a column.
CREATE TABLE blobs (
    blob_hash  BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(blob_hash) = 32),
    codec      TEXT    NOT NULL CHECK (codec IN ('raw', 'zstd')),
    raw_bytes  BIGINT NOT NULL CHECK (raw_bytes >= 0),
    body       BYTEA    NOT NULL
);

CREATE TABLE agents (
    agent_id     BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(agent_id) = 16),
    run_id       BYTEA    NOT NULL REFERENCES runs (run_id),
    role         TEXT    NOT NULL CHECK (role IN ('scout', 'skeptic')),
    island       BIGINT NOT NULL CHECK (island >= 0),
    phase        TEXT    NOT NULL CHECK (phase IN
                     ('ready', 'awaiting_model', 'awaiting_tool', 'awaiting_verifier', 'finished',
                      'budget_exhausted', 'quarantined', 'failed', 'cancelled')),
    next_step    BIGINT NOT NULL DEFAULT 0 CHECK (next_step >= 0),
    tool_calls   BIGINT NOT NULL DEFAULT 0 CHECK (tool_calls >= 0),
    tokens_used  BIGINT NOT NULL DEFAULT 0 CHECK (tokens_used >= 0),
    target       BYTEA    CHECK (octet_length(target) = 16)
);
CREATE INDEX agents_by_phase ON agents (run_id, phase);

-- AgentSnapshot.transcript, append-only.
CREATE TABLE agent_messages (
    agent_id   BYTEA    NOT NULL REFERENCES agents (agent_id),
    position   BIGINT NOT NULL CHECK (position >= 0),
    blob_hash  BYTEA    NOT NULL REFERENCES blobs (blob_hash),
    PRIMARY KEY (agent_id, position)
);

CREATE TABLE steps (
    step_id            BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(step_id) = 16),
    run_id             BYTEA    NOT NULL REFERENCES runs (run_id),
    agent_id           BYTEA    NOT NULL REFERENCES agents (agent_id),
    step_index         BIGINT NOT NULL CHECK (step_index >= 0),
    kind               TEXT    NOT NULL CHECK (kind IN ('model', 'sql', 'transform', 'verify')),
    input_hash         BYTEA    NOT NULL CHECK (octet_length(input_hash) = 32),
    state              TEXT    NOT NULL CHECK (state IN ('started', 'ok', 'error', 'quarantined')),
    attempt            BIGINT NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    reserved_spend     BIGINT NOT NULL DEFAULT 0 CHECK (reserved_spend >= 0),
    reserved_tokens    BIGINT NOT NULL DEFAULT 0 CHECK (reserved_tokens >= 0),
    output_hash        BYTEA    REFERENCES blobs (blob_hash),
    error_json         TEXT    CHECK (error_json IS NULL OR error_json::json IS NOT NULL),
    prompt_tokens      BIGINT NOT NULL DEFAULT 0,
    cached_tokens      BIGINT NOT NULL DEFAULT 0,
    completion_tokens  BIGINT NOT NULL DEFAULT 0,
    spend              BIGINT NOT NULL DEFAULT 0 CHECK (spend >= 0),
    started_ms         BIGINT NOT NULL,
    finished_ms        BIGINT,
    CHECK ((state = 'ok') = (output_hash IS NOT NULL)),
    CHECK ((state = 'error') = (error_json IS NOT NULL)),
    CHECK ((state = 'started') = (finished_ms IS NULL))
);
CREATE INDEX steps_by_agent ON steps (agent_id, step_index);
CREATE INDEX steps_open ON steps (run_id) WHERE state = 'started';

CREATE TABLE run_events (
    run_id     BYTEA    NOT NULL REFERENCES runs (run_id),
    seq        BIGINT NOT NULL CHECK (seq >= 1),
    at_ms      BIGINT NOT NULL,
    event      TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE hypotheses (
    hypothesis_id   BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(hypothesis_id) = 16),
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    ordinal         BIGINT NOT NULL CHECK (ordinal >= 1),
    claim_hash      BYTEA    CHECK (octet_length(claim_hash) = 32),
    claim_json      TEXT    CHECK (claim_json IS NULL OR claim_json::json IS NOT NULL),
    claim_version   BIGINT CHECK (claim_version >= 1),
    status          TEXT    NOT NULL CHECK (status IN
                        ('implicit', 'registered', 'unsupported', 'candidate', 'refuted', 'survived', 'finalist',
                         'certified', 'vault_rejected', 'abandoned')),
    island          BIGINT,
    author          BYTEA    REFERENCES agents (agent_id),
    p_log10         DOUBLE PRECISION    CHECK (p_log10 <= 0),
    effect          DOUBLE PRECISION,
    candidate_json  TEXT    CHECK (candidate_json IS NULL OR candidate_json::json IS NOT NULL),
    UNIQUE (run_id, ordinal),
    -- An implicit comparison (spec 05, MT-04) counts toward M but has no claim of its own.
    CHECK ((status = 'implicit') = (claim_hash IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_json IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_version IS NULL))
);
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10);

CREATE TABLE archive_cells (
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    island          BIGINT NOT NULL CHECK (island >= 0),
    entity          TEXT    NOT NULL,
    measure_family  TEXT    NOT NULL,
    method          TEXT    NOT NULL,
    effect_band     BIGINT NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    schema_version  BIGINT NOT NULL CHECK (schema_version >= 1),
    elite           BYTEA    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score           DOUBLE PRECISION    NOT NULL,
    visits          BIGINT NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band)
);

CREATE TABLE verification_receipts (
    receipt_hash    BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(receipt_hash) = 32),
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    kind            TEXT    NOT NULL CHECK (kind IN
                        ('query', 'transform', 'falsification', 'grounding', 'reward', 'certification',
                         'comparison', 'run', 'dataset_audit', 'adapter_promotion')),
    subject         BYTEA    REFERENCES hypotheses (hypothesis_id),
    schema_version  BIGINT NOT NULL CHECK (schema_version >= 1),
    body_json       TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms      BIGINT NOT NULL
);
CREATE INDEX receipts_by_subject ON verification_receipts (subject, kind);
CREATE UNIQUE INDEX one_certification_per_run ON verification_receipts (run_id) WHERE kind = 'certification';
CREATE UNIQUE INDEX one_comparison_per_run ON verification_receipts (run_id) WHERE kind = 'comparison';
CREATE UNIQUE INDEX one_run_receipt ON verification_receipts (run_id) WHERE kind = 'run';

-- At most one commitment per run.
CREATE TABLE freezes (
    run_id       BYTEA    NOT NULL PRIMARY KEY REFERENCES runs (run_id),
    freeze_hash  BYTEA    NOT NULL UNIQUE CHECK (octet_length(freeze_hash) = 32),
    m_run        BIGINT NOT NULL CHECK (m_run >= 0),
    finalists    BIGINT NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    body_json    TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms   BIGINT NOT NULL
);

CREATE TABLE vault_certificates (
    run_id            BYTEA    NOT NULL REFERENCES runs (run_id),
    hypothesis_id     BYTEA    NOT NULL REFERENCES hypotheses (hypothesis_id),
    freeze_hash       BYTEA    NOT NULL REFERENCES freezes (freeze_hash),
    certificate_hash  BYTEA    NOT NULL UNIQUE CHECK (octet_length(certificate_hash) = 32),
    schema_version    BIGINT NOT NULL CHECK (schema_version >= 1),
    look              BIGINT NOT NULL CHECK (look >= 1),
    vault_rank        BIGINT NOT NULL CHECK (vault_rank >= 1),
    denominator       BIGINT NOT NULL CHECK (denominator >= vault_rank),
    -- The p-value that entered the correction. 0 (p = 1) for the three verdicts below.
    p_used_log10      DOUBLE PRECISION    NOT NULL CHECK (p_used_log10 <= 0),
    p_adjusted_log10  DOUBLE PRECISION    NOT NULL CHECK (p_adjusted_log10 <= 0),
    verdict           TEXT    NOT NULL CHECK (verdict IN
                          ('certified', 'falsified', 'not_significant', 'effect_mismatch', 'insufficient_data')),
    body_json         TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    PRIMARY KEY (run_id, hypothesis_id),
    CHECK (p_adjusted_log10 >= p_used_log10),
    CHECK (verdict NOT IN ('falsified', 'effect_mismatch', 'insufficient_data') OR p_used_log10 = 0)
);

CREATE TABLE training_checkpoints (
    run_id         BYTEA    NOT NULL REFERENCES runs (run_id),
    job_id         BYTEA    NOT NULL CHECK (octet_length(job_id) = 16),
    step           BIGINT NOT NULL CHECK (step >= 0),
    adapter_hash   BYTEA    NOT NULL CHECK (octet_length(adapter_hash) = 32),
    schema_version BIGINT NOT NULL CHECK (schema_version >= 1),
    body_json      TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms     BIGINT NOT NULL,
    PRIMARY KEY (run_id, job_id, step)
);

CREATE TABLE rollout_batches (
    batch_id         BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(batch_id) = 16),
    run_id           BYTEA    NOT NULL REFERENCES runs (run_id),
    node_id          BYTEA    NOT NULL CHECK (octet_length(node_id) = 16),
    adapter_version  BIGINT NOT NULL CHECK (adapter_version >= 0),
    rollouts         BIGINT NOT NULL CHECK (rollouts >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('accepted', 'consumed', 'stale')),
    consumed_step    BIGINT,
    blob_hash        BYTEA    NOT NULL REFERENCES blobs (blob_hash),
    received_ms      BIGINT NOT NULL,
    CHECK ((state = 'consumed') = (consumed_step IS NOT NULL))
);
CREATE INDEX rollout_batches_ready ON rollout_batches (run_id, adapter_version) WHERE state = 'accepted';

CREATE TABLE vault_charges (
    charge_id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    freeze_hash        BYTEA    NOT NULL UNIQUE CHECK (octet_length(freeze_hash) = 32),
    run_id             BYTEA    NOT NULL CHECK (octet_length(run_id) = 16),
    vault_fingerprint  BYTEA    NOT NULL CHECK (octet_length(vault_fingerprint) = 32),
    lineage            BYTEA    NOT NULL CHECK (octet_length(lineage) = 32),
    range_start_ms     BIGINT,
    range_end_ms       BIGINT,
    m_run              BIGINT NOT NULL CHECK (m_run >= 0),
    -- 0 means the vault stayed closed: m_run still counts, the charge is not a use.
    finalists          BIGINT NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    m_prior            BIGINT NOT NULL CHECK (m_prior >= 0),
    uses_prior         BIGINT NOT NULL CHECK (uses_prior >= 0),
    ledger_new         BIGINT NOT NULL CHECK (ledger_new IN (0, 1)),
    charged_ms         BIGINT NOT NULL,
    CHECK ((range_start_ms IS NULL) = (range_end_ms IS NULL)),
    CHECK (range_start_ms <= range_end_ms)
);
CREATE INDEX vault_charges_by_lineage ON vault_charges (lineage);

CREATE TABLE sql_memo (
    memo_key    BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(memo_key) = 32),
    size_bytes  BIGINT NOT NULL CHECK (size_bytes = octet_length(arrow_ipc)),
    -- Logical clock: max(last_used) + 1 at each access. No wall time.
    last_used   BIGINT NOT NULL,
    arrow_ipc   BYTEA    NOT NULL
);
CREATE INDEX sql_memo_lru ON sql_memo (last_used, size_bytes);

CREATE TABLE programs (
    program_id       BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(program_id) = 16),
    finding          TEXT    NOT NULL,
    source_run_id    BYTEA    NOT NULL CHECK (octet_length(source_run_id) = 16),
    source_receipt   BYTEA    NOT NULL CHECK (octet_length(source_receipt) = 32),
    certificate      BYTEA    NOT NULL CHECK (octet_length(certificate) = 32),
    schema_version   BIGINT NOT NULL CHECK (schema_version >= 1),
    body_yaml        TEXT    NOT NULL,
    health           TEXT    NOT NULL CHECK (health IN ('warming', 'healthy', 'degraded', 'schema_drift')),
    last_run_ms      BIGINT,
    created_ms       BIGINT NOT NULL
);

-- Hash chain per program. Written before the outcome exists.
CREATE TABLE predictions (
    prediction_id   BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(prediction_id) = 16),
    program_id      BYTEA    NOT NULL REFERENCES programs (program_id),
    seq             BIGINT NOT NULL CHECK (seq >= 1),
    schema_version  BIGINT NOT NULL CHECK (schema_version >= 1),
    as_of_ms        BIGINT NOT NULL,
    resolves_at_ms  BIGINT NOT NULL,
    point           DOUBLE PRECISION    NOT NULL,
    lower_bound     DOUBLE PRECISION    NOT NULL,
    upper_bound     DOUBLE PRECISION    NOT NULL,
    inputs_hash     BYTEA    NOT NULL CHECK (octet_length(inputs_hash) = 32),
    prev_hash       BYTEA    NOT NULL CHECK (octet_length(prev_hash) = 32),
    record_hash     BYTEA    NOT NULL UNIQUE CHECK (octet_length(record_hash) = 32),
    recorded_ms     BIGINT NOT NULL,
    UNIQUE (program_id, seq),
    UNIQUE (program_id, prev_hash),
    CHECK (resolves_at_ms > as_of_ms),
    CHECK (recorded_ms < resolves_at_ms),
    CHECK (lower_bound <= point AND point <= upper_bound)
);
CREATE INDEX predictions_due ON predictions (program_id, resolves_at_ms);

CREATE TABLE prediction_outcomes (
    prediction_id   BYTEA    NOT NULL PRIMARY KEY REFERENCES predictions (prediction_id),
    actual          DOUBLE PRECISION    NOT NULL,
    covered         BIGINT NOT NULL CHECK (covered IN (0, 1)),
    absolute_error  DOUBLE PRECISION    NOT NULL CHECK (absolute_error >= 0),
    scored_ms       BIGINT NOT NULL
);

CREATE TABLE adapters (
    adapter_hash     BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(adapter_hash) = 32),
    base_model       TEXT    NOT NULL,
    job_id           BYTEA    NOT NULL CHECK (octet_length(job_id) = 16),
    version          BIGINT NOT NULL CHECK (version >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('candidate', 'active', 'retired', 'rejected')),
    promotion_receipt BYTEA   CHECK (octet_length(promotion_receipt) = 32),
    body_json        TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms       BIGINT NOT NULL,
    UNIQUE (job_id, version),
    CHECK (state <> 'active' OR promotion_receipt IS NOT NULL)
);
CREATE UNIQUE INDEX one_active_adapter ON adapters (base_model) WHERE state = 'active';

CREATE TABLE cluster_nodes (
    node_id           BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(node_id) = 16),
    name              TEXT    NOT NULL UNIQUE,
    role              TEXT    NOT NULL CHECK (role IN ('coordinator', 'rollout_worker')),
    address           TEXT    NOT NULL,
    certificate_hash  BYTEA    NOT NULL UNIQUE CHECK (octet_length(certificate_hash) = 32),
    revoked           BIGINT NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    body_json         TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    paired_ms         BIGINT NOT NULL
);

CREATE TRIGGER run_events_no_update BEFORE UPDATE ON run_events
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER run_events_no_delete BEFORE DELETE ON run_events
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER freezes_no_update BEFORE UPDATE ON freezes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER freezes_no_delete BEFORE DELETE ON freezes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_certificates_no_update BEFORE UPDATE ON vault_certificates
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_certificates_no_delete BEFORE DELETE ON vault_certificates
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER hypotheses_no_delete BEFORE DELETE ON hypotheses
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_charges_no_update BEFORE UPDATE ON vault_charges
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_charges_no_delete BEFORE DELETE ON vault_charges
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER predictions_no_update BEFORE UPDATE ON predictions
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER predictions_no_delete BEFORE DELETE ON predictions
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER prediction_outcomes_no_update BEFORE UPDATE ON prediction_outcomes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER prediction_outcomes_no_delete BEFORE DELETE ON prediction_outcomes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
```

**`crates/localrsi-swarm/migrations/postgres/0002_control_plane.sql`**

```sql
-- `state/0002_control_plane.sql` and `vault_ledger/0002_manifest.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

DROP TABLE archive_cells;
CREATE TABLE archive_cells (
    run_id           BYTEA    NOT NULL REFERENCES runs (run_id),
    island           BIGINT NOT NULL CHECK (island >= 0),
    entity           TEXT    NOT NULL,
    measure_family   TEXT    NOT NULL,
    method           TEXT    NOT NULL,
    effect_band      BIGINT NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    complexity_band  BIGINT NOT NULL CHECK (complexity_band BETWEEN 0 AND 3),
    schema_version   BIGINT NOT NULL CHECK (schema_version >= 2),
    elite            BYTEA    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score            DOUBLE PRECISION    NOT NULL,
    visits           BIGINT NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band, complexity_band)
);

ALTER TABLE agents ADD COLUMN archetype TEXT NOT NULL DEFAULT 'hypothesis_scout' CHECK (archetype IN
    ('hypothesis_scout', 'feature_engineer', 'anomaly_hunter', 'causal_prober', 'skeptic'));
ALTER TABLE agents ADD COLUMN rung BIGINT NOT NULL DEFAULT 0 CHECK (rung BETWEEN 0 AND 2);
ALTER TABLE agents ADD COLUMN stop_reason TEXT CHECK (stop_reason IN
    ('rung_pruned', 'novelty_stall', 'invalid_actions', 'security', 'invalidated', 'run_budget',
     'phase_ended', 'operator', 'shutdown'));

ALTER TABLE steps ADD COLUMN visible_epoch BIGINT CHECK (visible_epoch >= 0);
ALTER TABLE steps ADD COLUMN applied_epoch BIGINT CHECK (applied_epoch > visible_epoch);
ALTER TABLE steps ADD COLUMN tool_deadline BIGINT NOT NULL DEFAULT 0 CHECK (tool_deadline IN (0, 1));
-- PolicyTag of a model step.
ALTER TABLE steps ADD COLUMN base_weights_hash BYTEA CHECK (octet_length(base_weights_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_hash BYTEA CHECK (octet_length(adapter_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_version BIGINT NOT NULL DEFAULT 0 CHECK (adapter_version >= 0);
CREATE INDEX steps_by_epoch ON steps (run_id, applied_epoch, step_id) WHERE applied_epoch IS NOT NULL;

-- The input of the reducer. Replaying it rebuilds the state.
CREATE TABLE control_log (
    run_id     BYTEA    NOT NULL REFERENCES runs (run_id),
    lsn        BIGINT NOT NULL CHECK (lsn >= 1),
    at_ms      BIGINT NOT NULL,
    epoch      BIGINT NOT NULL CHECK (epoch >= 1),
    kind       TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    chain      BYTEA    NOT NULL CHECK (octet_length(chain) = 32),
    PRIMARY KEY (run_id, lsn)
);

CREATE TABLE epochs (
    run_id         BYTEA    NOT NULL REFERENCES runs (run_id),
    epoch          BIGINT NOT NULL CHECK (epoch >= 1),
    closed_lsn     BIGINT NOT NULL CHECK (closed_lsn >= 1),
    closed_by      TEXT    NOT NULL CHECK (closed_by IN ('turns', 'time', 'idle', 'phase', 'operator', 'memory')),
    turns          BIGINT NOT NULL CHECK (turns >= 0),
    -- Inputs that come from the machine (CP-19a).
    active_target  BIGINT NOT NULL CHECK (active_target >= 0),
    routes_up      BIGINT NOT NULL CHECK (routes_up >= 0),
    islands_held   BIGINT NOT NULL CHECK (islands_held >= 0),
    state_hash     BYTEA    NOT NULL CHECK (octet_length(state_hash) = 32),
    search_hash    BYTEA    NOT NULL CHECK (octet_length(search_hash) = 32),
    PRIMARY KEY (run_id, epoch)
);

CREATE TABLE blackboard_cards (
    run_id           BYTEA    NOT NULL REFERENCES runs (run_id),
    card_id          BYTEA    NOT NULL CHECK (octet_length(card_id) = 16),
    partition        TEXT    NOT NULL CHECK (partition IN ('discovery', 'fit')),
    kind             TEXT    NOT NULL CHECK (kind IN
                         ('etl_outage', 'confounder', 'leaky_column', 'dead_join', 'null_area', 'verified')),
    body_json        TEXT    NOT NULL CHECK ((body_json IS NULL OR body_json::json IS NOT NULL) AND length(body_json) <= 512),
    receipt_hash     BYTEA    NOT NULL REFERENCES verification_receipts (receipt_hash),
    island           BIGINT NOT NULL CHECK (island >= 0),
    support          BIGINT NOT NULL CHECK (support >= 1),
    created_epoch    BIGINT NOT NULL CHECK (created_epoch >= 1),
    confirmed_epoch  BIGINT NOT NULL CHECK (confirmed_epoch >= created_epoch),
    evicted_epoch    BIGINT,
    PRIMARY KEY (run_id, card_id)
);

-- Which tests a charge stands for. Written in the transaction of the charge, before it.
CREATE TABLE vault_tests (
    freeze_hash    BYTEA NOT NULL CHECK (octet_length(freeze_hash) = 32)
                   REFERENCES vault_charges (freeze_hash) DEFERRABLE INITIALLY DEFERRED,
    hypothesis_id  BYTEA NOT NULL CHECK (octet_length(hypothesis_id) = 16),
    PRIMARY KEY (freeze_hash, hypothesis_id)
);

CREATE TRIGGER control_log_no_update BEFORE UPDATE ON control_log
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER control_log_no_delete BEFORE DELETE ON control_log
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER epochs_no_update BEFORE UPDATE ON epochs
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER epochs_no_delete BEFORE DELETE ON epochs
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_tests_no_update BEFORE UPDATE ON vault_tests
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_tests_no_delete BEFORE DELETE ON vault_tests
FOR EACH ROW EXECUTE FUNCTION reject_mutation();

-- A trigger condition cannot hold a subquery here, so the conditions are in the functions. Each
-- pins its search path, because a function body is resolved when it runs.
CREATE FUNCTION reject_after_freeze() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id) THEN
        RAISE EXCEPTION 'the run is frozen: % is closed', TG_TABLE_NAME;
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION reject_new_hypothesis() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
       AND NOT EXISTS (SELECT 1 FROM hypotheses WHERE hypothesis_id = NEW.hypothesis_id) THEN
        RAISE EXCEPTION 'the run is frozen: M is final';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION reject_new_agent() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
       AND NOT EXISTS (SELECT 1 FROM agents WHERE agent_id = NEW.agent_id) THEN
        RAISE EXCEPTION 'the run is frozen: no new agent';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION require_quiet_run() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF (SELECT command FROM runs WHERE run_id = NEW.run_id) = 'discover'
       AND (EXISTS (SELECT 1 FROM steps WHERE run_id = NEW.run_id AND state = 'started')
            OR NEW.m_run <> (SELECT COUNT(*) FROM hypotheses WHERE run_id = NEW.run_id)
            OR NEW.m_run <> (SELECT m_run FROM runs WHERE run_id = NEW.run_id)) THEN
        RAISE EXCEPTION 'open steps or wrong M at the freeze';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION require_manifest() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF NEW.m_run <> (SELECT COUNT(*) FROM vault_tests WHERE freeze_hash = NEW.freeze_hash) THEN
        RAISE EXCEPTION 'm_run differs from the manifest';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION reject_charged_test() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM vault_charges WHERE freeze_hash = NEW.freeze_hash) THEN
        RAISE EXCEPTION 'this freeze is already charged';
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER hypotheses_closed BEFORE INSERT ON hypotheses
FOR EACH ROW EXECUTE FUNCTION reject_new_hypothesis();
CREATE TRIGGER agents_closed BEFORE INSERT ON agents
FOR EACH ROW EXECUTE FUNCTION reject_new_agent();
CREATE TRIGGER steps_closed BEFORE INSERT ON steps
FOR EACH ROW EXECUTE FUNCTION reject_after_freeze();
CREATE TRIGGER archive_closed BEFORE INSERT ON archive_cells
FOR EACH ROW EXECUTE FUNCTION reject_after_freeze();
CREATE TRIGGER cards_closed BEFORE INSERT ON blackboard_cards
FOR EACH ROW EXECUTE FUNCTION reject_after_freeze();
CREATE TRIGGER freezes_need_quiet BEFORE INSERT ON freezes
FOR EACH ROW EXECUTE FUNCTION require_quiet_run();
CREATE TRIGGER vault_charges_counted BEFORE INSERT ON vault_charges
FOR EACH ROW EXECUTE FUNCTION require_manifest();
CREATE TRIGGER vault_tests_closed BEFORE INSERT ON vault_tests
FOR EACH ROW EXECUTE FUNCTION reject_charged_test();
```

**`crates/localrsi-swarm/migrations/postgres/0003_control_commands.sql`**

```sql
-- `state/0003_control_commands.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE control_commands (
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    actor           TEXT    NOT NULL CHECK (actor IN ('tui', 'signal', 'governor')),
    -- The 64 bits of the unsigned ID.
    command_id      BIGINT NOT NULL,
    payload_digest  BYTEA    NOT NULL CHECK (octet_length(payload_digest) = 32),
    ack_json        TEXT    NOT NULL CHECK (ack_json IS NULL OR ack_json::json IS NOT NULL),
    PRIMARY KEY (run_id, actor, command_id)
);

CREATE TRIGGER control_commands_no_update BEFORE UPDATE ON control_commands
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER control_commands_no_delete BEFORE DELETE ON control_commands
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
```

**`crates/localrsi-swarm/migrations/postgres/0004_former_lineages.sql`**

```sql
-- `vault_ledger/0003_former_lineages.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE former_lineages (
    lineage  BYTEA NOT NULL CHECK (octet_length(lineage) = 32),
    former   BYTEA NOT NULL CHECK (octet_length(former) = 32),
    PRIMARY KEY (lineage, former)
);
CREATE INDEX vault_charges_by_vault ON vault_charges (vault_fingerprint);

CREATE TRIGGER former_lineages_no_update BEFORE UPDATE ON former_lineages
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER former_lineages_no_delete BEFORE DELETE ON former_lineages
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
```

**`crates/localrsi-swarm/migrations/postgres/0005_step_attempts.sql`**

```sql
-- `state/0004_step_attempts.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE step_attempts (
    step_id             BYTEA  NOT NULL REFERENCES steps (step_id),
    attempt             BIGINT NOT NULL CHECK (attempt >= 1),
    run_id              BYTEA  NOT NULL REFERENCES runs (run_id),
    reserved_micro_usd  BIGINT NOT NULL CHECK (reserved_micro_usd >= 0),
    billed_micro_usd    BIGINT CHECK (billed_micro_usd >= 0),
    started_ms          BIGINT NOT NULL,
    PRIMARY KEY (step_id, attempt)
);
```

**`crates/localrsi-swarm/migrations/postgres/0006_populations.sql`**

```sql
-- `vault_ledger/0004_populations.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE populations (
    population_id  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lineage        BYTEA    NOT NULL CHECK (octet_length(lineage) = 32),
    sketch_hash    BYTEA    NOT NULL CHECK (octet_length(sketch_hash) = 32),
    sketch         BYTEA    NOT NULL,
    UNIQUE (lineage, sketch_hash)
);

CREATE TRIGGER populations_no_update BEFORE UPDATE ON populations
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER populations_no_delete BEFORE DELETE ON populations
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
```

**`crates/localrsi-swarm/migrations/postgres/0007_attempt_ids.sql`**

```sql
-- `state/0005_attempt_ids.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE step_attempts_by_id (
    attempt_id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    step_id             BYTEA  NOT NULL REFERENCES steps (step_id),
    run_id              BYTEA  NOT NULL REFERENCES runs (run_id),
    reserved_micro_usd  BIGINT NOT NULL CHECK (reserved_micro_usd >= 0),
    billed_micro_usd    BIGINT CHECK (billed_micro_usd >= 0),
    started_ms          BIGINT NOT NULL
);

INSERT INTO step_attempts_by_id (step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms)
SELECT step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms
FROM step_attempts ORDER BY started_ms, step_id, attempt;

DROP TABLE step_attempts;
ALTER TABLE step_attempts_by_id RENAME TO step_attempts;
CREATE INDEX step_attempts_step ON step_attempts (step_id);
```

**`crates/localrsi-swarm/migrations/postgres/0008_population_links.sql`**

```sql
-- `vault_ledger/0005_population_links.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE population_links (
    lineage        BYTEA    NOT NULL CHECK (octet_length(lineage) = 32),
    other          BYTEA    NOT NULL CHECK (octet_length(other) = 32),
    verdict        TEXT     NOT NULL CHECK (verdict IN ('same_rows', 'not_excluded')),
    version        BIGINT   NOT NULL CHECK (version > 0),
    population_id  BIGINT   NOT NULL REFERENCES populations (population_id),
    linked_ms      BIGINT   NOT NULL,
    PRIMARY KEY (lineage, other)
);
CREATE INDEX former_lineages_by_former ON former_lineages (former);

INSERT INTO populations (lineage, sketch_hash, sketch)
SELECT DISTINCT c.lineage, c.lineage, CAST('\x00' AS BYTEA) FROM vault_charges AS c
WHERE NOT EXISTS (SELECT 1 FROM populations AS p WHERE p.lineage = c.lineage);

CREATE TRIGGER population_links_no_update BEFORE UPDATE ON population_links
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER population_links_no_delete BEFORE DELETE ON population_links
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
```

**`crates/localrsi-swarm/migrations/postgres/0009_program_crashes.sql`**

```sql
-- `state/0006_program_crashes.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE program_crashes (
    run_id     BYTEA   NOT NULL REFERENCES runs (run_id),
    code_hash  BYTEA   NOT NULL CHECK (octet_length(code_hash) = 32),
    crashes    BIGINT  NOT NULL CHECK (crashes > 0),
    last_ms    BIGINT  NOT NULL,
    PRIMARY KEY (run_id, code_hash)
);
```

**`crates/localrsi-swarm/migrations/postgres/0010_indexes_of_a_commit.sql`**

```sql
-- `state/0007_indexes_of_a_commit.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

DROP INDEX agents_by_phase;
DROP INDEX hypotheses_by_status;
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10) WHERE status <> 'implicit';
```

### 7.4 Transactions

These statements carry the guarantees of `02`, section 6. `localrsi-swarm` keeps them as named constants. Parameters are written `:name`; `sqlx` binds them by position.

**`crates/localrsi-swarm/src/store/recipes.sql`**

```sql
-- name: acquire_lease
UPDATE runs SET lease_owner = :owner, lease_epoch = lease_epoch + 1, lease_expires_ms = :expires, updated_ms = :now
WHERE run_id = :run AND (lease_expires_ms <= :now OR lease_owner = :owner)
RETURNING lease_epoch;

-- name: fence
-- First statement of every write transaction. No changed row means LeaseLost.
UPDATE runs SET updated_ms = :now WHERE run_id = :run AND lease_epoch = :epoch;

-- name: read_ends
-- What the next hypothesis, event and log entry of the run follow. The writer keeps them from one transaction
-- to the next. lsn and chain are NULL while the log is empty.
SELECT r.m_run, r.last_seq, c.lsn, c.chain
FROM runs AS r LEFT JOIN control_log AS c
    ON c.run_id = r.run_id AND c.lsn = (SELECT MAX(l.lsn) FROM control_log AS l WHERE l.run_id = r.run_id)
WHERE r.run_id = :run;

-- name: advance_phase
UPDATE runs SET phase = :to WHERE run_id = :run AND phase = :from RETURNING phase;

-- name: reserve
-- No changed row means BudgetExhausted.
UPDATE runs SET spend_reserved = spend_reserved + :spend, tokens_reserved = tokens_reserved + :tokens
WHERE run_id = :run
  AND (max_spend_microusd IS NULL OR spend_settled + spend_reserved + :spend <= max_spend_microusd)
  AND (max_tokens IS NULL OR tokens_settled + tokens_reserved + :tokens <= max_tokens);

-- name: open_step
-- the visible epoch and the policy tag. For a tool step the epoch and both hashes are
-- NULL and adapter_version is 0. `specialize` and `train` have no epochs and pass NULL.
INSERT INTO steps (step_id, run_id, agent_id, step_index, kind, input_hash, state, reserved_spend, reserved_tokens, started_ms,
                   visible_epoch, base_weights_hash, adapter_hash, adapter_version)
VALUES (:step, :run, :agent, :step_index, :kind, :input_hash, 'started', :spend, :tokens, :now,
        :visible_epoch, :base_weights_hash, :adapter_hash, :adapter_version);

-- name: charge_abandoned
-- A step found in 'started' was interrupted. Its reservation is assumed spent.
UPDATE runs SET spend_settled = spend_settled + s.reserved_spend, spend_reserved = spend_reserved - s.reserved_spend,
                tokens_settled = tokens_settled + s.reserved_tokens, tokens_reserved = tokens_reserved - s.reserved_tokens
FROM (SELECT run_id AS rid, reserved_spend, reserved_tokens FROM steps WHERE step_id = :step AND state = 'started') AS s
WHERE runs.run_id = s.rid
RETURNING spend_settled;

-- name: retry_step
UPDATE steps SET attempt = attempt + 1, reserved_spend = :spend, reserved_tokens = :tokens, started_ms = :now
WHERE step_id = :step AND state = 'started' AND attempt < :max_attempts
RETURNING attempt;

-- name: quarantine_step
UPDATE steps SET state = 'quarantined', finished_ms = :now, reserved_spend = 0, reserved_tokens = 0
WHERE step_id = :step AND state = 'started' AND attempt >= :max_attempts
RETURNING agent_id;

-- name: settle_run
-- No changed row means that the step does not run any more.
UPDATE runs SET spend_settled = spend_settled + :actual_spend, tokens_settled = tokens_settled + :actual_tokens,
                spend_reserved = spend_reserved - (SELECT reserved_spend FROM steps WHERE step_id = :step),
                tokens_reserved = tokens_reserved - (SELECT reserved_tokens FROM steps WHERE step_id = :step)
WHERE run_id = (SELECT run_id FROM steps WHERE step_id = :step AND state = 'started');

-- name: finish_step
-- cached_tokens and tool_deadline are written.
UPDATE steps SET state = 'ok', output_hash = :output_hash, prompt_tokens = :prompt_tokens, cached_tokens = :cached_tokens,
                 completion_tokens = :completion_tokens, spend = :actual_spend, tool_deadline = :tool_deadline,
                 finished_ms = :now
WHERE step_id = :step AND state = 'started';

-- name: fail_step
-- For StepOutcome::Err. Runs after settle_run, or after charge_abandoned when the usage is
-- unknown. :error is the JSON of ErrorReport.
UPDATE steps SET state = 'error', error_json = :error, prompt_tokens = :prompt_tokens, cached_tokens = :cached_tokens,
                 completion_tokens = :completion_tokens, spend = :actual_spend, tool_deadline = :tool_deadline,
                 finished_ms = :now
WHERE step_id = :step AND state = 'started';

-- name: reserve_attempt
-- Before a request leaves that may be billed. The ID is never given again, also when its row is
-- deleted. No row means that the step does not run any more.
INSERT INTO step_attempts (step_id, run_id, reserved_micro_usd, started_ms)
SELECT s.step_id, s.run_id, :spend, :now
FROM steps AS s WHERE s.step_id = :step AND s.run_id = :run AND s.state = 'started'
RETURNING attempt_id;

-- name: settle_attempt
-- What the try did cost. No row means that the end of its turn is on disk already.
UPDATE step_attempts SET billed_micro_usd = :actual_spend WHERE attempt_id = :attempt AND run_id = :run
RETURNING attempt_id;

-- name: lose_attempts
-- After charge_abandoned. :lost is what the tries of the step can have cost beyond its reservation,
-- and what the turns before did cost if the step ends here. Those have used :lost_tokens.
UPDATE runs SET spend_settled = spend_settled + :lost, tokens_settled = tokens_settled + :lost_tokens
WHERE run_id = :run;

-- name: forget_attempts
-- In the transaction that records the real cost of the turn.
DELETE FROM step_attempts WHERE step_id = :step;

-- name: count_crash
-- A worker process that a program has killed. The count is of the run, whatever process it is in.
INSERT INTO program_crashes (run_id, code_hash, crashes, last_ms) VALUES (:run, :code, 1, :now)
ON CONFLICT (run_id, code_hash) DO UPDATE SET crashes = program_crashes.crashes + 1, last_ms = excluded.last_ms
RETURNING crashes;

-- name: apply_turn
-- A turn may end long after its model step, so the epoch is written separately, once.
UPDATE steps SET applied_epoch = :epoch
WHERE step_id = :step AND kind = 'model' AND state <> 'started' AND applied_epoch IS NULL;

-- name: append_event
UPDATE runs SET last_seq = last_seq + 1 WHERE run_id = :run;
INSERT INTO run_events (run_id, seq, at_ms, event, body_json)
SELECT run_id, last_seq, :now, :event, :body FROM runs WHERE run_id = :run;

-- name: append_control
INSERT INTO control_log (run_id, lsn, at_ms, epoch, kind, body_json, chain)
VALUES (:run, :lsn, :at, :epoch, :kind, :body, :chain);

-- name: close_epoch
INSERT INTO epochs (run_id, epoch, closed_lsn, closed_by, turns, active_target, routes_up, islands_held, state_hash, search_hash)
VALUES (:run, :epoch, :lsn, :closed_by, :turns, :active_target, :routes_up, :islands_held, :state_hash, :search_hash);

-- name: register_hypothesis
INSERT INTO hypotheses (hypothesis_id, run_id, ordinal, claim_hash, claim_json, claim_version, status)
VALUES (:hypothesis, :run, (SELECT m_run + 1 FROM runs WHERE run_id = :run), :claim_hash, :claim, :claim_version, 'registered')
ON CONFLICT DO NOTHING;

-- name: register_implicit
-- Once per unseen group, after register_hypothesis, in the same transaction. Many of them run in one text and
-- are counted together, so the last ordinal comes from the table and not from m_run. The run comes from its own
-- table: SQLite compiles the statement again for every row if MAX() stands beside a parameter.
INSERT INTO hypotheses (hypothesis_id, run_id, ordinal, status)
VALUES (:hypothesis, :run,
        (SELECT COALESCE((SELECT MAX(h.ordinal) FROM hypotheses AS h WHERE h.run_id = r.run_id), 0) + 1
         FROM runs AS r WHERE r.run_id = :run),
        'implicit')
ON CONFLICT DO NOTHING;

-- name: count_hypothesis
-- After every insert above that added a row, or once for several with their number.
UPDATE runs SET m_run = m_run + :new WHERE run_id = :run;

-- name: put_receipt
-- The hash is that of the body, so a known one is the same receipt.
INSERT INTO verification_receipts (receipt_hash, run_id, kind, subject, schema_version, body_json, created_ms)
VALUES (:receipt, :run, :kind, :subject, :version, :body, :now)
ON CONFLICT (receipt_hash) DO NOTHING;

-- name: put_blob
INSERT INTO blobs (blob_hash, codec, raw_bytes, body) VALUES (:hash, :codec, :raw_bytes, :body)
ON CONFLICT (blob_hash) DO NOTHING;

-- name: put_message
INSERT INTO agent_messages (agent_id, position, blob_hash) VALUES (:agent, :position, :hash);

-- name: put_agent
INSERT INTO agents (agent_id, run_id, role, island, phase, next_step, tool_calls, tokens_used, target, archetype, rung, stop_reason)
VALUES (:agent, :run, :role, :island, :phase, :next_step, :tool_calls, :tokens, :target, :archetype, :rung, :stop)
ON CONFLICT (agent_id) DO UPDATE SET
    phase = excluded.phase, next_step = excluded.next_step, tool_calls = excluded.tool_calls,
    tokens_used = excluded.tokens_used, rung = excluded.rung, stop_reason = excluded.stop_reason;

-- name: move_agent
-- As put_agent, for an agent that has a step and so has a row. That is almost always, and this one takes a
-- fraction of the time and of the memory.
UPDATE agents SET phase = :phase, next_step = :next_step, tool_calls = :tool_calls, tokens_used = :tokens,
                  rung = :rung, stop_reason = :stop
WHERE agent_id = :agent;

-- name: offer_elite
-- complexity_band is part of the key.
INSERT INTO archive_cells (run_id, island, entity, measure_family, method, effect_band, complexity_band, schema_version, elite, score)
VALUES (:run, :island, :entity, :family, :method, :band, :complexity, 2, :elite, :score)
ON CONFLICT (run_id, island, entity, measure_family, method, effect_band, complexity_band) DO UPDATE SET
    visits = archive_cells.visits + 1,
    elite = CASE WHEN excluded.score > archive_cells.score
                   OR (excluded.score = archive_cells.score AND excluded.elite < archive_cells.elite)
                 THEN excluded.elite ELSE archive_cells.elite END,
    score = CASE WHEN excluded.score > archive_cells.score THEN excluded.score ELSE archive_cells.score END
RETURNING elite;

-- name: vacate_cell
-- No row means the elite was replaced already.
DELETE FROM archive_cells
WHERE run_id = :run AND island = :island AND entity = :entity AND measure_family = :family AND method = :method
  AND effect_band = :band AND complexity_band = :complexity AND elite = :elite
RETURNING score;

-- name: list_test
-- vault-ledger.db. Once per hypothesis, in the transaction of charge_vault and before it.
INSERT INTO vault_tests (freeze_hash, hypothesis_id) VALUES (:freeze, :hypothesis);

-- name: link_lineage
-- vault-ledger.db. Before charge_vault, once per lineage that earlier versions gave to this data.
INSERT INTO former_lineages (lineage, former) VALUES (:lineage, :former) ON CONFLICT (lineage, former) DO NOTHING;

-- name: add_population
-- vault-ledger.db. After the sketches of all other lineages were compared with it, in one transaction.
INSERT INTO populations (lineage, sketch_hash, sketch) VALUES (:lineage, :sketch_hash, :sketch)
ON CONFLICT (lineage, sketch_hash) DO NOTHING;

-- name: link_population
-- vault-ledger.db. Why link_lineage joined these two, in the same transaction. The first reason stays.
INSERT INTO population_links (lineage, other, verdict, version, population_id, linked_ms)
VALUES (:lineage, :other, :verdict, :version, :population, :now)
ON CONFLICT (lineage, other) DO NOTHING;

-- name: charge_vault
-- Its own transaction, taken with BEGIN IMMEDIATE. Durable before the first vault read.
-- An earlier charge counts if it was for this very vault, or for one of its kin: the same lineage, a
-- lineage that an earlier version gave to it, one with the same rows, or, step by step, any lineage
-- charged for the same vault. A time range excludes a charge of the same lineage only: with other columns
-- it may be the range of another column.
WITH RECURSIVE linked (lineage, other) AS (
    SELECT f.lineage, f.former FROM former_lineages AS f
    UNION
    SELECT a.lineage, b.lineage FROM vault_charges AS a
    JOIN vault_charges AS b ON b.vault_fingerprint = a.vault_fingerprint
), kin (lineage) AS (
    SELECT c.lineage FROM vault_charges AS c WHERE c.lineage = :lineage OR c.vault_fingerprint = :vault
    UNION
    SELECT f.former FROM former_lineages AS f WHERE f.lineage = :lineage
    UNION
    SELECT linked.other FROM kin JOIN linked ON linked.lineage = kin.lineage
), prior AS (
    SELECT COALESCE(SUM(c.m_run), 0) AS m, COUNT(*) FILTER (WHERE c.finalists > 0) AS uses FROM vault_charges AS c
    WHERE c.vault_fingerprint = :vault
       OR (c.lineage IN (SELECT kin.lineage FROM kin)
           AND NOT (c.lineage = :lineage AND c.range_start_ms IS NOT NULL AND :range_start IS NOT NULL
                    AND (c.range_end_ms < :range_start OR c.range_start_ms > :range_end)))
)
INSERT INTO vault_charges (freeze_hash, run_id, vault_fingerprint, lineage, range_start_ms, range_end_ms,
                           m_run, finalists, m_prior, uses_prior, ledger_new, charged_ms)
SELECT :freeze, :run, :vault, :lineage, :range_start, :range_end, :m_run, :finalists, prior.m, prior.uses,
       CASE WHEN EXISTS (SELECT 1 FROM vault_charges AS c JOIN kin ON kin.lineage = c.lineage) THEN 0 ELSE 1 END,
       :now
FROM prior WHERE TRUE
ON CONFLICT (freeze_hash) DO NOTHING;

-- name: read_charge
SELECT m_run, m_prior, uses_prior, ledger_new FROM vault_charges WHERE freeze_hash = :freeze;

-- name: evict_memo
DELETE FROM sql_memo WHERE memo_key IN (
    SELECT memo_key FROM (
        SELECT memo_key, SUM(size_bytes) OVER (ORDER BY last_used DESC, memo_key) AS running FROM sql_memo
    ) AS ranked WHERE running > :budget);

-- name: calibration
SELECT COUNT(*) AS scored, AVG(covered) AS coverage, AVG(absolute_error) AS mean_absolute_error
FROM (SELECT o.covered, o.absolute_error FROM prediction_outcomes AS o
      JOIN predictions AS p ON p.prediction_id = o.prediction_id
      WHERE p.program_id = :program ORDER BY p.seq DESC LIMIT :window) AS recent;

-- name: promote_adapter
UPDATE adapters SET state = 'retired'
WHERE state = 'active' AND base_model = (SELECT base_model FROM adapters WHERE adapter_hash = :adapter);
UPDATE adapters SET state = 'active', promotion_receipt = :receipt WHERE adapter_hash = :adapter RETURNING version;

-- name: stale_batches
UPDATE rollout_batches SET state = 'stale'
WHERE run_id = :run AND state = 'accepted' AND adapter_version < :oldest_accepted;

-- name: consume_batch
-- In the transaction that writes the checkpoint. No row means it was used or is stale.
UPDATE rollout_batches SET state = 'consumed', consumed_step = :optimizer_step
WHERE batch_id = :batch AND state = 'accepted' RETURNING rollouts;
```

| Operation | Statements, in one transaction |
| :--- | :--- |
| Any write | `fence` first. A statement that must change a row and changes none is an error, and the transaction ends without effect |
| `begin_step`, new | `reserve`, `open_step` |
| `begin_step`, found `started` | `charge_abandoned`, `lose_attempts` and `forget_attempts`, then `reserve` and `retry_step`; or `quarantine_step` at the attempt limit |
| `AttemptLedger::reserve` | `reserve_attempt`; barrier |
| `AttemptLedger::settle` | `settle_attempt`. No row, and no change, when the turn has ended |
| `ProgramCrashes::add` | `count_crash`; barrier |
| `commit_step` | Blobs, `settle_run`, `finish_step` for `StepOutcome::Ok` or `fail_step` for `StepOutcome::Err`, `forget_attempts`, agent row, `agent_messages`, `append_event` per event |
| `register_hypothesis` | `register_hypothesis` and, if it changed a row, `count_hypothesis`; then `register_implicit` per group, and one `count_hypothesis` for as many of them as were new |
| `ControlStore::commit` (internal to `localrsi-swarm`) | `append_control` per event, then the rows of each event (`put_blob`, `put_message`, `put_receipt`, `put_agent` or, for an agent that has a row, `move_agent`) with its `append_event`. `read_ends` only when the writer does not know the ends of the run. `08`, section 12.4 |
| Close of an epoch | Archive and card rows, agent rows, `close_epoch`; barrier |
| `VaultLedger::charge` | `read_charge`. Without a row: `list_test` per hypothesis, `charge_vault`, `read_charge` |
| `Stores::inherit_lineages` | `link_lineage` per former lineage, before the Vault Gate charges |
| `Stores::inherit_populations` | Compares every sketch in the ledger, 64 at a time, before the transaction, and in it the ones that came since; `link_population` and `link_lineage` in both directions per lineage that is the same or not excluded; `add_population` per sketch |
| `put_checkpoint` after a GRPO step | Insert checkpoint, `consume_batch` per batch |
| `promote_adapter` | `promote_adapter` |

**Isolation.** SQLite uses `BEGIN IMMEDIATE`. Postgres uses `READ COMMITTED`: `fence` locks the run row, so writers of one run are serialized. `charge_vault` spans runs, so on Postgres it runs after `LOCK TABLE vault_charges IN SHARE ROW EXCLUSIVE MODE`. Without that lock, two runs could both miss the other's M.

---

## 8. Wire formats

### 8.1 Cluster

**`crates/localrsi-cluster/proto/cluster.proto`**

```proto
syntax = "proto3";

package localrsi.cluster.v1;

// Plaintext listener, open only while a join code is valid (10 minutes, one use).
// Every field is public or authenticated: MACs are blake3 keyed with the 128-bit join secret.
service Pairing {
  rpc Pair(PairRequest) returns (PairResponse);
}

message PairRequest {
  string node_name = 1;
  bytes csr_der = 2;          // the node's private key never leaves the node
  bytes nonce = 3;            // 16 random bytes
  bytes mac = 4;              // keyed_hash(secret, "join" || nonce || node_name || csr_der)
}

message PairResponse {
  bytes node_id = 1;          // 16 bytes
  bytes certificate_der = 2;  // client and server auth, signed by the cluster CA
  bytes ca_certificate_der = 3;
  uint32 cluster_port = 4;
  bytes mac = 5;              // keyed_hash(secret, "accept" || nonce || fields 1 to 4)
}

// mTLS listener. Both sides present a certificate signed by the cluster CA.
service Cluster {
  // One long-lived stream per worker. Closing it marks the worker Lost.
  rpc Session(stream WorkerMessage) returns (stream CoordinatorMessage);
  // Idempotent on batch_id.
  rpc SubmitBatch(RolloutBatch) returns (BatchAck);
  // Resumable from any chunk index.
  rpc FetchAdapter(FetchAdapterRequest) returns (stream AdapterChunk);
  // Long poll, at most 10 s. An empty answer means no work.
  rpc ClaimTurn(ClaimTurnRequest) returns (ClaimTurnResponse);
  // Every 2 s while leases are held.
  rpc HeartbeatLease(HeartbeatLeaseRequest) returns (HeartbeatLeaseResponse);
  // Idempotent on (step_id, token).
  rpc SubmitTurnResult(SubmitTurnResultRequest) returns (SubmitTurnResultResponse);
  // The worker returns turns it will not finish.
  rpc RevokeLease(RevokeLeaseRequest) returns (RevokeLeaseResponse);
}

message WorkerMessage {
  oneof message {
    WorkerHello hello = 1;    // first message only
    Heartbeat heartbeat = 2;  // every 2 s
    TaskFailed task_failed = 3;
    CalibrationReply calibration = 4;
  }
}

message WorkerHello {
  string hardware_json = 1;   // localrsi_types::hardware::HardwareProfile
  uint32 slots = 2;
  uint64 adapter_version = 3;
  bytes base_weights_hash = 4;
  bytes tokenizer_hash = 5;
  string backend_version = 6;
}

message Heartbeat {
  uint64 adapter_version = 1;
  uint32 free_slots = 2;
  float tokens_per_second = 3;
}

message TaskFailed {
  bytes step_id = 1;
  string error_json = 2;      // localrsi_types::error::ErrorReport
}

// Turns are pulled with `ClaimTurn`, so field 1 (a pushed task) is reserved.
message CoordinatorMessage {
  reserved 1;
  oneof message {
    AdapterBroadcast adapter = 2;
    Cancel cancel = 3;
    Drain drain = 4;          // finish current tasks, then close
    CalibrationRequest calibration = 5;
  }
}

// Sent after WorkerHello and after every backend restart: 8 fixed sequences. The worker gets
// no task before it answers.
message CalibrationRequest {
  repeated TokenSequence sequences = 1;
}

message TokenSequence {
  repeated uint32 tokens = 1;   // packed
}

message CalibrationReply {
  repeated TokenLogprobs sequences = 1;
}

message TokenLogprobs {
  repeated float logprobs = 1;  // packed, one per token after the first
}

// Revokes a lease.
message Cancel {
  bytes step_id = 1;
  LeaseToken token = 2;
}

message Drain {}

message RolloutTask {
  bytes step_id = 1;
  string model = 2;
  uint64 adapter_version = 3;
  repeated Message messages = 4;
  Sampling sampling = 5;
  uint32 lease_ms = 6;        // reassigned when this passes without a result
}

message Message {
  string role = 1;
  string content = 2;         // redacted before it is constructed
  optional string tool_call_id = 3;
}

message Sampling {
  double temperature = 1;
  double top_p = 2;
  uint32 max_tokens = 3;
  repeated string stop = 4;
  optional uint64 seed = 5;
}

message RolloutBatch {
  uint32 schema_version = 1;
  bytes batch_id = 2;
  bytes job_id = 3;
  uint64 adapter_version = 4;
  optional bytes adapter_hash = 5;
  bytes tokenizer_hash = 6;
  repeated Rollout rollouts = 7;
  uint64 generation_ms = 8;
  // node_id is taken from the client certificate, never from the message.
}

message Rollout {
  bytes step_id = 1;
  bytes prompt_tokens_hash = 2;
  repeated uint32 tokens = 3;   // packed
  repeated float logprobs = 4;  // packed, natural log, same length as tokens
  FinishReason finish = 5;
}

enum FinishReason {
  FINISH_REASON_UNSPECIFIED = 0;  // rejected
  FINISH_REASON_STOP = 1;
  FINISH_REASON_LENGTH = 2;
  FINISH_REASON_TOOL_CALL = 3;
}

message BatchAck {
  bool accepted = 1;            // false: stale adapter or unknown task
  uint64 oldest_accepted = 2;
}

message AdapterBroadcast {
  uint32 schema_version = 1;
  bytes job_id = 2;
  string adapter_json = 3;      // localrsi_types::inference::LoraAdapterRef
  uint32 chunk_bytes = 4;       // 1 MiB
  uint32 chunks = 5;
  uint64 oldest_accepted = 6;
}

message FetchAdapterRequest {
  bytes adapter_hash = 1;
  uint32 first_chunk = 2;
}

message AdapterChunk {
  uint32 index = 1;
  bytes data = 2;
}

// Fencing token. Compared for equality with the current token of the step.
message LeaseToken {
  uint64 run_epoch = 1;
  uint64 lease_epoch = 2;
}

message ClaimTurnRequest {
  uint32 free_lanes = 1;
  uint64 adapter_version = 2;
  repeated fixed64 prefixes = 3;   // at most 64, newest first
}

message ClaimTurnResponse {
  repeated LeasedTurn turns = 1;   // at most free_lanes
}

message LeasedTurn {
  RolloutTask task = 1;            // task.lease_ms is 6000
  LeaseToken token = 2;
  optional string json_schema = 3;
  bool token_logprobs = 4;
  uint64 deadline_ms = 5;          // duration, not a time of day
}

message HeldLease {
  bytes step_id = 1;
  LeaseToken token = 2;
  uint32 tokens_generated = 3;
}

message HeartbeatLeaseRequest {
  repeated HeldLease leases = 1;
}

message HeartbeatLeaseResponse {
  repeated LeaseVerdict verdicts = 1;   // same order as the request
}

enum LeaseVerdict {
  LEASE_VERDICT_UNSPECIFIED = 0;   // treated as FENCED
  LEASE_VERDICT_HELD = 1;
  LEASE_VERDICT_FENCED = 2;        // stop and discard
}

message SubmitTurnResultRequest {
  bytes step_id = 1;
  LeaseToken token = 2;
  bytes content_hash = 3;          // of_parts("localrsi.blob.v1", [text])
  oneof result {
    TurnOutput output = 4;
    string error_json = 5;         // localrsi_types::error::ErrorReport
  }
}

message TurnOutput {
  string text = 1;                 // redacted by the worker and again by the coordinator
  FinishReason finish = 2;
  uint32 prompt_tokens = 3;
  uint32 cached_prompt_tokens = 4;
  uint32 completion_tokens = 5;
  uint64 adapter_version = 6;      // must equal the version of the task
  optional Rollout trace = 7;      // when token_logprobs was set
}

message SubmitTurnResultResponse {
  SubmitVerdict verdict = 1;
}

enum SubmitVerdict {
  SUBMIT_VERDICT_UNSPECIFIED = 0;
  SUBMIT_VERDICT_ACCEPTED = 1;
  SUBMIT_VERDICT_DUPLICATE = 2;
  SUBMIT_VERDICT_FENCED = 3;
}

message RevokeLeaseRequest {
  repeated HeldLease leases = 1;
  string reason = 2;
}

message RevokeLeaseResponse {}
```

**`crates/localrsi-cluster/build.rs`**

```rust
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=proto/cluster.proto");
    // `protox` compiles the schema in Rust, so contributors need no `protoc` binary.
    let descriptors = protox::compile(["proto/cluster.proto"], ["proto"])?;
    tonic_prost_build::configure().compile_fds(descriptors)?;
    Ok(())
}
```

Message size limit: 4 MiB for calls, 1 MiB plus overhead for adapter chunks. Unknown enum values and byte fields of the wrong length are refused with `INVALID_ARGUMENT`.

### 8.2 Python workers

Frame header, limits and messages: `sidecar.rs`. Arrow columns: `columns.rs`. JSON messages are the `serde` form of the Rust types. The Python side reads the header like this:

```python
import struct

HEADER = struct.Struct("<4sHBBIIQQ")  # magic, version, kind, flags, request, reserved, sequence, length
LIMITS = {4: 8 << 20, 6: 0, 9: 0, 10: 0}


def read_header(raw: bytes, expected_sequence: int) -> tuple[int, int, int]:
    magic, version, kind, flags, request, reserved, sequence, length = HEADER.unpack(raw)
    if magic != b"LRSI" or version != 1 or flags or reserved or not 1 <= kind <= 10:
        raise ValueError("bad frame header")
    if sequence != expected_sequence or length > LIMITS.get(kind, 1 << 20):
        raise ValueError("bad frame sequence or length")
    return kind, request, length
```

### 8.3 Decision Program

The normative schema of `*.localrsi.yaml` is `CompiledProgram` in `program.rs`. An annotated example is in `02`, section 9.1.

---

## 9. Contract tests

They ship with the scaffold commit and must stay green in every worktree.

**`crates/localrsi-types/tests/contracts.rs`**

```rust
//! Contract tests: object safety, `Send`, wire stability, scope enforcement.
use std::sync::Arc;

use arrow_array::RecordBatch;
use localrsi_types::{
    async_trait, cluster, control, data::*, error::*, hardware, id::*, inference::*, num::*,
    program::*, redact::*, sandbox::*, sidecar, specialize, store, swarm::*, time::*, verify::*,
};

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

#[test]
fn every_trait_is_object_safe_and_shareable() {
    assert_send_sync::<dyn Clock>();
    assert_send_sync::<dyn DataSource>();
    assert_send_sync::<dyn Redactor>();
    assert_send_sync::<dyn SandboxExecutor>();
    assert_send_sync::<dyn Verifier>();
    assert_send_sync::<dyn Analytics>();
    assert_send_sync::<dyn Predictor>();
    assert_send_sync::<dyn VaultGate>();
    assert_send_sync::<dyn InferenceBackend>();
    assert_send_sync::<dyn hardware::HardwareProbe>();
    assert_send_sync::<dyn hardware::TierPlanner>();
    assert_send_sync::<dyn specialize::TrainerBackend>();
    assert_send_sync::<dyn cluster::RolloutPool>();
    assert_send_sync::<dyn sidecar::SidecarHost>();
    assert_send_sync::<dyn store::RunStore>();
    assert_send_sync::<dyn store::VaultLedger>();
    assert_send_sync::<dyn store::PredictionLedger>();
    assert_send_sync::<dyn store::MemoStore>();
    assert_send_sync::<dyn store::ProjectStore>();
    assert_send_sync::<dyn control::ControlPort>();
    assert_send_sync::<dyn control::SnapshotSource>();
    assert_send_sync::<dyn hardware::HostPort>();
    fn assert_send<T: Send + ?Sized>() {}
    assert_send::<dyn sidecar::SidecarSession>();
    assert_send::<dyn RedactionStream>();
}

struct Source(AccessScope, SchemaCatalog, OntologyGraph, VisibleSchema);

#[async_trait]
impl DataSource for Source {
    fn scope(&self) -> AccessScope {
        self.0
    }
    fn isolation(&self) -> VaultIsolation {
        VaultIsolation::Physical
    }
    fn catalog(&self) -> &SchemaCatalog {
        &self.1
    }
    fn ontology(&self) -> &OntologyGraph {
        &self.2
    }
    fn schema(&self) -> &VisibleSchema {
        &self.3
    }
    async fn query(&self, _: &SqlRequest) -> Result<QueryResult, DataError> {
        Err(DataError::Execute {
            kind: QueryFailure::EngineRejected,
        })
    }
    async fn fingerprint(&self, _: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        Err(LocalRsiError::NotImplemented { feature: "test" }.into())
    }
}

fn source(scope: AccessScope) -> Arc<dyn DataSource> {
    let fp = ContentHash::of_parts("t", &[]);
    Arc::new(Source(
        scope,
        SchemaCatalog {
            schema_version: 1,
            source_name: "t".into(),
            dialect: SqlDialect::DataFusion,
            tables: vec![],
            dataset_fingerprint: fp,
        },
        OntologyGraph {
            schema_version: 1,
            catalog_fingerprint: fp,
            entities: vec![],
            relations: vec![],
            measures: vec![],
        },
        VisibleSchema {
            dialect: SqlDialect::DataFusion,
            tables: vec![],
        },
    ))
}

#[test]
fn a_production_source_never_becomes_an_agent_handle() {
    assert!(DiscoveryHandle::new(source(AccessScope::Production)).is_none());
    assert!(DiscoveryHandle::new(source(AccessScope::Discovery)).is_some());
}

#[test]
fn the_inner_holdout_is_out_of_reach_for_agents() {
    let (fit, held) = (
        AccessScope::Fit { fold: 0 },
        AccessScope::InnerHoldout { fold: 0 },
    );
    assert!(DiscoveryHandle::new(source(fit)).is_some());
    assert!(DiscoveryHandle::new(source(held)).is_none());
    assert!(InnerHoldoutHandle::new(source(held)).is_some());
    for scope in [AccessScope::Discovery, fit, AccessScope::Production] {
        assert!(InnerHoldoutHandle::new(source(scope)).is_none());
    }
}

#[test]
fn verdicts_and_partitions_are_flat_on_the_wire() {
    let result = FalsifierResult {
        falsifier: FalsifierKind::SimpsonParadox,
        applicable: true,
        verdict: Verdict::Reject {
            check: CheckId::SignReversal,
        },
        metrics: [("reversed_weight".to_owned(), finite(1.0))].into(),
        explanation: Redacted::literal("reversed in every stratum"),
        query_receipts: vec![],
    };
    let json = serde_json::to_string(&result).unwrap();
    assert!(json.contains(r#""verdict":"reject","check":"sign_reversal""#));
    assert_eq!(
        serde_json::from_str::<FalsifierResult>(&json).unwrap(),
        result
    );
    let side = Partition::InnerHoldout { fold: 3 };
    let json = serde_json::to_string(&side).unwrap();
    assert_eq!(json, r#"{"side":"inner_holdout","fold":3}"#);
    assert_eq!(serde_json::from_str::<Partition>(&json).unwrap(), side);
}

pub fn finite(v: f64) -> FiniteF64 {
    FiniteF64::new(v).unwrap()
}

fn program() -> CompiledProgram {
    let h = |s: &str| ContentHash::of_parts(s, &[]);
    let body = ProgramBody {
        inputs: vec![ProgramInput {
            table: TableRef {
                schema: None,
                name: "orders".into(),
            },
            columns: vec![
                InputColumn {
                    name: "customer_id".into(),
                    logical_type: LogicalType::Int,
                },
                InputColumn {
                    name: "amount".into(),
                    logical_type: LogicalType::Decimal {
                        precision: 12,
                        scale: 2,
                    },
                },
            ],
        }],
        nodes: vec![
            ProgramNode {
                id: "base".into(),
                op: NodeOp::Sql {
                    query: Redacted::literal(
                        "SELECT grp, n, successes FROM orders -- 'no': yes\nWHERE a > 1",
                    ),
                },
            },
            ProgramNode {
                id: "test".into(),
                op: NodeOp::Stat {
                    input: "base".into(),
                    shape: SampleShape::GroupedCounts,
                    test: StatTest::TwoProportionZ,
                    direction: Direction::Less,
                },
            },
            ProgramNode {
                id: "alert".into(),
                op: NodeOp::Rule {
                    input: "test".into(),
                    all: vec![
                        Comparison {
                            field: "effect".into(),
                            op: CompareOp::Lt,
                            value: finite(-0.02),
                        },
                        Comparison {
                            field: "p_value".into(),
                            op: CompareOp::Lt,
                            value: finite(1e-12),
                        },
                    ],
                    action: "no".into(),
                },
            },
        ],
        drift: vec![DriftGuard {
            node: "base".into(),
            column: "n".into(),
            edges: vec![finite(100.0)],
            reference: vec![UnitF64::new(0.25).unwrap(), UnitF64::new(0.75).unwrap()],
            max_psi: finite(0.2),
        }],
        prediction: Some(PredictionSpec {
            target: "churn_rate_7d".into(),
            node: "test".into(),
            field: "effect".into(),
            horizon_ms: 604_800_000,
            outcome_query: Redacted::literal(
                "SELECT avg(churned) AS actual FROM orders WHERE ts >= $as_of AND ts < $resolves_at",
            ),
            half_width: finite(0.013),
            coverage: UnitF64::new(0.8).unwrap(),
            min_coverage: UnitF64::new(0.7).unwrap(),
            window: 50,
        }),
    };
    let hypothesis_id = HypothesisId::derive(&[b"x"]);
    let body_hash = ContentHash::of_json("localrsi.program_body.v1", &body).unwrap();
    CompiledProgram {
        schema_version: 1,
        program_id: ProgramId::derive(&[&hypothesis_id.0, &body_hash.0]),
        finding: "F-0007".into(),
        hypothesis_id,
        source_receipt: h("r"),
        certificate: h("c"),
        body,
    }
}

#[test]
fn program_round_trips_through_yaml_and_json() {
    let p = program();
    let yaml = serde_saphyr::to_string(&p).unwrap();
    println!("{yaml}");
    let back: CompiledProgram = serde_saphyr::from_str(&yaml).unwrap();
    assert_eq!(back, p);
    assert_eq!(serde_saphyr::to_string(&back).unwrap(), yaml);
    let json = serde_json::to_string(&p).unwrap();
    assert_eq!(serde_json::from_str::<CompiledProgram>(&json).unwrap(), p);
    // A model node is not expressible.
    let hostile = yaml.replace("kind: sql", "kind: llm");
    assert_ne!(hostile, yaml);
    assert!(serde_saphyr::from_str::<CompiledProgram>(&hostile).is_err());
    assert!(
        serde_saphyr::from_str::<CompiledProgram>(
            &yaml.replace("half_width: 0.013", "half_width: .nan")
        )
        .is_err()
    );
}

#[test]
fn run_config_and_event_round_trip() {
    let cfg = RunConfig::Discover {
        config: Box::new(SwarmConfig {
            schema_version: 1,
            seed: 7,
            trajectories: 500,
            islands: 8,
            migration_interval: 64,
            skeptics_per_candidate: 2,
            archive_max_cells: 10_000,
            split: SplitPreference::Auto,
            min_isolation: VaultIsolation::Rewriter,
            correction: Correction::BenjaminiHochberg,
            alpha: UnitF64::new(0.05).unwrap(),
            max_finalists: 64,
            agent: AgentLimits::default(),
            query: QueryLimits::default(),
            sandbox: SandboxLimits::default(),
            budget: BudgetSpec::default(),
            egress: EgressClass::None,
            model: "qwen3-8b".into(),
            focus: None,
            control: ControlPolicy::default(),
        }),
    };
    assert_eq!(
        serde_json::from_str::<RunConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(),
        cfg
    );
    let event = SwarmEvent {
        schema_version: 1,
        run_id: RunId::derive(&[]),
        seq: 1,
        at: UnixMillis(0),
        kind: SwarmEventKind::PhaseEntered {
            phase: RunPhase::Seal,
        },
    };
    let json = serde_json::to_string(&event).unwrap();
    assert_eq!(serde_json::from_str::<SwarmEvent>(&json).unwrap(), event);
    println!(
        "{json}\nevent {} B, snapshot {} B, completion request {} B",
        size_of::<SwarmEvent>(),
        size_of::<AgentSnapshot>(),
        size_of::<CompletionRequest>()
    );
}

#[test]
fn split_rules_are_flat_and_ordered_isolation() {
    let t = TableSplit {
        table: TableRef {
            schema: None,
            name: "t".into(),
        },
        class: TableClass::Entity {
            column: "id".into(),
        },
    };
    let json = serde_json::to_string(&t).unwrap();
    assert_eq!(serde_json::from_str::<TableSplit>(&json).unwrap(), t);
    assert!(VaultIsolation::Physical < VaultIsolation::Rewriter);
    assert!(EgressClass::None < EgressClass::Transcripts);
}

#[test]
fn vault_values_do_not_print() {
    let s = TestSample::Values {
        a: vec![finite(123.456)],
        b: vec![],
    };
    assert!(!format!("{s:?}").contains("123"));
}

#[test]
fn token_traces_reject_bad_logprobs() {
    assert!(TokenTrace::new(vec![1], vec![f32::NAN]).is_err());
    assert!(TokenTrace::new(vec![1], vec![0.1]).is_err());
    assert!(TokenTrace::new(vec![1, 2], vec![-0.1]).is_err());
    assert!(serde_json::from_str::<TokenTrace>(r#"{"tokens":[1],"logprobs":[]}"#).is_err());
}

#[allow(dead_code)]
fn batches_cross_threads(b: RecordBatch) -> impl Send + Sync {
    b
}
```

Each implementing crate adds the tests of its own spec. In addition:

| Crate | Required by this document |
| :--- | :--- |
| `swarm` | Every row of section 7.4 against SQLite, and against Postgres when `LOCALRSI_TEST_PG` is set: fencing, budget race, retry, quarantine, failed step, cached tokens, duplicate and implicit hypotheses, ledger overlap, a zero-finalist charge that adds M but no use, append-only triggers, adapter swap, batch reuse |
| `swarm` | 200 random `kill -9` points (NFR-025, NFR-026) |
| `sql-vault` | `trybuild`: `SealedSql` cannot be built, `SealedVault` cannot be cloned or used twice |
| `verifier` | `trybuild`: no p-value without a `Registration`. The vectors of `05` §5.6 for both denominators |
| `cli` | One test per `Exit` value. `Cli::command().debug_assert()`. Every command and flag in `01` §2 parses, and nothing else does |
| `data-fabric` | Frame fuzzing from Python and Rust; a worker killed mid-frame |
| Workspace | The graph check of ARC-04 |

---

## 10. Coverage of the brief

| Asked for | Where |
| :--- | :--- |
| `DataSource`, `SchemaCatalog`, `OntologyGraph`, `VaultSplitSpec`, `VaultRewriteResult` | `data.rs` |
| `Redactor`, `RedactionReport` | `redact.rs` |
| `SandboxExecutor`, `TransformSpec`, `TransformResult` | `sandbox.rs` |
| `Verifier`, `FalsificationReport`, `GroundingReport`, `RewardBreakdown`, `VaultCertificate` | `verify.rs` |
| `InferenceBackend`, `ModelDescriptor`, `CompletionRequest`, `CompletionChunk`, `LoraAdapterRef` | `inference.rs` |
| `HardwareProfile`, `ResearchTier`, `TierPlan` | `hardware.rs` |
| `SwarmConfig`, `HypothesisCandidate`, `ArchiveCell`, `SwarmEvent` | `swarm.rs` |
| `CompiledProgram` | `program.rs` |
| Control plane of `08`: `ControlPort`, `ControlCommand`, `SwarmSnapshot`, `SnapshotSource` | `control.rs` |
| `SpecializeConfig`, `DatasetAuditReport`, `SpecializePlan`, `TrainerBackend`, `TrainingCheckpoint` | `specialize.rs` |
| `ClusterNode`, `RolloutBatch`, `AdapterBroadcast` | `cluster.rs` |
| Tables: runs, hypotheses, archive cells, SQL memo, verification receipts, prediction ledger | Section 7 |
| Workspace manifest with reasons | Section 3 |

The open points of the first draft are resolved in `07-SPEC-REVIEW.md`, section 2.
