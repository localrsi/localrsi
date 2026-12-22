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
