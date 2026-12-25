//! Sources, partitioning, ontology, and the host for Python workers.
//!
//! ```text
//! open ──> OpenSource ──propose_split──> VaultSplitSpec
//!              │
//!             seal ──> SealedSource { discovery, folds, vault ticket, profile }
//! ```
//!
//! For files and `--snapshot`, `seal` writes each side of the split into a directory of its own
//! before any agent query runs, and the Discovery context knows only its directory. For a live
//! PostgreSQL server the rewriter of `localrsi-sql-vault` confines each query instead. Both
//! paths use the same guard, the same masks and the same error classes.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

mod backend;
mod dsn;
mod engine;
mod fabric;
mod files;
mod isolate;
#[doc(hidden)]
pub mod link_check;
mod meter;
mod names;
pub mod net;
mod ontology;
mod partition;
mod plan;
mod population;
mod postgres;
mod private;
mod profile;
mod reason;
mod sidecar;
mod source;
mod sql;
mod survey;
mod ticket;

pub use dsn::Dsn;
pub use fabric::{
    FabricDeps, FoldSources, OpenSource, Outside, SealedSource, SourceConfig, SourceLocation,
    SplitPins, open, open_pinned, open_pinned_with, open_production, open_production_with,
    open_with, split_hash,
};
pub use files::{DuckDb, TableIntake};
pub use isolate::EntityOverlap;
pub use ontology::{Neighborhood, neighborhoods, pack_schema};
pub use population::{POPULATION_VERSION, Population, compare_populations};
pub use profile::{ColumnProfile, TableProfile};
pub use sidecar::ProcessSidecarHost;
pub use source::DataPlane;
