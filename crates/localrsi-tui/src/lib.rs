//! Live observatory.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::sync::Arc;

use localrsi_types::{
    control::{ControlPort, SnapshotSource},
    error::LocalRsiError,
    id::RunId,
    store::RunStore,
    swarm::SwarmEvent,
};
use tokio::sync::broadcast;

#[doc(hidden)]
pub mod link_check;

/// Attached to the process that owns the run.
pub struct LiveView {
    pub events: broadcast::Receiver<SwarmEvent>,
    pub snapshots: Arc<dyn SnapshotSource>,
    pub control: Arc<dyn ControlPort>,
}

/// Draws until the user quits. Catches up from `runs.events` after a `Lagged` receive, so it
/// never slows the swarm. With `live = None` it follows a run of another process from the store,
/// read-only.
pub async fn run(
    _run_id: RunId,
    _runs: Arc<dyn RunStore>,
    _live: Option<LiveView>,
) -> std::io::Result<()> {
    Err(std::io::Error::other(LocalRsiError::NotImplemented {
        feature: "tui::run",
    }))
}
