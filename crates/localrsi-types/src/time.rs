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
