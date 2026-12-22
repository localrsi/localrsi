//! Which ready turn gets the next free lane (spec `08`, section 3). Timing only: nothing here can
//! change what an agent sees (CP-18). Pure like `core`.

pub(crate) mod affinity;
pub(crate) mod drr;
pub(crate) mod lanes;
pub(crate) mod warm;
