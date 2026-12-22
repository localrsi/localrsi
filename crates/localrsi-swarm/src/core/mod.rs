//! The pure heart of the swarm: agent records, state machine, reducer and epoch fold.
//!
//! Nothing here does I/O, reads a clock, takes a lock or uses a float, except `event`, where
//! verifier values are converted (CP-22). The test `pure_core` enforces it.

pub(crate) mod arena;
pub(crate) mod epoch;
pub(crate) mod event;
pub(crate) mod fsm;
pub(crate) mod fx;
pub(crate) mod hash;
pub(crate) mod hyps;
pub(crate) mod note;
pub(crate) mod reducer;
pub(crate) mod rng;
pub(crate) mod state;
#[cfg(test)]
mod tests;
