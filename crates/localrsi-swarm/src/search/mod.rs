//! What the swarm looks for: islands, archive, novelty, blackboard, and who gets the next turn.
//!
//! Pure like `core`: no I/O, clock, float or `HashMap` (test `pure_core`).

pub(crate) mod allot;
pub(crate) mod archetype;
pub(crate) mod archive;
pub(crate) mod bandit;
pub(crate) mod blackboard;
pub(crate) mod island;
pub(crate) mod migration;
pub(crate) mod novelty;
pub(crate) mod parents;
pub(crate) mod route;
pub(crate) mod rung;
