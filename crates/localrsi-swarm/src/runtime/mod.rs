//! Policies and shells around the reducer: pure rules first, then everything that touches the
//! outside.

pub(crate) mod action;
pub(crate) mod breaker;
pub(crate) mod brief;
pub(crate) mod budget;
pub(crate) mod coordinator;
pub(crate) mod engine;
pub(crate) mod front;
pub(crate) mod kernel;
pub(crate) mod memory;
pub(crate) mod observe;
pub(crate) mod pool;
pub(crate) mod prompt;
pub(crate) mod recover;
pub(crate) mod tool;
pub(crate) mod turn;
