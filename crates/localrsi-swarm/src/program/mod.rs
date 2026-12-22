//! Zero-token Decision Programs: from a certificate to a YAML file, and from there to actions and
//! scored predictions (`02`, section 9).
//!
//! Nothing here can reach a model. This crate has no path to `localrsi-inference`, and a program
//! has no node that could ask for one (FR-086).

mod compile;
mod graph;
mod run;
#[cfg(test)]
mod tests;
mod watch;

pub(crate) use compile::compile;
#[cfg(test)]
pub(crate) use compile::complete;
pub use compile::{complete_program, program_from_yaml, program_to_yaml};
#[cfg(test)]
pub(crate) use run::Runner;
pub(crate) use run::{Executed, run};
pub(crate) use watch::{Watch, watch};
