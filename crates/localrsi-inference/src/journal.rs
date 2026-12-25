//! Tries that a provider may bill, on disk before they are sent (`11f`, H-4).
//!
//! The governor knows what a run has spent, but only as long as its process lives. One turn can be
//! billed several times: a request that broke off and its retry, or a frontier model and the cheap
//! one after it. Each of them has its own entry, so that a crash in between loses none.

use std::{error::Error, fmt, sync::Arc};

use async_trait::async_trait;
use localrsi_types::{error::InferenceError, id::StepId};

use crate::budget::NanoUsd;

/// Installed with [`DollarBudgetGovernor::record_in`](crate::DollarBudgetGovernor::record_in), so
/// it covers every router that shares the governor.
#[async_trait]
pub trait AttemptJournal: Send + Sync {
    /// Returns the ID of the try once the entry survives a crash. No other try ever gets it: the
    /// cost can arrive after the entry was forgotten and the step has sent another request. After
    /// an error nothing is sent.
    async fn reserve(
        &self,
        step: StepId,
        most: NanoUsd,
    ) -> Result<u64, Box<dyn Error + Send + Sync>>;

    /// What the try did cost, and 0 if it was not billed. Until then it counts with `most`. An
    /// entry that is gone stays gone, and no other one changes.
    async fn settle(&self, attempt: u64, cost: NanoUsd)
    -> Result<(), Box<dyn Error + Send + Sync>>;
}

/// Cause of [`InferenceError::Connect`] when a try could not be written down. No request was sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotRecorded;

impl fmt::Display for NotRecorded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the cost of this call could not be recorded, so it was not sent")
    }
}

impl Error for NotRecorded {}

/// One try that is on disk.
pub(crate) struct Recorded {
    journal: Arc<dyn AttemptJournal>,
    step: StepId,
    attempt: u64,
}

impl Recorded {
    pub async fn write(
        journal: Arc<dyn AttemptJournal>,
        step: StepId,
        most: NanoUsd,
    ) -> Result<Self, InferenceError> {
        match journal.reserve(step, most).await {
            Ok(attempt) => Ok(Self {
                journal,
                step,
                attempt,
            }),
            Err(error) => {
                tracing::warn!(%step, %error, "a try cannot be recorded");
                Err(InferenceError::Connect(Box::new(NotRecorded)))
            }
        }
    }

    pub async fn settle(self, cost: NanoUsd) {
        let settled = self.journal.settle(self.attempt, cost).await;
        if let Err(error) = settled {
            tracing::warn!(step = %self.step, %error, "a try counts with all that it could cost");
        }
    }

    /// For the end of a stream, which cannot wait. If the process dies first, the try counts with
    /// all that it could cost.
    pub fn settle_later(self, cost: NanoUsd) {
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(self.settle(cost));
        }
    }
}
