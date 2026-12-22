//! Passes over a fixed training set, with a check after each. Used by RFT and DPO in `train` and
//! by the RFT route of `specialize`.

use async_trait::async_trait;
use localrsi_types::{
    error::SwarmError,
    id::ContentHash,
    inference::LoraAdapterRef,
    specialize::{TrainRequest, TrainerBackend, TrainingCheckpoint},
};
use tokio_util::sync::CancellationToken;

use crate::{
    adapter::{AdapterStore, blocking},
    batch::{Row, publish},
    math::config,
    online::drive,
    receipt::Ledger,
};

#[async_trait]
pub(crate) trait Validate: Send + Sync {
    /// Higher is better. `None` is the policy that training starts from.
    async fn score(&self, adapter: Option<&LoraAdapterRef>) -> Result<f64, SwarmError>;
}

pub(crate) struct Passes<'a> {
    pub trainer: &'a dyn TrainerBackend,
    pub ledger: &'a Ledger,
    pub store: &'a AdapterStore,
    /// Without dataset and step count: both follow from the rows.
    pub request: TrainRequest,
    pub passes: u64,
}

pub(crate) struct Trained {
    /// `None` when nothing beat the start.
    pub best: Option<LoraAdapterRef>,
    /// The last pass brought no gain.
    pub plateaued: bool,
}

impl Passes<'_> {
    async fn import(
        &self,
        checkpoint: &TrainingCheckpoint,
        version: u64,
    ) -> Result<LoraAdapterRef, SwarmError> {
        let (store, source) = (self.store.clone(), checkpoint.adapter.clone());
        blocking(move || store.import(&source, version)).await
    }

    async fn discard(&self, hash: ContentHash) -> Result<(), SwarmError> {
        let store = self.store.clone();
        blocking(move || store.discard(hash)).await
    }

    /// Trains until a pass brings nothing on validation. Continues from the last checkpoint of the
    /// same job.
    pub async fn run(
        &self,
        rows: &[Row],
        validation: &dyn Validate,
        cancel: &CancellationToken,
    ) -> Result<Trained, SwarmError> {
        if rows.is_empty() {
            return Err(config("the training set is empty"));
        }
        let data = publish(rows)?;
        let hyper = &self.request.hyper;
        let per_step = u64::from(hyper.batch_size * hyper.gradient_accumulation).max(1);
        let mut request = TrainRequest {
            dataset_hash: Some(data.hash),
            ..self.request.clone()
        };
        // The schedule of the learning rate spans all passes.
        request.hyper.max_steps = (rows.len() as u64).div_ceil(per_step) * self.passes;
        let mut best = (validation.score(None).await?, None::<LoraAdapterRef>);
        let mut resume = self
            .ledger
            .runs
            .latest_checkpoint(self.ledger.lease.run_id)
            .await?
            .filter(|c| c.job_id == request.job_id);
        let first = resume
            .as_ref()
            .map_or(0, |c| c.step * self.passes / request.hyper.max_steps);
        if let Some(checkpoint) = &resume {
            let adapter = self.import(checkpoint, first).await?;
            let score = validation.score(Some(&adapter)).await?;
            if score > best.0 {
                best = (score, Some(adapter));
            }
        }
        for pass in first..self.passes {
            let checkpoint = drive(
                self.trainer,
                self.ledger,
                request.clone(),
                resume.take(),
                cancel,
            )
            .await?;
            self.ledger
                .runs
                .put_checkpoint(&self.ledger.lease, &checkpoint)
                .await?;
            let adapter = self.import(&checkpoint, pass + 1).await?;
            let score = validation.score(Some(&adapter)).await?;
            tracing::info!(pass, score, best = best.0, "validation after a pass");
            if score <= best.0 {
                self.discard(adapter.adapter_hash).await?;
                return Ok(Trained {
                    best: best.1,
                    plateaued: true,
                });
            }
            best = (score, Some(adapter));
            resume = Some(checkpoint);
        }
        Ok(Trained {
            best: best.1,
            plateaued: false,
        })
    }
}
