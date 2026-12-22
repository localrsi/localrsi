//! Receipts and the run lifecycle shared by `specialize` and `train`.

use std::sync::Arc;

use localrsi_types::{
    error::{StoreError, SwarmError},
    hardware::HardwareProfile,
    id::ContentHash,
    inference::ModelDescriptor,
    num::MicroUsd,
    schema,
    store::{Lease, ReceiptKind, RunStore, StoredReceipt},
    swarm::{RunPhase, RunReceipt, RunStatus},
    verify::CertificationSummary,
};
use serde::Serialize;

/// One run in the store, with this process as its writer.
#[derive(Clone)]
pub(crate) struct Ledger {
    pub runs: Arc<dyn RunStore>,
    pub lease: Lease,
}

pub(crate) fn corrupt(error: serde_json::Error) -> SwarmError {
    StoreError::Corrupt(error).into()
}

const PHASES: [RunPhase; 8] = [
    RunPhase::Connect,
    RunPhase::Seal,
    RunPhase::Profile,
    RunPhase::Scout,
    RunPhase::Challenge,
    RunPhase::Freeze,
    RunPhase::Gate,
    RunPhase::Report,
];

/// What a run adds to its record.
#[derive(Default)]
pub(crate) struct Closing {
    pub freeze_hash: Option<ContentHash>,
    pub model: Option<ModelDescriptor>,
    pub adapter_hash: Option<ContentHash>,
    pub certification: Option<CertificationSummary>,
    pub certified: Vec<ContentHash>,
    pub rejected: Vec<ContentHash>,
    pub tokens: u64,
    pub spend: MicroUsd,
}

impl Ledger {
    /// Moves forward to `to`, one phase at a time. A phase that is already behind stays there, so
    /// a resumed run can call this again.
    pub async fn enter(&self, to: RunPhase) -> Result<(), SwarmError> {
        let mut now = self.runs.run(self.lease.run_id).await?.phase;
        while now < to {
            let Some(next) = PHASES.iter().copied().find(|p| *p > now) else {
                break;
            };
            self.runs.advance_phase(&self.lease, now, next).await?;
            now = next;
        }
        Ok(())
    }

    /// Stores a receipt. Its hash is that of its canonical JSON.
    pub async fn put<T: Serialize + Sync>(
        &self,
        kind: ReceiptKind,
        schema_version: u32,
        body: &T,
    ) -> Result<ContentHash, SwarmError> {
        let receipt_hash = ContentHash::of_json("localrsi.receipt.v1", body).map_err(corrupt)?;
        let body_json = serde_json::to_string(body).map_err(corrupt)?;
        let receipt = StoredReceipt {
            receipt_hash,
            kind,
            subject: None,
            schema_version,
            body_json,
        };
        self.runs.put_receipt(&self.lease, &receipt).await?;
        Ok(receipt_hash)
    }

    /// Seals the split if nobody has yet.
    pub async fn seal(&self, dataset: ContentHash, split: ContentHash) -> Result<(), SwarmError> {
        let record = self.runs.run(self.lease.run_id).await?;
        match (record.dataset_fingerprint, record.split_hash) {
            (Some(_), Some(_)) => Ok(()),
            _ => Ok(self.runs.seal(&self.lease, dataset, split).await?),
        }
    }

    /// The run's last receipt, and its status.
    pub async fn close(
        &self,
        closing: Closing,
        hardware: HardwareProfile,
    ) -> Result<RunReceipt, SwarmError> {
        self.enter(RunPhase::Report).await?;
        let record = self.runs.run(self.lease.run_id).await?;
        let unsealed = || SwarmError::Config {
            reason: "the run was never sealed".to_owned(),
        };
        let mut receipt = RunReceipt {
            schema_version: schema::RUN_RECEIPT,
            run_id: record.run.run_id,
            config: record.run.config,
            config_hash: record.run.config_hash,
            code_version: record.run.code_version,
            dataset_fingerprint: record.dataset_fingerprint.ok_or_else(unsealed)?,
            dataset_fingerprint_end: None,
            split_hash: record.split_hash.ok_or_else(unsealed)?,
            freeze_hash: closing.freeze_hash,
            model: closing.model,
            adapter_hash: closing.adapter_hash,
            backend_version: None,
            hardware,
            m_run: record.m_run,
            certification: closing.certification,
            vault_ledger_new: false,
            certified: closing.certified,
            rejected: closing.rejected,
            usage_total_tokens: closing.tokens,
            spend: closing.spend,
            receipt_hash: ContentHash([0; 32]),
        };
        receipt.receipt_hash = receipt_hash(&receipt)?;
        let stored = StoredReceipt {
            receipt_hash: receipt.receipt_hash,
            kind: ReceiptKind::Run,
            subject: None,
            schema_version: schema::RUN_RECEIPT,
            body_json: serde_json::to_string(&receipt).map_err(corrupt)?,
        };
        self.runs.put_receipt(&self.lease, &stored).await?;
        self.runs
            .set_status(&self.lease, RunStatus::Completed)
            .await?;
        Ok(receipt)
    }

    /// Records how a run ended when it did not complete.
    pub async fn abandon(&self, error: &SwarmError) {
        let status = if matches!(error, SwarmError::Cancelled) {
            RunStatus::Paused
        } else {
            RunStatus::Failed
        };
        if let Err(second) = self.runs.set_status(&self.lease, status).await {
            tracing::warn!(error = %second, "the status of the run was not stored");
        }
    }
}

/// `localrsi.receipt.v1` over the body without its own hash. That field is the last one.
fn receipt_hash(receipt: &RunReceipt) -> Result<ContentHash, SwarmError> {
    let mut json = serde_json::to_string(receipt).map_err(corrupt)?;
    if let Some(at) = json.rfind(",\"receipt_hash\":") {
        json.truncate(at);
        json.push('}');
    }
    Ok(ContentHash::of_parts(
        "localrsi.receipt.v1",
        &[json.as_bytes()],
    ))
}
