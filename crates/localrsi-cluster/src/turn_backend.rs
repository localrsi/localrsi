//! `InferenceBackend` over turn leases (spec `08`, section 9.1). Scaffold: no lane, no request.

use async_trait::async_trait;
use localrsi_types::{error::InferenceError, id::ContentHash, inference::*};

use crate::todo;

pub(crate) struct TurnBackend {
    model: ModelDescriptor,
    /// First half of every lease token.
    _run_epoch: u64,
}

impl TurnBackend {
    pub(crate) fn new(model: ModelDescriptor, run_epoch: u64) -> Self {
        Self {
            model,
            _run_epoch: run_epoch,
        }
    }
}

#[async_trait]
impl InferenceBackend for TurnBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.model
    }

    fn slots(&self) -> u32 {
        0
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Err(todo("TurnBackend::health").into())
    }

    async fn complete(&self, _: CompletionRequest) -> Result<CompletionStream, InferenceError> {
        Err(todo("TurnBackend::complete").into())
    }

    async fn load_adapter(&self, _: &LoraAdapterRef) -> Result<(), InferenceError> {
        Err(todo("TurnBackend::load_adapter").into())
    }

    async fn unload_adapter(&self, _: ContentHash) -> Result<(), InferenceError> {
        Err(todo("TurnBackend::unload_adapter").into())
    }
}
