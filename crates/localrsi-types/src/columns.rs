//! Arrow schemas of the data frames exchanged with Python workers.
//!
//! These functions are the wire contract. Each worker asserts equality on the first batch and
//! answers `Failed` on a mismatch.

use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};

fn list(item: DataType) -> DataType {
    DataType::List(Arc::new(Field::new("item", item, false)))
}

/// One row per trajectory, for every training method.
///
/// | method | uses |
/// |---|---|
/// | `Rft`, `Distill` | `tokens`, `loss_mask` |
/// | `Dpo` | plus `group_id` (the pair) and `chosen` |
/// | `Grpo`, `SelfPlay` | plus `group_id` (the task), `logprobs`, `reward`, `advantage` |
///
/// `tokens`, `loss_mask` and `logprobs` have equal lengths. `loss_mask` is `true` only for
/// tokens the model produced (TR-03); `logprobs` is `0.0` where the mask is `false`.
#[must_use]
pub fn train_batch_schema() -> Schema {
    Schema::new(vec![
        Field::new("trajectory_id", DataType::FixedSizeBinary(16), false),
        Field::new("group_id", DataType::UInt64, false),
        Field::new("tokens", list(DataType::UInt32), false),
        Field::new("loss_mask", list(DataType::Boolean), false),
        Field::new("adapter_version", DataType::UInt64, false),
        Field::new("chosen", DataType::Boolean, true),
        Field::new("logprobs", list(DataType::Float32), true),
        Field::new("reward", DataType::Float64, true),
        // Already divided by `max(sigma_run, 0.1)` (TR-30).
        Field::new("advantage", DataType::Float64, true),
    ])
}

/// Output of `PredictTabular` and of every [`Predictor`](crate::verify::Predictor).
///
/// Regression and forecasting fill `point` and, once calibrated, `lower` and `upper`.
/// Classification fills `label` and `score`: the probability of `label`, or of the positive
/// class for binary tasks. Extraction fills `label` with canonical JSON.
#[must_use]
pub fn prediction_schema() -> Schema {
    Schema::new(vec![
        Field::new("point", DataType::Float64, true),
        Field::new("lower", DataType::Float64, true),
        Field::new("upper", DataType::Float64, true),
        Field::new("label", DataType::Utf8, true),
        Field::new("score", DataType::Float64, true),
    ])
}
