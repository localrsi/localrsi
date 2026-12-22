//! Query results for tests.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use localrsi_types::{
    data::{CacheOutcome, Partition, QueryReceipt, QueryResult},
    id::ContentHash,
    schema,
};

pub(crate) fn receipt() -> QueryReceipt {
    let hash = ContentHash::of_parts("test", &[]);
    QueryReceipt {
        schema_version: schema::QUERY_RECEIPT,
        sealed_hash: hash,
        split_hash: hash,
        partition: Partition::Discovery,
        result_hash: hash,
        rows: 0,
        bytes: 0,
        truncated: false,
        elapsed_us: 0,
        cache: CacheOutcome::Miss,
    }
}

pub(crate) fn text<S: AsRef<str>>(values: impl IntoIterator<Item = S>) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(values))
}

/// Counts, as a database returns them.
pub(crate) fn whole(values: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(values))
}

pub(crate) fn real(values: impl IntoIterator<Item = f64>) -> ArrayRef {
    Arc::new(Float64Array::from_iter_values(values))
}

pub(crate) fn table(columns: Vec<(&str, ArrayRef)>) -> QueryResult {
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let mut receipt = receipt();
    receipt.rows = batch.num_rows() as u64;
    QueryResult {
        schema: batch.schema(),
        batches: vec![batch],
        receipt,
    }
}
