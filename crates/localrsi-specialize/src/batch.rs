//! Training rows as Arrow, and the exchange that hands them to a trainer.
//!
//! `TrainerBackend::train` names its data only by `TrainRequest::dataset_hash`. The orchestrator
//! publishes the batches under that hash and holds a [`Published`] guard; a trainer in the same
//! process fetches them with [`training_data`]. The key is the content, so a mix-up is impossible.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use arrow_array::{
    ArrayRef, RecordBatch,
    builder::{
        BooleanBuilder, FixedSizeBinaryBuilder, Float32Builder, Float64Builder, ListBuilder,
        UInt32Builder, UInt64Builder,
    },
};
use arrow_schema::{ArrowError, DataType, Field};
use localrsi_types::{
    columns::train_batch_schema,
    error::{DataError, SwarmError},
    id::ContentHash,
};

use crate::{math::config, selfplay::Role, trajectory::TokenRow};

/// Rows per record batch: far below the 8 MiB frame limit at 4,096 tokens.
const ROWS_PER_BATCH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Row {
    pub id: [u8; 16],
    /// The task for GRPO, the pair for DPO.
    pub group: u64,
    pub tokens: TokenRow,
    pub adapter_version: u64,
    pub chosen: Option<bool>,
    /// Reward and advantage. Online methods only.
    pub scored: Option<(f64, f64)>,
}

/// The ID of a row that is not a whole trajectory, such as a Skeptic's turn: a hash of the role,
/// the group and the row's own tokens and mask (`11b`, P2-M9). Workers look reference
/// log-probabilities up by this ID, so two rows with other tokens must never share one.
pub(crate) fn row_id(role: Role, group: u64, tokens: &TokenRow) -> [u8; 16] {
    let role = match role {
        Role::Investigator => b"investigator".as_slice(),
        Role::Skeptic => b"skeptic".as_slice(),
    };
    let mut body = Vec::with_capacity(tokens.tokens.len() * 5 + 8);
    body.extend((tokens.tokens.len() as u64).to_le_bytes());
    for (token, mask) in tokens.tokens.iter().zip(&tokens.mask) {
        body.extend(token.to_le_bytes());
        body.push(u8::from(*mask));
    }
    let hash = ContentHash::of_parts("localrsi.row.v1", &[role, &group.to_le_bytes(), &body]);
    let mut out = [0; 16];
    out.copy_from_slice(&hash.0[..16]);
    out
}

/// P2-M9: one ID names one sequence of tokens. The same trajectory twice, as in two DPO pairs, is
/// harmless; two different sequences under one ID would make the worker use the wrong reference,
/// or fail on lengths.
fn unique(rows: &[Row]) -> Result<(), SwarmError> {
    let mut seen: BTreeMap<[u8; 16], &Row> = BTreeMap::new();
    for row in rows {
        if let Some(other) = seen.insert(row.id, row)
            && (other.tokens.tokens != row.tokens.tokens || other.tokens.mask != row.tokens.mask)
        {
            return Err(config("two different training rows have the same ID"));
        }
    }
    Ok(())
}

fn arrow(error: ArrowError) -> SwarmError {
    DataError::Arrow(error).into()
}

fn encode(rows: &[Row]) -> Result<RecordBatch, SwarmError> {
    let item = |kind| Field::new("item", kind, false);
    let mut id = FixedSizeBinaryBuilder::new(16);
    let mut group = UInt64Builder::new();
    let mut tokens = ListBuilder::new(UInt32Builder::new()).with_field(item(DataType::UInt32));
    let mut mask = ListBuilder::new(BooleanBuilder::new()).with_field(item(DataType::Boolean));
    let mut version = UInt64Builder::new();
    let mut chosen = BooleanBuilder::new();
    let mut logprobs = ListBuilder::new(Float32Builder::new()).with_field(item(DataType::Float32));
    let mut reward = Float64Builder::new();
    let mut advantage = Float64Builder::new();
    for row in rows {
        let t = &row.tokens;
        if t.tokens.len() != t.mask.len() || t.tokens.len() != t.logprobs.len() {
            return Err(config("a training row has columns of different lengths"));
        }
        if row
            .scored
            .is_some_and(|(r, a)| !r.is_finite() || !a.is_finite())
        {
            return Err(config("a reward or an advantage is not finite"));
        }
        id.append_value(row.id).map_err(arrow)?;
        group.append_value(row.group);
        tokens.append_value(t.tokens.iter().copied().map(Some));
        mask.append_value(t.mask.iter().copied().map(Some));
        version.append_value(row.adapter_version);
        chosen.append_option(row.chosen);
        if row.scored.is_some() {
            logprobs.append_value(t.logprobs.iter().copied().map(Some));
        } else {
            logprobs.append_null();
        }
        reward.append_option(row.scored.map(|s| s.0));
        advantage.append_option(row.scored.map(|s| s.1));
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(id.finish()),
        Arc::new(group.finish()),
        Arc::new(tokens.finish()),
        Arc::new(mask.finish()),
        Arc::new(version.finish()),
        Arc::new(chosen.finish()),
        Arc::new(logprobs.finish()),
        Arc::new(reward.finish()),
        Arc::new(advantage.finish()),
    ];
    RecordBatch::try_new(Arc::new(train_batch_schema()), columns).map_err(arrow)
}

fn hash(rows: &[Row]) -> ContentHash {
    let mut bytes = vec![];
    for row in rows {
        bytes.extend(row.id);
        bytes.extend(row.group.to_le_bytes());
        bytes.extend(row.adapter_version.to_le_bytes());
        bytes.push(row.chosen.map_or(2, u8::from));
        bytes.extend((row.tokens.tokens.len() as u64).to_le_bytes());
        for ((token, mask), logprob) in row
            .tokens
            .tokens
            .iter()
            .zip(&row.tokens.mask)
            .zip(&row.tokens.logprobs)
        {
            bytes.extend(token.to_le_bytes());
            bytes.push(u8::from(*mask));
            bytes.extend(logprob.to_le_bytes());
        }
        if let Some((reward, advantage)) = row.scored {
            bytes.extend(reward.to_le_bytes());
            bytes.extend(advantage.to_le_bytes());
        }
    }
    ContentHash::of_parts("localrsi.train_rows.v1", &[&bytes])
}

struct Entry {
    batches: Vec<RecordBatch>,
    holders: usize,
}

static EXCHANGE: Mutex<BTreeMap<ContentHash, Entry>> = Mutex::new(BTreeMap::new());

fn exchange<T>(f: impl FnOnce(&mut BTreeMap<ContentHash, Entry>) -> T) -> T {
    f(&mut EXCHANGE.lock().unwrap_or_else(PoisonError::into_inner))
}

/// Keeps one training set available. Dropping the last guard frees it.
#[derive(Debug)]
pub(crate) struct Published {
    pub hash: ContentHash,
}

impl Drop for Published {
    fn drop(&mut self) {
        exchange(|all| {
            if let Some(entry) = all.get_mut(&self.hash) {
                entry.holders -= 1;
                if entry.holders == 0 {
                    all.remove(&self.hash);
                }
            }
        });
    }
}

pub(crate) fn publish(rows: &[Row]) -> Result<Published, SwarmError> {
    unique(rows)?;
    let batches = rows
        .chunks(ROWS_PER_BATCH)
        .map(encode)
        .collect::<Result<Vec<_>, _>>()?;
    let hash = hash(rows);
    exchange(|all| {
        all.entry(hash)
            .or_insert(Entry {
                batches,
                holders: 0,
            })
            .holders += 1
    });
    Ok(Published { hash })
}

/// The Arrow batches published under `TrainRequest::dataset_hash`, in
/// [`train_batch_schema`]. For implementations of `TrainerBackend`.
#[must_use]
pub fn training_data(dataset: ContentHash) -> Option<Vec<RecordBatch>> {
    exchange(|all| all.get(&dataset).map(|entry| entry.batches.clone()))
}

#[cfg(test)]
mod tests {
    use arrow_array::Array;

    use super::*;

    pub(crate) fn row(id: u8, scored: Option<(f64, f64)>) -> Row {
        Row {
            id: [id; 16],
            group: 1,
            tokens: TokenRow {
                tokens: vec![1, 2, 3],
                mask: vec![false, true, true],
                logprobs: vec![0.0, -0.1, -0.2],
            },
            adapter_version: 0,
            chosen: None,
            scored,
        }
    }

    #[test]
    fn batches_have_the_contract_schema() {
        let rows: Vec<Row> = (0..70).map(|i| row(i, None)).collect();
        let guard = publish(&rows).unwrap();
        let batches = training_data(guard.hash).unwrap();
        assert_eq!(
            batches
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>(),
            [64, 6]
        );
        assert_eq!(*batches[0].schema(), train_batch_schema());
        assert_eq!(
            batches[0].column_by_name("logprobs").unwrap().null_count(),
            64
        );
    }

    #[test]
    fn data_lives_as_long_as_its_guards() {
        let rows = [row(200, Some((1.0, 0.5)))];
        let (a, b) = (publish(&rows).unwrap(), publish(&rows).unwrap());
        let hash = a.hash;
        drop(a);
        assert!(training_data(hash).is_some());
        drop(b);
        assert!(training_data(hash).is_none());
    }

    /// `11b`, P2-M9.
    #[test]
    fn p2_m9_row_ids_follow_role_and_tokens_and_collisions_are_refused() {
        let base = row(7, None);
        let mut other = base.clone();
        other.tokens.tokens[0] = 99;
        let id = |role, r: &Row| row_id(role, r.group, &r.tokens);
        assert_eq!(id(Role::Skeptic, &base), id(Role::Skeptic, &base));
        assert_ne!(id(Role::Skeptic, &base), id(Role::Skeptic, &other));
        assert_ne!(id(Role::Skeptic, &base), id(Role::Investigator, &base));
        assert_ne!(
            id(Role::Skeptic, &base),
            row_id(Role::Skeptic, base.group + 1, &base.tokens)
        );
        // An Investigator row and a Skeptic row of one game with the old shared ID.
        let collision = [base.clone(), other.clone()];
        assert!(matches!(
            publish(&collision),
            Err(SwarmError::Config { .. })
        ));
        // The same row twice names the same reference.
        assert!(publish(&[base.clone(), base.clone()]).is_ok());
        let mut fixed = other;
        fixed.id = id(Role::Skeptic, &fixed);
        assert!(publish(&[base, fixed]).is_ok());
    }

    #[test]
    fn rw11_non_finite_rewards_are_errors() {
        assert!(publish(&[row(201, Some((f64::NAN, 0.0)))]).is_err());
        let mut uneven = row(202, None);
        uneven.tokens.mask.pop();
        assert!(publish(&[uneven]).is_err());
    }
}
