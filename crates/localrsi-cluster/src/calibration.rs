//! Log-probabilities of a worker against those of the trainer (ARC-60, TR-42).

use async_trait::async_trait;
use localrsi_types::{
    error::{ClusterError, InferenceError},
    num::FiniteF64,
};

use crate::{identity::refused, proto};

/// Above this mean absolute difference per token, the trainer recomputes a node's values.
pub const DRIFT_MAX: f64 = 0.05;
const SEQUENCES_MAX: usize = 8;
const TOKENS_MAX: usize = 4_096;

/// Fixed token sequences and the trainer's log-probability of each token after the first.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSet {
    sequences: Vec<Vec<u32>>,
    logprobs: Vec<Vec<f32>>,
}

impl CalibrationSet {
    /// At most 8 sequences (TR-42 uses 8), each with at least 2 tokens.
    pub fn new(sequences: Vec<Vec<u32>>, logprobs: Vec<Vec<f32>>) -> Result<Self, ClusterError> {
        let shape = (1..=SEQUENCES_MAX).contains(&sequences.len())
            && sequences.len() == logprobs.len()
            && sequences.iter().zip(&logprobs).all(|(tokens, values)| {
                (2..=TOKENS_MAX).contains(&tokens.len()) && values.len() == tokens.len() - 1
            });
        if shape && logprobs.iter().flatten().all(|value| value.is_finite()) {
            Ok(Self {
                sequences,
                logprobs,
            })
        } else {
            Err(refused("the calibration set is malformed"))
        }
    }

    pub(crate) fn request(set: Option<&Self>) -> proto::CalibrationRequest {
        let sequences = set.map_or(&[][..], |set| &set.sequences);
        proto::CalibrationRequest {
            sequences: sequences
                .iter()
                .map(|tokens| proto::TokenSequence {
                    tokens: tokens.clone(),
                })
                .collect(),
        }
    }

    /// `None` if the worker could not score all sequences, which an incomplete reply says.
    pub(crate) fn drift(&self, reply: &proto::CalibrationReply) -> Option<FiniteF64> {
        if reply.sequences.len() != self.logprobs.len() {
            return None;
        }
        let (mut sum, mut count) = (0.0, 0_u32);
        for (ours, theirs) in self.logprobs.iter().zip(&reply.sequences) {
            if ours.len() != theirs.logprobs.len() {
                return None;
            }
            for (a, b) in ours.iter().zip(&theirs.logprobs) {
                sum += (f64::from(*a) - f64::from(*b)).abs();
                count += 1;
            }
        }
        FiniteF64::new(sum / f64::from(count)).ok()
    }
}

/// Scores given tokens with the worker's model. `InferenceBackend` cannot do this, so it is a
/// separate, optional capability. A worker without it joins with an unknown drift, and the trainer
/// recomputes its log-probabilities.
#[async_trait]
pub trait SequenceScorer: Send + Sync {
    /// Natural-log probability of each token after the first, under the base model.
    async fn score(&self, tokens: &[u32]) -> Result<Vec<f32>, InferenceError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(values: &[&[f32]]) -> proto::CalibrationReply {
        proto::CalibrationReply {
            sequences: values
                .iter()
                .map(|values| proto::TokenLogprobs {
                    logprobs: values.to_vec(),
                })
                .collect(),
        }
    }

    #[test]
    fn tr_42_drift_is_the_mean_absolute_difference_per_token() {
        let set = CalibrationSet::new(
            vec![vec![1, 2, 3], vec![4, 5]],
            vec![vec![-1.0, -2.0], vec![-3.0]],
        )
        .unwrap();
        let drift = |values: &[&[f32]]| set.drift(&reply(values)).map(FiniteF64::get);
        assert_eq!(drift(&[&[-1.0, -2.0], &[-3.0]]), Some(0.0));
        assert_eq!(drift(&[&[-1.5, -1.5], &[-2.5]]), Some(0.5));
        assert_eq!(drift(&[]), None);
        assert_eq!(drift(&[&[-1.0], &[-3.0]]), None);
        assert_eq!(drift(&[&[f32::NAN, -2.0], &[-3.0]]), None);
    }

    #[test]
    fn malformed_sets_are_refused() {
        for (sequences, logprobs) in [
            (vec![], vec![]),
            (vec![vec![1]], vec![vec![]]),
            (vec![vec![1, 2]], vec![vec![-1.0, -1.0]]),
            (vec![vec![1, 2]], vec![vec![f32::INFINITY]]),
            (vec![vec![1, 2]; 9], vec![vec![-1.0]; 9]),
        ] {
            assert!(CalibrationSet::new(sequences, logprobs).is_err());
        }
    }
}
