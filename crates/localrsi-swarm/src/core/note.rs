//! Messages that the reducer writes into a transcript.
//!
//! They are stored as typed facts and rendered from templates when a prompt is built. So the
//! reducer knows their hash without producing text, and every replay renders the same words.

use localrsi_types::{
    error::{ErrorClass, SqlRejection},
    id::{ContentHash, HypothesisId},
    swarm::HypothesisStatus,
    verify::Direction,
};
use serde::{Deserialize, Serialize};

use super::{
    arena::Archetype,
    event::{Cause, Method, ReducerError},
    hyps::HypRow,
};
use crate::search::{blackboard::CardFact, island::Focus, parents::Operator};

/// What an agent may learn about a hypothesis: facts of a Discovery receipt, no words of its
/// author.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Known {
    pub(crate) hypothesis: HypothesisId,
    pub(crate) entity: u16,
    pub(crate) measure: u16,
    pub(crate) method: Method,
    pub(crate) direction: Direction,
    pub(crate) status: HypothesisStatus,
    pub(crate) log10p_milli: u32,
    pub(crate) effect_q16: i32,
}

impl Known {
    pub(crate) fn of(row: &HypRow) -> Self {
        Self {
            hypothesis: row.id,
            entity: row.entity,
            measure: row.measure,
            method: row.method,
            direction: row.direction(),
            status: row.status,
            log10p_milli: row.log10p_milli,
            effect_q16: row.effect_q16,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "note", rename_all = "snake_case")]
pub(crate) enum Note {
    /// First message of a Scout.
    Opening {
        archetype: Archetype,
        focus: Focus,
        operator: Option<Operator>,
        parent: Option<Known>,
        inspirations: Vec<Known>,
        cards: Vec<CardFact>,
    },
    /// First message of a Skeptic. It names the claim; the text comes from `SkepticBrief`.
    Brief {
        hypothesis: HypothesisId,
        focus: [u8; 2],
    },
    /// The claim is known (CP-50). The status is as of the turn's visible epoch.
    Repeat {
        known: Known,
        exact: bool,
        refocus: Option<Focus>,
    },
    Invalid {
        cause: Option<SqlRejection>,
    },
    ToolFailed {
        class: ErrorClass,
        deadline: bool,
        cause: Cause,
    },
    /// Sent with a promotion.
    NextRung {
        rung: u8,
        cards: Vec<CardFact>,
    },
}

/// Domain of all blobs.
pub(crate) const BLOB: &str = "localrsi.blob.v1";

impl Note {
    /// Rendered lines, for the estimate of the prompt length.
    pub(crate) fn lines(&self) -> usize {
        match self {
            Self::Opening {
                inspirations,
                cards,
                parent,
                ..
            } => 4 + inspirations.len() + cards.len() + usize::from(parent.is_some()),
            // A brief shows the claim, its SQL, the battery and the tables around it.
            Self::Brief { .. } => 60,
            Self::Repeat { .. } => 4,
            Self::Invalid { .. } | Self::ToolFailed { .. } => 2,
            Self::NextRung { cards, .. } => 2 + cards.len(),
        }
    }

    /// Hash of the stored blob, which is this note as compact JSON.
    pub(crate) fn hash(&self) -> Result<ContentHash, ReducerError> {
        ContentHash::of_json(BLOB, self).map_err(|_| ReducerError::Invalid {
            reason: "a note cannot be encoded",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hash_is_the_hash_of_the_stored_bytes() {
        let note = Note::ToolFailed {
            class: ErrorClass::Permanent,
            deadline: true,
            cause: Cause::Sql(SqlRejection::UnknownColumn),
        };
        let bytes = serde_json::to_vec(&note).unwrap();
        assert_eq!(note.hash().unwrap(), ContentHash::of_parts(BLOB, &[&bytes]));
        assert_eq!(serde_json::from_slice::<Note>(&bytes).unwrap(), note);
    }
}
