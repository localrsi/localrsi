//! How many claims each inner holdout has scored (`05` section 9.6, RW-07).
//!
//! The count is reserved on disk before a claim reads the holdout, so a process that dies between
//! the two has counted a read too many and never one too few. A resumed run continues the count.

use std::{collections::BTreeMap, path::Path, path::PathBuf};

use localrsi_types::{error::SwarmError, id::ContentHash};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::{
    adapter::{blocking, write_atomic},
    math::config,
    receipt::corrupt,
};

/// Section 9.6: one database gives at most this many rewarded claims per inner holdout.
pub(crate) const HOLDOUT_CLAIMS_MAX: u64 = 2_000;

const FILE: &str = "holdout_claims.json";
const SCHEMA: u32 = 1;

/// One inner holdout: a database by its stable identity, and the fold.
pub(crate) type Holdout = (ContentHash, usize);

type Counts = BTreeMap<Holdout, u64>;

#[derive(Serialize, Deserialize)]
struct Line {
    database: ContentHash,
    fold: usize,
    claims: u64,
}

#[derive(Serialize, Deserialize)]
struct Document {
    schema_version: u32,
    holdouts: Vec<Line>,
}

pub(crate) struct HoldoutBudget {
    path: PathBuf,
    counts: Mutex<Counts>,
}

fn write(path: &Path, counts: &Counts) -> Result<(), SwarmError> {
    let document = Document {
        schema_version: SCHEMA,
        holdouts: counts
            .iter()
            .map(|((database, fold), claims)| Line {
                database: *database,
                fold: *fold,
                claims: *claims,
            })
            .collect(),
    };
    write_atomic(path, &serde_json::to_vec(&document).map_err(corrupt)?)
}

fn read(path: &Path) -> Result<Option<Counts>, SwarmError> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(config(format!(
                "the holdout claims of this run cannot be read: {}",
                error.kind()
            )));
        }
    };
    let document: Document = serde_json::from_slice(&bytes).map_err(corrupt)?;
    if document.schema_version != SCHEMA {
        return Err(config(
            "the holdout claims of this run were counted by another version",
        ));
    }
    let lines = document.holdouts.into_iter();
    Ok(Some(
        lines
            .map(|line| ((line.database, line.fold), line.claims))
            .collect(),
    ))
}

impl HoldoutBudget {
    /// The counts of the run in `run_dir`, or a new file with none. `started` says that the run
    /// has already trained: its count must then be there, because starting again at zero would
    /// open every holdout a second time.
    pub async fn open(run_dir: &Path, started: bool) -> Result<Self, SwarmError> {
        let path = run_dir.join(FILE);
        let file = path.clone();
        let counts = blocking(move || match read(&file)? {
            Some(counts) => Ok(counts),
            None if started => Err(config(
                "this run has trained but its holdout claims were not counted; start a new run",
            )),
            None => {
                write(&file, &Counts::new())?;
                Ok(Counts::new())
            }
        })
        .await?;
        Ok(Self {
            path,
            counts: Mutex::new(counts),
        })
    }

    /// Takes one claim from each named holdout, in order, and stores the new counts before it
    /// returns. `false` where the holdout has none left: that claim may not read it.
    pub async fn reserve(&self, wanted: &[Holdout]) -> Result<Vec<bool>, SwarmError> {
        let mut counts = self.counts.lock().await;
        let mut next = counts.clone();
        let granted = wanted
            .iter()
            .map(|holdout| {
                let claims = next.entry(*holdout).or_default();
                let free = *claims < HOLDOUT_CLAIMS_MAX;
                *claims += u64::from(free);
                free
            })
            .collect::<Vec<bool>>();
        if granted.contains(&true) {
            let (path, stored) = (self.path.clone(), next.clone());
            blocking(move || write(&path, &stored)).await?;
            *counts = next;
        }
        Ok(granted)
    }

    /// Keeps the items whose `claims` claims all still fit, next to those of the items before.
    /// A group is never cut: its members are compared with each other, so all of them are scored
    /// on the holdout or none is played.
    pub async fn admit<T>(
        &self,
        items: Vec<T>,
        claims: u64,
        holdout: impl Fn(&T) -> Holdout,
    ) -> Vec<T> {
        let mut planned = self.counts.lock().await.clone();
        items
            .into_iter()
            .filter(|item| {
                let used = planned.entry(holdout(item)).or_default();
                let fits = used.saturating_add(claims) <= HOLDOUT_CLAIMS_MAX;
                if fits {
                    *used += claims;
                }
                fits
            })
            .collect()
    }

    #[cfg(test)]
    pub async fn claims(&self, holdout: Holdout) -> u64 {
        self.counts.lock().await.get(&holdout).copied().unwrap_or(0)
    }

    /// Sets a count, as if that many claims had been made.
    #[cfg(test)]
    pub async fn spend(&self, holdouts: impl IntoIterator<Item = Holdout>, claims: u64) {
        let mut counts = self.counts.lock().await;
        counts.extend(holdouts.into_iter().map(|holdout| (holdout, claims)));
        write(&self.path, &counts).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Holdout = (ContentHash([1; 32]), 0);
    const B: Holdout = (ContentHash([2; 32]), 0);

    /// `11e`, P2-M11: the cap holds inside one round, per holdout, and after a restart.
    #[tokio::test]
    async fn p2_m11_no_reservation_passes_the_cap_or_forgets_a_claim() {
        let home = tempfile::tempdir().unwrap();
        let budget = HoldoutBudget::open(home.path(), false).await.unwrap();
        budget.spend([A], HOLDOUT_CLAIMS_MAX - 1).await;
        assert_eq!(
            budget.reserve(&[A, A, B, A]).await.unwrap(),
            [true, false, true, false]
        );
        drop(budget);
        let again = HoldoutBudget::open(home.path(), true).await.unwrap();
        assert_eq!(again.claims(A).await, HOLDOUT_CLAIMS_MAX);
        assert_eq!(again.claims(B).await, 1);
        assert_eq!(again.reserve(&[A]).await.unwrap(), [false]);
        // Another fold of the same database is another holdout.
        assert_eq!(again.reserve(&[(A.0, 1)]).await.unwrap(), [true]);
    }

    /// `11e`, P2-M11: a group that does not fit whole is left out whole.
    #[tokio::test]
    async fn p2_m11_a_group_fits_whole_or_not_at_all() {
        let home = tempfile::tempdir().unwrap();
        let budget = HoldoutBudget::open(home.path(), false).await.unwrap();
        budget.spend([A], HOLDOUT_CLAIMS_MAX - 15).await;
        budget.spend([B], HOLDOUT_CLAIMS_MAX - 7).await;
        // Two groups of eight want 16 of the 15 claims that A has left.
        assert_eq!(budget.admit(vec![A, B, A], 8, |h| *h).await, [A]);
    }

    /// `11e`, P2-M11: a run that has trained never starts counting at zero.
    #[tokio::test]
    async fn p2_m11_a_started_run_without_its_counts_is_refused() {
        let home = tempfile::tempdir().unwrap();
        let error = HoldoutBudget::open(home.path(), true).await.err().unwrap();
        assert!(error.to_string().contains("not counted"), "{error}");
        std::fs::write(home.path().join(FILE), b"{}").unwrap();
        assert!(HoldoutBudget::open(home.path(), true).await.is_err());
    }
}
