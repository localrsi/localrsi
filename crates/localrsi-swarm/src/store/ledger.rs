//! `VaultLedger` on `vault-ledger.db`, shared by every run of the project.

use async_trait::async_trait;
use localrsi_types::{
    error::StoreError,
    id::ContentHash,
    store::{VaultCharge, VaultClaim, VaultLedger},
};
use sqlx::SqliteConnection;

use super::{
    access::{conflict, db, hash, int, key, unsigned},
    recipes::Recipe,
    sqlite::{Databases, Value, execute},
};

async fn read(
    connection: &mut SqliteConnection,
    freeze_hash: ContentHash,
) -> Result<Option<VaultCharge>, StoreError> {
    let values = [("freeze", Value::Blob(&freeze_hash.0))];
    let row = execute(connection, Recipe::ReadCharge, &values)
        .await
        .map_err(db)?;
    let charge = |row| {
        Ok(VaultCharge {
            m_run: unsigned(&row, "m_run")?,
            m_prior: unsigned(&row, "m_prior")?,
            uses_prior: unsigned(&row, "uses_prior")?,
            ledger_new: unsigned(&row, "ledger_new")? == 1,
        })
    };
    row.map(charge).transpose()
}

#[async_trait]
impl VaultLedger for Databases {
    async fn charge(&self, claim: &VaultClaim) -> Result<VaultCharge, StoreError> {
        // The connection is opened with `synchronous = FULL` and `fullfsync`.
        let mut tx = self
            .vault_ledger
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(db)?;
        if let Some(charge) = read(&mut tx, claim.freeze_hash).await? {
            let sql = "SELECT run_id, vault_fingerprint FROM vault_charges WHERE freeze_hash = ?1";
            let row = sqlx::query(sql)
                .bind(claim.freeze_hash.0.as_slice())
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
            // Not the lineage: one vault has one, and a charge of an earlier version keeps the
            // name-derived one it was written with (H-2).
            let same = key(&row, "run_id")? == claim.run_id.0
                && hash(&row, "vault_fingerprint")? == claim.vault_fingerprint
                && charge.m_run == claim.m_run;
            return if same {
                Ok(charge)
            } else {
                Err(conflict("charged", "charged for another vault or run"))
            };
        }
        let freeze = ("freeze", Value::Blob(&claim.freeze_hash.0));
        for test in &claim.tests {
            let values = [freeze, ("hypothesis", Value::Blob(&test.0))];
            execute(&mut tx, Recipe::ListTest, &values)
                .await
                .map_err(db)?;
        }
        let (start, end) = match claim.time_range {
            Some((start, end)) => (Value::Int(start.0), Value::Int(end.0)),
            None => (Value::Null, Value::Null),
        };
        let values = [
            freeze,
            ("run", Value::Blob(&claim.run_id.0)),
            ("vault", Value::Blob(&claim.vault_fingerprint.0)),
            ("lineage", Value::Blob(&claim.lineage.0)),
            ("range_start", start),
            ("range_end", end),
            ("m_run", Value::Int(int(claim.m_run)?)),
            ("finalists", Value::Int(int(claim.finalists)?)),
            ("now", Value::Int(self.now().0)),
        ];
        execute(&mut tx, Recipe::ChargeVault, &values)
            .await
            .map_err(db)?;
        let charge = read(&mut tx, claim.freeze_hash).await?;
        tx.commit().await.map_err(db)?;
        charge.ok_or_else(|| super::access::missing("the charge"))
    }

    async fn find(&self, freeze_hash: ContentHash) -> Result<Option<VaultCharge>, StoreError> {
        let mut connection = self.vault_ledger.acquire().await.map_err(db)?;
        read(&mut connection, freeze_hash).await
    }
}

/// `former_lineages`: `former` were lineages of the same data under an earlier version, so their
/// charges count against `lineage` too (`11`, H-2). No charge is changed.
pub(super) async fn link(
    store: &Databases,
    lineage: ContentHash,
    former: &[ContentHash],
) -> Result<(), StoreError> {
    let mut tx = store
        .vault_ledger
        .begin_with("BEGIN IMMEDIATE")
        .await
        .map_err(db)?;
    for former in former {
        let values = [
            ("lineage", Value::Blob(&lineage.0)),
            ("former", Value::Blob(&former.0)),
        ];
        execute(&mut tx, Recipe::LinkLineage, &values)
            .await
            .map_err(db)?;
    }
    tx.commit().await.map_err(db)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use localrsi_types::{
        id::{HypothesisId, RunId},
        time::UnixMillis,
    };

    use super::*;

    fn claim(run: u8, m_run: u64, finalists: u64) -> VaultClaim {
        let test = |n: u64| HypothesisId::derive(&[&[run], &n.to_le_bytes()]);
        let mut tests: Vec<_> = (0..m_run).map(test).collect();
        tests.sort();
        VaultClaim {
            freeze_hash: ContentHash([run; 32]),
            run_id: RunId([run; 16]),
            vault_fingerprint: ContentHash([9; 32]),
            lineage: ContentHash([8; 32]),
            time_range: None,
            m_run,
            finalists,
            tests,
        }
    }

    async fn charge(dir: &Path, claim: &VaultClaim) -> Result<VaultCharge, StoreError> {
        let db = Databases::open(dir, claim.run_id).await?;
        let charge = db.charge(claim).await;
        db.close().await;
        charge
    }

    /// FR-048, MT-14: neither a new run nor a new process resets M or the number of looks.
    #[tokio::test]
    async fn fr_048_m_adds_across_runs() {
        let dir = tempfile::tempdir().unwrap();
        let first = charge(dir.path(), &claim(1, 40, 3)).await.unwrap();
        assert_eq!(
            first,
            VaultCharge {
                m_run: 40,
                m_prior: 0,
                uses_prior: 0,
                ledger_new: true
            }
        );
        // A run that opens no vault counts its tests, but it is no look.
        let closed = charge(dir.path(), &claim(2, 7, 0)).await.unwrap();
        assert_eq!(
            closed,
            VaultCharge {
                m_run: 7,
                m_prior: 40,
                uses_prior: 1,
                ledger_new: false
            }
        );
        let third = charge(dir.path(), &claim(3, 5, 5)).await.unwrap();
        assert_eq!(
            third,
            VaultCharge {
                m_run: 5,
                m_prior: 47,
                uses_prior: 1,
                ledger_new: false
            }
        );
        // A repeat after a crash finds the first charge.
        assert_eq!(charge(dir.path(), &claim(1, 40, 3)).await.unwrap(), first);
        let other = VaultClaim {
            m_run: 39,
            tests: claim(1, 39, 3).tests,
            ..claim(1, 39, 3)
        };
        assert!(charge(dir.path(), &other).await.is_err());
    }

    /// Audit H-2: a charge on the same vault counts whatever lineage it was written with, and so
    /// does every charge that hangs on it.
    #[tokio::test]
    async fn h2_a_new_name_keeps_m_and_the_looks() {
        let dir = tempfile::tempdir().unwrap();
        let under = |run: u8, vault: u8, lineage: u8| VaultClaim {
            vault_fingerprint: ContentHash([vault; 32]),
            lineage: ContentHash([lineage; 32]),
            ..claim(run, 10, 1)
        };
        // Written by an earlier version: `a` and its renamed copy `b`, and `b` with another seed.
        charge(dir.path(), &under(1, 1, 0xa)).await.unwrap();
        let renamed = charge(dir.path(), &under(2, 1, 0xb)).await.unwrap();
        assert_eq!((renamed.m_prior, renamed.uses_prior), (10, 1));
        assert!(!renamed.ledger_new);
        charge(dir.path(), &under(3, 2, 0xb)).await.unwrap();

        // The lineage of today shares the vault of the first two, and through `b` finds the third.
        let now = charge(dir.path(), &under(4, 1, 0xc)).await.unwrap();
        assert_eq!((now.m_prior, now.uses_prior), (30, 3));
        // The first charge is found again under the lineage of today (`--resume`, `--replay`).
        let again = charge(dir.path(), &under(1, 1, 0xc)).await.unwrap();
        assert_eq!((again.m_prior, again.ledger_new), (0, true));
        // Other data.
        let other = charge(dir.path(), &under(5, 9, 0xd)).await.unwrap();
        assert_eq!((other.m_prior, other.ledger_new), (0, true));
    }

    /// Audit H-2: with another split the vault is another one, and only the link says that the
    /// charges of an earlier version belong to this data.
    #[tokio::test]
    async fn h2_a_linked_lineage_counts_and_nothing_is_rewritten() {
        let dir = tempfile::tempdir().unwrap();
        let (old, new) = (ContentHash([8; 32]), ContentHash([7; 32]));
        charge(dir.path(), &claim(1, 10, 1)).await.unwrap();
        let today = VaultClaim {
            vault_fingerprint: ContentHash([3; 32]),
            lineage: new,
            ..claim(2, 5, 1)
        };
        let db = Databases::open(dir.path(), today.run_id).await.unwrap();
        for _ in 0..2 {
            link(&db, new, &[old]).await.unwrap();
        }
        let found = db.charge(&today).await.unwrap();
        assert_eq!((found.m_prior, found.uses_prior), (10, 1));
        assert!(!found.ledger_new);
        let kept: Vec<(Vec<u8>,)> =
            sqlx::query_as("SELECT lineage FROM vault_charges ORDER BY charge_id")
                .fetch_all(&db.vault_ledger)
                .await
                .unwrap();
        assert_eq!(kept, [(old.0.to_vec(),), (new.0.to_vec(),)]);
        for change in [
            "DELETE FROM former_lineages",
            "UPDATE former_lineages SET former = lineage",
        ] {
            let refused = sqlx::query(change).execute(&db.vault_ledger).await;
            assert!(refused.unwrap_err().to_string().contains("append-only"));
        }
    }

    #[tokio::test]
    async fn disjoint_time_ranges_do_not_add_up() {
        let dir = tempfile::tempdir().unwrap();
        let range = |from, to| Some((UnixMillis(from), UnixMillis(to)));
        let old = VaultClaim {
            vault_fingerprint: ContentHash([1; 32]),
            time_range: range(0, 99),
            ..claim(1, 10, 1)
        };
        let later = VaultClaim {
            vault_fingerprint: ContentHash([2; 32]),
            time_range: range(100, 200),
            ..claim(2, 10, 1)
        };
        let overlapping = VaultClaim {
            vault_fingerprint: ContentHash([3; 32]),
            time_range: range(150, 300),
            ..claim(3, 10, 1)
        };
        charge(dir.path(), &old).await.unwrap();
        assert_eq!(charge(dir.path(), &later).await.unwrap().m_prior, 0);
        let last = charge(dir.path(), &overlapping).await.unwrap();
        assert_eq!((last.m_prior, last.uses_prior), (10, 1));
        // The very same vault again: whatever ranges are stated, it is the same data.
        let same = VaultClaim {
            time_range: range(500, 600),
            vault_fingerprint: ContentHash([1; 32]),
            ..claim(4, 10, 1)
        };
        let last = charge(dir.path(), &same).await.unwrap();
        assert_eq!((last.m_prior, last.uses_prior), (10, 1));
    }

    #[tokio::test]
    async fn the_manifest_must_match_m() {
        let dir = tempfile::tempdir().unwrap();
        let wrong = VaultClaim {
            m_run: 11,
            ..claim(1, 10, 1)
        };
        assert!(charge(dir.path(), &wrong).await.is_err());
        let db = Databases::open(dir.path(), wrong.run_id).await.unwrap();
        assert_eq!(db.find(wrong.freeze_hash).await.unwrap(), None);
    }
}
