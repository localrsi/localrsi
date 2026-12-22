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
            let sql = "SELECT run_id, vault_fingerprint, lineage FROM vault_charges WHERE freeze_hash = ?1";
            let row = sqlx::query(sql)
                .bind(claim.freeze_hash.0.as_slice())
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
            let same = key(&row, "run_id")? == claim.run_id.0
                && hash(&row, "vault_fingerprint")? == claim.vault_fingerprint
                && hash(&row, "lineage")? == claim.lineage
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

    #[tokio::test]
    async fn disjoint_time_ranges_do_not_add_up() {
        let dir = tempfile::tempdir().unwrap();
        let range = |from, to| Some((UnixMillis(from), UnixMillis(to)));
        let old = VaultClaim {
            time_range: range(0, 99),
            ..claim(1, 10, 1)
        };
        let later = VaultClaim {
            time_range: range(100, 200),
            ..claim(2, 10, 1)
        };
        let overlapping = VaultClaim {
            time_range: range(150, 300),
            ..claim(3, 10, 1)
        };
        charge(dir.path(), &old).await.unwrap();
        assert_eq!(charge(dir.path(), &later).await.unwrap().m_prior, 0);
        let last = charge(dir.path(), &overlapping).await.unwrap();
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
