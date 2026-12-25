//! `VaultLedger` on `vault-ledger.db`, shared by every run of the project.

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use localrsi_types::{
    error::StoreError,
    id::ContentHash,
    store::{VaultCharge, VaultClaim, VaultLedger},
};
use sqlx::SqliteConnection;

use super::{
    access::{conflict, db, get, hash, int, key, unsigned},
    recipes::Recipe,
    sqlite::{Databases, Value, backend, execute},
};
use crate::{Inherited, Population, PopulationRule};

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

/// Sketches that are read at once.
const PAGE: usize = 64;

/// Sketches of other lineages that are not joined to `?1` yet, after `?2`, the oldest first. All of
/// them count, however old. The mark of a lineage without a sketch counts until there is a real
/// one, also under the name that the lineage has today.
const UNRELATED: &str = "SELECT p.population_id, p.lineage, p.sketch FROM populations AS p \
    WHERE p.population_id > ?2 AND p.lineage <> ?1 \
      AND NOT EXISTS (SELECT 1 FROM former_lineages AS f WHERE f.lineage = ?1 AND f.former = p.lineage) \
      AND NOT (p.sketch = x'00' AND EXISTS ( \
          SELECT 1 FROM populations AS r WHERE r.sketch <> x'00' AND (r.lineage = p.lineage \
              OR r.lineage IN (SELECT f.lineage FROM former_lineages AS f WHERE f.former = p.lineage \
                  AND NOT EXISTS (SELECT 1 FROM population_links AS l \
                      WHERE l.lineage = f.lineage AND l.other = f.former))))) \
    ORDER BY p.population_id LIMIT ?3";

/// What the sketches of a source have in common with the ones in the ledger.
struct Search {
    lineage: ContentHash,
    own: Arc<[Vec<u8>]>,
    rule: PopulationRule,
    /// The last sketch that was compared.
    seen: i64,
    /// Lineages to join, each with the sketch that says so.
    kin: BTreeMap<[u8; 32], (Population, i64)>,
}

impl Search {
    /// Compares every sketch that was added since the last call.
    async fn go_on(&mut self, connection: &mut SqliteConnection) -> Result<(), StoreError> {
        loop {
            let rows = sqlx::query(UNRELATED)
                .bind(self.lineage.0.as_slice())
                .bind(self.seen)
                .bind(PAGE as i64)
                .fetch_all(&mut *connection)
                .await
                .map_err(db)?;
            let full = rows.len() == PAGE;
            let mut page = Vec::with_capacity(rows.len());
            for row in &rows {
                self.seen = get(row, "population_id")?;
                let lineage = key(row, "lineage")?;
                let known = self.kin.get(&lineage).map(|(verdict, _)| *verdict);
                if known != Some(Population::Same) {
                    page.push((self.seen, lineage, get::<Vec<u8>>(row, "sketch")?));
                }
            }
            let (own, compare) = (self.own.clone(), self.rule.compare);
            let verdicts = tokio::task::spawn_blocking(move || {
                let verdict = |(id, lineage, theirs): (i64, _, Vec<u8>)| {
                    let verdicts = own.iter().map(|mine| compare(mine, &theirs));
                    Some((lineage, (verdicts.max()?, id)))
                };
                page.into_iter().filter_map(verdict).collect::<Vec<_>>()
            });
            for (lineage, found) in verdicts.await.map_err(backend)? {
                let best = self.kin.entry(lineage).or_insert(found);
                if found.0 > best.0 {
                    *best = found;
                }
            }
            if !full {
                return Ok(());
            }
        }
    }
}

/// `populations`: finds the lineages with the same rows, or with rows that may be the same, and links
/// them in both directions, because a charge under either name counts for the other from now on. No
/// charge is changed.
pub(super) async fn relate(
    store: &Databases,
    lineage: ContentHash,
    sketches: &[Vec<u8>],
    rule: PopulationRule,
) -> Result<Inherited, StoreError> {
    let mut search = Search {
        lineage,
        own: sketches.into(),
        rule,
        seen: 0,
        kin: BTreeMap::new(),
    };
    // The long part does not lock the ledger.
    let mut connection = store.vault_ledger.acquire().await.map_err(db)?;
    search.go_on(&mut connection).await?;
    drop(connection);
    // Two runs that seal at the same time must not miss each other, so the rest is one transaction.
    let mut tx = store
        .vault_ledger
        .begin_with("BEGIN IMMEDIATE")
        .await
        .map_err(db)?;
    search.go_on(&mut tx).await?;
    let now = store.now().0;
    for (other, (verdict, population)) in &search.kin {
        let verdict = match verdict {
            Population::Same => "same_rows",
            Population::NotExcluded => "not_excluded",
            Population::Other => continue,
        };
        for (one, two) in [(&lineage.0, other), (other, &lineage.0)] {
            let values = [("lineage", Value::Blob(one)), ("former", Value::Blob(two))];
            execute(&mut tx, Recipe::LinkLineage, &values)
                .await
                .map_err(db)?;
            let values = [
                ("lineage", Value::Blob(one)),
                ("other", Value::Blob(two)),
                ("verdict", Value::Text(verdict)),
                ("version", Value::Int(i64::from(rule.version))),
                ("population", Value::Int(*population)),
                ("now", Value::Int(now)),
            ];
            execute(&mut tx, Recipe::LinkPopulation, &values)
                .await
                .map_err(db)?;
        }
    }
    for sketch in sketches {
        let hash = ContentHash::of_parts("localrsi.population.v1", &[sketch]);
        let values = [
            ("lineage", Value::Blob(&lineage.0)),
            ("sketch_hash", Value::Blob(&hash.0)),
            ("sketch", Value::Blob(sketch)),
        ];
        execute(&mut tx, Recipe::AddPopulation, &values)
            .await
            .map_err(db)?;
    }
    let sql = "SELECT COUNT(*) FILTER (WHERE verdict = 'same_rows') AS same, \
                      COUNT(*) FILTER (WHERE verdict = 'not_excluded') AS open \
               FROM population_links WHERE lineage = ?1";
    let row = sqlx::query(sql)
        .bind(lineage.0.as_slice())
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
    let inherited = Inherited {
        same_rows: unsigned(&row, "same")?,
        not_excluded: unsigned(&row, "open")?,
    };
    tx.commit().await.map_err(db)?;
    Ok(inherited)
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

    /// The first byte stands for the rows. Of a sketch that begins with `?` nobody can tell.
    const RULE: PopulationRule = PopulationRule {
        version: 7,
        compare: |one, other| match (one.first(), other.first()) {
            (Some(b'?' | 0), _) | (_, Some(b'?' | 0)) => Population::NotExcluded,
            (one, other) if one == other => Population::Same,
            _ => Population::Other,
        },
    };

    const fn joined(same_rows: u64, not_excluded: u64) -> Inherited {
        Inherited {
            same_rows,
            not_excluded,
        }
    }

    /// Seals and charges ten tests: what was joined, M and the looks before, and whether it is new.
    async fn run(
        dir: &Path,
        number: u8,
        lineage: u8,
        sketches: &[&[u8]],
    ) -> (Inherited, u64, u64, bool) {
        let claim = VaultClaim {
            vault_fingerprint: ContentHash([0x40 + number; 32]),
            lineage: ContentHash([lineage; 32]),
            ..claim(number, 10, 1)
        };
        let db = Databases::open(dir, claim.run_id).await.unwrap();
        let sketches: Vec<Vec<u8>> = sketches.iter().map(|s| s.to_vec()).collect();
        let kin = relate(&db, claim.lineage, &sketches, RULE).await.unwrap();
        let charge = db.charge(&claim).await.unwrap();
        db.close().await;
        (kin, charge.m_prior, charge.uses_prior, charge.ledger_new)
    }

    /// `11f`, H-2: a lineage with other columns and the same rows counts what the first one has
    /// charged, and the first one counts what the new one adds. Other rows stay apart.
    #[tokio::test]
    async fn h2_lineages_with_the_same_rows_count_together() {
        let dir = tempfile::tempdir().unwrap();
        let run =
            async |number, lineage, sketches| run(dir.path(), number, lineage, sketches).await;
        assert_eq!(
            run(1, 0xa, &[b"orders 1", b"customers"]).await,
            (joined(0, 0), 0, 0, true)
        );
        // A column more.
        assert_eq!(
            run(2, 0xb, &[b"orders 2"]).await,
            (joined(1, 0), 10, 1, false)
        );
        // Unrelated data.
        assert_eq!(
            run(3, 0xc, &[b"patients"]).await,
            (joined(0, 0), 0, 0, true)
        );
        // Back to the first columns, and then to a third set that only knows the second.
        assert_eq!(
            run(5, 0xa, &[b"orders 1"]).await,
            (joined(1, 0), 20, 2, false)
        );
        assert_eq!(
            run(6, 0xe, &[b"orders 3"]).await,
            (joined(2, 0), 30, 3, false)
        );
        // Nobody can tell: everything counts, and the ledger says why.
        assert_eq!(
            run(7, 0xf, &[b"zebras", b"? orders"]).await,
            (joined(0, 4), 50, 5, false)
        );

        let db = Databases::open(dir.path(), RunId([9; 16])).await.unwrap();
        let links: Vec<(String, i64, i64)> = sqlx::query_as(
            "SELECT verdict, version, COUNT(*) FROM population_links \
             GROUP BY verdict, version ORDER BY verdict",
        )
        .fetch_all(&db.vault_ledger)
        .await
        .unwrap();
        let expected = [("not_excluded", 7, 8), ("same_rows", 7, 6)];
        assert_eq!(links, expected.map(|(v, n, k)| (v.to_owned(), n, k)));
        for change in [
            "DELETE FROM populations",
            "UPDATE populations SET sketch = x'00'",
            "DELETE FROM population_links",
            "UPDATE population_links SET verdict = 'same_rows'",
        ] {
            let refused = sqlx::query(change).execute(&db.vault_ledger).await;
            assert!(refused.unwrap_err().to_string().contains("append-only"));
        }
    }

    /// `11f`, H-2: the sketch that shows it is found however many came after it, also from the same
    /// lineage.
    #[tokio::test]
    async fn h2_an_old_sketch_is_not_forgotten() {
        let dir = tempfile::tempdir().unwrap();
        let first = run(dir.path(), 1, 0xa, &[b"orders"]).await;
        assert_eq!(first, (joined(0, 0), 0, 0, true));
        let db = Databases::open(dir.path(), RunId([9; 16])).await.unwrap();
        for lineage in [0xa, 0xb] {
            let later: Vec<Vec<u8>> = (0..150).map(|n| format!("x{n}").into_bytes()).collect();
            relate(&db, ContentHash([lineage; 32]), &later, RULE)
                .await
                .unwrap();
        }
        db.close().await;
        let later = run(dir.path(), 2, 0xc, &[b"orders"]).await;
        assert_eq!(later, (joined(1, 0), 10, 1, false));
    }

    /// `11f`, H-2: nothing is known about the rows of a charge from before there were sketches. It
    /// counts for every lineage to come, until its own lineage has a sketch.
    #[tokio::test]
    async fn h2_a_charge_without_a_sketch_counts_until_it_has_one() {
        let dir = tempfile::tempdir().unwrap();
        charge(dir.path(), &claim(1, 10, 1)).await.unwrap();
        let db = Databases::open(dir.path(), RunId([9; 16])).await.unwrap();
        // What the migration does.
        let sql = include_str!("../../migrations/vault_ledger/0005_population_links.sql");
        let mark = sql.split(';').find(|part| part.contains("INSERT INTO"));
        let mark = sqlx::AssertSqlSafe(mark.unwrap());
        sqlx::query(mark).execute(&db.vault_ledger).await.unwrap();
        db.close().await;
        // This one was joined to the unknown rows by doubt, so it says nothing about them.
        let doubt = run(dir.path(), 2, 0xb, &[b"machines"]).await;
        assert_eq!(doubt, (joined(0, 1), 10, 1, false));
        let doubt = run(dir.path(), 3, 0xc, &[b"patients"]).await;
        assert_eq!(doubt, (joined(0, 1), 20, 2, false));
        // The lineage of the first charge, under the name that it has today.
        let db = Databases::open(dir.path(), RunId([10; 16])).await.unwrap();
        let (today, before) = (ContentHash([0xd; 32]), ContentHash([8; 32]));
        link(&db, today, &[before]).await.unwrap();
        let orders = [b"orders".to_vec()];
        let kin = relate(&db, today, &orders, RULE).await.unwrap();
        assert_eq!(kin, joined(0, 0));
        db.close().await;
        let apart = run(dir.path(), 4, 0xe, &[b"schools"]).await;
        assert_eq!(apart, (joined(0, 0), 0, 0, true));
        let same = run(dir.path(), 5, 0xf, &[b"orders"]).await;
        assert_eq!((same.0, same.3), (joined(1, 0), false));
    }

    /// `11f`, H-2: with another column the range may be the one of another time, so it excludes
    /// nothing.
    #[tokio::test]
    async fn h2_a_range_of_other_columns_excludes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let range = |from, to| Some((UnixMillis(from), UnixMillis(to)));
        let under = |run: u8, lineage: u8, time_range| VaultClaim {
            vault_fingerprint: ContentHash([0x40 + run; 32]),
            lineage: ContentHash([lineage; 32]),
            time_range,
            ..claim(run, 10, 1)
        };
        let db = Databases::open(dir.path(), RunId([9; 16])).await.unwrap();
        let mut found = Vec::new();
        for claim in [
            under(1, 0xa, range(0, 99)),
            under(2, 0xa, range(100, 200)),
            under(3, 0xb, range(300, 400)),
        ] {
            let sketches = [b"orders".to_vec()];
            relate(&db, claim.lineage, &sketches, RULE).await.unwrap();
            found.push(db.charge(&claim).await.unwrap().m_prior);
        }
        assert_eq!(found, [0, 0, 20]);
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
        let db = loop {
            // A process that another test starts at this moment has the lock file too, until its
            // program is loaded.
            match Databases::open(dir.path(), wrong.run_id).await {
                Err(StoreError::LeaseHeld { .. }) => {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                db => break db.unwrap(),
            }
        };
        assert_eq!(db.find(wrong.freeze_hash).await.unwrap(), None);
    }
}
