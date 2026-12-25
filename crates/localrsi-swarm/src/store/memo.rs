//! `MemoStore` on `memo.db`: a disposable cache of Discovery results.

use async_trait::async_trait;
use localrsi_types::{error::StoreError, id::ContentHash, store::MemoStore};

use super::{
    access::{db, int},
    recipes::Recipe,
    sqlite::{Databases, Value, backend, execute},
};

/// 512 MiB in total, of which 64 MiB is in memory (ARC-24).
const DISK_BUDGET: u64 = 448 << 20;

/// Entries that this process adds before it counts all bytes again. Other processes add some too.
const COUNTED: u32 = 256;

/// The bytes in `memo.db`, as far as this process knows.
#[derive(Debug, Default)]
pub(crate) struct MemoSize {
    bytes: u64,
    /// How many more entries may be added on top of it.
    left: u32,
}

/// Moves an entry to the front. The clock is logical, so eviction does not depend on time.
const TOUCH: &str = "UPDATE sql_memo SET last_used = (SELECT MAX(last_used) + 1 FROM sql_memo) \
                     WHERE memo_key = ?1 RETURNING arrow_ipc";

impl Databases {
    async fn put_within(
        &self,
        key: ContentHash,
        value: &[u8],
        budget: u64,
    ) -> Result<(), StoreError> {
        let mut tx = self.memo.begin_with("BEGIN IMMEDIATE").await.map_err(db)?;
        let sql = "INSERT INTO sql_memo (memo_key, size_bytes, last_used, arrow_ipc) \
                   VALUES (?1, ?2, (SELECT COALESCE(MAX(last_used), 0) + 1 FROM sql_memo), ?3) \
                   ON CONFLICT (memo_key) DO UPDATE SET last_used = excluded.last_used";
        sqlx::query(sql)
            .bind(key.0.as_slice())
            .bind(int(value.len() as u64)?)
            .bind(value)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        // To rank all entries takes longer than the query of a small result, so that happens only
        // when something has to go.
        let mut size = self.memo_size.lock().await;
        size.bytes = size.bytes.saturating_add(value.len() as u64);
        if size.left == 0 || size.bytes > budget {
            let count = "SELECT COALESCE(SUM(size_bytes), 0) FROM sql_memo";
            let bytes: i64 = sqlx::query_scalar(count)
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
            let bytes = u64::try_from(bytes).map_err(backend)?;
            if bytes > budget {
                let values = [("budget", Value::Int(int(budget)?))];
                execute(&mut tx, Recipe::EvictMemo, &values)
                    .await
                    .map_err(db)?;
            }
            *size = MemoSize {
                bytes: bytes.min(budget),
                left: COUNTED,
            };
        }
        size.left -= 1;
        tx.commit().await.map_err(db)
    }
}

#[async_trait]
impl MemoStore for Databases {
    async fn get(&self, key: ContentHash) -> Result<Option<Vec<u8>>, StoreError> {
        sqlx::query_scalar(TOUCH)
            .bind(key.0.as_slice())
            .fetch_optional(&self.memo)
            .await
            .map_err(db)
    }

    async fn put(&self, key: ContentHash, value: &[u8]) -> Result<(), StoreError> {
        self.put_within(key, value, DISK_BUDGET).await
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::id::RunId;

    use super::*;

    /// To rank all entries for each new one took longer than most queries (`11f`, 10).
    #[tokio::test]
    async fn entries_are_counted_from_time_to_time() {
        let dir = tempfile::tempdir().unwrap();
        let db = Databases::open(dir.path(), RunId([1; 16])).await.unwrap();
        let key = |n: u32| ContentHash::of_parts("test", &[&n.to_le_bytes()]);
        let known = async || {
            let size = db.memo_size.lock().await;
            (size.bytes, size.left)
        };
        // The first one counts what is there from earlier runs.
        db.put_within(key(0), &[0; 10], 10_000).await.unwrap();
        assert_eq!(known().await, (10, COUNTED - 1));
        for n in 1..COUNTED {
            db.put_within(key(n), &[0; 10], 10_000).await.unwrap();
        }
        assert_eq!(known().await, (u64::from(COUNTED) * 10, 0));
        // What another process has written is seen at the next count, and then it has to fit.
        let other = "INSERT INTO sql_memo (memo_key, size_bytes, last_used, arrow_ipc) \
                     VALUES (zeroblob(32), 9000, 0, zeroblob(9000))";
        sqlx::query(other).execute(&db.memo).await.unwrap();
        db.put_within(key(COUNTED), &[0; 10], 10_000).await.unwrap();
        let (bytes, left) = known().await;
        assert!(bytes <= 10_000 && left == COUNTED - 1, "{bytes} {left}");
        assert_eq!(db.get(ContentHash([0; 32])).await.unwrap(), None);
        let kept: i64 = sqlx::query_scalar("SELECT SUM(size_bytes) FROM sql_memo")
            .fetch_one(&db.memo)
            .await
            .unwrap();
        assert_eq!(
            kept,
            i64::from(COUNTED + 1) * 10,
            "only the oldest had to go"
        );
    }

    #[tokio::test]
    async fn the_least_recently_used_entry_goes_first() {
        let dir = tempfile::tempdir().unwrap();
        let db = Databases::open(dir.path(), RunId([1; 16])).await.unwrap();
        let key = |n: u8| ContentHash([n; 32]);
        for n in 1..=3 {
            db.put_within(key(n), &[n; 100], 300).await.unwrap();
        }
        assert_eq!(db.get(key(1)).await.unwrap().unwrap(), [1; 100]);
        db.put_within(key(4), &[4; 100], 300).await.unwrap();
        assert_eq!(db.get(key(2)).await.unwrap(), None);
        assert!(db.get(key(1)).await.unwrap().is_some());
        // One entry over the whole budget is not kept.
        db.put_within(key(5), &[5; 301], 300).await.unwrap();
        assert_eq!(db.get(key(5)).await.unwrap(), None);
    }
}
