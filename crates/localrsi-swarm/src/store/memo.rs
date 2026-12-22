//! `MemoStore` on `memo.db`: a disposable cache of Discovery results.

use async_trait::async_trait;
use localrsi_types::{error::StoreError, id::ContentHash, store::MemoStore};

use super::{
    access::{db, int},
    recipes::Recipe,
    sqlite::{Databases, Value, execute},
};

/// 512 MiB in total, of which 64 MiB is in memory (ARC-24).
const DISK_BUDGET: u64 = 448 << 20;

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
        execute(
            &mut tx,
            Recipe::EvictMemo,
            &[("budget", Value::Int(int(budget)?))],
        )
        .await
        .map_err(db)?;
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
