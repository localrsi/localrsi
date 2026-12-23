//! Shared by all stores: transactions, conversions, blobs.

use localrsi_types::{
    error::StoreError,
    id::{ContentHash, RunId},
    schema,
    store::Lease,
    swarm::{SwarmEvent, SwarmEventKind},
    time::UnixMillis,
};
use serde::{Serialize, de::DeserializeOwned};
use sqlx::{Row, Sqlite, SqliteConnection, SqlitePool, Transaction, sqlite::SqliteRow};
use tokio::sync::MutexGuard;

use super::{
    recipes::Recipe,
    sqlite::{Databases, Value, backend, execute},
};
use crate::core::note::BLOB;

/// Blobs below this size are stored as they are.
const PACK_FROM: usize = 256;

/// The unit variant of an enum as its column text.
pub(crate) fn tag<T: Serialize>(value: &T) -> Result<String, StoreError> {
    match serde_json::to_value(value)? {
        serde_json::Value::String(text) => Ok(text),
        _ => Err(backend("an enum with fields has no column text")),
    }
}

pub(crate) fn untag<T: DeserializeOwned>(text: String) -> Result<T, StoreError> {
    Ok(serde_json::from_value(serde_json::Value::String(text))?)
}

/// Domain of every receipt.
pub(crate) fn receipt_hash<T: Serialize>(body: &T) -> Result<ContentHash, StoreError> {
    Ok(ContentHash::of_json("localrsi.receipt.v1", body)?)
}

pub(crate) fn int(value: u64) -> Result<i64, StoreError> {
    i64::try_from(value).map_err(backend)
}

/// A typed column. Every column that is read this way is `NOT NULL` or read as an `Option`.
pub(crate) fn get<'r, T>(row: &'r SqliteRow, column: &str) -> Result<T, StoreError>
where
    T: sqlx::Decode<'r, Sqlite> + sqlx::Type<Sqlite>,
{
    row.try_get(column).map_err(backend)
}

pub(crate) fn unsigned(row: &SqliteRow, column: &str) -> Result<u64, StoreError> {
    u64::try_from(get::<i64>(row, column)?).map_err(backend)
}

pub(crate) fn bytes<const N: usize>(
    row: &SqliteRow,
    column: &str,
) -> Result<Option<[u8; N]>, StoreError> {
    let found: Option<&[u8]> = get(row, column)?;
    found
        .map(|found| found.try_into().map_err(backend))
        .transpose()
}

pub(crate) fn key<const N: usize>(row: &SqliteRow, column: &str) -> Result<[u8; N], StoreError> {
    bytes(row, column)?.ok_or_else(|| missing(column))
}

pub(crate) fn hash(row: &SqliteRow, column: &str) -> Result<ContentHash, StoreError> {
    key(row, column).map(ContentHash)
}

pub(crate) fn missing(entity: impl std::fmt::Display) -> StoreError {
    StoreError::NotFound {
        entity: entity.to_string(),
    }
}

pub(crate) fn conflict(from: &str, to: &str) -> StoreError {
    StoreError::IllegalTransition {
        from: from.to_owned(),
        to: to.to_owned(),
    }
}

/// SQLite's result code 5, `SQLITE_BUSY`, with any extension in the higher bits.
pub(crate) fn db(error: sqlx::Error) -> StoreError {
    let code = error.as_database_error().and_then(|error| error.code());
    match code.and_then(|code| code.parse::<u32>().ok()) {
        Some(code) if code & 0xFF == 5 => StoreError::Busy,
        _ => backend(error),
    }
}

/// A blob as it is stored. Compression is CPU work, so executors do it before they hand over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Packed {
    pub(crate) hash: ContentHash,
    pub(crate) raw_bytes: usize,
    zstd: bool,
    body: Vec<u8>,
}

impl Packed {
    pub(crate) fn of(bytes: Vec<u8>) -> Self {
        let hash = ContentHash::of_parts(BLOB, &[&bytes]);
        let raw_bytes = bytes.len();
        if raw_bytes >= PACK_FROM
            && let Ok(body) = zstd::bulk::compress(&bytes, 3)
            && body.len() < raw_bytes
        {
            return Self {
                hash,
                raw_bytes,
                zstd: true,
                body,
            };
        }
        Self {
            hash,
            raw_bytes,
            zstd: false,
            body: bytes,
        }
    }

    /// Stands for a text that a simulation never wrote.
    #[cfg(test)]
    pub(crate) fn stand_in(hash: ContentHash) -> Self {
        Self {
            hash,
            raw_bytes: 0,
            zstd: false,
            body: Vec::new(),
        }
    }

    pub(crate) fn unpack(&self) -> Result<Vec<u8>, StoreError> {
        let bytes = if self.zstd {
            zstd::bulk::decompress(&self.body, self.raw_bytes).map_err(backend)?
        } else {
            self.body.clone()
        };
        if ContentHash::of_parts(BLOB, &[&bytes]) == self.hash {
            Ok(bytes)
        } else {
            Err(backend("a blob does not match its hash"))
        }
    }

    pub(crate) fn stored_bytes(&self) -> usize {
        self.body.len()
    }

    pub(crate) async fn insert(&self, connection: &mut SqliteConnection) -> Result<(), StoreError> {
        let sql = "INSERT INTO blobs (blob_hash, codec, raw_bytes, body) VALUES (?1, ?2, ?3, ?4) \
                   ON CONFLICT DO NOTHING";
        sqlx::query(sql)
            .bind(self.hash.0.as_slice())
            .bind(if self.zstd { "zstd" } else { "raw" })
            .bind(int(self.raw_bytes as u64)?)
            .bind(self.body.as_slice())
            .execute(connection)
            .await
            .map(drop)
            .map_err(db)
    }

    pub(crate) async fn read(pool: &SqlitePool, hash: ContentHash) -> Result<Self, StoreError> {
        let sql = "SELECT codec, raw_bytes, body FROM blobs WHERE blob_hash = ?1";
        let row = sqlx::query(sql)
            .bind(hash.0.as_slice())
            .fetch_optional(pool)
            .await
            .map_err(db)?;
        let row = row.ok_or_else(|| missing(format!("blob {hash}")))?;
        Ok(Self {
            hash,
            raw_bytes: unsigned(&row, "raw_bytes")? as usize,
            zstd: get::<&str>(&row, "codec")? == "zstd",
            body: get(&row, "body")?,
        })
    }
}

/// A write transaction on `state.db` that has passed the fence.
pub(crate) struct Write<'a> {
    /// Before the guard, so that it is rolled back or committed before the next writer starts.
    pub(crate) tx: Transaction<'static, Sqlite>,
    _writer: MutexGuard<'a, bool>,
    pub(crate) run: RunId,
    pub(crate) now: i64,
    pub(crate) m_run: u64,
    pub(crate) last_seq: u64,
    /// What observers get once the transaction is durable.
    pub(crate) events: Vec<SwarmEvent>,
}

impl Databases {
    /// `PRAGMA shrink_memory` on every connection. Each has a page cache of its own, so one per
    /// pool is not enough (`11b`, P2-L1). Returns how many there were.
    pub(crate) async fn shrink_memory(&self) -> Result<usize, StoreError> {
        let _one = self.shrinking.lock().await;
        let mut shrunk = 0;
        for pool in [
            &self.state,
            &self.readers,
            &self.checkpoints,
            &self.vault_ledger,
            &self.memo,
            &self.project,
        ] {
            // Held together until all are done, or the pool could give the same one twice.
            let mut held = Vec::new();
            for _ in 0..pool.options().get_max_connections() {
                let mut connection = pool.acquire().await.map_err(db)?;
                sqlx::query("PRAGMA shrink_memory")
                    .execute(&mut *connection)
                    .await
                    .map_err(db)?;
                held.push(connection);
            }
            shrunk += held.len();
        }
        Ok(shrunk)
    }

    /// `synced` commits survive power loss, the others only the death of the process.
    pub(crate) async fn begin(
        &self,
        synced: bool,
    ) -> Result<(Transaction<'static, Sqlite>, MutexGuard<'_, bool>), StoreError> {
        let synced = synced && self.syncs;
        let mut writer = self.writer.lock().await;
        if *writer != synced {
            let level = if synced {
                "PRAGMA synchronous = FULL"
            } else {
                "PRAGMA synchronous = NORMAL"
            };
            sqlx::query(level).execute(&self.state).await.map_err(db)?;
            *writer = synced;
        }
        let tx = self.state.begin_with("BEGIN IMMEDIATE").await.map_err(db)?;
        Ok((tx, writer))
    }

    pub(crate) async fn write(&self, lease: &Lease, synced: bool) -> Result<Write<'_>, StoreError> {
        let (mut tx, writer) = self.begin(synced).await?;
        let now = self.now().0;
        let values = [
            ("run", Value::Blob(&lease.run_id.0)),
            ("epoch", Value::Int(int(lease.epoch)?)),
            ("now", Value::Int(now)),
        ];
        let fence = execute(&mut tx, Recipe::Fence, &values).await.map_err(db)?;
        let fence = fence.ok_or(StoreError::LeaseLost { run: lease.run_id })?;
        let (m_run, last_seq) = (unsigned(&fence, "m_run")?, unsigned(&fence, "last_seq")?);
        Ok(Write {
            tx,
            _writer: writer,
            run: lease.run_id,
            now,
            m_run,
            last_seq,
            events: Vec::new(),
        })
    }
}

impl Write<'_> {
    /// `run` and `now` are always bound.
    pub(crate) async fn run(
        &mut self,
        recipe: Recipe,
        values: &[(&str, Value<'_>)],
    ) -> Result<Option<SqliteRow>, StoreError> {
        let mut all = Vec::with_capacity(values.len() + 2);
        all.extend_from_slice(values);
        all.push(("run", Value::Blob(&self.run.0)));
        all.push(("now", Value::Int(self.now)));
        execute(&mut self.tx, recipe, &all).await.map_err(db)
    }

    pub(crate) async fn event(&mut self, event: &SwarmEventKind) -> Result<(), StoreError> {
        let body = serde_json::to_string(event)?;
        // The tag is a field of the body. Reading it back keeps the names in one place.
        let value: serde_json::Value = serde_json::from_str(&body)?;
        let name = value
            .get("event")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        self.run(
            Recipe::AppendEvent,
            &[("event", Value::Text(name)), ("body", Value::Text(&body))],
        )
        .await?;
        self.last_seq += 1;
        self.events.push(SwarmEvent {
            schema_version: schema::SWARM_EVENT,
            run_id: self.run,
            seq: self.last_seq,
            at: UnixMillis(self.now),
            kind: event.clone(),
        });
        Ok(())
    }

    pub(crate) async fn commit(self) -> Result<(), StoreError> {
        self.tx.commit().await.map_err(db)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P2-L1: one of the two readers and the checkpoint connection kept their page caches.
    #[tokio::test]
    async fn p2_l1_shrink_memory_reaches_every_connection() {
        let dir = tempfile::tempdir().unwrap();
        let run = RunId::derive(&[b"shrink"]);
        let store = Databases::open(dir.path(), run).await.unwrap();
        // One writer, two readers, checkpoints, ledger, memo and project.
        assert_eq!(store.shrink_memory().await.unwrap(), 7);
        // Several at once must not wait for each other's connections.
        let all = tokio::join!(
            store.shrink_memory(),
            store.shrink_memory(),
            store.shrink_memory()
        );
        assert_eq!((all.0.unwrap(), all.1.unwrap(), all.2.unwrap()), (7, 7, 7));
    }

    #[test]
    fn blobs_are_packed_and_checked() {
        for text in ["", "short", &"a long text that repeats ".repeat(100)] {
            let packed = Packed::of(text.as_bytes().to_vec());
            assert_eq!(packed.unpack().unwrap(), text.as_bytes());
            assert!(packed.stored_bytes() <= text.len());
        }
        let mut damaged = Packed::of(b"content".to_vec());
        damaged.body[0] ^= 1;
        assert!(damaged.unpack().is_err());
    }

    #[test]
    fn tags_are_column_texts() {
        use localrsi_types::swarm::{RunPhase, StepKind, StopReason};
        assert_eq!(tag(&StepKind::Sql).unwrap(), "sql");
        assert_eq!(tag(&StopReason::RunBudget).unwrap(), "run_budget");
        assert_eq!(
            untag::<RunPhase>("gate".to_owned()).unwrap(),
            RunPhase::Gate
        );
        assert!(untag::<RunPhase>("vault".to_owned()).is_err());
    }
}
