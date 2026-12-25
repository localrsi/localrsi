//! Shared by all stores: transactions, conversions, blobs.

use std::collections::VecDeque;

use futures_util::TryStreamExt;
use localrsi_types::{
    error::{BudgetResource, StoreError},
    id::{ContentHash, RunId, StepId},
    schema,
    store::Lease,
    swarm::{SwarmEvent, SwarmEventKind},
    time::UnixMillis,
};
use serde::{Serialize, de::DeserializeOwned};
use sqlx::{
    Either, Executor, Row, Sqlite, SqliteConnection, SqlitePool, Transaction, sqlite::SqliteRow,
};
use tokio::sync::MutexGuard;

use super::{
    control::LOG_START,
    recipes::{Copies, PHRASES, Phrase, Recipe, Script},
    sqlite::{Bound, Databases, Owned, Value, backend, bound, change, execute, of},
};
use crate::core::note::BLOB;

/// Starts a transaction whose commit survives power loss. `sqlx` hands both statements to SQLite as
/// one command.
pub(crate) const BEGIN_SYNCED: &str = "PRAGMA synchronous = FULL; BEGIN IMMEDIATE";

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

    /// For the warm cache. `None` if it is too large for any.
    pub(crate) fn shelve(&self) -> Option<Shelved> {
        Some(Shelved {
            raw_bytes: self.raw_bytes.try_into().ok()?,
            zstd: self.zstd,
            body: self.body.as_slice().into(),
        })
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

    pub(crate) fn insert(&self, write: &mut Write<'_>) -> Result<(), StoreError> {
        let values = [
            ("hash", Value::Blob(&self.hash.0)),
            ("codec", Value::Text(if self.zstd { "zstd" } else { "raw" })),
            ("raw_bytes", Value::Int(int(self.raw_bytes as u64)?)),
            ("body", Value::Blob(&self.body)),
        ];
        write.later(Recipe::PutBlob.script(), &values, Need::Nothing)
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

/// A blob without its hash, which is the key where it is kept, and without room for more.
pub(crate) struct Shelved {
    raw_bytes: u32,
    zstd: bool,
    body: Box<[u8]>,
}

impl Shelved {
    pub(crate) fn stored_bytes(&self) -> usize {
        self.body.len()
    }

    pub(crate) fn packed(&self, hash: ContentHash) -> Packed {
        Packed {
            hash,
            raw_bytes: self.raw_bytes as usize,
            zstd: self.zstd,
            body: self.body.to_vec(),
        }
    }
}

/// What the writer knows from the last transaction.
#[derive(Debug, Default)]
pub(crate) struct Writer {
    /// Nobody else writes to the file ([`Databases::open`] has locked it). `None` after a transaction
    /// that did not commit.
    ends: Option<(RunId, Ends)>,
}

/// What the next hypothesis, event and log entry of a run follow.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Ends {
    pub(crate) m_run: u64,
    pub(crate) last_seq: u64,
    pub(crate) lsn: u64,
    pub(crate) chain: ContentHash,
}

/// What it means if a statement changes no row.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Need {
    Nothing,
    Lease,
    /// For so much spend.
    Budget(u64),
    /// This step does not run any more.
    Running(StepId),
    Entity(&'static str),
    /// What was expected, and what came.
    State(&'static str, &'static str),
}

/// Statements that go to the database before the next one that has an answer, or at the end of the
/// transaction. Then they are sent in as few texts as possible (see [`Phrase`]).
#[derive(Default)]
struct Queue {
    scripts: Vec<(&'static Script, Need)>,
    /// Of all scripts, in their order.
    values: VecDeque<Owned>,
}

/// A write transaction on `state.db`. The fence is its first statement.
pub(crate) struct Write<'a> {
    /// Before the guard, so that it is rolled back or committed before the next writer starts.
    tx: Transaction<'static, Sqlite>,
    writer: MutexGuard<'a, Writer>,
    queue: Queue,
    pub(crate) run: RunId,
    pub(crate) now: i64,
    pub(crate) ends: Ends,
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
    ///
    /// The level is set in the command that starts the transaction, on its connection, every time.
    /// The writer used to remember the level and to set it only for a change. If a caller gave up in
    /// between, SQLite had another level than the writer believed, and a barrier was not synced
    /// (`11f` round 3). Now there is nothing to remember, and no moment in between.
    pub(crate) async fn begin(
        &self,
        synced: bool,
    ) -> Result<(Transaction<'static, Sqlite>, MutexGuard<'_, Writer>), StoreError> {
        let begin = if synced && self.syncs {
            BEGIN_SYNCED
        } else {
            "PRAGMA synchronous = NORMAL; BEGIN IMMEDIATE"
        };
        let writer = self.writer.lock().await;
        let tx = self.state.begin_with(begin).await.map_err(db)?;
        Ok((tx, writer))
    }

    pub(crate) async fn write(&self, lease: &Lease, synced: bool) -> Result<Write<'_>, StoreError> {
        let (tx, mut writer) = self.begin(synced).await?;
        // They count again once this transaction is committed.
        let known = writer.ends.take().filter(|(run, _)| *run == lease.run_id);
        let mut write = Write {
            tx,
            writer,
            queue: Queue::default(),
            run: lease.run_id,
            now: self.now().0,
            ends: Ends {
                m_run: 0,
                last_seq: 0,
                lsn: 0,
                chain: LOG_START,
            },
            events: Vec::new(),
        };
        let epoch = [("epoch", Value::Int(int(lease.epoch)?))];
        write.later(Recipe::Fence.script(), &epoch, Need::Lease)?;
        write.ends = match known {
            Some((_, ends)) => ends,
            None => write.read_ends().await?,
        };
        Ok(write)
    }
}

fn with_run<'a>(
    run: &'a RunId,
    now: i64,
    values: &[(&'a str, Value<'a>)],
) -> Vec<(&'a str, Value<'a>)> {
    let mut all = Vec::with_capacity(values.len() + 2);
    all.extend_from_slice(values);
    all.push(("run", Value::Blob(&run.0)));
    all.push(("now", Value::Int(now)));
    all
}

impl Write<'_> {
    async fn read_ends(&mut self) -> Result<Ends, StoreError> {
        let row = self.run(Recipe::ReadEnds, &[]).await?;
        let row = row.ok_or_else(|| missing("run"))?;
        let lsn: Option<i64> = get(&row, "lsn")?;
        Ok(Ends {
            m_run: unsigned(&row, "m_run")?,
            last_seq: unsigned(&row, "last_seq")?,
            lsn: u64::try_from(lsn.unwrap_or(0)).map_err(backend)?,
            chain: bytes(&row, "chain")?.map_or(LOG_START, ContentHash),
        })
    }

    /// Has done all that came before.
    pub(crate) async fn connection(&mut self) -> Result<&mut SqliteConnection, StoreError> {
        self.flush().await?;
        Ok(&mut self.tx)
    }

    /// `run` and `now` are always bound, here and in the others.
    pub(crate) async fn run(
        &mut self,
        recipe: Recipe,
        values: &[(&str, Value<'_>)],
    ) -> Result<Option<SqliteRow>, StoreError> {
        let run = self.run;
        let all = with_run(&run, self.now, values);
        let connection = self.connection().await?;
        execute(connection, recipe, &all).await.map_err(db)
    }

    /// As [`Self::run`]. How many rows it has changed.
    pub(crate) async fn change(
        &mut self,
        recipe: Recipe,
        values: &[(&str, Value<'_>)],
    ) -> Result<u64, StoreError> {
        let run = self.run;
        let all = with_run(&run, self.now, values);
        let connection = self.connection().await?;
        change(connection, recipe, &all).await.map_err(db)
    }

    /// Runs `script` with the statements around it. `need` is for the first of its statements.
    pub(crate) fn later(
        &mut self,
        script: &'static Script,
        values: &[(&str, Value<'_>)],
        need: Need,
    ) -> Result<(), StoreError> {
        let run = self.run;
        let all = with_run(&run, self.now, values);
        for param in &script.params {
            let value = of(&all, param).map_err(db)?;
            self.queue.values.push_back(value.into());
        }
        self.queue.scripts.push((script, need));
        Ok(())
    }

    /// As [`Self::later`], for each of `rows`. The last text is filled up with copies of the last row,
    /// so the recipe must do nothing for a known one.
    pub(crate) fn copies_later<'a, const N: usize>(
        &mut self,
        copies: &'static Copies,
        rows: &[[(&'a str, Value<'a>); N]],
    ) -> Result<(), StoreError> {
        let run = self.run;
        let mut left = rows;
        while let Some(last) = left.last() {
            let (places, script) = copies.fitting(left.len());
            let (now, later) = left.split_at(places.min(left.len()));
            let params = script.params.chunks(script.params.len() / places);
            for (params, row) in params.zip(now.iter().chain(std::iter::repeat(last))) {
                let all = with_run(&run, self.now, row);
                for param in params {
                    let value = of(&all, param).map_err(db)?;
                    self.queue.values.push_back(value.into());
                }
            }
            self.queue.scripts.push((script, Need::Nothing));
            left = later;
        }
        Ok(())
    }

    /// As [`Self::copies_later`], but now. Returns how many rows they have changed.
    pub(crate) async fn copies<'a, const N: usize>(
        &mut self,
        copies: &'static Copies,
        rows: &[[(&'a str, Value<'a>); N]],
    ) -> Result<u64, StoreError> {
        self.flush().await?;
        self.copies_later(copies, rows)?;
        self.flush().await
    }

    /// Runs what waits, and returns how many rows it has changed. After an error the transaction can
    /// only be dropped: statements behind the one that failed may have run.
    async fn flush(&mut self) -> Result<u64, StoreError> {
        let Queue {
            scripts,
            mut values,
        } = std::mem::take(&mut self.queue);
        let mut total = 0;
        let mut left = scripts.as_slice();
        while let Some((first, _)) = left.first() {
            let next = |phrase: &&Phrase| {
                let mut both = phrase.scripts.iter().zip(left);
                phrase.scripts.len() <= left.len() && both.all(|(a, (b, _))| std::ptr::eq(*a, *b))
            };
            let (sql, count) = match PHRASES.iter().find(next) {
                Some(phrase) => (phrase.sql.as_str(), phrase.scripts.len()),
                None => (first.sql.as_str(), 1),
            };
            let (now, later) = left.split_at(count);
            left = later;
            let places: usize = now.iter().map(|(script, _)| script.params.len()).sum();
            let query = bound(sql, values.drain(..places)).map_err(db)?;
            let (changed, unmet) = self.together(query, now).await?;
            total += changed;
            if let Some(need) = unmet {
                return Err(self.refused(need).await?);
            }
        }
        Ok(total)
    }

    /// Runs one text. How many rows it has changed, and the need that was not met.
    async fn together(
        &mut self,
        query: Bound,
        scripts: &[(&'static Script, Need)],
    ) -> Result<(u64, Option<Need>), StoreError> {
        let mut total = 0;
        let mut answers = self.tx.fetch_many(query);
        for (script, need) in scripts {
            for statement in 0..script.statements {
                let changed = loop {
                    match answers.try_next().await.map_err(db)? {
                        Some(Either::Left(done)) => break done.rows_affected(),
                        Some(Either::Right(_)) => {}
                        None => return Err(backend("a statement gave no answer")),
                    }
                };
                total += changed;
                if (statement, changed) == (0, 0) && !matches!(need, Need::Nothing) {
                    return Ok((total, Some(*need)));
                }
            }
        }
        Ok((total, None))
    }

    async fn refused(&mut self, need: Need) -> Result<StoreError, StoreError> {
        Ok(match need {
            Need::Nothing => backend("a statement changed nothing"),
            Need::Lease => StoreError::LeaseLost { run: self.run },
            Need::Budget(spend) => exhausted(&mut self.tx, self.run, spend).await?,
            Need::Running(step) => StoreError::ReplayMismatch { step },
            Need::Entity(entity) => missing(entity),
            Need::State(from, to) => conflict(from, to),
        })
    }

    pub(crate) fn event(&mut self, event: &SwarmEventKind) -> Result<(), StoreError> {
        let body = serde_json::to_string(event)?;
        // The tag is a field of the body. Reading it back keeps the names in one place.
        let value: serde_json::Value = serde_json::from_str(&body)?;
        let name = value
            .get("event")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let values = [("event", Value::Text(name)), ("body", Value::Text(&body))];
        self.later(Recipe::AppendEvent.script(), &values, Need::Entity("run"))?;
        self.ends.last_seq += 1;
        self.events.push(SwarmEvent {
            schema_version: schema::SWARM_EVENT,
            run_id: self.run,
            seq: self.ends.last_seq,
            at: UnixMillis(self.now),
            kind: event.clone(),
        });
        Ok(())
    }

    pub(crate) async fn commit(mut self) -> Result<(), StoreError> {
        self.flush().await?;
        self.tx.commit().await.map_err(db)?;
        self.writer.ends = Some((self.run, self.ends));
        Ok(())
    }
}

/// Which of the two budgets has no room for `spend`.
async fn exhausted(
    connection: &mut SqliteConnection,
    run: RunId,
    spend: u64,
) -> Result<StoreError, StoreError> {
    let sql = "SELECT max_spend_microusd IS NOT NULL AND spend_settled + spend_reserved + ?2 > max_spend_microusd \
               FROM runs WHERE run_id = ?1";
    let query = sqlx::query_scalar::<_, bool>(sql)
        .bind(run.0.as_slice())
        .bind(int(spend)?);
    let by_spend = query.fetch_one(connection).await.map_err(db)?;
    let resource = if by_spend {
        BudgetResource::Spend
    } else {
        BudgetResource::Tokens
    };
    Ok(StoreError::BudgetExhausted { resource })
}

#[cfg(test)]
mod tests {
    use localrsi_types::store::RunStore;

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

    const RUN: RunId = RunId([1; 16]);

    /// A run with 100 micro-dollars to spend and nothing in it.
    async fn a_run() -> (tempfile::TempDir, Databases, Lease) {
        let dir = tempfile::tempdir().unwrap();
        let db = Databases::open(dir.path(), RUN).await.unwrap();
        let db = db.without_sync();
        let run = "INSERT INTO runs (run_id, command, config_json, config_hash, code_version, phase, status, \
                                     max_spend_microusd, created_ms, updated_ms) \
                   VALUES (x'01010101010101010101010101010101', 'discover', '{}', zeroblob(32), 't', 'scout', \
                           'running', 100, 0, 0)";
        sqlx::query(run).execute(&db.state).await.unwrap();
        let lease = db.acquire_lease(RUN, "test", 1).await.unwrap();
        (dir, db, lease)
    }

    fn entry(write: &mut Write<'_>) {
        let phase = localrsi_types::swarm::RunPhase::Scout;
        let event = SwarmEventKind::PhaseEntered { phase };
        write.event(&event).unwrap();
    }

    fn reserve(write: &mut Write<'_>, spend: u64) {
        let values = [
            ("spend", Value::Int(spend as i64)),
            ("tokens", Value::Int(1)),
        ];
        let script = Recipe::Reserve.script();
        write.later(script, &values, Need::Budget(spend)).unwrap();
    }

    /// Events, last number and reserved spend of the run.
    async fn stored(db: &Databases) -> (i64, i64, i64) {
        let sql = "SELECT (SELECT COUNT(*) FROM run_events), last_seq, spend_reserved FROM runs";
        let query = sqlx::query_as::<_, (i64, i64, i64)>(sql);
        query.fetch_one(&db.state).await.unwrap()
    }

    /// Statements wait and go to the database together. The one that changes nothing still gives its
    /// own error, and nothing around it stays.
    #[tokio::test]
    async fn a_queued_statement_reports_its_own_error() {
        let (_dir, db, lease) = a_run().await;
        let mut write = db.write(&lease, false).await.unwrap();
        entry(&mut write);
        reserve(&mut write, 60);
        entry(&mut write);
        assert_eq!(write.events[1].seq, 2, "known before anything is written");
        write.commit().await.unwrap();
        assert_eq!(stored(&db).await, (2, 2, 60));

        // The statements after the reservation run in the same text, and go with it.
        let mut write = db.write(&lease, false).await.unwrap();
        entry(&mut write);
        reserve(&mut write, 41);
        entry(&mut write);
        let refused = write.commit().await.unwrap_err();
        let spend = BudgetResource::Spend;
        assert!(
            matches!(refused, StoreError::BudgetExhausted { resource } if resource == spend),
            "{refused:?}"
        );
        assert_eq!(stored(&db).await, (2, 2, 60));

        // A step that nobody has opened.
        let step = StepId([9; 16]);
        let mut write = db.write(&lease, false).await.unwrap();
        entry(&mut write);
        let outcome = localrsi_types::store::StepOutcome::Ok {
            output_hash: ContentHash([3; 32]),
            usage: Default::default(),
            spend: localrsi_types::num::MicroUsd(0),
        };
        super::super::state::finish_step(&mut write, step, &outcome, None, false).unwrap();
        entry(&mut write);
        let refused = write.commit().await.unwrap_err();
        assert!(
            matches!(refused, StoreError::ReplayMismatch { step: found } if found == step),
            "{refused:?}"
        );
        assert_eq!(stored(&db).await, (2, 2, 60));

        // The numbers go on from what is stored, not from what the failed transactions had.
        let mut write = db.write(&lease, false).await.unwrap();
        entry(&mut write);
        assert_eq!(write.events[0].seq, 3);
        write.commit().await.unwrap();
        assert_eq!(stored(&db).await, (3, 3, 60));
    }

    /// The first statement of every transaction is the fence, also when it waits with others.
    #[tokio::test]
    async fn inv_12_nothing_of_a_fenced_owner_is_written() {
        let (_dir, db, old) = a_run().await;
        let mut write = db.write(&old, false).await.unwrap();
        entry(&mut write);
        write.commit().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let new = db.acquire_lease(RUN, "other", 60_000).await.unwrap();
        assert!(new.epoch > old.epoch);
        let mut late = db.write(&old, false).await.unwrap();
        entry(&mut late);
        reserve(&mut late, 10);
        let refused = late.commit().await.unwrap_err();
        assert!(
            matches!(refused, StoreError::LeaseLost { run } if run == RUN),
            "{refused:?}"
        );
        assert_eq!(stored(&db).await, (1, 1, 0));
    }

    /// `11f` round 3, ARC-31: a caller that gives up an ordinary write, at whatever place it waits,
    /// takes nothing from the next barrier. SQLite had gone down to `NORMAL` and the writer still
    /// believed in `FULL`, so a request that may be billed was sent before its entry was synced.
    #[tokio::test]
    async fn arc_31_a_barrier_is_synced_after_a_write_that_was_given_up() {
        use crate::store::control::ControlStore as _;
        let (_dir, mut db, _) = a_run().await;
        db.syncs = true;
        let lease = db.acquire_lease(RUN, "test", 60_000).await.unwrap();
        let step = StepId([6; 16]);
        for row in [
            "INSERT INTO agents (agent_id, run_id, role, island, phase) \
             VALUES (x'05050505050505050505050505050505', x'01010101010101010101010101010101', \
                     'scout', 1, 'awaiting_model')",
            "INSERT INTO steps (step_id, run_id, agent_id, step_index, kind, input_hash, state, \
                                reserved_spend, started_ms) \
             VALUES (x'06060606060606060606060606060606', x'01010101010101010101010101010101', \
                     x'05050505050505050505050505050505', 0, 'model', zeroblob(32), 'started', 100, 1)",
        ] {
            sqlx::query(row).execute(&db.state).await.unwrap();
        }
        // The pool of the writer has one connection.
        let level = async || -> i64 {
            let level = sqlx::query_scalar("PRAGMA synchronous");
            level.fetch_one(&db.state).await.unwrap()
        };
        let barrier = async || {
            let most = localrsi_types::num::MicroUsd(300);
            let attempt = db.reserve_attempt(&lease, step, most).await.unwrap();
            (attempt, level().await)
        };
        let mut lowered = 0;
        for round in 0..16 {
            let (attempt, before) = barrier().await;
            let free = localrsi_types::num::MicroUsd(0);
            let mut ordinary = Box::pin(db.settle_attempt(&lease, attempt, free));
            // Each time at another place, twice at each.
            for _ in 0..round / 2 {
                if futures_util::poll!(&mut ordinary).is_ready() {
                    break;
                }
                // SQLite does what it was told, and nobody takes the answer.
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            drop(ordinary);
            lowered += usize::from(level().await == 1);
            let (_, after) = barrier().await;
            assert_eq!([before, after], [2, 2], "round {round}");
        }
        assert!(lowered >= 12, "{lowered} of the writes had begun");
        // What ends well is still not synced, and so is what follows a barrier.
        let (attempt, _) = barrier().await;
        let free = localrsi_types::num::MicroUsd(0);
        db.settle_attempt(&lease, attempt, free).await.unwrap();
        assert_eq!(level().await, 1);
    }

    /// The writer keeps the ends of the run in memory. They are those of the database after every
    /// commit, and it reads them again after everything else.
    #[tokio::test]
    async fn the_writer_knows_the_ends_of_its_run() {
        let (_dir, db, lease) = a_run().await;
        let known = |db: &Databases| {
            let writer = db.writer.try_lock().unwrap();
            writer.ends.map(|(run, ends)| (run, ends.last_seq))
        };
        for seq in 1..=3 {
            let mut write = db.write(&lease, false).await.unwrap();
            entry(&mut write);
            write.commit().await.unwrap();
            assert_eq!(known(&db), Some((RUN, seq)));
        }
        let mut dropped = db.write(&lease, false).await.unwrap();
        entry(&mut dropped);
        dropped.connection().await.unwrap();
        drop(dropped);
        assert_eq!(known(&db), None, "a transaction without its commit");
        let mut write = db.write(&lease, false).await.unwrap();
        let read = write.read_ends().await.unwrap();
        assert_eq!((read.last_seq, write.ends.last_seq), (3, 3));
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
