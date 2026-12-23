//! [`DataSource`]: guard, memo, coalescing, limits, receipts (FR-022 to FR-025).

use std::{collections::HashMap, sync::Arc, time::Instant};

use arrow_array::RecordBatch;
use arrow_ipc::{reader::StreamReader, writer::StreamWriter};
use arrow_schema::Schema;
use async_trait::async_trait;
use localrsi_sql_vault::{
    MemoCache, SealPolicy, SealedSql,
    flight::{Coalescer, FlightError, Join},
};
use localrsi_types::{
    data::{
        AccessScope, CacheOutcome, DataSource, OntologyGraph, Partition, QueryFingerprint,
        QueryLimits, QueryReceipt, QueryResult, SchemaCatalog, SqlRequest, VaultIsolation,
        VisibleSchema,
    },
    error::{DataError, QueryFailure},
    id::ContentHash,
    schema,
    store::MemoStore,
};
use tokio::sync::Semaphore;

use crate::{
    backend::Backend,
    engine::{Fetched, row_bytes},
    meter::{Held, Meter},
    private::PrivateDir,
    reason::{execute, lost_task},
};

/// Queries that execute at once. Others wait, and most of them find a memo entry then.
const RUNNING: usize = 4;
/// Schema metadata of a durable memo entry whose rows were cut.
const TRUNCATED: &str = "localrsi.truncated";

/// What all sources of one run share.
pub(crate) struct Plane {
    memo: MemoCache,
    memo_bytes: u64,
    durable: Option<Arc<dyn MemoStore>>,
    flights: Arc<Coalescer<QueryResult, DataError>>,
    running: Semaphore,
    /// Running queries and the caches of the engines.
    pub(crate) memory: Arc<Meter>,
}

impl Plane {
    pub(crate) fn new(memo_bytes: u64, durable: Option<Arc<dyn MemoStore>>) -> Self {
        Self {
            memo: MemoCache::new(memo_bytes),
            memo_bytes,
            durable,
            flights: Arc::default(),
            running: Semaphore::new(RUNNING),
            memory: Arc::default(),
        }
    }
}

/// Memory account of queries and the memo cache.
#[derive(Clone)]
pub struct DataPlane(pub(crate) Arc<Plane>);

impl DataPlane {
    /// Bytes of the memo cache, of the caches of the engines, and of what running queries have
    /// reserved or hold as results.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.cached_bytes() + self.0.memory.queries()
    }

    /// The highest [`Self::resident_bytes`] since the last call, as far as queries made it. A
    /// query between two samples of the governor leaves pages behind that only this explains.
    #[must_use]
    pub fn take_peak_bytes(&self) -> u64 {
        self.cached_bytes() + self.0.memory.take_peak()
    }

    fn cached_bytes(&self) -> u64 {
        self.0.memo.bytes() + self.0.memory.cache_bytes()
    }

    /// Lowers or restores the memo budget, in percent of the configured one. Entries leave in
    /// least-recently-used order until the rest fits, so a smaller budget keeps what is in use
    /// (`11b`, P2-M2). At 0 the caches of the engines are emptied too.
    pub fn limit_memo(&self, percent: u8) {
        let budget = self.0.memo_bytes / 100 * u64::from(percent.min(100));
        self.0.memo.set_budget(budget);
        if percent == 0 {
            self.0.memory.clear_caches();
        }
    }
}

/// One scope of a source. The only path from agent text to a [`Backend`].
pub(crate) struct Guarded {
    pub(crate) scope: AccessScope,
    pub(crate) isolation: VaultIsolation,
    pub(crate) catalog: Arc<SchemaCatalog>,
    pub(crate) ontology: Arc<OntologyGraph>,
    pub(crate) policy: Arc<SealPolicy>,
    pub(crate) backend: Backend,
    pub(crate) plane: Arc<Plane>,
    /// Converted files that `backend` reads. Deleted with the source.
    pub(crate) _staging: Option<Arc<PrivateDir>>,
}

impl Guarded {
    const fn partition(&self) -> Partition {
        match self.scope {
            AccessScope::Discovery => Partition::Discovery,
            AccessScope::Fit { fold } => Partition::Fit { fold },
            AccessScope::InnerHoldout { fold } => Partition::InnerHoldout { fold },
            AccessScope::Production => Partition::Unfiltered,
        }
    }

    fn seal(&self, request: &SqlRequest) -> Result<SealedSql, DataError> {
        let sql = request.sql.get();
        Ok(self
            .policy
            .seal(sql, self.partition(), request.limits.max_rows)?)
    }

    /// Live rows change under a certified program, so its results are never reused.
    fn shareable_key(&self, sealed: &SealedSql) -> Option<ContentHash> {
        match self.scope {
            AccessScope::Production => None,
            _ => sealed.shareable_key(),
        }
    }
}

#[async_trait]
impl DataSource for Guarded {
    fn scope(&self) -> AccessScope {
        self.scope
    }

    fn isolation(&self) -> VaultIsolation {
        self.isolation
    }

    fn catalog(&self) -> &SchemaCatalog {
        &self.catalog
    }

    fn schema(&self) -> &VisibleSchema {
        self.policy.visible_schema()
    }

    fn ontology(&self) -> &OntologyGraph {
        &self.ontology
    }

    async fn query(&self, request: &SqlRequest) -> Result<QueryResult, DataError> {
        let sealed = self.seal(request)?;
        let limits = request.limits;
        let Some(key) = self.shareable_key(&sealed) else {
            let _running = self.plane.running.acquire().await;
            return run(&self.backend, &sealed, &limits, &self.plane.memory).await;
        };
        // Callers with other limits could need another answer, so they do not share a flight.
        let key = ContentHash::of_parts(
            "localrsi.flight.v1",
            &[
                &key.0,
                &limits.max_result_bytes.to_le_bytes(),
                &limits.timeout_ms.to_le_bytes(),
            ],
        );
        let found = || self.plane.memo.get(&sealed).map(Arc::new);
        let result = match self.plane.flights.join(key, found) {
            Join::Found(result) => QueryResult::clone(&result),
            Join::Joined(joined) => {
                let leads = joined.leader.is_some();
                if let Some(leader) = joined.leader {
                    let (backend, plane) = (self.backend.clone(), Arc::clone(&self.plane));
                    let sealed = sealed.clone();
                    // In a task of its own: the query survives if the first caller leaves.
                    tokio::spawn(leader.run(async move {
                        let result = lead(&backend, &plane, &sealed, &limits).await?;
                        plane.memo.insert(&sealed, &result);
                        Ok(result)
                    }));
                }
                let result = joined.waiter.await.map_err(shared_error)?;
                let mut result = QueryResult::clone(&result);
                if !leads {
                    result.receipt.cache = CacheOutcome::Coalesced;
                }
                result
            }
        };
        if result.receipt.bytes > limits.max_result_bytes {
            return Err(DataError::ResultTooLarge {
                limit_bytes: limits.max_result_bytes,
            });
        }
        Ok(result)
    }

    async fn fingerprint(&self, request: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        let (sql, rows) = (request.sql.get(), request.limits.max_rows);
        Ok(self.policy.describe(sql, self.partition(), rows)?)
    }
}

/// The error of a flight, for each of its waiters.
fn shared_error(error: FlightError<DataError>) -> DataError {
    let FlightError::Failed(error) = error else {
        return execute(QueryFailure::SourceUnavailable);
    };
    match &*error {
        DataError::Guard(error) => DataError::Guard(error.clone()),
        DataError::Connect { reason } => DataError::Connect {
            reason: reason.clone(),
        },
        DataError::Role { reason } => DataError::Role {
            reason: reason.clone(),
        },
        DataError::Execute { kind } => execute(*kind),
        DataError::Timeout { timeout_ms } => DataError::Timeout {
            timeout_ms: *timeout_ms,
        },
        DataError::ResultTooLarge { limit_bytes } => DataError::ResultTooLarge {
            limit_bytes: *limit_bytes,
        },
        DataError::Split { reason } => DataError::Split {
            reason: reason.clone(),
        },
        DataError::IsolationTooWeak => DataError::IsolationTooWeak,
        DataError::NotImplemented(error) => DataError::NotImplemented(*error),
        // Its text comes from Arrow and could quote a value.
        DataError::Arrow(_) => execute(QueryFailure::EngineRejected),
    }
}

/// Durable memo, then the engine. A broken memo is slower, not wrong.
async fn lead(
    backend: &Backend,
    plane: &Plane,
    sealed: &SealedSql,
    limits: &QueryLimits,
) -> Result<QueryResult, DataError> {
    let _running = plane.running.acquire().await;
    let durable = plane.durable.as_ref().zip(sealed.shareable_key());
    if let Some((store, key)) = &durable {
        match store.get(*key).await {
            Ok(Some(bytes)) => {
                let sealed = sealed.clone();
                let decoded = tokio::task::spawn_blocking(move || revive(&sealed, &bytes));
                if let Some(result) = decoded.await.map_err(lost_task)? {
                    return Ok(result);
                }
            }
            Ok(None) => {}
            Err(_) => tracing::warn!("the durable memo cannot be read"),
        }
    }
    let result = run(backend, sealed, limits, &plane.memory).await?;
    if let Some((store, key)) = durable {
        let stored = result.clone();
        let encoded = tokio::task::spawn_blocking(move || {
            let mut marks = HashMap::new();
            if stored.receipt.truncated {
                marks.insert(TRUNCATED.to_owned(), "true".to_owned());
            }
            encode(&stored.schema, &stored.batches, marks)
        });
        let bytes = encoded.await.map_err(lost_task)??;
        if store.put(key, &bytes).await.is_err() {
            tracing::warn!("the durable memo cannot be written");
        }
    }
    Ok(result)
}

fn encode(
    schema: &Schema,
    batches: &[RecordBatch],
    marks: HashMap<String, String>,
) -> Result<Vec<u8>, DataError> {
    let mut metadata = schema.metadata().clone();
    metadata.extend(marks);
    let schema = Arc::new(schema.clone().with_metadata(metadata));
    let mut writer = StreamWriter::try_new(Vec::new(), &schema)?;
    for batch in batches {
        writer.write(batch)?;
    }
    Ok(writer.into_inner()?)
}

/// Decodes a durable entry. `None` if it is not readable.
fn revive(sealed: &SealedSql, bytes: &[u8]) -> Option<QueryResult> {
    let reader = StreamReader::try_new(bytes, None).ok()?;
    let mut metadata = reader.schema().metadata().clone();
    let truncated = metadata.remove(TRUNCATED).is_some();
    let schema = Arc::new(reader.schema().as_ref().clone().with_metadata(metadata));
    let batches = reader
        .map(|batch| batch.ok()?.with_schema(Arc::clone(&schema)).ok())
        .collect::<Option<Vec<_>>>()?;
    let batch = match batches.as_slice() {
        [batch] => batch.clone(),
        _ => return None,
    };
    let fetched = Fetched {
        batch,
        truncated,
        held: None,
    };
    let mut result = receipt(sealed, fetched, 0).ok()?;
    result.receipt.cache = CacheOutcome::Durable;
    Some(result)
}

/// Executes a sealed statement and describes the result.
pub(crate) async fn run(
    backend: &Backend,
    sealed: &SealedSql,
    limits: &QueryLimits,
    memory: &Arc<Meter>,
) -> Result<QueryResult, DataError> {
    let started = Instant::now();
    let row_limit = sealed.receipt().row_limit;
    let mut fetched = backend.fetch(sealed.as_sql(), row_limit, limits).await?;
    // Rows of a server are counted from here on, those of DataFusion since they were made.
    if fetched.held.is_none() {
        let mut held = Held::new(Arc::clone(memory));
        held.grow(row_bytes(&fetched.batch));
        fetched.held = Some(held);
    }
    let elapsed = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let sealed = sealed.clone();
    tokio::task::spawn_blocking(move || receipt(&sealed, fetched, elapsed))
        .await
        .map_err(lost_task)?
}

fn receipt(
    sealed: &SealedSql,
    fetched: Fetched,
    elapsed_us: u64,
) -> Result<QueryResult, DataError> {
    // `_held` counts the rows until this returns them. From then on the memo counts what it keeps.
    let Fetched {
        batch,
        truncated,
        held: _held,
    } = fetched;
    let schema = batch.schema();
    let encoded = encode(&schema, std::slice::from_ref(&batch), HashMap::new())?;
    let rewrite = sealed.receipt();
    Ok(QueryResult {
        receipt: QueryReceipt {
            schema_version: schema::QUERY_RECEIPT,
            sealed_hash: rewrite.sealed_hash,
            split_hash: rewrite.split_hash,
            partition: rewrite.partition,
            result_hash: ContentHash(*blake3::hash(&encoded).as_bytes()),
            rows: batch.num_rows() as u64,
            bytes: row_bytes(&batch),
            truncated,
            elapsed_us,
            cache: CacheOutcome::Miss,
        },
        schema,
        batches: vec![batch],
    })
}
