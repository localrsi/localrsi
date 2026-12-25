//! DataFusion: one context per partition, bounded execution, errors without text.
//!
//! A context knows only the files that were registered with it. The Discovery context is built
//! from the Discovery directory, so no query against it can reach a vault row, whatever its text
//! is (VLT-22). DataFusion has no `OFFSET 0` fence, so this separation is what protects file
//! sources, and the rewriter is the second layer.

use std::{
    collections::HashMap,
    fmt,
    hash::{Hash, Hasher},
    path::Path,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use arrow_array::{Array, Int64Array, RecordBatch, cast::AsArray};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use datafusion::{
    arrow::compute::concat_batches,
    catalog::MemorySchemaProvider,
    common::{
        TableReference,
        config::{ConfigOptions, Dialect},
        tree_node::{Transformed, TreeNode},
    },
    error::DataFusionError,
    execution::{
        TaskContext,
        context::SQLOptions,
        memory_pool::{
            GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
        },
        runtime_env::RuntimeEnv,
    },
    logical_expr::{ColumnarValue, ScalarUDF, Volatility, create_udf},
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, PhysicalExpr,
        coop::CooperativeExec,
        execute_stream,
        joins::{HashJoinExec, NestedLoopJoinExec, NestedLoopJoinExecBuilder, utils::JoinFilter},
    },
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use futures_util::{Stream, StreamExt, TryStreamExt};
use localrsi_sql_vault::{ENTITY_BUCKET_FUNCTION, entity_bucket};
use localrsi_types::{
    data::{QueryLimits, TableRef},
    error::{DataError, QueryFailure},
};
use tokio_util::sync::CancellationToken;

use crate::{
    meter::{Caches, Held, Meter},
    reason::{execute, lost_task},
};

/// SQL-54.
const QUERY_MEMORY_BYTES: usize = 512 * 1024 * 1024;
/// Rows that operators hand to each other at once. Most of them allocate their buffers for a whole
/// batch before they see a row, so this is what a small query costs. It is no setting: the last bits
/// of a sum depend on it.
const BATCH_ROWS: usize = 512;

pub(crate) type BatchStream = Pin<Box<dyn Stream<Item = Result<RecordBatch, DataError>> + Send>>;

/// A whole result as one batch, so that its encoding does not depend on how the engine cut it.
pub(crate) struct Fetched {
    pub(crate) batch: RecordBatch,
    /// Rows beyond the limit existed and were dropped.
    pub(crate) truncated: bool,
    /// Counts `batch` as data plane until it is described and handed over. `None` for rows that
    /// are counted elsewhere.
    pub(crate) held: Option<Held>,
}

/// `(salt, canonical key) -> bucket`, the function that guards call (VLT-04).
///
/// Its body is [`entity_bucket`] of `localrsi-sql-vault`, which also defines the expression that
/// guards use on Postgres. A `NULL` key gives `NULL`, and such a row is quarantined.
pub(crate) fn entity_bucket_udf() -> ScalarUDF {
    let body = |arguments: &[ColumnarValue]| {
        let arrays = ColumnarValue::values_to_arrays(arguments)?;
        let [salts, keys] = arrays.as_slice() else {
            return Err(DataFusionError::Internal("two arguments".to_owned()));
        };
        let (Some(salts), Some(keys)) = (salts.as_string_opt::<i32>(), keys.as_string_opt::<i32>())
        else {
            return Err(DataFusionError::Internal("text arguments".to_owned()));
        };
        let buckets = salts
            .iter()
            .zip(keys)
            .map(|(salt, key)| Some(i64::from(entity_bucket(salt?, key?))));
        Ok(ColumnarValue::Array(Arc::new(
            buckets.collect::<Int64Array>(),
        )))
    };
    create_udf(
        ENTITY_BUCKET_FUNCTION,
        vec![DataType::Utf8, DataType::Utf8],
        DataType::Int64,
        Volatility::Immutable,
        Arc::new(body),
    )
}

/// A per-query limit that also adds up over all queries, for `DataPlane::resident_bytes`.
#[derive(Debug)]
struct Metered {
    limit: GreedyMemoryPool,
    total: Arc<Meter>,
    /// What this pool added to `total`.
    share: AtomicUsize,
}

impl Metered {
    fn add(&self, bytes: usize) {
        self.share.fetch_add(bytes, Ordering::Relaxed);
        self.total.add(bytes as u64);
    }
}

impl fmt::Display for Metered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "metered({})", self.limit)
    }
}

impl MemoryPool for Metered {
    fn name(&self) -> &str {
        "metered"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.limit.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.limit.unregister(consumer);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.limit.grow(reservation, additional);
        self.add(additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.limit.shrink(reservation, shrink);
        self.share.fetch_sub(shrink, Ordering::Relaxed);
        self.total.sub(shrink as u64);
    }

    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> datafusion::error::Result<()> {
        self.limit.try_grow(reservation, additional)?;
        self.add(additional);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.limit.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.limit.memory_limit()
    }
}

impl Drop for Metered {
    fn drop(&mut self) {
        let left = *self.share.get_mut() as u64;
        self.total.sub(left);
    }
}

/// Whether minima and maxima in the files may answer a query or skip rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Statistics {
    /// For files from `parquet_writer`, which leaves them out where they would be wrong.
    Used,
    /// For files of the user. Parquet statistics do not mention `NaN`, but DataFusion takes a
    /// column whose minimum is its maximum for a constant, so `NaN` would become a number.
    Ignored,
}

/// Lets a query stop inside a join (SQL-51).
///
/// DataFusion gives control back when it reads input. A join can make billions of rows from a
/// few kilobytes, so there is a pause after each batch of a join. A join with a condition that
/// no row meets returns no batch at all, so its condition checks the token too.
#[derive(Debug)]
struct StopInJoins(CancellationToken);

impl StopInJoins {
    fn guarded(&self, filter: &JoinFilter) -> JoinFilter {
        let condition = StopCheck {
            condition: Arc::clone(filter.expression()),
            stop: self.0.clone(),
        };
        let columns = filter.column_indices().to_vec();
        JoinFilter::new(Arc::new(condition), columns, Arc::clone(filter.schema()))
    }

    fn wrap(
        &self,
        node: Arc<dyn ExecutionPlan>,
    ) -> datafusion::error::Result<Transformed<Arc<dyn ExecutionPlan>>> {
        if node.children().len() < 2 {
            return Ok(Transformed::no(node));
        }
        let hash = node.downcast_ref::<HashJoinExec>();
        let nested = node.downcast_ref::<NestedLoopJoinExec>();
        let join: Arc<dyn ExecutionPlan> = if let Some((join, filter)) =
            hash.and_then(|join| Some((join, join.filter()?)))
        {
            let filter = Some(self.guarded(filter));
            Arc::new(join.builder().with_filter(filter).build()?)
        } else if let Some((join, filter)) = nested.and_then(|join| Some((join, join.filter()?))) {
            let filter = Some(self.guarded(filter));
            Arc::new(
                NestedLoopJoinExecBuilder::from(join)
                    .with_filter(filter)
                    .build()?,
            )
        } else {
            node
        };
        Ok(Transformed::yes(Arc::new(CooperativeExec::new(join))))
    }
}

impl PhysicalOptimizerRule for StopInJoins {
    fn name(&self) -> &str {
        "stop_in_joins"
    }

    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        Ok(plan.transform_up(|node| self.wrap(node))?.data)
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// `condition`, or an error once the query was stopped.
#[derive(Debug)]
struct StopCheck {
    condition: Arc<dyn PhysicalExpr>,
    stop: CancellationToken,
}

impl PartialEq for StopCheck {
    fn eq(&self, other: &Self) -> bool {
        self.condition.eq(&other.condition)
    }
}

impl Eq for StopCheck {}

impl Hash for StopCheck {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.condition.hash(state);
    }
}

impl fmt::Display for StopCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.condition, f)
    }
}

impl PhysicalExpr for StopCheck {
    fn data_type(&self, input: &Schema) -> datafusion::error::Result<DataType> {
        self.condition.data_type(input)
    }

    fn nullable(&self, input: &Schema) -> datafusion::error::Result<bool> {
        self.condition.nullable(input)
    }

    fn evaluate(&self, batch: &RecordBatch) -> datafusion::error::Result<ColumnarValue> {
        if self.stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "the query was stopped".to_owned(),
            ));
        }
        self.condition.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.condition]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> datafusion::error::Result<Arc<dyn PhysicalExpr>> {
        let condition = children.into_iter().next();
        Ok(Arc::new(Self {
            condition: condition.unwrap_or_else(|| Arc::clone(&self.condition)),
            stop: self.stop.clone(),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.condition.fmt_sql(f)
    }
}

/// The files of one partition, or the raw files before the split.
#[derive(Clone)]
pub(crate) struct Engine {
    context: SessionContext,
    memory: Arc<Meter>,
    /// Kept here for the meter, which knows them only weakly.
    _caches: Arc<Caches>,
}

impl Engine {
    pub(crate) fn new(memory: Arc<Meter>, statistics: Statistics) -> Result<Self, DataError> {
        // One partition per query: the same query then returns the same rows in the same order,
        // and float sums do not depend on scheduling. Queries still run in parallel.
        let mut config = SessionConfig::new()
            .with_target_partitions(1)
            .with_default_catalog_and_schema("localrsi", "public")
            .with_information_schema(false)
            .with_batch_size(BATCH_ROWS);
        let options = config.options_mut();
        options.sql_parser.dialect = Dialect::PostgreSQL;
        // Plain strings, because Python workers and the IPC encoding expect them.
        options.sql_parser.map_string_types_to_utf8view = false;
        options.execution.parquet.schema_force_view_types = false;
        if statistics == Statistics::Ignored {
            options.execution.collect_statistics = false;
            options.execution.parquet.pruning = false;
            options.execution.parquet.enable_page_index = false;
        }
        let caches = Arc::new(Caches::new());
        memory.watch(&caches);
        let runtime = caches.runtime().map_err(failure)?;
        let context = SessionContext::new_with_config_rt(config, runtime);
        context.register_udf(entity_bucket_udf());
        // Names that the guard allows. DataFusion has the functions under other names.
        let sign = datafusion::functions::math::signum();
        context.register_udf(sign.as_ref().clone().with_aliases(["sign"]));
        let every = datafusion::functions_aggregate::bool_and_or::bool_and_udaf();
        context.register_udaf(every.as_ref().clone().with_aliases(["every"]));
        // It reads `strftime` patterns and returns `YYYY-MM-DD` unchanged. An error is better.
        context.deregister_udf("to_char");
        Ok(Self {
            context,
            memory,
            _caches: caches,
        })
    }

    /// Registers one Parquet file. Files are only ever opened for reading.
    pub(crate) async fn register(&self, table: &TableRef, file: &Path) -> Result<(), DataError> {
        let schema = table.schema.as_deref().unwrap_or("public");
        let catalog = self
            .context
            .catalog("localrsi")
            .ok_or_else(|| execute(QueryFailure::EngineRejected))?;
        if catalog.schema(schema).is_none() {
            catalog
                .register_schema(schema, Arc::new(MemorySchemaProvider::new()))
                .map_err(failure)?;
        }
        let extension = file.extension().unwrap_or_default().to_string_lossy();
        let options = ParquetReadOptions::new().file_extension(&extension);
        let reference = TableReference::partial(schema, table.name.as_str());
        self.context
            .register_parquet(reference.clone(), file_url(file), options.clone())
            .await
            .map_err(failure)?;
        let Some(wide) = widened(&*self.schema_of(table).await?) else {
            return Ok(());
        };
        self.context
            .deregister_table(reference.clone())
            .map_err(failure)?;
        self.context
            .register_parquet(reference, file_url(file), options.schema(&wide))
            .await
            .map_err(failure)
    }

    pub(crate) async fn schema_of(&self, table: &TableRef) -> Result<SchemaRef, DataError> {
        let schema = table.schema.as_deref().unwrap_or("public");
        let reference = TableReference::partial(schema, table.name.as_str());
        let provider = self.context.table_provider(reference).await;
        provider.map(|table| table.schema()).map_err(failure)
    }

    /// Plans `sql` and starts it. Only a query passes: DDL, DML and session statements are
    /// refused here again, although the guard has already refused them (NFR-013).
    ///
    /// A cancelled `stop` ends it, but the caller should also drop the stream.
    pub(crate) async fn stream(
        &self,
        sql: &str,
        stop: CancellationToken,
    ) -> Result<(SchemaRef, BatchStream), DataError> {
        // No pool knows what a planner allocates, and it is more than most queries need to run. So
        // plans are made one after another. The permit is back before the first row is read.
        let planning = self.memory.planning.acquire().await;
        // Shared with every other query and never changed. What belongs to this one is in the plan
        // and in the task below, so nothing of a query is left for the next.
        let state = self.context.state();
        let plan = state.create_logical_plan(sql).await.map_err(failure)?;
        SQLOptions::new()
            .with_allow_ddl(false)
            .with_allow_dml(false)
            .with_allow_statements(false)
            .verify_plan(&plan)
            .map_err(|_| execute(QueryFailure::WriteAttempt))?;
        let physical = state.create_physical_plan(&plan).await.map_err(failure)?;
        drop(plan);
        let physical = StopInJoins(stop)
            .optimize(physical, state.config_options())
            .map_err(failure)?;
        let task = self.task(state.session_id().to_owned(), state.config().clone());
        drop((state, planning));
        let rows = execute_stream(physical, task).map_err(failure)?;
        Ok((rows.schema(), Box::pin(rows.map_err(failure))))
    }

    /// What one query runs with: its own memory limit, and the files and caches of the engine. The
    /// plan has its functions already, so the registries stay empty.
    fn task(&self, session: String, config: SessionConfig) -> Arc<TaskContext> {
        let pool = Metered {
            limit: GreedyMemoryPool::new(QUERY_MEMORY_BYTES),
            total: Arc::clone(&self.memory),
            share: AtomicUsize::new(0),
        };
        let shared = self.context.runtime_env();
        let runtime = RuntimeEnv {
            memory_pool: Arc::new(pool),
            ..RuntimeEnv::clone(&shared)
        };
        Arc::new(TaskContext::new(
            None,
            session,
            config,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            Arc::new(runtime),
        ))
    }

    /// `row_limit` is that of the sealed query, whose `LIMIT` is one higher (SQL-50).
    pub(crate) async fn fetch(
        &self,
        sql: &str,
        row_limit: u32,
        limits: &QueryLimits,
    ) -> Result<Fetched, DataError> {
        let (engine, sql) = (self.clone(), sql.to_owned());
        let max_bytes = limits.max_result_bytes;
        // Queries are CPU work, so they stay away from the threads that serve timers and
        // sockets. When the caller leaves or the time is up, the token stops the query at its
        // next batch.
        let stop = CancellationToken::new();
        let inner = stop.clone();
        let work = async move {
            let (schema, stream) = engine.stream(&sql, inner).await?;
            let held = Held::new(Arc::clone(&engine.memory));
            collect(schema, stream, row_limit, max_bytes, held).await
        };
        let _stop_on_drop = stop.clone().drop_guard();
        let runtime = tokio::runtime::Handle::current();
        let running =
            tokio::task::spawn_blocking(move || runtime.block_on(stop.run_until_cancelled(work)));
        within(limits.timeout_ms, async {
            let finished = running.await.map_err(lost_task)?;
            finished.unwrap_or(Err(execute(QueryFailure::SourceUnavailable)))
        })
        .await
    }
}

pub(crate) async fn within<T>(
    timeout_ms: u64,
    work: impl Future<Output = Result<T, DataError>>,
) -> Result<T, DataError> {
    tokio::time::timeout(Duration::from_millis(timeout_ms), work)
        .await
        .unwrap_or(Err(DataError::Timeout { timeout_ms }))
}

/// Bytes of the rows themselves, not of the buffers they are cut from.
pub(crate) fn row_bytes(batch: &RecordBatch) -> u64 {
    let size = |column: &Arc<dyn Array>| {
        let data = column.to_data();
        data.get_slice_memory_size()
            .unwrap_or_else(|_| column.get_array_memory_size()) as u64
    };
    batch.columns().iter().map(size).sum()
}

async fn collect(
    schema: SchemaRef,
    mut stream: BatchStream,
    row_limit: u32,
    max_bytes: u64,
    mut held: Held,
) -> Result<Fetched, DataError> {
    let (mut batches, mut rows, mut bytes) = (Vec::new(), 0usize, 0u64);
    let mut truncated = false;
    while let Some(batch) = stream.next().await {
        let mut batch = batch?;
        let room = (row_limit as usize).saturating_sub(rows);
        if batch.num_rows() > room {
            batch = batch.slice(0, room);
            truncated = true;
        }
        rows += batch.num_rows();
        let size = row_bytes(&batch);
        held.grow(size);
        bytes = bytes.saturating_add(size);
        if bytes > max_bytes {
            return Err(DataError::ResultTooLarge {
                limit_bytes: max_bytes,
            });
        }
        batches.push(batch);
        if truncated {
            break;
        }
    }
    // Both the parts and the whole exist until the parts are dropped.
    held.grow(bytes);
    let batch = concat_batches(&schema, &batches)?;
    drop(batches);
    held.shrink_to(row_bytes(&batch));
    Ok(Fetched {
        batch,
        truncated,
        held: Some(held),
    })
}

/// SQL-63: the class comes from the variant. The text is dropped, because it can quote a value,
/// a path or the name of a withheld column.
pub(crate) fn failure(error: DataFusionError) -> DataError {
    execute(classify(&error))
}

fn classify(error: &DataFusionError) -> QueryFailure {
    use DataFusionError as E;
    match error {
        E::ArrowError(error, _) => classify_arrow(error),
        E::Context(_, inner) | E::Diagnostic(_, inner) => classify(inner),
        E::Collection(errors) => errors
            .first()
            .map_or(QueryFailure::EngineRejected, classify),
        E::Shared(inner) => classify(inner),
        E::External(inner) => match inner.downcast_ref::<DataFusionError>() {
            Some(inner) => classify(inner),
            None => inner
                .downcast_ref::<ArrowError>()
                .map_or(QueryFailure::EngineRejected, classify_arrow),
        },
        // The guard has resolved every name, so what is left for the planner to refuse is types.
        E::Plan(_) => QueryFailure::TypeMismatch,
        E::ResourcesExhausted(_) => QueryFailure::ResourceLimit,
        E::ParquetError(_) | E::ObjectStore(_) | E::IoError(_) | E::ExecutionJoin(_) => {
            QueryFailure::SourceUnavailable
        }
        _ => QueryFailure::EngineRejected,
    }
}

fn classify_arrow(error: &ArrowError) -> QueryFailure {
    match error {
        ArrowError::DivideByZero => QueryFailure::DivisionByZero,
        ArrowError::ArithmeticOverflow(_) => QueryFailure::NumericOverflow,
        ArrowError::CastError(_) | ArrowError::ParseError(_) => QueryFailure::InvalidCast,
        ArrowError::MemoryError(_) | ArrowError::OffsetOverflowError(_) => {
            QueryFailure::ResourceLimit
        }
        ArrowError::IoError(..) | ArrowError::ParquetError(_) => QueryFailure::SourceUnavailable,
        ArrowError::ExternalError(inner) => match inner.downcast_ref::<DataFusionError>() {
            Some(inner) => classify(inner),
            None => QueryFailure::EngineRejected,
        },
        _ => QueryFailure::EngineRejected,
    }
}

/// Every integer as `Int64`, or `None` if that is already so. DataFusion computes in the type of
/// the column and wraps without an error, so `price * quantity` would be wrong above 2^31.
/// `UInt64` stays: a cast could fail, and then the error would depend on the data.
fn widened(schema: &Schema) -> Option<Schema> {
    let narrow = |field: &Arc<Field>| {
        field.data_type().is_integer()
            && !matches!(field.data_type(), DataType::Int64 | DataType::UInt64)
    };
    schema.fields().iter().any(narrow).then(|| {
        let fields = schema.fields().iter().map(|field| {
            if narrow(field) {
                Arc::new(field.as_ref().clone().with_data_type(DataType::Int64))
            } else {
                Arc::clone(field)
            }
        });
        Schema::new_with_metadata(fields.collect::<Vec<_>>(), schema.metadata().clone())
    })
}

/// A `file:` URL. As a plain path, `[`, `*` and `?` would be read as a pattern.
fn file_url(file: &Path) -> String {
    use std::{fmt::Write as _, os::unix::ffi::OsStrExt};
    let mut url = String::from("file://");
    for byte in file.as_os_str().as_bytes() {
        if byte.is_ascii_alphanumeric() || b"/-._~".contains(byte) {
            url.push(char::from(*byte));
        } else {
            // Writing to a `String` cannot fail.
            let _ = write!(url, "%{byte:02X}");
        }
    }
    url
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use arrow_array::{ArrayRef, Float64Array, Int32Array, StringArray, UInt8Array};
    use datafusion::parquet::arrow::ArrowWriter;

    use super::*;

    fn table(name: &str) -> TableRef {
        TableRef {
            schema: None,
            name: name.to_owned(),
        }
    }

    async fn ask(engine: &Engine, sql: &str) -> Result<String, DataError> {
        let fetched = engine.fetch(sql, 100, &QueryLimits::default()).await?;
        let text = datafusion::arrow::util::display::array_value_to_string;
        let column = fetched.batch.column(0);
        let values = (0..column.len()).map(|row| text(column, row).unwrap());
        Ok(values.collect::<Vec<_>>().join(","))
    }

    fn write(file: &Path, batch: &RecordBatch) {
        let file = File::create(file).unwrap();
        let mut writer = crate::partition::parquet_writer(file, batch.schema()).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    fn failed(result: Result<String, DataError>) -> QueryFailure {
        match result {
            Err(DataError::Execute { kind }) => kind,
            other => panic!("{other:?}"),
        }
    }

    /// `n` is 0.5 and once `NaN`, which Parquet statistics do not mention.
    fn batch() -> RecordBatch {
        let numbers: ArrayRef = Arc::new(Float64Array::from(vec![0.5, 0.5, f64::NAN]));
        let texts: ArrayRef = Arc::new(StringArray::from(vec!["1", "x", "3"]));
        RecordBatch::try_from_iter([("n", numbers), ("s", texts)]).unwrap()
    }

    #[tokio::test]
    async fn nan_is_not_lost_through_file_statistics() {
        let dir = tempfile::tempdir().unwrap();
        // A space and pattern characters, because names of users contain them.
        let (own, foreign) = (
            dir.path().join("own [1].parquet"),
            dir.path().join("a?.parquet"),
        );
        write(&own, &batch());
        let mut writer =
            ArrowWriter::try_new(File::create(&foreign).unwrap(), batch().schema(), None).unwrap();
        writer.write(&batch()).unwrap();
        writer.close().unwrap();

        for (file, statistics) in [(own, Statistics::Used), (foreign, Statistics::Ignored)] {
            let engine = Engine::new(Arc::default(), statistics).unwrap();
            engine.register(&table("t"), &file).await.unwrap();
            for (sql, expected) in [
                ("SELECT n FROM t", "0.5,0.5,NaN"),
                ("SELECT MAX(n) FROM t", "NaN"),
                ("SELECT COUNT(*) FROM t WHERE n > 1", "1"),
                ("SELECT COUNT(*) FROM t WHERE n = 0.5", "2"),
                ("SELECT COUNT(*) FROM t", "3"),
            ] {
                assert_eq!(
                    ask(&engine, sql).await.unwrap(),
                    expected,
                    "{statistics:?} {sql}"
                );
            }
        }
    }

    #[tokio::test]
    async fn narrow_integers_do_not_wrap() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("t.parquet");
        let price: ArrayRef = Arc::new(Int32Array::from(vec![Some(i32::MAX), None, Some(2)]));
        let count: ArrayRef = Arc::new(UInt8Array::from(vec![3, 1, 0]));
        let batch = RecordBatch::try_from_iter([("price", price), ("count", count)]).unwrap();
        write(&file, &batch);
        for statistics in [Statistics::Used, Statistics::Ignored] {
            let engine = Engine::new(Arc::default(), statistics).unwrap();
            engine.register(&table("t"), &file).await.unwrap();
            let sql = "SELECT price * count FROM t";
            assert_eq!(ask(&engine, sql).await.unwrap(), "6442450941,,0");
            let sql = "SELECT count - 1 FROM t WHERE price > 1";
            assert_eq!(ask(&engine, sql).await.unwrap(), "2,-1");
        }
    }

    /// The runtime of this test has one thread, so a query that never pauses would also stop
    /// the clock.
    #[tokio::test]
    async fn joins_that_keep_nothing_stop_in_time() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("t.parquet");
        let numbers: ArrayRef = Arc::new(Int32Array::from_iter_values(0..5_000));
        write(
            &file,
            &RecordBatch::try_from_iter([("n", numbers)]).unwrap(),
        );
        let engine = Engine::new(Arc::default(), Statistics::Used).unwrap();
        engine.register(&table("t"), &file).await.unwrap();
        let limits = QueryLimits {
            timeout_ms: 200,
            ..QueryLimits::default()
        };
        for sql in [
            "SELECT COUNT(*) FROM t a CROSS JOIN t b CROSS JOIN t c WHERE a.n + b.n + c.n = -1",
            "SELECT COUNT(*) FROM t a JOIN t b ON a.n % 2 = b.n % 2 JOIN t c ON b.n % 2 = c.n % 2 \
             WHERE a.n + b.n + c.n = -1",
        ] {
            let started = std::time::Instant::now();
            let result = engine.fetch(sql, 1, &limits).await;
            assert!(
                matches!(result, Err(DataError::Timeout { timeout_ms: 200 })),
                "{sql}"
            );
            assert!(started.elapsed() < Duration::from_secs(2), "{sql}");
        }
        // The queries themselves have ended too: their memory is free.
        let started = std::time::Instant::now();
        while engine.memory.queries() > 0 {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "a query still runs"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// P2-M2: 71 MiB of default caches were neither limited nor reported.
    #[tokio::test]
    async fn p2_m2_engine_caches_are_small_shared_and_reported() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("t.parquet");
        write(&file, &batch());
        let meter = Arc::new(Meter::default());
        let engine = Engine::new(Arc::clone(&meter), Statistics::Used).unwrap();
        engine.register(&table("t"), &file).await.unwrap();
        let limits = |runtime: &datafusion::execution::runtime_env::RuntimeEnv| {
            let caches = &runtime.cache_manager;
            [
                caches.get_metadata_cache_limit(),
                caches.get_file_statistic_cache_limit(),
                caches.get_list_files_cache_limit(),
            ]
        };
        let expected = [8 << 20, 2 << 20, 1 << 20];
        assert_eq!(limits(&engine.context.runtime_env()), expected);

        let limit = QueryLimits::default();
        let fetched = engine.fetch("SELECT * FROM t", 10, &limit).await.unwrap();
        assert_eq!(meter.queries(), row_bytes(&fetched.batch), "the result");
        assert!(meter.take_peak() >= 2 * row_bytes(&fetched.batch));
        drop(fetched);
        assert_eq!(meter.queries(), 0);
        let cached = meter.cache_bytes();
        assert!(cached > 0, "the footer of `t` is cached");
        // A query derives its own runtime, and that must not restore the defaults.
        ask(&engine, "SELECT count(*) FROM t").await.unwrap();
        assert_eq!(limits(&engine.context.runtime_env()), expected);
        meter.clear_caches();
        assert_eq!(meter.cache_bytes(), 0);
        ask(&engine, "SELECT count(*) FROM t").await.unwrap();
        drop(engine);
        assert_eq!(meter.cache_bytes(), 0, "caches end with their engine");
    }

    #[tokio::test]
    async fn only_queries_run_and_errors_carry_no_text() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("t.parquet");
        write(&file, &batch());
        let memory = Arc::new(Meter::default());
        let engine = Engine::new(Arc::clone(&memory), Statistics::Used).unwrap();
        engine.register(&table("t"), &file).await.unwrap();

        let elsewhere = dir.path().join("out").display().to_string();
        for sql in [
            "CREATE TABLE x AS SELECT 1".to_owned(),
            "DROP TABLE t".to_owned(),
            "INSERT INTO t VALUES (1, 'a')".to_owned(),
            format!("COPY t TO '{elsewhere}' STORED AS PARQUET"),
            format!("CREATE EXTERNAL TABLE x STORED AS CSV LOCATION '{elsewhere}'"),
            "SET datafusion.execution.batch_size = 1".to_owned(),
        ] {
            assert_eq!(
                failed(ask(&engine, &sql).await),
                QueryFailure::WriteAttempt,
                "{sql}"
            );
        }
        assert!(!dir.path().join("out").exists());

        let cases = [
            ("SELECT CAST(s AS INT) FROM t", QueryFailure::InvalidCast),
            (
                "SELECT 1 / (COUNT(*) - 3) FROM t",
                QueryFailure::DivisionByZero,
            ),
        ];
        for (sql, expected) in cases {
            assert_eq!(failed(ask(&engine, sql).await), expected, "{sql}");
        }
        let error = ask(&engine, "SELECT secret_column FROM t")
            .await
            .unwrap_err();
        let text = format!("{error} {error:?}");
        assert!(
            !text.contains("secret_column") && !text.contains("parquet"),
            "{text}"
        );
        assert_eq!(memory.queries(), 0, "finished queries hold no memory");
    }

    #[tokio::test]
    async fn functions_mean_what_the_guard_takes_them_for() {
        let engine = Engine::new(Arc::default(), Statistics::Used).unwrap();
        for (sql, expected) in [
            ("SELECT sign(-2.5)", "-1.0"),
            ("SELECT every(x > 0) FROM (VALUES (1), (2)) AS t(x)", "true"),
            (
                "SELECT every(x > 1) FROM (VALUES (1), (2)) AS t(x)",
                "false",
            ),
            ("SELECT date_part('dow', DATE '2026-02-03')", "2"),
        ] {
            assert_eq!(ask(&engine, sql).await.unwrap(), expected, "{sql}");
        }
        let sql = "SELECT to_char(DATE '2026-02-03', 'YYYY-MM-DD')";
        assert_eq!(failed(ask(&engine, sql).await), QueryFailure::TypeMismatch);
    }

    #[tokio::test]
    async fn the_bucket_function_is_the_bucket_of_the_guard() {
        let engine = Engine::new(Arc::default(), Statistics::Used).unwrap();
        for key in ["1", "42", "customer-7", "", "žluť"] {
            let sql = format!("SELECT {ENTITY_BUCKET_FUNCTION}('salt', '{key}')");
            let expected = entity_bucket("salt", key).to_string();
            assert_eq!(ask(&engine, &sql).await.unwrap(), expected);
        }
        let sql = format!("SELECT {ENTITY_BUCKET_FUNCTION}('salt', CAST(NULL AS VARCHAR)) IS NULL");
        assert_eq!(ask(&engine, &sql).await.unwrap(), "true");
    }
}
