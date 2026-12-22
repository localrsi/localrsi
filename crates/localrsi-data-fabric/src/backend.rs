//! What executes SQL: a set of Parquet files or a PostgreSQL server.

use std::sync::Arc;

use localrsi_types::{
    data::{ColumnSchema, QueryLimits, SqlDialect},
    error::DataError,
};
use tokio_util::sync::CancellationToken;

use crate::{
    engine::{BatchStream, Engine, Fetched},
    postgres::{Frozen, Live},
};

/// Accepts any SQL, so it never leaves this crate. Agents reach it only through `Guarded`.
#[derive(Clone)]
pub(crate) enum Backend {
    Files(Arc<Engine>),
    /// Every query sees the current rows.
    Live(Arc<Live>),
    /// Every query sees the rows of one transaction.
    Frozen(Arc<Frozen>),
}

impl Backend {
    pub(crate) const fn dialect(&self) -> SqlDialect {
        match self {
            Self::Files(_) => SqlDialect::DataFusion,
            Self::Live(_) | Self::Frozen(_) => SqlDialect::Postgres,
        }
    }

    pub(crate) async fn fetch(
        &self,
        sql: &str,
        row_limit: u32,
        limits: &QueryLimits,
    ) -> Result<Fetched, DataError> {
        match self {
            Self::Files(engine) => engine.fetch(sql, row_limit, limits).await,
            Self::Live(server) => server.fetch(sql, row_limit, limits).await,
            Self::Frozen(server) => server.fetch(sql, row_limit, limits).await,
        }
    }

    /// Whole tables. `columns` are the output columns of `sql`, in order: PostgreSQL does not
    /// announce the scale of a `numeric`, and all batches of a stream need one type.
    pub(crate) async fn stream(
        &self,
        sql: &str,
        columns: &[ColumnSchema],
    ) -> Result<(arrow_schema::SchemaRef, BatchStream), DataError> {
        match self {
            Self::Files(engine) => engine.stream(sql, CancellationToken::new()).await,
            Self::Frozen(server) => server.stream(sql, columns).await,
            Self::Live(_) => Err(crate::reason::connect(
                "partition files need a snapshot of the database",
            )),
        }
    }

    /// Queries that can run at once without waiting for each other.
    pub(crate) const fn parallelism(&self) -> usize {
        match self {
            Self::Files(_) | Self::Live(_) => 4,
            Self::Frozen(_) => 1,
        }
    }
}
