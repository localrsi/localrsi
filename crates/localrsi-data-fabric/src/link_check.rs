//! Phase 3B only: one real call into DataFusion and the Postgres driver (plus optional S3), so
//! that the linker keeps them (`02` ARC-28).

use std::{path::Path, time::Duration};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use datafusion::{
    dataframe::DataFrameWriteOptions,
    prelude::{ParquetReadOptions, SessionContext},
};
use localrsi_types::error::Cause;
#[cfg(feature = "s3")]
use object_store::{ObjectStoreExt, aws::AmazonS3Builder, path::Path as ObjectPath};
use sqlx::{
    ConnectOptions,
    postgres::{PgConnectOptions, PgSslMode},
};

/// Writes Parquet files below `dir`, then joins, groups and windows over them.
pub async fn datafusion(dir: &Path) -> Result<String, Cause> {
    let context = SessionContext::new();
    let at = |name: &str| format!("{}/{name}", dir.display());
    let rows = context
        .sql("SELECT value AS id, value % 7 AS grp FROM generate_series(1, 1000)")
        .await?;
    let plain = DataFrameWriteOptions::new;
    rows.clone()
        .write_parquet(&at("a.parquet"), plain(), None)
        .await?;
    rows.write_parquet(&at("b.parquet"), plain(), None).await?;
    let parquet = ParquetReadOptions::default();
    context
        .register_parquet("a", at("a.parquet"), parquet.clone())
        .await?;
    context
        .register_parquet("b", at("b.parquet"), parquet)
        .await?;
    let result = context
        .sql(
            "WITH g AS (SELECT a.grp, COUNT(*) AS n, AVG(b.id) AS m, starts_with('ab', 'a') AS r \
             FROM a JOIN b ON a.id = b.id GROUP BY a.grp) \
             SELECT CAST(SUM(n) OVER (ORDER BY grp) AS BIGINT) AS total FROM g ORDER BY total DESC LIMIT 1",
        )
        .await?
        .collect()
        .await?;
    let total = result
        .first()
        .and_then(|batch| batch.column(0).as_primitive_opt::<Int64Type>())
        .and_then(|column| column.iter().next().flatten());
    if total == Some(1000) {
        Ok("DataFusion join over Parquet".to_owned())
    } else {
        Err(format!("DataFusion returned {total:?}").into())
    }
}

/// Must fail: port 1 on loopback refuses connections. Nothing leaves the machine.
pub async fn clients() -> Result<String, Cause> {
    let postgres = PgConnectOptions::new_without_pgpass()
        .host("127.0.0.1")
        .port(1)
        .username("none")
        .ssl_mode(PgSslMode::Require);
    let connected = tokio::time::timeout(Duration::from_secs(5), postgres.connect()).await?;
    if connected.is_ok() {
        return Err("a Postgres server answered on port 1".into());
    }
    #[cfg(feature = "s3")]
    {
        let store = AmazonS3Builder::new()
            .with_bucket_name("none")
            .with_region("none")
            .with_endpoint("http://127.0.0.1:1")
            .with_allow_http(true)
            .with_access_key_id("none")
            .with_secret_access_key("none")
            .with_retry(object_store::RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
            .build()?;
        if store.get(&ObjectPath::from("none")).await.is_ok() {
            return Err("an S3 server answered on port 1".into());
        }
    }
    Ok("sqlx Postgres client, refused as expected".to_owned())
}
