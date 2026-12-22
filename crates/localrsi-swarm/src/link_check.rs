//! Phase 3B only: one real call into `sqlx`, `croner`, `jiff` and `serde-saphyr`, so that the
//! linker keeps them (`02` ARC-28).

use std::path::Path;

use localrsi_types::{error::Cause, id::RunId};

use crate::store::sqlite::Databases;

pub async fn sqlite(project_dir: &Path) -> Result<String, Cause> {
    let databases = Databases::open(project_dir, RunId([0; 16])).await?;
    let version: String = sqlx::query_scalar("SELECT sqlite_version()")
        .fetch_one(&databases.readers)
        .await?;
    databases.close().await;
    Ok(format!("SQLite {version}, four databases migrated"))
}

/// What `watch` needs: a program document and the next run of a cron line in a named time zone.
pub fn schedule() -> Result<String, Cause> {
    let program: std::collections::BTreeMap<String, String> =
        serde_saphyr::from_str("cron: \"0 9 * * MON\"\nzone: Europe/Berlin\n")?;
    let field = |name: &str| program.get(name).ok_or("field missing");
    let start = jiff::civil::date(2026, 1, 1).at(0, 0, 0, 0);
    let start = start.in_tz(field("zone")?)?;
    let cron: croner::Cron = field("cron")?.parse()?;
    let next = cron.find_next_occurrence(&start, false)?;
    let expected = jiff::civil::date(2026, 1, 5).at(9, 0, 0, 0);
    if next.datetime() == expected {
        Ok("YAML, cron and time zone".to_owned())
    } else {
        Err(format!("next run at {next}").into())
    }
}
