//! `ProjectStore` and `PredictionLedger` on `project.db`.

use async_trait::async_trait;
use localrsi_types::{
    cluster::ClusterNode,
    error::StoreError,
    id::{ContentHash, NodeId, PredictionId, ProgramId, TrainingJobId},
    inference::LoraAdapterRef,
    num::{FiniteF64, UnitF64},
    program::{
        CalibrationSummary, CompiledProgram, PredictionDraft, PredictionOutcome, PredictionRecord,
        ProgramHealth,
    },
    schema,
    store::{PredictionLedger, ProgramRecord, ProjectStore},
    time::UnixMillis,
};
use sqlx::{Sqlite, Transaction, sqlite::SqliteRow};

use super::{
    access::{conflict, db, get, hash, int, key, missing, tag, unsigned, untag},
    recipes::Recipe,
    sqlite::{Databases, Value, backend, execute},
};

fn finite(row: &SqliteRow, column: &str) -> Result<FiniteF64, StoreError> {
    FiniteF64::new(get(row, column)?).map_err(backend)
}

/// `prev_hash` of the first record: the program ID, padded with zeros.
fn genesis(program: ProgramId) -> ContentHash {
    let mut bytes = [0; 32];
    bytes[..16].copy_from_slice(&program.0);
    ContentHash(bytes)
}

fn record_hash(prev_hash: ContentHash, draft: &PredictionDraft) -> Result<ContentHash, StoreError> {
    let draft = ContentHash::of_json("localrsi.prediction_record.v1", draft)?;
    Ok(ContentHash::of_parts(
        "localrsi.prediction_record.v1",
        &[&prev_hash.0, &draft.0],
    ))
}

fn prediction(row: &SqliteRow) -> Result<PredictionRecord, StoreError> {
    Ok(PredictionRecord {
        seq: unsigned(row, "seq")?,
        draft: PredictionDraft {
            schema_version: unsigned(row, "schema_version")? as u32,
            prediction_id: PredictionId(key(row, "prediction_id")?),
            program_id: ProgramId(key(row, "program_id")?),
            as_of: UnixMillis(get(row, "as_of_ms")?),
            resolves_at: UnixMillis(get(row, "resolves_at_ms")?),
            point: finite(row, "point")?,
            lower: finite(row, "lower_bound")?,
            upper: finite(row, "upper_bound")?,
            inputs_hash: hash(row, "inputs_hash")?,
        },
        prev_hash: hash(row, "prev_hash")?,
        record_hash: hash(row, "record_hash")?,
    })
}

fn yaml(program: &CompiledProgram) -> Result<String, StoreError> {
    serde_saphyr::to_string(program).map_err(backend)
}

impl Databases {
    /// For what has to survive power loss: a prediction is worth nothing if it could have been
    /// written after its outcome. The level stays, because this file has few writes.
    async fn begin_project(&self) -> Result<Transaction<'static, Sqlite>, StoreError> {
        sqlx::query("PRAGMA synchronous = FULL")
            .execute(&self.project)
            .await
            .map_err(db)?;
        self.project.begin_with("BEGIN IMMEDIATE").await.map_err(db)
    }
}

#[async_trait]
impl PredictionLedger for Databases {
    async fn append(&self, draft: &PredictionDraft) -> Result<PredictionRecord, StoreError> {
        let mut tx = self.begin_project().await?;
        let known = sqlx::query("SELECT * FROM predictions WHERE prediction_id = ?1")
            .bind(draft.prediction_id.0.as_slice())
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
        if let Some(known) = known {
            let known = prediction(&known)?;
            return if known.draft == *draft {
                Ok(known)
            } else {
                Err(conflict("predicted", "predicted differently"))
            };
        }
        let now = self.now();
        if draft.resolves_at <= now {
            return Err(conflict("resolved", "predicted"));
        }
        let last = sqlx::query("SELECT seq, record_hash FROM predictions WHERE program_id = ?1 ORDER BY seq DESC LIMIT 1")
            .bind(draft.program_id.0.as_slice())
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
        let (seq, prev_hash) = match last {
            Some(last) => (unsigned(&last, "seq")? + 1, hash(&last, "record_hash")?),
            None => (1, genesis(draft.program_id)),
        };
        let record = PredictionRecord {
            seq,
            draft: draft.clone(),
            prev_hash,
            record_hash: record_hash(prev_hash, draft)?,
        };
        let sql = "INSERT INTO predictions (prediction_id, program_id, seq, schema_version, as_of_ms, resolves_at_ms, \
                       point, lower_bound, upper_bound, inputs_hash, prev_hash, record_hash, recorded_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)";
        sqlx::query(sql)
            .bind(draft.prediction_id.0.as_slice())
            .bind(draft.program_id.0.as_slice())
            .bind(int(seq)?)
            .bind(i64::from(draft.schema_version))
            .bind(draft.as_of.0)
            .bind(draft.resolves_at.0)
            .bind(draft.point.get())
            .bind(draft.lower.get())
            .bind(draft.upper.get())
            .bind(draft.inputs_hash.0.as_slice())
            .bind(prev_hash.0.as_slice())
            .bind(record.record_hash.0.as_slice())
            .bind(now.0)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(record)
    }

    async fn due(
        &self,
        program: ProgramId,
        now: UnixMillis,
        limit: u32,
    ) -> Result<Vec<PredictionRecord>, StoreError> {
        let sql = "SELECT p.* FROM predictions AS p LEFT JOIN prediction_outcomes AS o USING (prediction_id) \
                   WHERE p.program_id = ?1 AND p.resolves_at_ms <= ?2 AND o.prediction_id IS NULL \
                   ORDER BY p.resolves_at_ms, p.seq LIMIT ?3";
        let rows = sqlx::query(sql)
            .bind(program.0.as_slice())
            .bind(now.0)
            .bind(i64::from(limit))
            .fetch_all(&self.project)
            .await
            .map_err(db)?;
        rows.iter().map(prediction).collect()
    }

    /// The first outcome of a prediction stays.
    async fn score(&self, outcome: &PredictionOutcome) -> Result<(), StoreError> {
        let sql = "INSERT INTO prediction_outcomes (prediction_id, actual, covered, absolute_error, scored_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT (prediction_id) DO NOTHING";
        sqlx::query(sql)
            .bind(outcome.prediction_id.0.as_slice())
            .bind(outcome.actual.get())
            .bind(outcome.covered)
            .bind(outcome.absolute_error.get())
            .bind(outcome.scored_at.0)
            .execute(&self.project)
            .await
            .map(drop)
            .map_err(db)
    }

    async fn calibration(
        &self,
        program: ProgramId,
        window: u32,
    ) -> Result<CalibrationSummary, StoreError> {
        let spec = self.program(program).await?.program.body.prediction;
        let mut connection = self.project.acquire().await.map_err(db)?;
        let sql = "SELECT COUNT(o.prediction_id) AS scored, COUNT(*) AS made FROM predictions \
                   LEFT JOIN prediction_outcomes AS o USING (prediction_id) WHERE program_id = ?1";
        let counts = sqlx::query(sql)
            .bind(program.0.as_slice())
            .fetch_one(&mut *connection)
            .await
            .map_err(db)?;
        let scored = unsigned(&counts, "scored")?;
        let values = [
            ("program", Value::Blob(&program.0)),
            ("window", Value::Int(i64::from(window))),
        ];
        let recent = execute(&mut connection, Recipe::Calibration, &values)
            .await
            .map_err(db)?;
        let recent = recent.ok_or_else(|| missing("calibration"))?;
        let coverage: Option<f64> = get(&recent, "coverage")?;
        let error: Option<f64> = get(&recent, "mean_absolute_error")?;
        let health = match (coverage, spec) {
            (Some(coverage), Some(spec)) if scored >= u64::from(window) => {
                if coverage < spec.min_coverage.get() {
                    ProgramHealth::Degraded
                } else {
                    ProgramHealth::Healthy
                }
            }
            (_, Some(_)) => ProgramHealth::Warming,
            // Nothing is predicted, so there is nothing to wait for.
            (_, None) => ProgramHealth::Healthy,
        };
        Ok(CalibrationSummary {
            program_id: program,
            scored,
            pending: unsigned(&counts, "made")? - scored,
            coverage: coverage.map(UnitF64::new).transpose().map_err(backend)?,
            mean_absolute_error: error.map(FiniteF64::new).transpose().map_err(backend)?,
            health,
        })
    }

    async fn verify_chain(&self, program: ProgramId) -> Result<Option<u64>, StoreError> {
        const PAGE: i64 = 512;
        let sql =
            "SELECT * FROM predictions WHERE program_id = ?1 AND seq > ?2 ORDER BY seq LIMIT ?3";
        let (mut seq, mut prev_hash) = (0, genesis(program));
        loop {
            let rows = sqlx::query(sql)
                .bind(program.0.as_slice())
                .bind(int(seq)?)
                .bind(PAGE)
                .fetch_all(&self.project)
                .await
                .map_err(db)?;
            for row in &rows {
                seq += 1;
                // A record that cannot be read is a bad record.
                let good = prediction(row).is_ok_and(|record| {
                    record.seq == seq
                        && record.prev_hash == prev_hash
                        && record_hash(prev_hash, &record.draft)
                            .is_ok_and(|hash| hash == record.record_hash)
                });
                if !good {
                    return Ok(Some(seq));
                }
                prev_hash = hash(row, "record_hash")?;
            }
            if (rows.len() as i64) < PAGE {
                return Ok(None);
            }
        }
    }
}

#[async_trait]
impl ProjectStore for Databases {
    async fn put_program(&self, program: &CompiledProgram) -> Result<(), StoreError> {
        let body = yaml(program)?;
        let sql = "INSERT INTO programs (program_id, finding, source_run_id, source_receipt, certificate, schema_version, \
                                         body_yaml, health, created_ms) \
                   VALUES (?1, ?2, ?8, ?3, ?4, ?5, ?6, 'warming', ?7) ON CONFLICT (program_id) DO NOTHING";
        sqlx::query(sql)
            .bind(program.program_id.0.as_slice())
            .bind(program.finding.as_str())
            .bind(program.source_receipt.0.as_slice())
            .bind(program.certificate.0.as_slice())
            .bind(i64::from(program.schema_version))
            .bind(body)
            .bind(self.now().0)
            .bind(self.run.0.as_slice())
            .execute(&self.project)
            .await
            .map(drop)
            .map_err(db)
    }

    async fn program(&self, id: ProgramId) -> Result<ProgramRecord, StoreError> {
        let row = sqlx::query(
            "SELECT body_yaml, health, last_run_ms FROM programs WHERE program_id = ?1",
        )
        .bind(id.0.as_slice())
        .fetch_optional(&self.project)
        .await
        .map_err(db)?;
        let row = row.ok_or_else(|| missing(format!("program {id}")))?;
        let program: CompiledProgram =
            serde_saphyr::from_str(get(&row, "body_yaml")?).map_err(backend)?;
        schema::check(
            "compiled_program",
            program.schema_version,
            schema::COMPILED_PROGRAM,
        )?;
        Ok(ProgramRecord {
            program,
            health: untag(get(&row, "health")?)?,
            last_run: get::<Option<i64>>(&row, "last_run_ms")?.map(UnixMillis),
        })
    }

    async fn record_program_run(
        &self,
        id: ProgramId,
        at: UnixMillis,
        health: ProgramHealth,
    ) -> Result<(), StoreError> {
        let done =
            sqlx::query("UPDATE programs SET last_run_ms = ?2, health = ?3 WHERE program_id = ?1")
                .bind(id.0.as_slice())
                .bind(at.0)
                .bind(tag(&health)?)
                .execute(&self.project)
                .await
                .map_err(db)?;
        if done.rows_affected() == 1 {
            Ok(())
        } else {
            Err(missing(format!("program {id}")))
        }
    }

    async fn put_adapter(
        &self,
        job: TrainingJobId,
        adapter: &LoraAdapterRef,
    ) -> Result<(), StoreError> {
        let sql = "INSERT INTO adapters (adapter_hash, base_model, job_id, version, state, body_json, created_ms) \
                   VALUES (?1, ?2, ?3, ?4, 'candidate', ?5, ?6) ON CONFLICT (adapter_hash) DO NOTHING";
        sqlx::query(sql)
            .bind(adapter.adapter_hash.0.as_slice())
            .bind(adapter.base_model.as_str())
            .bind(job.0.as_slice())
            .bind(int(adapter.version)?)
            .bind(serde_json::to_string(adapter)?)
            .bind(self.now().0)
            .execute(&self.project)
            .await
            .map(drop)
            .map_err(db)
    }

    async fn promote_adapter(
        &self,
        adapter: ContentHash,
        receipt: ContentHash,
    ) -> Result<(), StoreError> {
        let mut tx = self.begin_project().await?;
        let values = [
            ("adapter", Value::Blob(&adapter.0)),
            ("receipt", Value::Blob(&receipt.0)),
        ];
        let row = execute(&mut tx, Recipe::PromoteAdapter, &values)
            .await
            .map_err(db)?;
        row.ok_or_else(|| missing(format!("adapter {adapter}")))?;
        tx.commit().await.map_err(db)
    }

    async fn active_adapter(&self, base_model: &str) -> Result<Option<LoraAdapterRef>, StoreError> {
        let row = sqlx::query(
            "SELECT body_json FROM adapters WHERE base_model = ?1 AND state = 'active'",
        )
        .bind(base_model)
        .fetch_optional(&self.project)
        .await
        .map_err(db)?;
        row.map(|row| Ok(serde_json::from_str(get(&row, "body_json")?)?))
            .transpose()
    }

    async fn put_node(&self, node: &ClusterNode) -> Result<(), StoreError> {
        let sql = "INSERT INTO cluster_nodes (node_id, name, role, address, certificate_hash, body_json, paired_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
                   ON CONFLICT (node_id) DO UPDATE SET name = excluded.name, role = excluded.role, \
                       address = excluded.address, certificate_hash = excluded.certificate_hash, \
                       body_json = excluded.body_json";
        sqlx::query(sql)
            .bind(node.node_id.0.as_slice())
            .bind(node.name.as_str())
            .bind(tag(&node.role)?)
            .bind(node.address.as_str())
            .bind(node.certificate_fingerprint.0.as_slice())
            .bind(serde_json::to_string(node)?)
            .bind(self.now().0)
            .execute(&self.project)
            .await
            .map(drop)
            .map_err(db)
    }

    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError> {
        let rows =
            sqlx::query("SELECT body_json FROM cluster_nodes WHERE revoked = 0 ORDER BY node_id")
                .fetch_all(&self.project)
                .await
                .map_err(db)?;
        rows.iter()
            .map(|row| Ok(serde_json::from_str(get(row, "body_json")?)?))
            .collect()
    }

    async fn revoke_node(&self, id: NodeId) -> Result<(), StoreError> {
        let done = sqlx::query("UPDATE cluster_nodes SET revoked = 1 WHERE node_id = ?1")
            .bind(id.0.as_slice())
            .execute(&self.project)
            .await
            .map_err(db)?;
        if done.rows_affected() == 1 {
            Ok(())
        } else {
            Err(missing(format!("node {id}")))
        }
    }
}
